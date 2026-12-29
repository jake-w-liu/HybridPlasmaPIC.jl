include("pec_particles_kernels.jl")

const _CYP_CONTEXT = "CUDA PEC Yee electromagnetic PIC"
const _CYP_TALLY = 10
include("pec_intervals.jl")
const _CYPMotion = Tuple{_CHF,NTuple{3,_CHF}}
const _CYPParticleBinding = Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}
const _CYPLedger = @NamedTuple{
    opening_kinetic::Float64,
    kinetic::Float64,
    opening_field_energy::Float64,
    field_energy::Float64,
    current_work::Float64,
    field_work_defect::Float64,
    particle_work_defect::Float64,
    left_plate_charge::Float64,
    right_plate_charge::Float64,
    wall_impulse::NTuple{2,Float64},
    contacts::NTuple{2,Int},
    wall_work::Float64,
    continuity_residual::Float64,
    gauss_residual::Float64,
}

const _CYPSolve = @NamedTuple{
    iterations::Int,
    velocity_residual::Float64,
    ampere_residual::Float64,
    scaled_residual::Float64,
}
const _CYPImplicitLedger =
    NamedTuple{(fieldnames(_CYPLedger)..., :nonlinear),Tuple{fieldtypes(_CYPLedger)...,_CYPSolve}}

struct _CYPIteration
    velocity::Vector{NTuple{3,_CHF}}
    electric::NTuple{2,_CHF}
    status::_CHStatus
end

struct _CYPECFields
    E::NTuple{3,_CHF}
    B::NTuple{2,_CHF}
    Q::_CHF
end

struct _CYPCycle
    fields::_CYPECFields
    motion::Vector{_CYPMotion}
    impulse::NTuple{3,_CHF}
end

mutable struct _ResidentCUDAYeePEC{C,L} <: _CH.CUDAYeeEMStepper
    # Only a validated restart may change the ordered population counts.
    const construction::C
    configuration::C
    const layout::L
    const species::Vector{_CHParticle}
    const owners::Tuple{Vararg{_CHParticle}}
    binding::Vector{_CYPParticleBinding}
    fields::_CYPECFields
    previous::_CYPECFields
    candidate::_CYPECFields
    motion::Vector{_CYPMotion}
    previous_motion::Vector{_CYPMotion}
    impulse::NTuple{3,_CHF}
    next_impulse::NTuple{3,_CHF}
    cycles::Union{Nothing,_CYPCycle}
    iteration::Union{Nothing,_CYPIteration}
    const bins::_CHStatus
    const opening_Q::_CHF
    const scan_rhs::_CHF
    const scan::_CHF
    const residuals::NTuple{2,_CHF}
    const tally::_CHF
    const plates::_CHF
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    time::Float64
    step::Int
    interval::typeof(_CYP_ORIGIN)
    ledger::Union{_CYPLedger,_CYPImplicitLedger}
end

_cyp_impulse(n) = (_ch_float(n), _ch_float(n + 1), _ch_float(n + 1))
_cyp_fields(n) = _CYPECFields(_cyp_impulse(n), _cyv_pair(n), _ch_float(n + 1))
_cyp_arrays(f::_CYPECFields) = (f.E..., f.B..., f.Q)
_cyp_transverse(f::_CYPECFields) = _CUDAYeeVacuumFields(Base.tail(f.E), f.B)

function _cyp_layout(n)
    nodes = n + 1
    return (;
        n,
        oldQ = 0,
        newQ = nodes,
        Ix = 2nodes,
        Iy = 2nodes + n,
        Iz = 3nodes + n,
        tally = 4nodes + n,
        stride = 4nodes + n + _CYP_TALLY,
    )
end

function _cyp_storage(st, species)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CYP_CONTEXT requires nearest rounding and gradual underflow"))
    cfg, layout = st.configuration, st.layout
    isequal((; cfg..., counts = st.construction.counts), st.construction) ||
        throw(ArgumentError("$_CYP_CONTEXT fixed configuration changed"))
    k = length(cfg.counts)
    length(st.species) == k || throw(ArgumentError("$_CYP_CONTEXT species count changed"))
    axes(species, 1) == Base.OneTo(k) &&
        length(st.binding) == length(st.motion) == length(st.previous_motion) == k ||
        throw(ArgumentError("$_CYP_CONTEXT requires its ordered populations"))
    cycle = st.cycles
    (
        cycle === nothing ? !hasproperty(cfg, :subcycles) :
        hasproperty(cfg, :subcycles) && length(cycle.motion) == k
    ) || throw(ArgumentError("$_CYP_CONTEXT fine workspace differs from the schedule"))
    arrays = Any[]
    function add(a, count)
        _ch_leaf(a, count, st.context, st.device)
        push!(arrays, a)
        return nothing
    end
    for i = 1:k
        ps = species[i]
        q, m, _ = cfg.factors[i]
        ps === st.species[i] === st.owners[i] && isequal((ps.q, ps.m), (q, m)) || throw(
            ArgumentError("$_CYP_CONTEXT population object, order or original factors changed"),
        )
        leaves = _ch_binding(ps)
        all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
            throw(ArgumentError("$_CYP_CONTEXT particle storage changed"))
        for a in leaves
            add(a, cfg.counts[i])
        end
        for (x, v) in (st.motion[i], st.previous_motion[i]), a in (x, v...)
            add(a, cfg.counts[i])
        end
    end
    n = layout.n
    states = (st.fields, st.previous, st.candidate)
    impulses = (st.impulse, st.next_impulse)
    if cycle !== nothing
        for (i, (x, v)) in enumerate(cycle.motion), a in (x, v...)
            add(a, cfg.counts[i])
        end
        states = (states..., cycle.fields)
        impulses = (impulses..., cycle.impulse)
    end
    work = st.iteration
    (work !== nothing) == hasproperty(cfg, :implicit) ||
        throw(ArgumentError("$_CYP_CONTEXT nonlinear workspace differs from its method"))
    if work !== nothing
        length(work.velocity) == k ||
            throw(ArgumentError("$_CYP_CONTEXT trial population count changed"))
        for (i, v) in enumerate(work.velocity), a in v
            add(a, cfg.counts[i])
        end
        for a in work.electric
            add(a, n + 1)
        end
        add(work.status, 7)
    end
    for f in states
        for a in (f.E[1], f.B...)
            add(a, n)
        end
        for a in (Base.tail(f.E)..., f.Q)
            add(a, n + 1)
        end
    end
    for I in impulses, i = 1:3
        add(I[i], i == 1 ? n : n + 1)
    end
    for (a, count) in (
        (st.bins, layout.stride * _CYP_BINS),
        (st.opening_Q, n + 1),
        (st.scan_rhs, n),
        (st.scan, n),
        (st.residuals[1], n + 1),
        (st.residuals[2], n + 1),
        (st.tally, _CYP_TALLY),
        (st.plates, 2),
        (st.status, 3),
    )
        add(a, count)
    end
    _ch_independent(arrays)
    return nothing
end

function _cyp_operation(f, st, species)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("$_CYP_CONTEXT state already has an active operation"))
    try
        _cyp_storage(st, species)
        _cyp_clock(st.configuration, st.time, st.step, st.interval) ||
            throw(ArgumentError("$_CYP_CONTEXT clock differs from its accepted phase"))
        return _cyv_scope(f, st.context, st.stream)
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _cyp_field_values(st, f)
    n = st.layout.n
    fill!(st.status, Int64(0))
    _ch_enqueue!(st, "PEC Yee vacuum fields", _cyv_pec_values!, n + 1, Base.tail(f.E), f.B)
    _ch_enqueue!(st, "PEC PIC longitudinal field", _ch_vector_values!, n, (f.E[1],))
    _ch_enqueue!(st, "PEC PIC nodal charge", _ch_vector_values!, n + 1, (f.Q,))
    return _ch_status!(st.status, st.stream, "PEC PIC opening fields")
end

function _cyp_extract!(st, out, offset, launch::F = _ch_launch!, queue = st) where {F}
    return launch(
        queue,
        "PEC PIC represented sum",
        _cyp_bins_to_vector!,
        length(out),
        out,
        st.bins,
        st.layout.stride,
        offset,
    )
end

function _cyp_bootstrap!(st, f)
    n, left = st.layout.n, st.configuration.left_electric
    _ch_launch!(st, "PEC PIC Gauss source", _cyp_gauss_rhs!, n, st.scan_rhs, f.Q)
    accumulate!(+, st.scan, st.scan_rhs)
    _ch_launch!(st, "PEC PIC Gauss field", _cyp_gauss_bias!, n, f.E[1], st.scan, left)
    return nothing
end

function _cyp_charge_residuals!(st, opening, final, impulse, launch::F) where {F}
    layout = st.layout
    return launch(
        st,
        "PEC PIC charge continuity and Gauss law",
        _cyp_residuals!,
        layout.n + 1,
        st.residuals...,
        final.E[1],
        final.Q,
        opening.Q,
        impulse[1],
    )
end

function _cyp_constraints(st, opening, final, impulse, absQ, step)
    _cyp_charge_residuals!(st, opening, final, impulse, _ch_launch!)
    return _cyp_check_constraints(st, final, absQ, step)
end

function _cyp_check_constraints(st, final, absQ, step)
    layout = st.layout
    gauss, continuity = map(maximum, st.residuals)
    ex = maximum(abs, final.E[1])
    # Deposited bins round once independently of population or block order.
    # The allowed Gauss residual also covers initialization scan depth
    # and accumulated rounded Ampère updates.
    Q = _CH._exact_rational
    tol = Q(eps(Float64)) * 64
    depth = 8 * (1 + ndigits(layout.n, base = 2)) + BigInt(step)
    Q(continuity) <= tol * Q(absQ) && Q(gauss) <= tol * depth * Q(max(absQ, ex)) || throw(
        ArgumentError(
            "$_CYP_CONTEXT charge continuity or interior Gauss residual exceeds its envelope",
        ),
    )
    return gauss, continuity
end

function _cyp_measure(st, opening, final, impulse, step; seed = false)
    cfg, layout = st.configuration, st.layout
    # The opening check drained seed kernels. Otherwise preserve the
    # first error from any closing kick through all mesh-only receipts.
    seed && fill!(st.status, Int64(0))
    _ch_enqueue!(
        st,
        "PEC PIC field and current work",
        _cyp_energy!,
        layout.n + 1,
        st.bins,
        layout,
        final.E,
        final.B,
        opening.E,
        opening.B,
        impulse,
        only(cfg.dx),
        cfg.electric_energy,
        cfg.magnetic_energy,
    )
    _cyp_extract!(st, st.tally, layout.tally, _ch_enqueue!)
    _cyp_charge_residuals!(st, opening, final, impulse, _ch_enqueue!)
    _ch_enqueue!(
        st,
        "PEC PIC induced plate charge",
        _cyp_plates!,
        2,
        st.plates,
        final.E[1],
        final.Q,
    )
    _ch_status!(st.status, st.stream, "PEC PIC closing kick, charge and work")
    absQ, oldK, K, leftP, rightP, leftN, rightN, H0, H, W = Array(st.tally)
    gauss, continuity = _cyp_check_constraints(st, final, absQ, step)
    σL, σR = Array(st.plates)
    fdefect = (H - H0) + W
    pdefect = (K - (seed ? K : oldK)) - W
    isfinite(fdefect) && isfinite(pdefect) ||
        throw(ArgumentError("$_CYP_CONTEXT field or particle work residual is nonfinite"))
    return (;
        opening_kinetic = seed ? K : oldK,
        kinetic = K,
        opening_field_energy = H0,
        field_energy = H,
        current_work = W,
        field_work_defect = fdefect,
        particle_work_defect = pdefect,
        left_plate_charge = σL,
        right_plate_charge = σR,
        wall_impulse = (leftP, rightP),
        contacts = (Int(leftN), Int(rightN)),
        wall_work = 0.0,
        continuity_residual = continuity,
        gauss_residual = gauss,
    ),
    absQ
end

function _cyp_schema(cfg)
    mover = _cye_rel_policy(cfg) === nothing ? 1 : 2
    base = hasproperty(cfg, :subcycles) ? mover + 2 : mover
    base += 4Int(hasproperty(cfg, :implicit))
    return base + 8Int(_cyp_variable(cfg))
end

function _cyp_mover(cfg, index)
    rel = _cye_rel_policy(cfg)
    rel === nothing && return nothing
    hasproperty(cfg, :implicit) && return (; cfg.c, rel.light, rel.power)
    return (; cfg.c, rel.light, rel.power, rel.kicks[index]...)
end

function _cyp_seed!(st, species, f, impulse)
    cfg, layout = st.configuration, st.layout
    L, dx = only(cfg.L), only(cfg.dx)
    fill!(st.bins, 0)
    foreach(a -> fill!(a, 0.0), impulse)
    for (index, (ps, (q, m, _))) in enumerate(zip(species, cfg.factors))
        _ch_launch!(
            st,
            "PEC PIC opening particles",
            _cyp_seed_particles!,
            length(ps.weight),
            st.bins,
            layout,
            only(ps.x),
            ps.v,
            ps.weight,
            q,
            m,
            L,
            dx,
            _cyp_mover(cfg, index),
        )
    end
    _cyp_extract!(st, f.Q, layout.newQ)
    _cyp_bootstrap!(st, f)
    _cyp_field_values(st, f)
    ledger = first(_cyp_measure(st, f, f, impulse, 0; seed = true))
    return hasproperty(cfg, :implicit) ? (; ledger..., nonlinear = _CYPSolve((0, 0.0, 0.0, 0.0))) :
           ledger
end

function _cyp_sources!(st, species, input, old, next, impulse, motions, work, cfg, initial = false)
    layout = st.layout
    n, L, dx, h = layout.n, only(cfg.L), only(cfg.dx), get(cfg, :fine_dt, cfg.dt)
    fill!(st.bins, 0)
    # Only the drift reads particle-indexed data from the opening.
    # Later mesh kernels use fixed lengths and valid slot numbers even
    # if a rejected marker left a partial sum. Check the shared error
    # flag before any gather from the proposed particle positions.
    queue = work === nothing ? st : work
    fill!(queue.status, Int64(0))
    for (index, (ps, (x, v), (q, m, qm))) in enumerate(zip(species, motions, cfg.factors))
        x0, v0 = input === nothing ? (only(ps.x), ps.v) : input[index]
        _ch_enqueue!(
            queue,
            "PEC PIC drift and plate contact",
            _cyp_drift!,
            length(ps.weight),
            st.bins,
            layout,
            x,
            v,
            x0,
            v0,
            ps.weight,
            q,
            m,
            qm,
            old.E,
            old.B,
            h,
            L,
            dx,
            _cyp_mover(cfg, index),
            work === nothing ? nothing : initial ? v0 : work.velocity[index],
        )
    end
    _cyp_extract!(st, st.opening_Q, layout.oldQ, _ch_enqueue!, queue)
    _ch_enqueue!(
        queue,
        "PEC PIC bound opening charge",
        _cye_replay_fields!,
        n + 1,
        (st.opening_Q,),
        (old.Q,),
    )
    _cyp_extract!(st, next.Q, layout.newQ, _ch_enqueue!, queue)
    for (a, offset) in zip(impulse, (layout.Ix, layout.Iy, layout.Iz))
        _cyp_extract!(st, a, offset, _ch_enqueue!, queue)
    end
    _ch_enqueue!(
        queue,
        "PEC PIC longitudinal Ampère",
        _cyp_axial_field!,
        n,
        next.E[1],
        old.E[1],
        impulse[1],
    )
    return nothing
end

include("pec_midpoint.jl")

function _cyp_fine!(st, species, input, old, next, impulse, motions, step, cfg)
    _cyp_field_values(st, old)
    layout = st.layout
    if hasproperty(cfg, :implicit)
        return _cyp_implicit_fine!(st, species, input, old, next, impulse, motions, step, cfg)
    end
    L, dx, h = only(cfg.L), only(cfg.dx), get(cfg, :fine_dt, cfg.dt)
    _cyp_sources!(st, species, input, old, next, impulse, motions, nothing, cfg)
    _cyv_pec_step!(
        st,
        _cyp_transverse(old),
        _cyp_transverse(next),
        Base.tail(impulse),
        _ch_enqueue!,
        cfg,
    )
    _ch_status!(st.status, st.stream, "PEC PIC Boris drift, plate contact and field update")
    fill!(st.status, Int64(0))
    for (index, (ps, (x, v), (_, m, qm))) in enumerate(zip(species, motions, cfg.factors))
        _ch_enqueue!(
            st,
            "PEC PIC closing Boris kick",
            _cyp_finish!,
            length(ps.weight),
            st.bins,
            layout,
            x,
            v,
            ps.weight,
            m,
            qm,
            next.E,
            next.B,
            h / 2,
            L,
            dx,
            _cyp_mover(cfg, index),
        )
    end
    return _cyp_measure(st, old, next, impulse, step)
end

include("pec_particles_subcycles.jl")

function _cyp_replay_vectors!(st, label, actual, expected)
    fill!(st.status, Int64(0))
    for (a, b) in zip(actual, expected)
        _ch_enqueue!(st, label, _cye_replay_fields!, length(a), (a,), (b,))
    end
    return _ch_status!(st.status, st.stream, label)
end

function _cyp_new_state(cfg, layout, owners, ctx, dev, stream)
    n = layout.n
    f, old, next = ntuple(_ -> _cyp_fields(n), 3)
    motion = map(_cye_position_velocity, collect(cfg.counts))
    prior = map(_cye_position_velocity, collect(cfg.counts))
    ledger = _CYPLedger((ntuple(_ -> 0.0, 9)..., (0.0, 0.0), (0, 0), 0.0, 0.0, 0.0))
    cycles =
        hasproperty(cfg, :subcycles) ?
        _CYPCycle(
            _cyp_fields(n),
            map(_cye_position_velocity, collect(cfg.counts)),
            _cyp_impulse(n),
        ) : nothing
    work = if hasproperty(cfg, :implicit)
        velocity = NTuple{3,_CHF}[ntuple(_ -> _ch_float(count), 3) for count in cfg.counts]
        _CYPIteration(velocity, _cyv_pair(n + 1), _CHStatus(undef, 7))
    end
    return _ResidentCUDAYeePEC(
        cfg,
        cfg,
        layout,
        owners,
        Tuple(owners),
        map(_ch_binding, owners),
        f,
        old,
        next,
        motion,
        prior,
        _cyp_impulse(n),
        _cyp_impulse(n),
        cycles,
        work,
        _CHStatus(undef, layout.stride * _CYP_BINS),
        _ch_float(n + 1),
        _ch_float(n),
        _ch_float(n),
        _cyv_pair(n + 1),
        _ch_float(_CYP_TALLY),
        _ch_float(2),
        _CHStatus(undef, 3),
        ctx,
        dev,
        stream,
        Threads.Atomic{Bool}(false),
        0.0,
        0,
        _CYP_ORIGIN,
        ledger,
    )
end

"""
    cuda_yee_pec_em_stepper(n, L, species; dt, c=1, left_electric=0, relativistic=false,
                            subcycles=1, implicit=nothing, variable_dt=false, E=nothing, B=nothing)

Construct a ready resident Float64 D1/3V CUDA electromagnetic PIC state with
two stationary PEC plates and specular particle reflection. Provide the two
transverse electric seeds at the `n+1` nodes, including zero plate values,
and the two magnetic seeds at the `n` cells. Longitudinal E is initialized
from particle charge and the left electric trace. The model uses CIC and
admits a represented normal flight shorter than one cell per fine step.
Pass `subcycles=s` for `s` synchronized particle and field updates of
exactly `dt/s` per publication. The CFL condition applies to that interval.
With `relativistic=true`, pass physical velocities as usual. The kick uses
proper momentum, and reflection transfers relativistic momentum to the plate.

Select a coupled midpoint update with `implicit=(atol=1e-13, rtol=1e-13,
max_iterations=64)`. The solver pairs the trajectory current with an
orbit-averaged Lorentz force. Both methods store physical velocities.
Each fine interval must satisfy the CFL and single-cell travel bounds.
Pass `variable_dt=true` for synchronized variable steps. Each positive
`step!(st; dt=h)` rebuilds the coefficients for `h/subcycles` when needed.
Omitting `dt` uses the constructor interval. A sequence of sub-CFL
explicit intervals can amplify short waves by parametric resonance.
Use a fixed step or the coupled midpoint method for long wave trains.
"""
function _CH.cuda_yee_pec_em_stepper(
    n::Tuple,
    L::Tuple,
    species::AbstractVector;
    dt::Real,
    c::Real = 1,
    left_electric::Real = 0,
    relativistic::Bool = false,
    subcycles = 1,
    implicit = nothing,
    variable_dt::Bool = false,
    E = nothing,
    B = nothing,
)
    h = _ch_positive("PEC PIC dt", _ch_duration(dt))
    fine, stages = _cyp_fine_duration(h, subcycles, variable_dt)
    cfg = _cyv_configuration(n, L, fine, c, (:pec,))
    n = only(cfg.n)
    dx = only(cfg.dx)
    Q = _CH._exact_rational
    n * Q(dx) == Q(only(cfg.L)) ||
        throw(ArgumentError("$_CYP_CONTEXT requires an exact represented uniform cell tiling"))
    layout = _cyp_layout(n)
    layout.stride <= fld(_CH_INDEX_LIMIT, _CYP_BINS) ||
        throw(ArgumentError("$_CYP_CONTEXT grid exceeds the deterministic source workspace range"))
    owners = _ch_populations(species)
    factors = map(ps -> _cye_factor(ps.q, ps.m), owners)
    count = Tuple(length(ps.weight) for ps in owners)
    # At most four path pieces from one marker contribute to one node.
    # Even a hot node then requires fewer than 57 signed accumulator bits.
    sum(BigInt, count) <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CYP_CONTEXT total population count exceeds the accumulator range"))
    mag = _CH._from_exact(Float64, Q(cfg.c)^2 * Q(dx) / 2)
    cfg = merge(
        cfg,
        (
            stencil = :pec_cic_specular_yee_kdk,
            source = :represented_split_path_dyadic_v1,
            wall = :stationary_elastic_one_contact,
            left_electric = _cye_signed(left_electric, "left electric trace"),
            electric_energy = _ch_positive("PEC PIC electric energy coefficient", dx / 2),
            magnetic_energy = _ch_positive("PEC PIC magnetic energy coefficient", mag),
            factors = Tuple((f.q, f.m, f.qm) for f in factors),
            counts = count,
        ),
    )
    if relativistic
        rel = if implicit === nothing
            _cye_rel_configuration(factors, cfg.dt, cfg.c)
        else
            power = Int32(exponent(cfg.c))
            (;
                policy = :proper_midpoint_physical_storage,
                beta2_max = _CYE_MAX_BETA2,
                light = ldexp(cfg.c, -power),
                power,
            )
        end
        cfg = (; cfg..., relativistic_mover = rel)
    end
    if implicit !== nothing
        controls = _cyp_implicit_controls(implicit)
        cfg = (; cfg..., stencil = :pec_cic_specular_midpoint, implicit = controls)
    end
    if stages > 1
        cfg = (; cfg..., dt = h, subcycles = stages, fine_dt = fine)
    end
    variable_dt && (cfg = (; cfg..., variable_dt = true))
    CUDA.functional() || throw(ArgumentError("$_CYP_CONTEXT requires a functional CUDA device"))
    ctx, dev = CUDA.context(only(first(owners).x)), CUDA.device(only(first(owners).x))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _cyv_scope(ctx, stream) do
            st = _cyp_new_state(cfg, layout, owners, ctx, dev, stream)
            _cyp_storage(st, owners)
            _cyv_seed!(Base.tail(st.fields.E), E, st)
            _cyv_seed!(st.fields.B, B, st)
            st.ledger = _cyp_seed!(st, owners, st.fields, st.impulse)
            foreach(copyto!, _cyp_arrays(st.previous), _cyp_arrays(st.fields))
            for (ps, (x, v)) in zip(owners, st.previous_motion)
                copyto!(x, only(ps.x))
                foreach(copyto!, v, ps.v)
            end
            CUDA.synchronize(stream)
            return st
        end
    end
end

_CH.cuda_yee_pec_em_stepper(n::Tuple, L::Tuple, ps::_CHParticle; kwargs...) =
    _CH.cuda_yee_pec_em_stepper(n, L, _CHParticle[ps]; kwargs...)

function _CH.step!(
    st::_ResidentCUDAYeePEC,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    return _cyp_operation(st, species) do
        variable = _cyp_variable(st.configuration)
        h = _ch_duration(dt, variable ? nothing : st.configuration.dt)
        if iszero(h)
            _cyp_field_values(st, st.fields)
            return st
        end
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        cfg = _cyp_active(st.configuration, h)
        interval = variable ? (time = st.time, step = st.step, dt = h) : _CYP_ORIGIN
        ledger = _cyp_propose!(
            st,
            species,
            st.fields,
            st.candidate,
            st.next_impulse,
            st.motion,
            step,
            cfg,
        )
        previous = _CYPMotion[(only(ps.x), ps.v) for ps in species]
        binding = _CYPParticleBinding[
            (x, v..., ps.weight, ps.id, ps.tag) for (ps, (x, v)) in zip(species, st.motion)
        ]
        CUDA.synchronize(st.stream)
        for (ps, (x, v)) in zip(species, st.motion)
            ps.x, ps.v = (x,), v
        end
        st.previous_motion, st.motion = previous, st.previous_motion
        st.fields, st.previous, st.candidate = st.candidate, st.fields, st.previous
        st.impulse, st.next_impulse = st.next_impulse, st.impulse
        st.interval = interval
        st.binding, st.time, st.step, st.ledger = binding, time, step, ledger
        return st
    end
end

_CH.step!(st::_ResidentCUDAYeePEC, dt::Real) = _CH.step!(st; dt)
_CH.step!(st::_ResidentCUDAYeePEC, species::AbstractVector, dt::Real) = _CH.step!(st, species; dt)
_CH.step!(st::_ResidentCUDAYeePEC, ps::_CHParticle; dt::Real = st.configuration.dt) =
    _CH.step!(st, _CHParticle[ps]; dt)
_CH.step!(st::_ResidentCUDAYeePEC, ps::_CHParticle, dt::Real) = _CH.step!(st, ps; dt)
_CH.maxwell_cfl(st::_ResidentCUDAYeePEC) = st.configuration.cfl
