include("../resident_yee_subcycles.jl")

const _MYE_CONTEXT = "Metal Yee electromagnetic PIC"
const _MYEVector = NTuple{3,_MESF}
const _MYEShape = Union{_MES.CIC,_MES.TSC,_MES.PCS}

struct _MetalYeeEMFields
    E::_MYEVector
    B::NTuple{2,_MESF}
    rho::_MESF
end

struct _MetalYeeEMMotion
    x::_MESF
    v::_MYEVector
end

mutable struct _ResidentMetalYeeEM{C,D,P,S<:_MYEShape,K} <: _MES.MetalYeeEMStepper
    const configuration::C
    const shape::S
    const device::D
    const species::P
    binding::Vector{_MESBinding}
    fields::_MetalYeeEMFields
    previous::_MetalYeeEMFields
    candidate::_MetalYeeEMFields
    motion::Vector{_MetalYeeEMMotion}
    previous_velocity::Vector{_MYEVector}
    last_impulse::_MYEVector
    candidate_impulse::_MYEVector
    cycles::K
    const work::_MESF
    const increment::_MESF
    const controls::_MESF
    const flag::_MESFlag
    initialized::Bool
    time::Float32
    step::Int
    const busy::Threads.Atomic{Bool}
end

_mye_vector(n) = ntuple(_ -> _mes_float(n), 3)
_mye_fields(n) = _MetalYeeEMFields(_mye_vector(n), _mvm_pair(n), _mes_float(n))
_mye_motion(n) = _MetalYeeEMMotion(_mes_float(n), _mye_vector(n))
_mye_position_velocity(n) = (_mes_float(n), _mye_vector(n))
_mye_arrays(f::_MetalYeeEMFields) = (f.E..., f.B..., f.rho)

_mye_shape_kernels(::_MES.CIC) =
    (locations = _mye_locations!, kick = _mye_kick!, drift = _mye_drift!, charge = _mes_charge!)
_mye_shape_kernels(::_MES.TSC) = (
    locations = _mye_tsc_locations!,
    kick = _mye_tsc_kick!,
    drift = _mye_tsc_drift!,
    charge = _mes_tsc_charge!,
)
_mye_shape_kernels(::_MES.PCS) = (
    locations = _mye_pcs_locations!,
    kick = _mye_pcs_kick!,
    drift = _mye_pcs_drift!,
    charge = _mye_pcs_charge!,
)

_mye_shape_tag(shape::_MES.TSC) = _mes_shape_tag(shape)
_mye_shape_tag(::_MES.PCS) = :nodal_pcs_face_quadratic

function _mye_signed(value, name)
    rounded = Float32(value)
    isfinite(value) &&
        _mes_supported(rounded) &&
        (_MES._particle_stored_zero(value) || !_mes_zero(rounded)) ||
        throw(ArgumentError("$_MYE_CONTEXT $name must be zero or normal Float32"))
    return rounded
end

function _mye_boris_coefficient(q, m, dt)
    _mes_supported(q) && _mes_supported(m) && m > 0.0f0 || throw(
        ArgumentError("$_MYE_CONTEXT requires normal positive masses and normal or zero charges"),
    )
    Q = _MES._exact_rational
    a = _MES._from_exact(Float32, Q(q) * Q(dt) / (4 * Q(m)))
    _mes_supported(a) && isfinite(2.0f0 * a) && (_mes_zero(q) || !_mes_zero(a)) ||
        throw(ArgumentError("$_MYE_CONTEXT Boris coefficient exceeds the native range"))
    return a
end

function _mye_storage(st)
    Metal.device() == st.device ||
        throw(ArgumentError("$_MYE_CONTEXT requires its bound Metal task device"))
    _MES._boris_accuracy_mode() ||
        throw(ArgumentError("$_MYE_CONTEXT requires nearest host rounding and gradual underflow"))
    cfg, dev = st.configuration, st.device
    n, species = only(cfg.n), st.species
    length(st.binding) == length(st.motion) == length(st.previous_velocity) == length(species) ||
        throw(ArgumentError("$_MYE_CONTEXT workspace layout differs from the ordered populations"))
    grid_arrays = (
        _mye_arrays(st.fields)...,
        _mye_arrays(st.previous)...,
        _mye_arrays(st.candidate)...,
        st.last_impulse...,
        st.candidate_impulse...,
        st.increment,
    )
    leaf(a, k) = _mes_storage_leaf(a, k, dev; owner = _MYE_CONTEXT)
    foreach(a -> leaf(a, n), grid_arrays)
    leaf(st.work, cfg.scan_cells)
    leaf(st.controls, 2)
    leaf(st.flag, 1)
    owned = Any[grid_arrays..., st.work, st.controls, st.flag]
    if st.cycles !== nothing
        length(st.cycles.alternate) == length(species) ||
            throw(ArgumentError("$_MYE_CONTEXT fine particle workspace differs"))
        for ((x, v), ps) in zip(st.cycles.alternate, species)
            foreach(a -> leaf(a, length(ps.weight)), (x, v...))
            append!(owned, (x, v...))
        end
        for bank in (st.cycles.accepted, st.cycles.candidate)
            length(bank.fields) == cfg.subcycles - 1 && length(bank.impulses) == cfg.subcycles ||
                throw(ArgumentError("$_MYE_CONTEXT fine field workspace differs"))
            for a in _yee_cycle_grid_arrays(bank)
                leaf(a, n)
                push!(owned, a)
            end
        end
    end
    for (i, ps) in enumerate(species)
        leaves = _mes_binding(ps)
        isequal((ps.q, ps.m), cfg.species[i]) &&
            all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
            throw(ArgumentError("$_MYE_CONTEXT population storage or original factors differ"))
        k = length(ps.weight)
        0 <= k <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("$_MYE_CONTEXT particle count exceeds the Metal index range"))
        w = st.motion[i]
        particle_arrays = (leaves..., w.x, w.v..., st.previous_velocity[i]...)
        foreach(a -> leaf(a, k), particle_arrays)
        append!(owned, particle_arrays)
    end
    _mes_independent(owned; owner = _MYE_CONTEXT)
    return nothing
end

function _mye_operation(f, st)
    _mes_acquire(st; owner = _MYE_CONTEXT)
    try
        _mye_storage(st)
        return f()
    finally
        _mes_release(st)
    end
end

function _mye_validate_clock(st)
    _mes_phase(
        st.initialized,
        st.time,
        st.step,
        iszero(st.step) ? 0.0f0 : st.configuration.dt,
        st.configuration.dt,
    )
    return nothing
end

"""
    metal_yee_em_stepper(g::YeeGrid{1,Float32}, species; dt, c=1, shape=CIC(),
                         background_charge=0, mean_electric_x=0, Bx=0,
                         E=nothing, B=nothing, subcycles=1)

Create an initialized, resident periodic Float32 electromagnetic PIC state.
Supply ordered private Metal particle populations, optional transverse
`(Ey, Ez)` and `(By, Bz)` seed pairs, and a constant longitudinal `Bx`.
Choose `CIC()`, `TSC()` or `PCS()` for nodal charge and the corresponding staggered
field gathers and trajectory currents. The initial longitudinal electric
field is derived by the device Gauss solve. For `subcycles>1`, each published
step spans `dt` and runs that many coupled fine intervals. See
`docs/METAL_YEE_ELECTROMAGNETIC.md`.
"""
function _MES.metal_yee_em_stepper(
    g::_MES.YeeGrid{1,Float32},
    species::AbstractVector;
    dt::Real,
    c::Real = 1,
    shape = _MES.CIC(),
    background_charge::Real = 0,
    mean_electric_x::Real = 0,
    Bx::Real = 0,
    E = nothing,
    B = nothing,
    subcycles = 1,
)
    only(g.periodic) || throw(ArgumentError("$_MYE_CONTEXT requires a periodic Yee grid"))
    h = _mvm_parameter("dt", dt)
    fine, subcycles = _yee_fine_duration(h, subcycles, _MES, _MYE_CONTEXT)
    base = _mvm_configuration(g, fine, c)
    if subcycles > 1
        base = merge(base, (dt = h, subcycles = subcycles, fine_dt = fine))
    end
    shape isa _MYEShape || throw(ArgumentError("$_MYE_CONTEXT supports CIC(), TSC() or PCS()"))
    n, dx = only(base.n), only(base.dx)
    _mvm_parameter("half-cell width", dx / 2.0f0)
    !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) &&
        all(ps -> ps isa _MESParticle, species) || throw(
        ArgumentError(
            "$_MYE_CONTEXT requires a nonempty ordered array of private Float32 Metal populations",
        ),
    )
    _metal_functional() || throw(ArgumentError("$_MYE_CONTEXT requires a functional Metal device"))
    dev = Metal.device()
    owners = Tuple(species)
    common = merge(
        base,
        (
            stencil = :periodic_sourced_yee_kdk,
            background_charge = _mye_signed(background_charge, "fixed charge"),
            mean_electric_x = _mye_signed(mean_electric_x, "initial mean electric field"),
            Bx = _mye_signed(Bx, "fixed axial magnetic field"),
            scan_cells = nextpow(2, n),
            species = Tuple((ps.q, ps.m) for ps in owners),
            boris = Tuple(_mye_boris_coefficient(ps.q, ps.m, fine) for ps in owners),
            motion_policy = :synchronized_boris_half_drift_half,
            coupling = :cic_transverse_and_compatible_longitudinal_segment_impulse,
        ),
    )
    cfg = if shape isa _MES.TSC
        merge(
            common,
            (
                coupling = :tsc_transverse_and_compatible_longitudinal_segment_impulse,
                shape = _mye_shape_tag(shape),
            ),
        )
    elseif shape isa _MES.PCS
        merge(
            common,
            (
                coupling = :pcs_transverse_and_compatible_longitudinal_segment_impulse,
                shape = _mye_shape_tag(shape),
            ),
        )
    else
        common
    end
    counts = Int[length(ps.weight) for ps in owners]
    for (ps, k) in zip(owners, counts)
        0 <= k <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("$_MYE_CONTEXT particle count exceeds the Metal index range"))
        foreach(a -> _mes_storage_leaf(a, k, dev; owner = _MYE_CONTEXT), _mes_binding(ps))
    end
    return _mes_batch() do
        Ey, Ez = _mvm_seed(E, n, dev, "E"; owner = _MYE_CONTEXT)
        magnetic = _mvm_seed(B, n, dev, "B"; owner = _MYE_CONTEXT)
        fields = _MetalYeeEMFields((_mes_float(n), Ey, Ez), magnetic, _mes_float(n))
        cycles =
            _yee_cycle_banks(n, subcycles, counts, _mye_fields, _mye_vector, _mye_position_velocity)
        st = _ResidentMetalYeeEM(
            cfg,
            shape,
            dev,
            owners,
            _MESBinding[_mes_binding(ps) for ps in owners],
            fields,
            _mye_fields(n),
            _mye_fields(n),
            map(_mye_motion, counts),
            map(_mye_vector, counts),
            _mye_vector(n),
            _mye_vector(n),
            cycles,
            _mes_float(cfg.scan_cells),
            _mes_float(n),
            _mes_float(2),
            _MESFlag(UInt32[0]),
            false,
            0.0f0,
            0,
            Threads.Atomic{Bool}(false),
        )
        return _MES.init!(st)
    end
end

_MES.maxwell_cfl(st::_ResidentMetalYeeEM) = st.configuration.cfl

function _mye_charge!(st, rho, positions)
    cfg = st.configuration
    n, dx = only(cfg.n), only(cfg.dx)
    fill!(rho, cfg.background_charge)
    charge = _mye_shape_kernels(st.shape).charge
    for (ps, x) in zip(st.species, positions)
        _mes_zero(ps.q) && continue
        _mes_launch!(st, charge, length(x), rho, x, ps.weight, ps.q, dx, n)
    end
    _mes_launch!(st, _mes_validate_fields!, n, (rho,))
    return nothing
end

function _mye_validate_phase_particles!(st, particles)
    _mes_validate_particles(st, particles)
    cfg = st.configuration
    locations = _mye_shape_kernels(st.shape).locations
    for ps in particles
        x = only(ps.x)
        _mes_launch!(st, locations, length(x), x, only(cfg.dx), only(cfg.n))
    end
    return nothing
end

function _mye_initial_Ex!(st, Ex, rho)
    _mes_field_from_charge!(st, Ex, rho)
    cfg = st.configuration
    if !_mes_zero(cfg.mean_electric_x)
        _mes_launch!(st, _mye_add_mean!, only(cfg.n), Ex, cfg.mean_electric_x)
    end
    return nothing
end

function _mye_kick!(st, out, v, x, fields, i)
    cfg = st.configuration
    _mes_launch!(
        st,
        _mye_shape_kernels(st.shape).kick,
        length(x),
        out,
        v,
        x,
        fields.E,
        fields.B,
        cfg.Bx,
        cfg.boris[i],
        only(cfg.dx),
        only(cfg.n),
    )
    return nothing
end

function _mye_field_step!(st, trial, impulse, old = st.fields)
    cfg = st.configuration
    n = only(cfg.n)
    _mes_launch!(st, _mvm_magnetic!, n, trial.B, old.B, (old.E[2], old.E[3]), cfg.alpha, n)
    _mes_launch!(st, _mye_electric!, n, trial.E, old.E, trial.B, impulse, cfg.beta)
    _mes_launch!(st, _mvm_magnetic!, n, trial.B, trial.B, (trial.E[2], trial.E[3]), cfg.alpha, n)
    return nothing
end

function _mye_publish!(st, prepared)
    prepared.cycles isa typeof(st.cycles) ||
        throw(ArgumentError("$_MYE_CONTEXT prepared fine workspace differs from its owner"))
    for (ps, leaves) in zip(st.species, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.fields, st.previous, st.candidate = prepared.fields, prepared.previous, prepared.candidate
    st.previous_velocity, st.motion, st.binding =
        prepared.previous_velocity, prepared.motion, prepared.binding
    st.last_impulse, st.candidate_impulse = prepared.impulse, st.last_impulse
    st.cycles = prepared.cycles
    st.time, st.step, st.initialized = prepared.time, prepared.step, true
    return st
end

function _MES.init!(st::_ResidentMetalYeeEM)
    return _mye_operation(st) do
        prepared = _mes_batch() do
            n, next = only(st.configuration.n), st.candidate
            previous = st.initialized ? _mye_fields(n) : st.previous
            previous_velocity =
                st.initialized ?
                _MYEVector[_mye_vector(length(ps.weight)) for ps in st.species] :
                st.previous_velocity
            fill!(st.flag, UInt32(0))
            _mye_validate_phase_particles!(st, st.species)
            foreach(
                copyto!,
                (next.E[2], next.E[3], next.B...),
                (st.fields.E[2], st.fields.E[3], st.fields.B...),
            )
            _mye_charge!(st, next.rho, (only(ps.x) for ps in st.species))
            _mye_initial_Ex!(st, next.E[1], next.rho)
            _mes_launch!(st, _mes_validate_fields!, n, _mye_arrays(next))
            foreach(copyto!, _mye_arrays(previous), _mye_arrays(next))
            for (prior, ps) in zip(previous_velocity, st.species)
                foreach(copyto!, prior, ps.v)
            end
            impulse = st.candidate_impulse
            foreach(a -> fill!(a, 0.0f0), impulse)
            _mes_ready!(st, "initial synchronized phase"; owner = _MYE_CONTEXT)
            (;
                fields = next,
                previous,
                candidate = st.fields,
                previous_velocity,
                motion = st.motion,
                binding = st.binding,
                impulse,
                cycles = st.cycles,
                time = 0.0f0,
                step = 0,
            )
        end
        return _mye_publish!(st, prepared)
    end
end

function _mye_substep!(st, input, motion, old, next, impulse, h)
    cfg = st.configuration
    n, L, dx = only(cfg.n), only(cfg.L), only(cfg.dx)
    foreach(a -> fill!(a, 0.0f0), impulse)
    drift = _mye_shape_kernels(st.shape).drift
    for (i, (ps, (x, v), w)) in enumerate(zip(st.species, input, motion))
        _mye_kick!(st, w.v, v, x, old, i)
        _mes_launch!(st, drift, length(x), w.x, impulse, x, w.v, ps.weight, ps.q, h, L, dx, n)
    end
    _mye_charge!(st, next.rho, (w.x for w in motion))
    _mye_field_step!(st, next, impulse, old)
    for (i, w) in enumerate(motion)
        _mye_kick!(st, w.v, w.v, w.x, next, i)
    end
    _mes_launch!(st, _mes_validate_fields!, n, (_mye_arrays(next)..., impulse...))
    return nothing
end

function _mye_accumulate_impulse!(flag, count, macro_impulse, fine)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds for d = 1:3
            combined, valid = _mes_add(macro_impulse[d][i], fine[d][i])
            valid || _mes_mark!(flag)
            macro_impulse[d][i] = combined
        end
    end
    return nothing
end

function _mye_subcycle_proposal(st, input, impulse)
    cfg, cycles = st.configuration, st.cycles
    bank = cycles.candidate
    odd = st.motion
    even = [_MetalYeeEMMotion(x, v) for (x, v) in cycles.alternate]
    preceding = st.fields
    for k = 1:cfg.subcycles
        motion = isodd(k) ? odd : even
        next = k == cfg.subcycles ? st.candidate : bank.fields[k]
        fine_impulse = bank.impulses[k]
        _mye_substep!(st, input, motion, preceding, next, fine_impulse, cfg.fine_dt)
        if k == 1
            foreach(copyto!, impulse, fine_impulse)
        else
            _mes_launch!(st, _mye_accumulate_impulse!, only(cfg.n), impulse, fine_impulse)
        end
        preceding = next
        input = ((w.x, w.v) for w in motion)
    end
    final, spare = isodd(cfg.subcycles) ? (odd, even) : (even, odd)
    accepted =
        (accepted = bank, candidate = cycles.accepted, alternate = [(w.x, w.v) for w in spare])
    return final, accepted
end

function _MES.step!(st::_ResidentMetalYeeEM; dt::Real = st.configuration.dt)
    return _mye_operation(st) do
        cfg = st.configuration
        h = _mvm_parameter("dt", dt)
        isequal(h, cfg.dt) || throw(ArgumentError("$_MYE_CONTEXT requires its fixed timestep"))
        _mye_validate_clock(st)
        time, step = _MES._validated_step_clock(st.time, st.step, h)
        time > st.time || throw(ArgumentError("$_MYE_CONTEXT time must advance"))
        prepared = _mes_batch() do
            n = only(cfg.n)
            trial, impulse = st.candidate, st.candidate_impulse
            fill!(st.flag, UInt32(0))
            _mes_validate_particles(st, st.species)
            _mes_launch!(st, _mes_validate_fields!, n, _mye_arrays(st.fields))
            input = ((only(ps.x), ps.v) for ps in st.species)
            final, cycles = if st.cycles === nothing
                _mye_substep!(st, input, st.motion, st.fields, trial, impulse, h)
                st.motion, nothing
            else
                _mye_subcycle_proposal(st, input, impulse)
            end
            binding = _MESBinding[
                (w.x, w.v..., ps.weight, ps.id, ps.tag) for (ps, w) in zip(st.species, final)
            ]
            previous_velocity = _MYEVector[ps.v for ps in st.species]
            motion = _MetalYeeEMMotion[
                _MetalYeeEMMotion(only(ps.x), v) for
                (ps, v) in zip(st.species, st.previous_velocity)
            ]
            _mes_ready!(st, "complete candidate"; owner = _MYE_CONTEXT)
            (;
                fields = trial,
                previous = st.fields,
                candidate = st.previous,
                previous_velocity,
                motion,
                binding,
                impulse,
                cycles,
                time,
                step,
            )
        end
        return _mye_publish!(st, prepared)
    end
end
