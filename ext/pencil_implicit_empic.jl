# Synchronous electromagnetic PIC on physical pencils. The Newton rows stay
# with the opening owners until a whole step has passed its physical gates.
const HPIC = HybridPlasmaPIC
const _PENCIL_IMPLICIT_CONTEXT = "Distributed implicit electromagnetic PIC"

mutable struct DistributedImplicitEMPIC{T,G,F,S,K} <: HPIC._AbstractImplicitEM{3,T}
    const g::G
    const shape::_PencilPICShape
    const c::T
    const n_sub::Int
    const fields::F
    const owners::Vector{_PencilParticle{T}}
    const _bound_owners::Tuple{Vararg{_PencilParticle{T}}}
    const _species_scalars::Vector{Tuple{T,T}}
    const _population_counts::Vector{Int}
    const source_bindings::Vector{HPIC._ImplicitEMBinding{T}}
    const controls::HPIC._ImplicitHybridControls{T}
    const constraint_tolerances::Tuple{T,T}
    const _configuration::K
    const work::HPIC._ImplicitEMWorkspace{3,T}
    const initialized::Base.RefValue{Bool}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const last_dt::Base.RefValue{T}
    last_report::Union{Nothing,HPIC.ImplicitEMSolveReport{T}}
    busy::Bool
    _legacy_projection::Bool
    const _layout::_PencilParticleLayout
    const _source_spectral::S
    const background_charge::T
    const neutrality::Symbol
    const charge_rtol::T
end

# A physical pencil has identity memory permutation. The serial kernels see
# only the owned rows of its ordinary arrays. The wrappers never copy them.
function _implicit_pencils(g, fields)
    pencil = PencilArrays.pencil(g.physical)
    wrap(a) = PencilArrays.PencilArray(pencil, a)
    return (
        E = map(wrap, fields.E),
        B = map(wrap, fields.B),
        J = map(wrap, fields.J),
        Jraw = map(wrap, fields.Jraw),
        rho_n = wrap(fields.rho_n),
        rho_np1 = wrap(fields.rho_np1),
    )
end
_implicit_pencil_arrays(f) = (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)
function HPIC._implicit_em_local_fields(st::DistributedImplicitEMPIC)
    f = st.fields
    return HPIC._ImplicitEMFields(
        map(parent, f.E),
        map(parent, f.B),
        map(parent, f.J),
        map(parent, f.Jraw),
        parent(f.rho_n),
        parent(f.rho_np1),
    )
end
HPIC._implicit_em_cells(st::DistributedImplicitEMPIC) = size(parent(st.g.physical))
# Cap the common restart width by the number of global field rows. This cap
# stays independent of rank load and of the particle counts after migration.
HPIC._implicit_em_global_rows(st::DistributedImplicitEMPIC, rows) =
    HPIC._implicit_em_dimension(st.g, 0)
HPIC._implicit_em_local_fft_buffers(st::DistributedImplicitEMPIC) =
    (parent(st.g.physical), map(parent, _staging_buffers(st.g))...)
HPIC._implicit_em_fft_buffers(st::DistributedImplicitEMPIC) = (
    HPIC._implicit_em_local_fft_buffers(st)...,
    parent(st._source_spectral),
    parent(st.g.spectral),
    map(parent, st.g.spectral_work)...,
)

function HPIC._implicit_em_particles(st::DistributedImplicitEMPIC{T}, species) where {T}
    _pencil_require_populations(species, T)
    for (s, ps) in enumerate(species)
        st.work.mobile[s] || _pencil_empic_require_fixed_rest(ps)
        for d = 1:3
            all(x -> zero(T) <= x < st.g.L[d], ps.x[d]) ||
                throw(ArgumentError("implicit EM positions must lie in the periodic domain"))
        end
    end
    return nothing
end

"""
    distributed_implicit_empic(grid, species; shape=CIC(), c=5, mobile=nothing, n_sub=1,
                               reduce_turns=false, component_forcing=false, ...)

Construct the synchronous implicit midpoint Vlasov–Maxwell model on a periodic
three-dimensional CPU pencil grid with odd lengths. Each rank supplies every
species, possibly empty. The common `shape` selects CIC, TSC or PCS for
both charge deposits, the midpoint current and the force gathers.
Exact neutrality, charge-only rows at rest and
nonrelativistic motion follow `ImplicitEMPICStepper`, including its solver and
constraint keywords. With `reduce_turns=true`, reduce both periodic
positions before rounding and selecting their owners. The default
wraps the native floating-point lifts. With `component_forcing=true`
the GMRES target also depends on the largest normalized component
defect across all ranks. Both policies must agree across ranks.
Set `n_sub` to a common positive integer to solve particles and Maxwell
fields together on each of `n_sub` equal substeps of the requested interval.
Only a complete interval is published. The clock advances by each rounded
substep, while `step` counts complete intervals and `last_dt` stores the full
duration. Currents, density snapshots and the solve report refer to the last
substep. Each substep has its own solver and constraint checks.
Seed `fields.E` and `fields.B` on the owned cells, then
call `init!`, `step!` and `implicit_em_diagnostics` collectively. The caller
retains the grid and communicator. See docs/DISTRIBUTED_IMPLICIT_EM.md.
"""
function HPIC.distributed_implicit_empic(
    g::DistributedFourierGrid{T},
    species;
    shape = HPIC.CIC(),
    c = 5,
    mobile = nothing,
    n_sub = 1,
    reduce_turns = false,
    component_forcing = false,
    nonlinear_rtol = sqrt(eps(T)),
    nonlinear_atol = 64eps(T),
    max_newton = 20,
    max_linear = 200,
    memory = 20,
    max_backtrack = 12,
    max_jv_shrink = 8,
    constraint_rtol = 256eps(T),
    constraint_atol = zero(T),
) where {T}
    comm, context = g.fft.comm, _PENCIL_IMPLICIT_CONTEXT
    layout = HPIC._mpi_collective_stage(comm, context, "ownership") do
        _pencil_particle_layout(g)
    end
    parameters = _agree_configuration(comm, context) do
        HPIC._implicit_em_mode(T)
        _pencil_require_particle_shape(shape)
        all(isodd, g.n) || throw(ArgumentError("implicit EM requires odd grid lengths"))
        _pencil_require_populations(species, T)
        species isa Vector{<:HPIC.ParticleSet{3,T}} ||
            throw(ArgumentError("implicit EM requires a typed vector of populations"))
        mobility = mobile === nothing ? trues(length(species)) : mobile
        mobility isa AbstractVector{Bool} && axes(mobility, 1) == Base.OneTo(length(species)) ||
            throw(ArgumentError("implicit EM needs one Boolean per population"))
        n_sub isa Integer && !(n_sub isa Bool) && 1 <= n_sub <= typemax(Int) ||
            throw(ArgumentError("distributed implicit EM n_sub must be a positive Int"))
        speed = HPIC._require_finite_positive_real("implicit EM c", c, T)
        controls = HPIC._implicit_pic_controls(
            T,
            nonlinear_rtol,
            nonlinear_atol,
            max_newton,
            max_linear,
            memory,
            max_backtrack,
            max_jv_shrink,
            context,
        )
        tolerances = HPIC._implicit_em_constraint_controls(T, constraint_rtol, constraint_atol)
        factors = Tuple((ps.q, ps.m) for ps in species)
        config = HPIC._implicit_em_configuration(
            g,
            speed,
            factors,
            controls,
            tolerances,
            mobility,
            reduce_turns,
            component_forcing,
            shape,
        )
        return (config, controls, tolerances, Tuple(mobility), Tuple(layout.by_rank), Int(n_sub))
    end
    st = HPIC._mpi_collective_stage(comm, context, "allocation") do
        config, controls, tolerances, mobility, _, cycles = parameters
        owners = _PencilParticle{T}[ps for ps in species]
        factors = Tuple{T,T}[(ps.q, ps.m) for ps in owners]
        cells = size(parent(g.physical))
        work = HPIC._implicit_em_workspace(
            cells,
            T,
            owners,
            controls,
            mobility;
            global_rows = HPIC._implicit_em_dimension(g, 0),
        )
        state = DistributedImplicitEMPIC(
            g,
            shape,
            config.c,
            cycles,
            _implicit_pencils(g, HPIC._ImplicitEMFields(cells, T)),
            owners,
            Tuple(owners),
            factors,
            Int[length(ps.weight) for ps in owners],
            HPIC._implicit_em_bindings(owners, mobility),
            controls,
            tolerances,
            config,
            work,
            Ref(false),
            Ref(zero(T)),
            Ref(0),
            Ref(zero(T)),
            nothing,
            false,
            false,
            layout,
            HPIC.distributed_fft_output(g.fft),
            zero(T),
            :require,
            zero(T),
        )
        HPIC._implicit_em_reserve!(state, owners)
        HPIC._implicit_em_binding(state, species)
        state
    end
    _pencil_pic_charges(st, st.owners, context)
    return st
end

# Every entry point acquires the same model on all ranks or none. Collective
# validation completes before the private solve or any IO.
function _with_implicit_pencils(f, st)
    HPIC._mpi_collective_stage(st.g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, "acquisition") do
        st.busy && throw(ArgumentError("implicit EM permits one nonreentrant caller"))
    end
    st.busy = true
    try
        return f()
    finally
        st.busy = false
    end
end

_implicit_report_record(::Nothing) = nothing
_implicit_report_record(r::HPIC.ImplicitEMSolveReport) =
    NamedTuple{fieldnames(typeof(r))}(ntuple(i -> getfield(r, i), fieldcount(typeof(r))))
_implicit_phase(st) = (
    initialized = st.initialized[],
    time = st.time[],
    step = st.step[],
    last_dt = st.last_dt[],
    last_report = _implicit_report_record(st.last_report),
)

function HPIC._implicit_em_fast_dt(st::DistributedImplicitEMPIC{T}, h, original = h) where {T}
    fast = _pencil_empic_fast_dt(h, st.n_sub)
    if st.n_sub > 1 && !iszero(h) && fast < 4floatmin(T)
        # Near the half-step boundary either conversion or division can
        # round a short interval up. Even a large count stays exact here.
        minimum = st.n_sub * HPIC._exact_rational(2floatmin(T))
        h >= minimum && original >= minimum ||
            throw(ArgumentError("implicit EM dt/n_sub must resolve each substep half interval"))
    end
    return fast
end
function HPIC._implicit_em_history_clock(st::DistributedImplicitEMPIC, time, step, h, fast)
    st.n_sub == 1 && return HPIC._implicit_pic_check_clock(time, step, fast)
    _pencil_empic_substep_clock(time, step, h, fast, st.n_sub) ||
        throw(ArgumentError("implicit EM clock differs from its common substep history"))
    return nothing
end

function _implicit_agreement(
    st::DistributedImplicitEMPIC{T},
    species,
    action,
    dt = zero(T),
) where {T}
    _, _, _, _, h = _agree_configuration(st.g.fft.comm, _PENCIL_IMPLICIT_CONTEXT) do
        ready = action !== :initialize && action !== :restore
        HPIC._implicit_em_binding(
            st,
            species;
            values = action !== :restore,
            counts = ready,
            sources = ready,
        )
        if ready
            HPIC._implicit_em_boundary(st)
            _pencil_owned_particles(species, st.g, st._layout)
        elseif action === :initialize
            _finite_vector_magnitude(st.fields.E)
            _finite_vector_magnitude(st.fields.B)
        end
        dt isa Real || throw(ArgumentError("implicit EM needs a real step"))
        interval =
            HPIC._validated_step_dt(T, dt, st.n_sub; min_NB = 1, name = "implicit EM step!")
        HPIC._implicit_em_fast_dt(st, interval, dt)
        iszero(interval) &&
            !iszero(dt) &&
            throw(ArgumentError("implicit EM nonzero dt must survive conversion"))
        (
            (action, st.n_sub, ready && st._legacy_projection),
            st._configuration,
            Tuple(st._layout.by_rank),
            ready ? _implicit_phase(st) : (),
            interval,
        )
    end
    return h
end

function _implicit_publish!(st, prepared, time, step, h, report)
    counts, bindings =
        HPIC._mpi_collective_stage(st.g.fft.comm, _PENCIL_IMPLICIT_CONTEXT, "commit preparation") do
            _pencil_owned_particles(prepared, st.g, st._layout)
            Int[length(ps.weight) for ps in prepared],
            HPIC._implicit_em_bindings(prepared, st.work.mobile)
        end
    return HPIC._implicit_em_commit!(
        st,
        prepared,
        counts,
        bindings,
        st.work.endpoint,
        time,
        step,
        h,
        report,
    )
end

include("pencil_implicit_solve.jl")
include("pencil_implicit_diagnostics.jl")
include("pencil_implicit_checkpoint.jl")

function HPIC.init!(st::DistributedImplicitEMPIC{T}, species) where {T}
    return _with_implicit_pencils(st) do
        context, g, w = _PENCIL_IMPLICIT_CONTEXT, st.g, st.work
        _implicit_agreement(st, species, :initialize)
        prepared = _pencil_migrate(st.owners, g, st._layout, context)
        charges = _pencil_pic_charges(st, prepared, context)
        f = HPIC._mpi_collective_stage(g.fft.comm, context, "initial values") do
            HPIC._implicit_em_stage!(st, prepared, zero(T))
            foreach(a -> fill!(a, zero(T)), (w.endpoint.J..., w.endpoint.Jraw...))
            _implicit_pencils(g, w.endpoint)
        end
        _pencil_deposit_charge!(f.rho_n, st, prepared, context)
        copyto!(w.endpoint.rho_np1, w.endpoint.rho_n)
        if !_implicit_transverse_seed(st, f)
            projection = _implicit_pencil_projection(st, w.endpoint.E)
            _pencil_empic_constraint!(
                st,
                f.E,
                f.E,
                f.rho_n,
                nothing,
                one(T),
                Val(false),
                context;
                projection,
            )
        end
        _implicit_constraints!(st, f, charges)
        _implicit_publish!(st, prepared, zero(T), 0, zero(T), nothing)
        st._legacy_projection = false
        st
    end
end

function _implicit_pencil_advance!(st::DistributedImplicitEMPIC{T}, time, count) where {T}
    w = st.work
    # Use the density just checked against the cached endpoint.
    copyto!(w.old.rho_n, w.density)
    scales = (w.velocity_scale, w.electric_scale, w.magnetic_scale)
    w.velocity_scale, w.electric_scale, w.magnetic_scale = _implicit_pencil_maxima(st, scales)
    HPIC._implicit_pic_solve!(st, T)
    copyto!(w.endpoint.rho_n, w.old.rho_n)
    report = _implicit_pencil_report(st, time, count)
    prepared = _pencil_migrate(w.endpoint_species, st.g, st._layout, _PENCIL_IMPLICIT_CONTEXT)
    return prepared, report
end

function HPIC.step!(st::DistributedImplicitEMPIC{T}, species, dt) where {T}
    return _with_implicit_pencils(st) do
        context, g, w = _PENCIL_IMPLICIT_CONTEXT, st.g, st.work
        h = _implicit_agreement(st, species, :step, dt)
        fast = HPIC._require_resolved_dt("implicit EM substep", HPIC._implicit_em_fast_dt(st, h))
        HPIC._mpi_collective_stage(g.fft.comm, context, "staging") do
            HPIC._implicit_em_stage!(st, species, fast)
        end
        _implicit_ready!(st, st.fields, st.owners, st.last_report)
        iszero(h) && return st
        time, count = HPIC._validated_step_clock(st.time[], st.step[], fast)
        if st.n_sub > 1
            # Replay in exponent bands so even an impossible large count
            # fails before performing any nonlinear solves.
            closing = HPIC._fixed_step_replayed_time(fast, st.n_sub, st.time[])
            HPIC._implicit_em_history_clock(st, closing, count, h, fast)
        end
        prepared, report = _implicit_pencil_advance!(st, time, count)
        for _ = 2:st.n_sub
            # Migration returned detached populations. Check the last
            # interval on their new owners before reusing its density.
            _implicit_ready!(st, _implicit_pencils(g, w.endpoint), prepared, report)
            let rows = prepared
                HPIC._mpi_collective_stage(g.fft.comm, context, "substep staging") do
                    HPIC._implicit_em_stage!(st, rows, fast, w.endpoint)
                end
            end
            time += fast
            prepared, report = _implicit_pencil_advance!(st, time, count)
        end
        _implicit_publish!(st, prepared, time, count, h, report)
    end
end
