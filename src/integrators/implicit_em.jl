# Synchronous implicit Vlasov–Maxwell with actual endpoint-charge coupling.
struct _ImplicitEMFields{D,T}
    E::NTuple{3,Array{T,D}}
    B::NTuple{3,Array{T,D}}
    J::NTuple{3,Array{T,D}}
    Jraw::NTuple{3,Array{T,D}}
    rho_n::Array{T,D}
    rho_np1::Array{T,D}
end
function _ImplicitEMFields(g::FourierGrid{D,T}) where {D,T}
    return _ImplicitEMFields(g.n, T)
end
function _ImplicitEMFields(n::NTuple{D,Int}, ::Type{T}) where {D,T}
    vector() = ntuple(_ -> zeros(T, n), 3)
    return _ImplicitEMFields(vector(), vector(), vector(), vector(), zeros(T, n), zeros(T, n))
end
_implicit_em_field_state(f::_ImplicitEMFields) =
    (E = f.E, B = f.B, J = f.J, Jraw = f.Jraw, rho_n = f.rho_n, rho_np1 = f.rho_np1)
_implicit_em_field_arrays(f::_ImplicitEMFields) =
    (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)

struct _ImplicitEMBinding{T}
    weight::Vector{T}
    id::Vector{UInt64}
    tag::Vector{UInt32}
    fixed_position::Union{Nothing,Tuple{Vararg{Vector{T}}}}
end
struct ImplicitEMSolveReport{T}
    step::Int
    time::T
    dt::T
    initial_residual::T
    tolerance::T
    velocity_residual::T
    electric_residual::T
    magnetic_residual::T
    scales::NTuple{3,T}
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    continuity::T
    gauss::T
    magnetic_divergence::T
    constraint_scales::NTuple{2,Rational{BigInt}}
    delta_kinetic::Rational{BigInt}
    delta_field::Rational{BigInt}
    particle_work::Rational{BigInt}
    raw_work::Rational{BigInt}
    current_work::Rational{BigInt}
    defects::NTuple{4,Rational{BigInt}}
    energy_change::Rational{BigInt}
    momentum_change::NTuple{3,Rational{BigInt}}
end
struct _ImplicitEMTrialError <: Exception
    reason::Symbol
end
Base.showerror(io::IO, e::_ImplicitEMTrialError) =
    print(io, "implicit EM trial outside admitted ", e.reason, " domain")
struct ImplicitEMConvergenceError{T} <: Exception
    reason::Symbol
    residuals::NTuple{3,T}
    tolerance::T
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    cause::Union{Nothing,CapturedException}
end
function Base.showerror(io::IO, e::ImplicitEMConvergenceError)
    print(
        io,
        "implicit EM ",
        e.reason,
        "; velocity/E/B residuals=",
        e.residuals,
        ", tolerance=",
        e.tolerance,
        ", Newton iterations=",
        e.newton_iterations,
    )
    e.cause === nothing || (print(io, "; "); showerror(io, e.cause.ex))
end
# A large longitudinal update on a Float32 line needs a separate
# double-precision transform. Allocate its plans only on first use.
struct _ImplicitEMLongitudinal{P,I}
    modes::Matrix{ComplexF64}
    forward::P
    inverse::I
end
function _ImplicitEMLongitudinal(n::Int)
    modes = Matrix{ComplexF64}(undef, n, 3)
    return _ImplicitEMLongitudinal(modes, plan_fft!(modes, (1,)), plan_ifft!(modes, (1,)))
end

mutable struct _ImplicitEMWorkspace{D,T}
    old::_ImplicitEMFields{D,T}
    midpoint::_ImplicitEMFields{D,T}
    endpoint::_ImplicitEMFields{D,T}
    old_species::Vector{_ElectrostaticHostParticle{D,T}}
    midpoint_species::Vector{_ElectrostaticHostParticle{D,T}}
    endpoint_species::Vector{_ElectrostaticHostParticle{D,T}}
    mobile::Vector{Bool}
    density::Array{T,D}
    curlE::NTuple{3,Array{T,D}}
    curlB::NTuple{3,Array{T,D}}
    divergence::NTuple{3,Array{T,D}}
    current_work::Vector{T}
    longitudinal::Union{Nothing,_ImplicitEMLongitudinal}
    Ep::NTuple{3,Vector{T}}
    Bp::NTuple{3,Vector{T}}
    z::Vector{T}
    residual::Vector{T}
    probe::Vector{T}
    probe_residual::Vector{T}
    trial::Vector{T}
    trial_residual::Vector{T}
    rhs::Vector{T}
    action::Vector{T}
    solver::_RestartedGMRES{T}
    h::T
    velocity_scale::T
    electric_scale::T
    magnetic_scale::T
    charge_floor::Rational{BigInt}
    charge_scale::Rational{BigInt}
    divergence_scale::Rational{BigInt}
    initial_residual::T
    tolerance::T
    velocity_residual::T
    electric_residual::T
    magnetic_residual::T
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
end
# The serial and physical-pencil steppers share the same local rows, work
# storage and solver policy. Only the latter must communicate between rows.
abstract type _AbstractImplicitEM{D,T} end

mutable struct ImplicitEMPICStepper{D,T,G,K,S<:Union{CIC,TSC,PCS}} <: _AbstractImplicitEM{D,T}
    const g::G
    const shape::S
    const c::T
    const fields::_ImplicitEMFields{D,T}
    const owners::Vector{_ElectrostaticHostParticle{D,T}}
    const _bound_owners::Tuple{Vararg{_ElectrostaticHostParticle{D,T}}}
    const _species_scalars::Vector{Tuple{T,T}}
    const _population_counts::Vector{Int}
    const source_bindings::Vector{_ImplicitEMBinding{T}}
    const controls::_ImplicitHybridControls{T}
    const constraint_tolerances::Tuple{T,T}
    const _configuration::K
    const work::_ImplicitEMWorkspace{D,T}
    const initialized::Base.RefValue{Bool}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const last_dt::Base.RefValue{T}
    last_report::Union{Nothing,ImplicitEMSolveReport{T}}
    busy::Bool
end

function _implicit_em_mode(::Type{T}) where {T}
    T in (Float32, Float64) && Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(
            ArgumentError(
                "implicit EM requires CPU Float32/64 nearest rounding and gradual underflow",
            ),
        )
    return nothing
end
function _implicit_em_constraint_controls(::Type{T}, rtol, atol) where {T}
    r = _require_finite_nonnegative_real("constraint_rtol", rtol, T)
    a = _require_finite_nonnegative_real("constraint_atol", atol, T)
    r < one(T) && (r > 0 || a > 0) && (iszero(rtol) || r > 0) && (iszero(atol) || a > 0) || throw(
        ArgumentError(
            "implicit EM constraint tolerances must survive conversion and define a positive gate",
        ),
    )
    return r, a
end
const _COMPONENT_EM_SOLVER = :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_component_v3
_implicit_em_component_forcing(st) = st._configuration.solver === _COMPONENT_EM_SOLVER
const _REDUCED_EM_TURNS = :period_reduced_single_midpoint_v2
_implicit_em_reduce_turns(st) = st._configuration.quadrature === _REDUCED_EM_TURNS
_implicit_em_configuration(st::_AbstractImplicitEM) = _implicit_em_configuration(
    st.g,
    st.c,
    st._species_scalars,
    st.controls,
    st.constraint_tolerances,
    st.work.mobile,
    _implicit_em_reduce_turns(st),
    _implicit_em_component_forcing(st),
    st.shape,
)

function _implicit_em_configuration(
    g,
    c,
    scalars,
    controls,
    constraints,
    mobile,
    reduce_turns,
    component_forcing,
    shape,
)
    component_forcing isa Bool ||
        throw(ArgumentError("implicit EM component_forcing must be Boolean"))
    reduce_turns isa Bool || throw(ArgumentError("implicit EM reduce_turns must be Boolean"))
    return (
        family = :implicit_empic_midpoint,
        D = length(g.n),
        T = typeof(c),
        ncell = g.n,
        L = g.L,
        dx = g.dx,
        c = c,
        species_scalars = Tuple(scalars),
        shape = shape isa CIC ? :cic : shape isa TSC ? :tsc : :pcs,
        mobility = all(mobile) ? :all_mobile : Tuple(mobile),
        background = :zero_exact_neutral,
        grid_policy = :odd_axes,
        source_policy = :closed_frozen_weight_id_tag,
        phase = :synchronous_integer,
        residual = :boris_map_maxwell_midpoint_v1,
        force = :finite_represented_gather_original_factor_v1,
        quadrature = reduce_turns ? _REDUCED_EM_TURNS : :lifted_single_represented_midpoint_v1,
        current = :raw_midpoint_spectral_continuity_v1,
        derivative = :represented_fourier_odd_v1,
        norm = :fixed_reference_block_infinity_v1,
        solver = component_forcing ? _COMPONENT_EM_SOLVER :
                 :newton_forward_jv_gmres_vacuum_maxwell_right_armijo_v2,
        nonlinear_rtol = controls.rtol,
        nonlinear_atol = controls.atol,
        max_newton = controls.max_newton,
        max_linear = controls.max_linear,
        memory = controls.memory,
        max_backtrack = controls.max_backtrack,
        max_jv_shrink = controls.max_jv_shrink,
        constraint_rtol = constraints[1],
        constraint_atol = constraints[2],
    )
end
_implicit_em_dimension(g, particles) = _implicit_em_rows(g.n, particles)
_implicit_em_rows(cells, particles) = Base.checked_add(
    Base.checked_mul(3, particles),
    Base.checked_mul(6, foldl(Base.checked_mul, cells; init = 1)),
)
_implicit_em_cells(st::ImplicitEMPICStepper) = st.g.n
_implicit_em_local_fields(st::ImplicitEMPICStepper) = st.fields
_implicit_em_global_rows(st::ImplicitEMPICStepper, rows) = rows
_implicit_em_fft_buffers(st::ImplicitEMPICStepper) = (st.g.cbuf, st.g.tbuf, st.g.abuf, st.g.sbuf)
function _implicit_em_mobile_count(species, mobile)
    return foldl(zip(species, mobile); init = 0) do count, (ps, active)
        return active ? Base.checked_add(count, nparticles(ps)) : count
    end
end

function _implicit_em_workspace(g::FourierGrid{D,T}, species, controls, mobile) where {D,T}
    return _implicit_em_workspace(g.n, T, species, controls, mobile)
end
function _implicit_em_workspace(
    cells::NTuple{D,Int},
    ::Type{T},
    species,
    controls,
    mobile;
    global_rows = nothing,
) where {D,T}
    count = _implicit_em_mobile_count(species, mobile)
    n = _implicit_em_rows(cells, count)
    gridvector() = ntuple(_ -> zeros(T, cells), 3)
    particlevector() = ntuple(_ -> zeros(T, count), 3)
    vector() = zeros(T, n)
    return _ImplicitEMWorkspace(
        _ImplicitEMFields(cells, T),
        _ImplicitEMFields(cells, T),
        _ImplicitEMFields(cells, T),
        _ElectrostaticHostParticle{D,T}[],
        _ElectrostaticHostParticle{D,T}[],
        _ElectrostaticHostParticle{D,T}[],
        collect(Bool, mobile),
        zeros(T, cells),
        gridvector(),
        gridvector(),
        gridvector(),
        T[],
        nothing,
        particlevector(),
        particlevector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        vector(),
        _RestartedGMRES(
            T,
            n,
            controls.memory;
            right_preconditioned = true,
            global_rows = something(global_rows, n),
        ),
        zero(T),
        one(T),
        one(T),
        one(T),
        one(Rational{BigInt}),
        one(Rational{BigInt}),
        one(Rational{BigInt}),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        0,
        0,
        0,
        0,
    )
end
function _implicit_em_reserve!(st::_AbstractImplicitEM{D,T}, species) where {D,T}
    w = st.work
    total = _implicit_em_mobile_count(species, w.mobile)
    n = _implicit_em_rows(_implicit_em_cells(st), total)
    for stages in (w.old_species, w.midpoint_species, w.endpoint_species)
        _pic_prepare_species_stages!(stages, species)
    end
    for a in (w.Ep..., w.Bp...)
        resize!(a, total)
    end
    for a in
        (w.z, w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action)
        resize!(a, n)
    end
    length(w.solver.x) == n || (
        w.solver = _RestartedGMRES(
            T,
            n,
            st.controls.memory;
            right_preconditioned = true,
            global_rows = _implicit_em_global_rows(st, n),
        )
    )
    return nothing
end
_implicit_em_fixed_arrays(::Nothing) = ()
_implicit_em_fixed_arrays(position::Tuple) = position
_implicit_em_longitudinal_arrays(::Nothing) = ()
_implicit_em_longitudinal_arrays(cache::_ImplicitEMLongitudinal) = (cache.modes,)
_implicit_em_binding_arrays(bindings) = Tuple(
    a for b in bindings for
    a in (b.weight, b.id, b.tag, _implicit_em_fixed_arrays(b.fixed_position)...)
)
function _implicit_em_work_arrays(w::_ImplicitEMWorkspace)
    return (
        _implicit_em_field_arrays(w.old)...,
        _implicit_em_field_arrays(w.midpoint)...,
        _implicit_em_field_arrays(w.endpoint)...,
        w.old_species,
        w.midpoint_species,
        w.endpoint_species,
        _implicit_hybrid_particle_arrays(w.old_species)...,
        _implicit_hybrid_particle_arrays(w.midpoint_species)...,
        _implicit_hybrid_particle_arrays(w.endpoint_species)...,
        w.mobile,
        w.density,
        w.curlE...,
        w.curlB...,
        w.divergence...,
        w.current_work,
        _implicit_em_longitudinal_arrays(w.longitudinal)...,
        w.Ep...,
        w.Bp...,
        w.z,
        w.residual,
        w.probe,
        w.probe_residual,
        w.trial,
        w.trial_residual,
        w.rhs,
        w.action,
        w.solver.p,
        _gmres_arrays(w.solver)...,
    )
end
_implicit_em_local_fft_buffers(st::ImplicitEMPICStepper) = _implicit_em_fft_buffers(st)
function _implicit_em_owned_arrays(st::_AbstractImplicitEM)
    return (
        _implicit_em_field_arrays(_implicit_em_local_fields(st))...,
        st.owners,
        st._species_scalars,
        st._population_counts,
        st.source_bindings,
        _implicit_em_binding_arrays(st.source_bindings)...,
        _implicit_hybrid_particle_arrays(st.owners)...,
        _implicit_em_work_arrays(st.work)...,
        _implicit_em_fft_buffers(st)...,
    )
end
function _implicit_em_storage(st::_AbstractImplicitEM{D,T}) where {D,T}
    g, w, cells = st.g, st.work, _implicit_em_cells(st)
    ns = length(st.owners)
    for a in (st._species_scalars, st._population_counts, st.source_bindings, w.mobile)
        axes(a, 1) == Base.OneTo(ns) ||
            throw(DimensionMismatch("implicit EM binding/cache row count differs"))
    end
    for f in (_implicit_em_local_fields(st), w.old, w.midpoint, w.endpoint),
        a in _implicit_em_field_arrays(f)

        size(a) == cells || throw(DimensionMismatch("implicit EM field dimensions differ"))
    end
    for a in
        (w.density, w.curlE..., w.curlB..., w.divergence..., _implicit_em_local_fft_buffers(st)...)
        size(a) == cells || throw(DimensionMismatch("implicit EM grid work dimensions differ"))
    end
    for d = 1:D, a in (g.midx[d], g.kfull[d], g.ik[d], g.kvec[d])
        axes(a, 1) == Base.OneTo(g.n[d]) ||
            throw(DimensionMismatch("implicit EM Fourier metadata dimensions differ"))
    end
    if w.longitudinal !== nothing
        D == 1 && T === Float32 && size(w.longitudinal.modes) == (cells[1], 3) ||
            throw(DimensionMismatch("implicit EM longitudinal work dimensions differ"))
    end
    for stages in (w.old_species, w.midpoint_species, w.endpoint_species)
        length(stages) == ns ||
            throw(DimensionMismatch("implicit EM private species count differs"))
        foreach(_check_particle_storage_axes, stages)
    end
    total = _implicit_em_mobile_count(w.old_species, w.mobile)
    n = _implicit_em_rows(cells, total)
    length(w.z) == n &&
        all(a -> length(a) == total, (w.Ep..., w.Bp...)) &&
        all(
            a -> length(a) == n,
            (w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action),
        ) || throw(DimensionMismatch("implicit EM nonlinear/gather dimensions differ"))
    global_rows = _implicit_em_global_rows(st, n)
    _validate_gmres_layout(w.solver, n; right_preconditioned = true, global_rows)
    length(w.solver.V) == min(global_rows, st.controls.memory) ||
        throw(DimensionMismatch("implicit EM GMRES restart width differs"))
    all(a -> length(a) == n, _gmres_vectors(w.solver)) ||
        throw(DimensionMismatch("implicit EM GMRES dimensions differ"))
    arrays = _implicit_em_owned_arrays(st)
    metadata = (g.midx..., g.kfull..., g.ik..., g.kvec...)
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(arrays[i], arrays[j]) &&
                throw(ArgumentError("implicit EM public/private/source roles must be independent"))
        end
        for a in metadata
            _particle_arrays_mightalias(arrays[i], a) &&
                throw(ArgumentError("implicit EM writers must not alias Fourier metadata"))
        end
    end
    refs = (st.initialized, st.time, st.step, st.last_dt)
    for i in eachindex(refs), j = 1:(i-1)
        refs[i] === refs[j] &&
            throw(ArgumentError("implicit EM clock references must be independent"))
    end
    return nothing
end
function _implicit_em_particles(st::ImplicitEMPICStepper{D,T}, species) where {D,T}
    for (s, ps) in enumerate(species)
        _check_particle_storage_axes(ps)
        _validated_boris_factor(ps)
        _validate_particle_positions(ps)
        _require_finite_particle_velocities(ps, "implicit EM")
        st.work.mobile[s] ||
            all(a -> all(_particle_stored_zero, a), ps.v) ||
            throw(ArgumentError("implicit EM charge-only populations require zero velocities"))
        all(w -> isfinite(w) && _stored_nonnegative(w), ps.weight) ||
            throw(ArgumentError("implicit EM weights must be finite and nonnegative"))
        for d = 1:D
            all(x -> zero(T) <= x < st.g.L[d], ps.x[d]) ||
                throw(ArgumentError("implicit EM positions must lie in the periodic domain"))
        end
    end
    charges = _pic_collection_charges(st.g, zero(T), species)
    iszero(charges.net) ||
        throw(ArgumentError("implicit EM requires exact physical total charge zero"))
    return charges
end
function _implicit_em_binding(
    st::_AbstractImplicitEM{D,T},
    species;
    values = true,
    counts = values,
    sources = values,
) where {D,T}
    _implicit_em_mode(T)
    isequal(_implicit_em_configuration(st), st._configuration) ||
        throw(ArgumentError("implicit EM fixed configuration binding changed"))
    _implicit_em_storage(st)
    species isa Vector{<:ParticleSet{D,T}} &&
        length(species) == length(st.owners) == length(st._bound_owners) ||
        throw(ArgumentError("implicit EM requires its bound ordered ordinary population Vector"))
    for (s, ps) in enumerate(species)
        # The caller can pass st.owners itself. An object sharing the
        # original arrays would receive the next replacement in its place.
        ps === st.owners[s] === st._bound_owners[s] && ps isa _ElectrostaticHostParticle{D,T} ||
            throw(ArgumentError("implicit EM population identity/order/storage changed"))
        _require_particle_ordinary_stores(ps, "implicit EM")
        _check_particle_storage_axes(ps)
        q, m = st._species_scalars[s]
        _validated_charge_mass(q, m, T)
        values &&
            !isequal((ps.q, ps.m), st._species_scalars[s]) &&
            throw(ArgumentError("implicit EM original charge/mass changed"))
        counts &&
            nparticles(ps) != st._population_counts[s] &&
            throw(ArgumentError("implicit EM count changed outside initialization/restore"))
        if sources
            binding = st.source_bindings[s]
            isequal(ps.weight, binding.weight) &&
                isequal(ps.id, binding.id) &&
                isequal(ps.tag, binding.tag) ||
                throw(ArgumentError("implicit EM closed weight/provenance binding changed"))
            if !st.work.mobile[s]
                isequal(ps.x, binding.fixed_position) ||
                    throw(ArgumentError("implicit EM charge-only population positions changed"))
            end
        end
    end
    values && _implicit_em_particles(st, species)
    return nothing
end
function _implicit_em_bindings(
    species::Vector{_ElectrostaticHostParticle{D,T}},
    mobile = nothing,
) where {D,T}
    bindings = Vector{_ImplicitEMBinding{T}}(undef, length(species))
    for (s, ps) in enumerate(species)
        fixed = mobile === nothing || mobile[s] ? nothing : map(copy, ps.x)
        bindings[s] = _ImplicitEMBinding(copy(ps.weight), copy(ps.id), copy(ps.tag), fixed)
    end
    return bindings
end
_implicit_em_fast_dt(st, h) = h
_implicit_em_history_clock(st, time, step, h, fast) = _implicit_pic_check_clock(time, step, fast)
function _implicit_em_phase(
    st::_AbstractImplicitEM{D,T},
    initialized,
    time,
    step,
    h,
    report,
) where {D,T}
    initialized isa Bool &&
        time isa T &&
        step isa Int &&
        h isa T &&
        isfinite(time) &&
        time >= 0 &&
        step >= 0 &&
        isfinite(h) &&
        _stored_nonnegative(h) ||
        throw(ArgumentError("implicit EM clock/history types or values are invalid"))
    if step == 0
        _particle_stored_zero(time) && _particle_stored_zero(h) && report === nothing ||
            throw(ArgumentError("unstepped implicit EM requires zero clock/history and no report"))
    else
        fast = _implicit_em_fast_dt(st, h)
        initialized && time > 0 && _stored_positive(fast) && fast <= time || throw(
            ArgumentError(
                "advanced implicit EM requires positive initialized phase with last dt <= time for the represented solve",
            ),
        )
        _require_resolved_dt("implicit EM history", fast)
        _implicit_em_validate_report(st, report, time, step, fast)
        _implicit_em_history_clock(st, time, step, h, fast)
    end
    return nothing
end
# A marker must be mobile, charged and have weight to contribute current.
# Check the original factors separately so their product cannot underflow.
function _implicit_em_no_mobile_charge(species, mobile = nothing)
    for (s, ps) in enumerate(species)
        mobile === nothing || mobile[s] || continue
        !iszero(ps.q) && any(!iszero, ps.weight) && return false
    end
    return true
end
# Flags 6:8 share the source agreement reduction. A nonzero field on
# any pencil rules out a field-free interval. Otherwise a local maximum
# must reach the recorded row on at least one rank and exceed it on none.
const _IMPLICIT_EM_FIELD_PRESENT = 1 << 6
const _IMPLICIT_EM_AMPERE_REACHED = 1 << 7
const _IMPLICIT_EM_AMPERE_EXCEEDED = 1 << 8
function _implicit_em_zero_field_flags(fields, report)
    iszero(report.delta_field) || return _IMPLICIT_EM_FIELD_PRESENT
    for a in (fields.E..., fields.B...)
        any(!iszero, parent(a)) && return _IMPLICIT_EM_FIELD_PRESENT
    end
    # With zero opening and closing energies both fields and both curls
    # vanish. Round h*|J|/scale once, as in the raw Ampère residual.
    peak = maximum(a -> maximum(abs, parent(a)), fields.J)
    h, scale = report.dt, report.scales[2]
    row =
        iszero(peak) ? zero(h) :
        _implicit_pic_defect(zero(h), zero(h), h, -peak, scale, _boris_accuracy_mode())
    row == report.electric_residual && return _IMPLICIT_EM_AMPERE_REACHED
    return row > report.electric_residual ? _IMPLICIT_EM_AMPERE_EXCEEDED : 0
end

# Flags 0:2 mark directions with possible motion of weighted charges.
# Flags 3:5 mark deposited current without that motion on this rank.
# A remote marker can supply such a current. Combine flags before judging it.
function _implicit_em_source_flags(fields, species, mobile, report)
    if !iszero(report.newton_iterations)
        return _implicit_em_no_mobile_charge(species, mobile) ? 0 : 7
    end
    # The initial velocity iterate is the vector of opening velocities.
    # If Newton accepts it, each midpoint velocity equals the closing one.
    flags = _implicit_em_zero_field_flags(fields, report)
    for (s, ps) in enumerate(species)
        mobile[s] && !iszero(ps.q) || continue
        for p in eachindex(ps.weight)
            iszero(ps.weight[p]) && continue
            for c = 1:3
                iszero(ps.v[c][p]) || (flags |= 1 << (c - 1))
            end
            (flags & 7) == 7 && return flags
        end
    end
    for c = 1:3
        bit = 1 << (c - 1)
        iszero(flags & bit) || continue
        # The longitudinal correction can mix the spatial axes only.
        if any(!iszero, parent(fields.Jraw[c])) ||
           (c > ndims(fields.rho_n) && any(!iszero, parent(fields.J[c])))
            flags |= bit << 3
        end
    end
    return flags
end
function _implicit_em_static_sources(opening, closing, current, report)
    return parent(opening) == parent(closing) &&
           all(a -> all(iszero, parent(a)), current) &&
           iszero(report.particle_work) &&
           iszero(report.current_work)
end
function _implicit_em_source_history(st, fields, report, flags::Integer)
    motion = flags & 7
    if !iszero(motion)
        iszero(((flags >> 3) & 7) & ~motion) ||
            throw(ArgumentError("implicit EM current without motion along its axis"))
        # In 1D or 2D, motion in the extra velocity components can
        # carry transverse current without changing any charge position.
        # Both inputs to the spatial current correction must then vanish.
        D = ndims(fields.rho_n)
        if iszero(motion & ((1 << D) - 1))
            fields.rho_n == fields.rho_np1 && all(c -> all(iszero, fields.J[c]), 1:D) ||
                throw(ArgumentError("implicit EM source changed without spatial motion"))
        end
    else
        consistent =
            _implicit_em_static_sources(fields.rho_n, fields.rho_np1, fields.J, report) &&
            all(a -> all(iszero, parent(a)), fields.Jraw) &&
            iszero(report.delta_kinetic) &&
            iszero(report.raw_work) &&
            all(iszero, report.momentum_change)
        _implicit_pic_all(st, consistent) || throw(
            ArgumentError("implicit EM has source changes without mobile weight or charge motion"),
        )
    end
    if iszero(report.newton_iterations) && iszero(flags & _IMPLICIT_EM_FIELD_PRESENT)
        !iszero(flags & _IMPLICIT_EM_AMPERE_REACHED) &&
            iszero(flags & _IMPLICIT_EM_AMPERE_EXCEEDED) ||
            throw(ArgumentError("implicit EM current differs from the recorded Ampère residual"))
    end
    return nothing
end
function _implicit_em_boundary(st::_AbstractImplicitEM)
    fields = _implicit_em_local_fields(st)
    st.initialized[] || throw(ArgumentError("initialize implicit EM before ready use"))
    _implicit_em_phase(st, true, st.time[], st.step[], st.last_dt[], st.last_report)
    all(a -> all(isfinite, a), _implicit_em_field_arrays(fields)) ||
        throw(ArgumentError("implicit EM fields must be finite"))
    if st.step[] == 0
        all(a -> all(_particle_stored_zero, a), (fields.J..., fields.Jraw...)) &&
            isequal(fields.rho_n, fields.rho_np1) || throw(
            ArgumentError("unstepped implicit EM requires zero current and equal charge snapshots"),
        )
    elseif st isa ImplicitEMPICStepper
        # Distributed models make this decision collectively in _implicit_ready!.
        flags = _implicit_em_source_flags(fields, st.owners, st.work.mobile, st.last_report)
        _implicit_em_source_history(st, fields, st.last_report, flags)
    end
    return nothing
end
function _acquire_implicit_em!(st::ImplicitEMPICStepper)
    st.busy && throw(ArgumentError("implicit EM permits one nonreentrant caller"))
    st.busy = true
    return nothing
end
function _implicit_em_failure(st, reason, cause = nothing)
    w = st.work
    return ImplicitEMConvergenceError(
        reason,
        (w.velocity_residual, w.electric_residual, w.magnetic_residual),
        w.tolerance,
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        cause,
    )
end
_implicit_pic_residual!(out, st::_AbstractImplicitEM, z) = _implicit_em_residual!(out, st, z, false)
function _implicit_pic_final_residual!(out, st::_AbstractImplicitEM, z)
    metrics = _implicit_em_residual!(out, st, z, true)
    # Only the publication check can reuse the directional probe buffers.
    # Keep the signed Newton rows and the first report when both tests pass.
    w = st.work
    if out === w.residual && maximum(metrics) <= w.tolerance
        check = _implicit_em_line_check!(st, z)
        if check !== nothing && maximum(check) > w.tolerance
            return map(max, metrics, check)
        end
    end
    return metrics
end
_implicit_pic_failure(st::_AbstractImplicitEM, reason, cause = nothing) =
    _implicit_em_failure(st, reason, cause)
_implicit_pic_trial(::_AbstractImplicitEM, reason) = _ImplicitEMTrialError(reason)
_implicit_pic_trial_error(::_AbstractImplicitEM, err) = err isa _ImplicitEMTrialError
function _implicit_pic_scale(st::_AbstractImplicitEM, i, nv)
    return i <= nv ? st.work.velocity_scale :
           i <= nv + 3length(st.fields.rho_n) ? st.work.electric_scale : st.work.magnetic_scale
end
Base.eltype(::_ImplicitHybridJacobian{<:_AbstractImplicitEM{D,T}}) where {D,T} = T

# The equations of the fields without particles, solved for every wave. With g = h*c/2, changes e
# of E and b of B leave the residuals e - g*curl(c*b) and c*b + g*curl(e). For the sum
# f = e + im*c*b of a wave with the wave vector k this is f - t x f with t = g*k, and the inverse
# is (1 + [t x] + t*t')/(1 + t^2). The factor `ratio` is c in the units of the unknowns.
struct _ImplicitEMVacuumInverse{S,D,T,W}
    state::S
    t::NTuple{D,Vector{T}}
    ratio::T
    magnetic::W
end

_implicit_em_magnetic_buffers(st::ImplicitEMPICStepper) = ntuple(_ -> similar(st.g.cbuf), 3)

function _implicit_pic_right_preconditioner(st::_AbstractImplicitEM{D,T}, previous = I) where {D,T}
    Q, w = _exact_rational, st.work
    g = Q(w.h) * Q(st.c) / 2
    t = map(axis -> T[_from_exact(T, g * Q(k)) for k in axis], st.g.kvec)
    ratio = _from_exact(T, Q(st.c) * Q(w.magnetic_scale) / Q(w.electric_scale))
    # A packed FFT can erase the smaller block when the scales are far
    # apart. Split before the packing alone can cost half the mantissa.
    # The restart uses the same three extra local spectra for every action.
    limit = sqrt(eps(T))
    # Only the first frequency vanishes on these odd axes. A rounded
    # subnormal or zero t can lose a term restored by r or its reciprocal.
    normal(axis) = all(i -> floatmin(T) <= abs(axis[i]) <= floatmax(T) / 2, 2:length(axis))
    packed = limit <= ratio <= inv(limit) && all(normal, t)
    magnetic = packed ? nothing : _implicit_em_magnetic_buffers(st)
    return _ImplicitEMVacuumInverse(st, t, ratio, magnetic)
end

# A component pair that depends on a single coordinate has a first
# nonconstant sample on that axis, along a line through the origin.
# Verify every sample against the line. Return whether all rows are
# gradients or constants, and whether the entire input uses one axis.
# Zero means constant, and -1 means more than one axis is in use.
function _implicit_em_vacuum_axes(src, n::NTuple{D,Int}) where {D}
    cells = prod(n)
    base = length(src) - 6cells
    gradient, common = true, 0
    for d = 1:3
        e = base + (d - 1) * cells
        b = e + 3cells
        axis, stride = 0, 1
        for (i, I) in enumerate(CartesianIndices(n))
            if iszero(axis)
                src[e+i] == src[e+1] && src[b+i] == src[b+1] && continue
                axis = 1
                while axis < D && I[axis] == 1
                    stride *= n[axis]
                    axis += 1
                end
                gradient &= axis == d
                common = iszero(common) ? axis : common == axis ? common : -1
                !gradient && common < 0 && return (false, -1)
            end
            j = 1 + (I[axis] - 1) * stride
            src[e+i] == src[e+j] && src[b+i] == src[b+j] || return (false, -1)
        end
    end
    return gradient, common
end
_implicit_em_axial_rows(src, n) = first(_implicit_em_vacuum_axes(src, n))

# For a single axis d, the independent Maxwell pairs are (E_t, B_r)
# and (E_r, B_t) where d, t, r are cyclic. In either pair write
# z = E + im*ratio*B and a = ±h*c*k_d/2. Then the Fourier solution
# is (z[k] + a*conj(z[-k]))/(1+a^2). This keeps the two polarizations
# independent even when one is far weaker than the other.
@inline function _implicit_em_paired_modes!(
    result,
    sample,
    modes::Vector{T},
    sense,
    line_stride,
) where {T}
    n = length(modes)
    for j = 1:n
        i = 1 + (j - 1) * line_stride
        opposite = j == 1 ? 1 : 1 + (n + 1 - j) * line_stride
        a = sense * modes[j]
        s = inv(hypot(one(T), a))
        result[i] = s * (s * sample[i] + (s * a) * conj(sample[opposite]))
    end
    return result
end

function _implicit_em_paired_axis!(
    out,
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src,
    axis,
) where {D,T}
    g, ratio = N.state.g, N.ratio
    sample, result = g.cbuf, g.tbuf
    count = length(sample)
    base = length(src) - 6count
    n = g.n[axis]
    line_stride = stride(sample, axis)
    t = mod1(axis + 1, 3)
    r = 6 - axis - t
    for (electric, magnetic, sense) in ((t, r, 1), (r, t, -1))
        e = base + (electric - 1) * count
        b = base + (magnetic + 2) * count
        active = false
        for j = 2:n
            i = 1 + (j - 1) * line_stride
            if src[e+i] != src[e+1] || src[b+i] != src[b+1]
                active = true
                break
            end
        end
        active || continue
        for i in eachindex(sample)
            sample[i] = complex(src[e+i], ratio * src[b+i])
        end
        g.plan * sample
        D > 1 && fill!(result, zero(Complex{T}))
        _implicit_em_paired_modes!(result, sample, N.t[axis], sense, line_stride)
        g.iplan * result
        for i in eachindex(result)
            out[e+i] = real(result[i])
            out[b+i] = imag(result[i]) / ratio
        end
    end
    return out
end

function LinearAlgebra.mul!(
    out::Vector{T},
    N::_ImplicitEMVacuumInverse{<:ImplicitEMPICStepper{D,T}},
    src::Vector{T},
) where {D,T}
    g, ratio = N.state.g, N.ratio
    electric_waves, cells = (g.cbuf, g.tbuf, g.abuf), length(g.cbuf)
    packed = N.magnetic === nothing
    waves = packed ? electric_waves : (electric_waves..., N.magnetic...)
    electric(c) = length(src) - (7 - c) * cells
    copyto!(out, src)
    gradient, axis = D == 1 ? (false, 1) : _implicit_em_vacuum_axes(src, g.n)
    gradient && return out
    packed && axis > 0 && return _implicit_em_paired_axis!(out, N, src, axis)
    # For variation on just one axis, the axial rows have zero curl. Their
    # inverse is the identity. Packing them into one complex transform
    # can replace a weak guide field with roundoff from the electric row.
    axial(c) = axis > 0 && (c == axis || c == axis + 3)
    for (c, wave) in enumerate(waves)
        # Omit the forward transform too. Even separate FFTs can put
        # a repeated line into off-axis modes, swamping a weak pulse.
        if axial(c)
            fill!(wave, zero(Complex{T}))
            continue
        end
        e = electric(c)
        for i in eachindex(wave)
            wave[i] = packed ? complex(src[e+i], ratio * src[e+3cells+i]) : complex(src[e+i])
        end
        g.plan * wave
    end
    for I in CartesianIndices(g.cbuf)
        # An exactly repeated line has no off-axis modes. Roundoff in
        # those modes can contaminate a weak signal and create subnormals.
        if D > 1 && axis > 0 && any(d -> d != axis && I[d] != 1, 1:D)
            for wave in waves
                wave[I] = zero(Complex{T})
            end
            continue
        end
        t = ntuple(d -> d <= D ? N.t[d][I[d]] : zero(T), Val(3))
        if packed
            _implicit_em_vacuum_mode!(waves, t, I)
        else
            _implicit_em_separate_mode!(waves, t, I, N)
        end
    end
    for (c, wave) in enumerate(waves)
        axial(c) && continue
        e = electric(c)
        g.iplan * wave
        for i in eachindex(wave)
            out[e+i] = real(wave[i])
            packed && (out[e+3cells+i] = imag(wave[i]) / ratio)
        end
    end
    return out
end

@inline function _implicit_em_vacuum_mode!(waves, t::NTuple{3,T}, I) where {T}
    # The square of t may be too large, but s = 1/sqrt(1 + t^2) and u = s*t are at most one.
    s = inv(hypot(one(T), t...))
    u, f = map(x -> s * x, t), map(wave -> wave[I], waves)
    along = u[1] * f[1] + u[2] * f[2] + u[3] * f[3]
    turned = (u[2] * f[3] - u[3] * f[2], u[3] * f[1] - u[1] * f[3], u[1] * f[2] - u[2] * f[1])
    for c = 1:3
        waves[c][I] = s * (s * f[c] + turned[c]) + u[c] * along
    end
    return nothing
end

# In separate spectra, the even part of the inverse acts on each field
# independently. Only the odd cross products contain the scale ratio.
@inline function _implicit_em_separate_block(f, other, u, direct, parallel, gain)
    along = parallel * (u[1] * f[1] + u[2] * f[2] + u[3] * f[3])
    turned = (
        u[2] * other[3] - u[3] * other[2],
        u[3] * other[1] - u[1] * other[3],
        u[1] * other[2] - u[2] * other[1],
    )
    return ntuple(c -> direct * f[c] + u[c] * along + im * gain * turned[c], 3)
end

# If a scale or a wave overflows, reconstruct from the represented factors.
# The reciprocal of 1 + |t|² avoids an irrational square root in this form.
@noinline function _implicit_em_wide_blocks(
    e,
    b,
    I,
    N::_ImplicitEMVacuumInverse{S,D,T},
) where {S,D,T}
    st, Q = N.state, _exact_rational
    w = st.work
    ratio = Q(st.c) * Q(w.magnetic_scale) / Q(w.electric_scale)
    g = Q(w.h) * Q(st.c) / 2
    t = ntuple(d -> d <= D ? g * Q(st.g.kvec[d][I[d]]) : zero(g), 3)
    scale = inv(1 + sum(abs2, t))
    E, B = map(_spectral_exact_complex, e), map(_spectral_exact_complex, b)
    rounded(z) = complex(_from_exact(T, real(z)), _from_exact(T, imag(z)))
    return map(rounded, _implicit_em_separate_block(E, B, t, scale, scale, scale * ratio)),
    map(rounded, _implicit_em_separate_block(B, E, t, scale, scale, -scale / ratio))
end

# A large field ratio can restore a cross product that underflowed
# while multiplying a small wave number by the other field.
@inline function _implicit_em_cross_preserved(u, other, gain)
    gain <= one(gain) && return true
    for i = 1:3, j = 1:3
        (i == j || iszero(u[i])) && continue
        for x in reim(other[j])
            _spectral_product_lost_range(u[i], x, u[i] * x) && return false
        end
    end
    return true
end

@inline function _implicit_em_separate_mode!(waves, t::NTuple{3,T}, I, N) where {T}
    e = ntuple(c -> waves[c][I], 3)
    b = ntuple(c -> waves[c+3][I], 3)
    all(iszero, e) && all(iszero, b) && return nothing
    s = inv(hypot(one(T), t...))
    a, d = s * N.ratio, s / N.ratio
    # The direct coefficient may underflow before multiplying a large
    # input. Normal wave numbers can also lose range when scaled by s.
    direct = s^2
    u = map(x -> s * x, t)
    preserved = all(j -> I[j] == 1 || abs(u[j]) >= floatmin(T), 1:length(N.t))
    E, B =
        if preserved &&
           direct >= floatmin(T) &&
           floatmin(T) <= a <= floatmax(T) &&
           floatmin(T) <= d <= floatmax(T) &&
           _implicit_em_cross_preserved(u, b, a) &&
           _implicit_em_cross_preserved(u, e, d)
            _implicit_em_separate_block(e, b, u, direct, one(T), a),
            _implicit_em_separate_block(b, e, u, direct, one(T), -d)
        else
            _implicit_em_wide_blocks(e, b, I, N)
        end
    for c = 1:3
        waves[c][I] = E[c]
        waves[c+3][I] = B[c]
    end
    return nothing
end

function _implicit_em_mean(a::T, b::T) where {T}
    value = _implicit_pic_mean_value(a, b)
    isfinite(value) || throw(_ImplicitEMTrialError(:affine_range))
    return value
end
function _implicit_em_charge!(rho, st::ImplicitEMPICStepper{D,T}, species) where {D,T}
    return _empic_charge_sum!(
        rho,
        st.work.density,
        species,
        st.g,
        st.shape,
        zero(T),
        zero(Rational{BigInt}),
    )
end
# Every normalized row is rounded once. Only a tie with the represented
# tolerance can hide an excess, including a nonzero row rounded to zero.
# Check those rows on the final pass, when the trial and its projected
# fields must both pass. A particle row has no rate after the Boris kick.
@noinline function _implicit_em_check_tie(
    after,
    before,
    scale,
    tolerance,
    h = zero(scale),
    curl = zero(scale),
    c = one(scale),
    current = zero(scale),
)
    after == before && iszero(curl) && iszero(current) && return nothing
    Q = _exact_rational
    rate = Q(c)^2 * Q(curl) - Q(current)
    abs(Q(after) - Q(before) - Q(h) * rate) <= Q(scale) * Q(tolerance) ||
        throw(_ImplicitEMTrialError(:exact_final_residual))
    return nothing
end

@inline function _implicit_em_ampere_defect(
    after::T,
    before::T,
    curl::T,
    current::T,
    h::T,
    c::T,
    scale::T,
    nearest,
    final,
    tolerance,
) where {T}
    value = _round_once(T, nearest) do number
        rate = number(c) * number(c) * number(curl) - number(current)
        (number(after) - number(before) - number(h) * rate) / number(scale)
    end
    final &&
        abs(value) == tolerance &&
        _implicit_em_check_tie(after, before, scale, tolerance, h, curl, c, current)
    return value
end

@inline function _implicit_em_faraday_defect(
    after,
    before,
    h,
    rate,
    scale,
    nearest,
    final,
    tolerance,
)
    value = _implicit_pic_defect(after, before, h, rate, scale, nearest)
    final &&
        abs(value) == tolerance &&
        _implicit_em_check_tie(after, before, scale, tolerance, h, rate)
    return value
end
# Gradients have zero mean. A forward FFT can lose the entire uniform
# mode of a nearly longitudinal field or current before the projection
# removes the other modes. Retain its sum from the stored inputs.
function _implicit_em_dc(fields)
    # Reuse one bounded accumulator even for widely separated exponents.
    total = _ExactProductSum()
    return map(fields) do field
        _reset_product_sum!(total)
        for value in field
            iszero(value) || _add_product!(total, value, one(value))
        end
        _exact_rational(total)
    end
end

# A function of x_d in component d contributes only a gradient and the
# uniform mode. A large such term can bury small transverse modes during
# the forward transform, even when the original samples retain every bit.
# Collect the two extrema in each plane, with both signs arranged for a
# single maximum reduction across physical pencils.
function _implicit_em_planes(fields, n, owned)
    T = eltype(first(fields))
    bounds = fill(T(-Inf), 2 * sum(n) * (length(fields) ÷ 3))
    offset = 0
    for (c, field) in enumerate(fields)
        d = mod1(c, 3)
        d > length(n) && continue
        start = offset + first(owned[d]) - 1
        for I in CartesianIndices(field)
            i, x = start + I[d], field[I]
            bounds[i] = max(bounds[i], x)
            bounds[i+n[d]] = max(bounds[i+n[d]], -x)
        end
        offset += 2n[d]
    end
    return bounds
end

function _implicit_em_projection(dc, bounds::Vector{T}, n, owned) where {T}
    empty = view(bounds, 1:0)
    return ntuple(length(dc)) do c
        d = mod1(c, 3)
        d > length(n) && return (dc = dc[c], shift = empty)
        offset = 2 * (sum(n) * div(c - 1, 3) + sum(n[1:(d-1)]; init = 0))
        hi = view(bounds, (offset+1):(offset+n[d]))
        lo = view(bounds, (offset+n[d]+1):(offset+2n[d]))
        spread = maximum(i -> hi[i] + lo[i], eachindex(hi))
        peak = max(maximum(hi), maximum(lo))
        # A constant transverse plane can still acquire nonzero modes
        # from the butterflies on a prime-sized axis.
        if !iszero(peak) && spread <= sqrt(eps(T)) * peak
            # The subtraction is exact when all values in the plane
            # are within a factor two of its largest signed value.
            for i in owned[d]
                abs(hi[i]) < 2spread && (hi[i] = zero(T))
            end
            return (dc = dc[c], shift = view(hi, owned[d]))
        end
        return (dc = dc[c], shift = empty)
    end
end

function _implicit_em_projection(fields, g)
    dc = _implicit_em_dc(fields)
    owned = axes(first(fields))
    length(owned) == 1 && return map(x -> (dc = x, shift = ()), dc)
    return _implicit_em_projection(dc, _implicit_em_planes(fields, g.n, owned), g.n, owned)
end

function _implicit_em_project!(fields, rho, g::FourierGrid{D}) where {D}
    if D > 1 && (rho === nothing || all(iszero, rho)) && _implicit_em_flat_vector(fields, D)
        return fields
    end
    return _spectral_divergence_project!(
        fields,
        rho,
        g;
        projection = _implicit_em_projection(fields, g),
    )
end

# Transform the density difference separately so that subtracting
# two nearly equal electric fields cannot lose the current.
function _implicit_em_longitudinal_modes!(cache::_ImplicitEMLongitudinal, opening, closing, k)
    modes = cache.modes
    n = length(opening)
    for i = 1:n
        modes[i, 1] = opening[i]
        modes[i, 2] = closing[i]
        modes[i, 3] = modes[i, 1] - modes[i, 2]
    end
    cache.forward * modes
    for j = 1:3
        modes[1, j] = 0
        for i = 2:n
            modes[i, j] *= -im / Float64(k[i])
        end
    end
    cache.inverse * modes
    return modes
end

# In one dimension the charge uniquely fixes every nonuniform mode of
# the axial field. When a field change spans at least 64 opening scales,
# single-precision FFT errors alone can exceed the default row tolerance.
# Apply the inverse derivative to the opening and closing sources in
# double precision. The projections share the represented k vector.
function _implicit_em_longitudinal!(w, g, z::Vector{Float32})
    f, T = w.endpoint, Float32
    h = Float64(w.h)
    h * maximum(abs, f.J[1]) >= 64.0 * w.electric_scale || return
    # With zero opening field there are no two nonzero fields to pair.
    all(iszero, w.old.E[1]) && return
    all(isfinite, f.E[1]) || throw(_ImplicitEMTrialError(:field_range))
    n = length(w.old.rho_n)
    nv = length(z) - 6n
    w.longitudinal === nothing && (w.longitudinal = _ImplicitEMLongitudinal(n))
    modes = _implicit_em_longitudinal_modes!(w.longitudinal, w.old.rho_n, f.rho_np1, g.kvec[1])
    raw = view(z, (nv+1):(nv+n))
    dc = _implicit_em_dc((f.Jraw[1], w.old.E[1], raw))
    current, opening, trial = map(x -> _from_exact(Float64, x / n), dc)
    for i = 1:n
        a, b = real(modes[i, 1]), real(modes[i, 2])
        j = current + real(modes[i, 3]) / h
        # E1 = E0 - h J fixes the mean at the physical solution. When
        # differencing the two represented fields chooses the other
        # adjacent float bracketing J, prefer that one. An unresolved
        # difference falls back to direct rounding of the current.
        before = T(opening + a)
        after = T(opening - h * current + b)
        paired = T((Float64(before) - Float64(after)) / h)
        nearest = T(j)
        isfinite(nearest) || throw(_ImplicitEMTrialError(:current_range))
        other = j > nearest ? nextfloat(nearest) : j < nearest ? prevfloat(nearest) : nearest
        f.J[1][i] = isfinite(paired) && paired == other ? paired : nearest
        f.E[1][i] = T(trial + b)
    end
    return nothing
end

# A single conjugate pair has an analytic inverse derivative. In Float64
# the forward and inverse transforms can lose several spacings if the
# current dominates the opening field. Use bounded double-double arithmetic
# to certify each rounding independently. Keep the transform result for
# any undecided component, including inputs outside the bounded range.
function _implicit_em_single_mode(w)
    j = w.endpoint.J[1]
    return length(j) == 3 &&
           _boris_accuracy_mode() &&
           !all(iszero, w.old.E[1]) &&
           !_quotient_less(maximum(abs, j), w.electric_scale, 64.0, w.h)
end

function _implicit_em_longitudinal!(w, g, z::Vector{Float64})
    _implicit_em_single_mode(w) || return
    f = w.endpoint
    B = _bounded
    h = B(w.h)
    den = _bounded_sqrt(B(3.0)) * B(g.kvec[1][2])
    mean3(a, k = 0) = (B(a[k+1]) + B(a[k+2]) + B(a[k+3])) / B(3.0)
    raw = mean3(z, length(z) - 6length(f.J[1]))
    current = mean3(f.Jraw[1])
    opening = mean3(w.old.E[1])
    for i = 1:3
        left, right = mod1(i - 1, 3), mod1(i + 1, 3)
        l0, r0 = B(w.old.rho_n[left]), B(w.old.rho_n[right])
        l1, r1 = B(f.rho_np1[left]), B(f.rho_np1[right])
        # On three points P(rho)[i] = (rho[i-1]-rho[i+1])/(sqrt(3)*k).
        b = (l1 - r1) / den
        e, ok = _bounded_round(Float64, raw + b)
        ok && (f.E[1][i] = e)
        j = current + ((l0 - l1) - (r0 - r1)) / den / h
        nearest, ok = _bounded_round(Float64, j)
        ok || continue
        f.J[1][i] = nearest
        # As for Float32, only the other bracketing current is eligible.
        before, good0 = _bounded_round(Float64, opening + (l0 - r0) / den)
        after, good1 = _bounded_round(Float64, opening - h * current + b)
        good0 && good1 || continue
        paired, good = _bounded_round(Float64, (B(before) - B(after)) / h)
        good && paired != nearest || continue
        if (paired == nextfloat(nearest) && _bounded_positive(j - B(nearest))) ||
           (paired == prevfloat(nearest) && _bounded_positive(B(nearest) - j))
            f.J[1][i] = paired
        end
    end
    return nothing
end

# The shared depositors report out-of-range source arrays as argument
# errors. In a nonlinear trial the positions and velocities are iterates.
# A failed deposit must allow a smaller probe or the original line trial.
function _implicit_em_trial_deposit!(deposit!, arrays, reason)
    try
        return deposit!()
    catch err
        err isa ArgumentError && any(a -> !all(isfinite, a), arrays) || rethrow()
        throw(_ImplicitEMTrialError(reason))
    end
end

# A term in component d that depends only on x_d has zero curl. On a
# prime transverse axis FFT roundoff can turn it into a spurious derivative.
# Subtract a plane value only when every sample is close enough for an
# exact difference. Keep the midpoint intact for gathers and signed work.
@inline function _implicit_em_curl_shift(plane)
    level = first(plane)
    iszero(level) && return level
    bound = sqrt(eps(eltype(plane))) * abs(level)
    return all(x -> abs(x - level) <= bound, plane) ? level : zero(level)
end

# Without an axis of its own, a transverse component occupies
# one plane. Its uniform part vanishes from every derivative.
@inline function _implicit_em_transverse_input!(scratch, field)
    level = _implicit_em_curl_shift(field)
    iszero(level) && return field
    @inbounds @simd for i in eachindex(scratch, field)
        scratch[i] = field[i] - level
    end
    return scratch
end

function _implicit_em_curl_input!(scratch, field::Array{T,D}, ::Val{d}) where {D,T,d}
    d > D && return _implicit_em_transverse_input!(scratch, field)
    D == 1 && return field
    input = field
    for j in axes(field, d)
        level = _implicit_em_curl_shift(selectdim(field, d, j))
        iszero(level) && continue
        input === field && (input = copyto!(scratch, field))
        selectdim(input, d, j) .-= level
    end
    return input
end

# A line only differentiates the two transverse components.
@inline function _implicit_em_curl!(out, fields, g::FourierGrid{1}, scratch)
    y = _implicit_em_transverse_input!(scratch[2], fields[2])
    z = _implicit_em_transverse_input!(scratch[3], fields[3])
    return curl!(out, (fields[1], y, z), g)
end

function _implicit_em_curl!(out, fields, g::FourierGrid{D}, scratch) where {D}
    reduced = ntuple(Val(3)) do d
        _implicit_em_curl_input!(scratch[d], fields[d], Val(d))
    end
    return curl!(out, reduced, g)
end

# Sterbenz subtraction is exact across a factor of two. The endpoint
# remainder can matter well beyond a nearly constant line when h or
# c² amplifies curl. Test the ratio without overflowing a doubled bound.
@inline _implicit_em_curl_anchor(lo, hi) =
    !iszero(hi) && signbit(lo) == signbit(hi) && hi - lo <= min(abs(lo), abs(hi))

# A one-spacing change in either endpoint can round away at the
# midpoint. Restore that remainder after the exact line shift. In
# the scaled path even half a subnormal spacing can be significant.
function _implicit_em_curl_line!(scratch, input, mid, before, after, power)
    iszero(power) && input === mid && return mid
    T = eltype(input)
    @inbounds for i in eachindex(input)
        a, b = before[i], after[i]
        if !iszero(power)
            if a == b
                scratch[i] = ldexp(input[i], power)
            else
                Q = _exact_rational
                x = Q(input[i]) + (Q(a) + Q(b)) / 2 - Q(mid[i])
                scratch[i] = _from_exact(T, _exact_binary_scale(x, power))
            end
        elseif input[i] != mid[i] && a != b
            if 4floatmin(T) <= abs(a + b) <= floatmax(T)
                _, tail = _eft_two_sum(a, b)
                scratch[i] = fma(T(0.5), tail, input[i])
            else
                Q = _exact_rational
                scratch[i] = _from_exact(T, Q(input[i]) + (Q(a) + Q(b)) / 2 - Q(mid[i]))
            end
        end
    end
    return scratch
end

# An FFT may round a curl to zero before h or h*c² brings it back
# into range. For a large multiplier and a tiny input, move an even
# power of two from the multiplier into both derivative terms.
function _implicit_em_curl_power(st, plus, minus, magnetic)
    h, c = st.work.h, st.c
    T = typeof(c)
    iszero(h) && return 0
    gain = exponent(h) + (magnetic ? 2exponent(c) : 0)
    gain + exponent(floatmin(T)) >= 2exponent(eps(T)) || return 0
    magnitude(a) = a === nothing ? zero(T) : maximum(abs, a)
    peak = _implicit_pic_max(st, max(magnitude(plus), magnitude(minus)))
    peak <= sqrt(floatmin(T)) || return 0
    return 2 * (-exponent(floatmin(T)) ÷ 4)
end

# A level varying between parallel lines may be constant along just one
# of two transverse axes. Center the two partial derivatives separately
# and take their signed sum as a divergence. Keep the gather midpoint intact.
function _implicit_em_line_curl!(
    st::_AbstractImplicitEM{D},
    out,
    fields,
    before,
    after,
    bounds,
    wrap,
) where {D}
    scratch = st.work.divergence
    magnetic = out === st.work.curlB
    function centered(d, m, term)
        d > D && return nothing
        return _implicit_em_divergence_lines!(
            scratch[d],
            fields[m],
            Val(d),
            bounds[d],
            term,
            _implicit_em_curl_anchor,
        )
    end
    powers = ntuple(Val(3)) do c
        j, k = mod1(c + 1, 3), mod1(c + 2, 3)
        j > D && k > D && return -1
        plus, minus = centered(j, k, 1), centered(k, j, 2)
        power = _implicit_em_curl_power(st, plus, minus, magnetic)
        shifted = (j <= D && plus !== fields[k]) || (k <= D && minus !== fields[j])
        power > 0 || _implicit_pic_any(st, shifted) || return -1
        positive = if j <= D
            _implicit_em_curl_line!(scratch[j], plus, fields[k], before[k], after[k], power)
        end
        if k <= D
            minus = _implicit_em_curl_line!(scratch[k], minus, fields[j], before[j], after[j], power)
            scratch[k] .= .-minus
        end
        c <= D && fill!(scratch[c], zero(eltype(scratch[c])))
        inputs = ntuple(i -> wrap(i == j ? positive : scratch[i]), Val(D))
        divergence!(wrap(out[c]), inputs, st.g)
        return power
    end
    factor = magnetic ? st.c : st.work.h
    factors = map(p -> p > 0 ? ldexp(factor, magnetic ? -(p ÷ 2) : -p) : factor, powers)
    return (; changed = any(>=(0), powers), factors)
end

function _implicit_em_line_check!(st::ImplicitEMPICStepper{D,T}, z) where {D,T}
    w = st.work
    bounds = ntuple(_ -> nothing, Val(D))
    e = _implicit_em_line_curl!(st, w.curlE, w.midpoint.E, w.old.E, w.endpoint.E, bounds, identity)
    b = _implicit_em_line_curl!(st, w.curlB, w.midpoint.B, w.old.B, w.endpoint.B, bounds, identity)
    e.changed || b.changed || return nothing
    return _implicit_em_field_rows!(
        nothing,
        st,
        z,
        true,
        3length(w.Ep[1]),
        zero(T),
        e.factors,
        b.factors,
    )
end

function _implicit_em_residual!(
    out::Vector{T},
    st::ImplicitEMPICStepper{D,T},
    z::Vector{T},
    final::Bool = false,
) where {D,T}
    w, g = st.work, st.g
    _implicit_em_unpack!(w, g, z, _implicit_em_reduce_turns(st))
    _implicit_em_trial_deposit!((w.endpoint.rho_np1,), :charge_range) do
        _implicit_em_charge!(w.endpoint.rho_np1, st, w.endpoint_species)
    end
    active =
        all(w.mobile) ? w.midpoint_species :
        [ps for (i, ps) in enumerate(w.midpoint_species) if w.mobile[i]]
    _implicit_em_trial_deposit!(w.endpoint.Jraw, :current_range) do
        f = w.endpoint
        _empic_signed_current!(f.Jraw, f.J, w.curlB, active, g, st.shape, (1, 2, 3))
    end
    if D > 1 && w.old.rho_n == w.endpoint.rho_np1 && _implicit_em_flat_vector(w.endpoint.Jraw, D)
        foreach(copyto!, w.endpoint.J, w.endpoint.Jraw)
    else
        _empic_correct_current!(
            w.endpoint.J,
            w.endpoint.Jraw,
            w.old.rho_n,
            w.endpoint.rho_np1,
            g,
            w.h;
            projection = _implicit_em_projection(w.endpoint.Jraw, g),
        )
    end
    all(a -> all(isfinite, a), w.endpoint.J) || throw(_ImplicitEMTrialError(:current_range))
    _implicit_em_project!(w.endpoint.E, w.endpoint.rho_np1, g)
    _implicit_em_project!(w.endpoint.B, nothing, g)
    D == 1 && _implicit_em_longitudinal!(w, g, z)
    _implicit_em_midpoint!(w)
    _implicit_em_curl!(w.curlE, w.midpoint.E, g, w.divergence)
    _implicit_em_curl!(w.curlB, w.midpoint.B, g, w.divergence)
    return _implicit_em_defects!(out, st, z, final) do mid, Ep, Bp
        _gather_vector!(Ep, w.midpoint.E, mid, g, st.shape, Val(:implicit))
        _gather_vector!(Bp, w.midpoint.B, mid, g, st.shape, Val(:implicit))
    end
end

# Round the two periodic images independently. A remainder rounded to L
# belongs to the lower seam. Never advance from the rounded midpoint.
@inline _implicit_em_wrap(y, L) = y == L ? zero(L) : y
@noinline function _implicit_em_wide_orbit(x::T, v, h, L) where {T}
    Q = _exact_rational
    period = Q(L)
    flight = mod(Q(v) * Q(h) / 2, period)
    half = mod(Q(x) + flight, period)
    full = mod(half + flight, period)
    return _implicit_em_wrap(_from_exact(T, half), L), _implicit_em_wrap(_from_exact(T, full), L)
end

function _implicit_em_reduced_orbit(x::T, v::T, h::T, L::T) where {T}
    # h/2 is exact for an admitted step. Strictly interior fused results
    # already have the desired single rounding, including after cancellation.
    half, full = fma(v, h / 2, x), fma(v, h, x)
    0 < half < L && 0 < full < L && return half, full
    iszero(v) && return (x + zero(T), x + zero(T))

    a, ea = _dyadic_parts(x)
    b, eb = _dyadic_parts(L)
    u, eu = _dyadic_parts(v)
    t, et = _dyadic_parts(h)
    d, ed = widemul(u, t), eu + et - 1 # exact signed half-flight
    if ed >= eb
        # Reduce in units of 2^eb before introducing the low bits of x.
        # Each remainder has at most 53 bits. Even a flight outside the
        # floating range can be reduced in blocks of 127 - 53 bits.
        d = mod(d, Int128(b))
        while ed > eb && !iszero(d)
            shift = min(74, ed - eb)
            d = mod(d << shift, Int128(b))
            ed -= shift
        end
        iszero(d) && return (x + zero(T), x + zero(T))
    end

    # Align on a common binary unit. Reserve one bit for each sum of
    # residues and one for the sign. Since 0 <= x < L, bounding L covers x.
    e = min(ed, eb, iszero(a) ? eb : ea)
    if eb - e > leading_zeros(Int128(b)) - 2 || ed - e >= leading_zeros(abs(d))
        return _implicit_em_wide_orbit(x, v, h, L)
    end
    period = Int128(b) << (eb - e)
    delta = d << (ed - e)
    flight = ed == eb ? delta : mod(delta, period)
    midpoint = (Int128(a) << (ea - e)) + flight
    midpoint >= period && (midpoint -= period)
    endpoint = midpoint + flight
    endpoint >= period && (endpoint -= period)
    return _implicit_em_wrap(_from_exact(T, midpoint, e), L),
    _implicit_em_wrap(_from_exact(T, endpoint, e), L)
end

function _implicit_em_unpack!(w::_ImplicitEMWorkspace{D,T}, g, z, reduce_turns) where {D,T}
    w.residual_evaluations = Base.checked_add(w.residual_evaluations, 1)
    w.velocity_residual = w.electric_residual = w.magnetic_residual = T(Inf)
    all(isfinite, z) || throw(_ImplicitEMTrialError(:iterate_range))
    i = 0
    for (s, (old, mid, endpoint)) in
        enumerate(zip(w.old_species, w.midpoint_species, w.endpoint_species))
        w.mobile[s] || continue
        for c = 1:3, p in eachindex(old.weight)
            i += 1
            endpoint.v[c][p] = z[i]
            mid.v[c][p] = _implicit_em_mean(old.v[c][p], z[i])
        end
        for d = 1:D, p in eachindex(old.weight)
            x, v, L = old.x[d][p], mid.v[d][p], g.L[d]
            if reduce_turns
                mid.x[d][p], endpoint.x[d][p] = _implicit_em_reduced_orbit(x, v, w.h, L)
            else
                half = _coordinate_eval(Val(true), x, v, w.h / 2)
                full = _coordinate_eval(Val(true), x, v, w.h)
                isfinite(half) && isfinite(full) || throw(_ImplicitEMTrialError(:lift_range))
                mid.x[d][p] = _periodic_coordinate(half, zero(T), L, L)
                endpoint.x[d][p] = _periodic_coordinate(full, zero(T), L, L)
            end
        end
    end
    for (old, mid, endpoint) in
        ((w.old.E, w.midpoint.E, w.endpoint.E), (w.old.B, w.midpoint.B, w.endpoint.B))
        for c = 1:3, I in eachindex(old[c])
            i += 1
            endpoint[c][I] = z[i]
        end
    end
    return nothing
end

function _implicit_em_midpoint!(w)
    all(a -> all(isfinite, a), (w.endpoint.E..., w.endpoint.B...)) ||
        throw(_ImplicitEMTrialError(:field_range))
    for (old, mid, endpoint) in
        ((w.old.E, w.midpoint.E, w.endpoint.E), (w.old.B, w.midpoint.B, w.endpoint.B))
        for c = 1:3, I in eachindex(old[c])
            mid[c][I] = _implicit_em_mean(old[c][I], endpoint[c][I])
        end
    end
    return nothing
end

function _implicit_em_defects!(gather!, out, st::_AbstractImplicitEM{D,T}, z, final) where {D,T}
    w = st.work
    all(a -> all(isfinite, a), (w.curlE..., w.curlB...)) ||
        throw(_ImplicitEMTrialError(:curl_range))
    nearest = _boris_accuracy_mode()
    i, offset = 0, 0
    vmax = zero(T)
    for (s, (old, mid)) in enumerate(zip(w.old_species, w.midpoint_species))
        w.mobile[s] || continue
        n = nparticles(old)
        indices = (offset+1):(offset+n)
        Ep = ntuple(c -> view(w.Ep[c], indices), 3)
        Bp = ntuple(c -> view(w.Bp[c], indices), 3)
        gather!(mid, Ep, Bp)
        all(a -> all(isfinite, a), (Ep..., Bp...)) || throw(_ImplicitEMTrialError(:gather_range))
        factor = _validated_boris_factor(old)
        for p in eachindex(old.weight)
            kicked = _kick_eval(
                Val(true),
                old.v[1][p],
                old.v[2][p],
                old.v[3][p],
                Ep[1][p],
                Ep[2][p],
                Ep[3][p],
                Bp[1][p],
                Bp[2][p],
                Bp[3][p],
                factor,
                w.h,
            )
            all(isfinite, kicked) || throw(_ImplicitEMTrialError(:boris_range))
            for c = 1:3
                index = i + (c - 1) * n + p
                value = _implicit_pic_quotient(z[index], kicked[c], w.velocity_scale, nearest)
                isfinite(value) || throw(_ImplicitEMTrialError(:residual_range))
                final &&
                    abs(value) == w.tolerance &&
                    _implicit_em_check_tie(z[index], kicked[c], w.velocity_scale, w.tolerance)
                out[index] = value
                vmax = max(vmax, abs(value))
            end
        end
        i += 3n
        offset += n
    end
    return _implicit_em_field_rows!(out, st, z, final, i, vmax)
end

function _implicit_em_field_rows!(
    out,
    st::_AbstractImplicitEM{D,T},
    z,
    final,
    i,
    vmax,
    durations = ntuple(_ -> st.work.h, Val(3)),
    speeds = ntuple(_ -> st.c, Val(3)),
) where {D,T}
    w = st.work
    nearest = _boris_accuracy_mode()
    # Keep the signed Newton rows in raw coordinates. A line trial that
    # would stop Newton must also meet the tolerance after projection.
    # The endpoint is the only term that changes. Probes and the opening
    # guess retain their original norm. The final pass rechecks every row.
    trial = out === w.trial_residual && vmax <= w.tolerance
    projected_e, projected_b = zero(T), zero(T)
    emax, bmax = zero(T), zero(T)
    for c = 1:3, I in eachindex(w.old.E[c])
        i += 1
        args = (
            w.old.E[c][I],
            w.curlB[c][I],
            w.endpoint.J[c][I],
            w.h,
            speeds[c],
            w.electric_scale,
            nearest,
            final,
            w.tolerance,
        )
        value = _implicit_em_ampere_defect(z[i], args...)
        isfinite(value) || throw(_ImplicitEMTrialError(:residual_range))
        out === nothing || (out[i] = value)
        emax = max(emax, abs(value))
        if (final || (trial && emax <= w.tolerance)) && w.endpoint.E[c][I] != z[i]
            physical = _implicit_em_ampere_defect(w.endpoint.E[c][I], args...)
            isfinite(physical) || throw(_ImplicitEMTrialError(:residual_range))
            projected_e = max(projected_e, abs(physical))
        end
    end
    for c = 1:3, I in eachindex(w.old.B[c])
        i += 1
        args = (
            w.old.B[c][I],
            durations[c],
            -w.curlE[c][I],
            w.magnetic_scale,
            nearest,
            final,
            w.tolerance,
        )
        value = _implicit_em_faraday_defect(z[i], args...)
        isfinite(value) || throw(_ImplicitEMTrialError(:residual_range))
        out === nothing || (out[i] = value)
        bmax = max(bmax, abs(value))
        if (final || (trial && max(emax, bmax) <= w.tolerance)) && w.endpoint.B[c][I] != z[i]
            physical = _implicit_em_faraday_defect(w.endpoint.B[c][I], args...)
            isfinite(physical) || throw(_ImplicitEMTrialError(:residual_range))
            projected_b = max(projected_b, abs(physical))
        end
    end
    if final || (trial && max(emax, bmax) <= w.tolerance)
        emax = max(emax, projected_e)
        bmax = max(bmax, projected_b)
    end
    return vmax, emax, bmax
end
function _implicit_em_stage!(
    st::_AbstractImplicitEM{D,T},
    species,
    h::T,
    opening = _implicit_em_local_fields(st),
) where {D,T}
    _implicit_em_reserve!(st, species)
    w = st.work
    for fields in (w.old, w.midpoint, w.endpoint)
        # A private substep starts from the preceding private endpoint.
        fields === opening && continue
        foreach(copyto!, _implicit_em_field_arrays(fields), _implicit_em_field_arrays(opening))
    end
    w.h = h
    w.velocity_scale = max(
        one(T),
        maximum((maximum(abs, a; init = zero(T)) for ps in species for a in ps.v); init = zero(T)),
    )
    w.electric_scale = max(one(T), maximum(a -> maximum(abs, a), w.old.E))
    w.magnetic_scale = max(one(T), maximum(a -> maximum(abs, a), w.old.B))
    w.initial_residual = w.tolerance = zero(T)
    w.velocity_residual = w.electric_residual = w.magnetic_residual = T(Inf)
    w.newton_iterations = w.linear_iterations = w.residual_evaluations = w.backtracks = 0
    i = 0
    for (s, ps) in enumerate(species)
        w.mobile[s] || continue
        for c = 1:3, value in ps.v[c]
            i += 1
            w.z[i] = value
        end
    end
    for field in (w.old.E, w.old.B), c = 1:3, value in field[c]
        i += 1
        w.z[i] = value
    end
    return nothing
end
function _implicit_em_replacements(species::Vector{_ElectrostaticHostParticle{D,T}}) where {D,T}
    return (
        _ElectrostaticHostParticle{D,T}[
            _prepare_particle_replacement(ps, collect(eachindex(ps.weight))) for ps in species
        ],
        Int[nparticles(ps) for ps in species],
    )
end
function _implicit_em_commit!(st, prepared, counts, bindings, fields, time, step, h, report)
    for s in eachindex(st.owners)
        _publish_particle_replacement!(st.owners[s], prepared[s])
        st.owners[s].q, st.owners[s].m = st._species_scalars[s]
    end
    foreach(
        copyto!,
        _implicit_em_field_arrays(_implicit_em_local_fields(st)),
        _implicit_em_field_arrays(fields),
    )
    copyto!(st._population_counts, counts)
    bindings === st.source_bindings || copyto!(st.source_bindings, bindings)
    st.last_report = report
    st.time[] = time
    st.step[] = step
    st.last_dt[] = h
    st.initialized[] = true
    return st
end

"""
    ImplicitEMPICStepper(g, shape, species; c=5, mobile=trues(length(species)),
        reduce_turns=false, component_forcing=false,
        nonlinear_rtol=sqrt(eps(T)),
        nonlinear_atol=64eps(T), max_newton=20, max_linear=200, memory=20,
        max_backtrack=12, max_jv_shrink=8, constraint_rtol=256eps(T), constraint_atol=0)

Distinct nonrelativistic synchronous CPU Float32/64 Vlasov–Maxwell collection on
odd periodic grids. Use `CIC()`, `TSC()` or `PCS()` for the same periodic
shape in both endpoint charges, midpoint current and field gathers.
Populations marked `mobile=false` supply fixed charge
with zero velocities. Total physical charge across all populations must be
exactly zero. Weights, counts and provenance remain fixed between init/restore.
Set `reduce_turns=true` to reduce the exact half and full displacements
of the represented midpoint velocity modulo each period before rounding
the positions. The default wraps the native floating-point lifts. Both
policies use a single midpoint for current and force.
Set `component_forcing=true` to cap the inner GMRES tolerance at one
quarter of the largest current normalized component defect. This can
help when many particle rows outweigh a few field equations.
Seed `fields.E/B`, then initialize full-time particles. The linear solver starts from
the exact inverse of the equations without particles. No exact conservation,
nonlinear stability, native-bit compatibility or speed guarantee is implied.
See docs/IMPLICIT_EM.md. One instance/population/grid permits one caller.
"""
function ImplicitEMPICStepper(
    g::FourierGrid{D,T},
    shape::Union{CIC,TSC,PCS},
    species;
    c = 5,
    reduce_turns = false,
    component_forcing = false,
    mobile::AbstractVector{Bool} = trues(length(species)),
    nonlinear_rtol = sqrt(eps(T)),
    nonlinear_atol = 64eps(T),
    max_newton = 20,
    max_linear = 200,
    memory = 20,
    max_backtrack = 12,
    max_jv_shrink = 8,
    constraint_rtol = 256eps(T),
    constraint_atol = zero(T),
) where {D,T}
    _implicit_em_mode(T)
    all(isodd, g.n) || throw(ArgumentError("implicit EM requires odd spatial grid lengths"))
    species isa Vector{<:ParticleSet{D,T}} &&
        all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) || throw(
        ArgumentError(
            "implicit EM requires an ordinary typed Vector of Vector-backed matching populations",
        ),
    )
    axes(mobile, 1) == Base.OneTo(length(species)) || throw(
        ArgumentError("implicit EM mobile must have one Boolean per species with one-based axes"),
    )
    speed = _require_finite_positive_real("implicit EM c", c, T)
    controls = _implicit_pic_controls(
        T,
        nonlinear_rtol,
        nonlinear_atol,
        max_newton,
        max_linear,
        memory,
        max_backtrack,
        max_jv_shrink,
        "implicit EM",
    )
    constraints = _implicit_em_constraint_controls(T, constraint_rtol, constraint_atol)
    owners = _ElectrostaticHostParticle{D,T}[ps for ps in species]
    scalars = Tuple{T,T}[(ps.q, ps.m) for ps in owners]
    bindings = _implicit_em_bindings(owners, mobile)
    config = _implicit_em_configuration(
        g,
        speed,
        scalars,
        controls,
        constraints,
        mobile,
        reduce_turns,
        component_forcing,
        shape,
    )
    st = ImplicitEMPICStepper(
        g,
        shape,
        speed,
        _ImplicitEMFields(g),
        owners,
        Tuple(owners),
        scalars,
        Int[nparticles(ps) for ps in owners],
        bindings,
        controls,
        constraints,
        config,
        _implicit_em_workspace(g, owners, controls, mobile),
        Ref(false),
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        nothing,
        false,
    )
    _implicit_em_reserve!(st, owners)
    _implicit_em_binding(st, species)
    return st
end
function init!(st::ImplicitEMPICStepper{D,T}, species::AbstractVector) where {D,T}
    _acquire_implicit_em!(st)
    try
        _implicit_em_binding(st, species; counts = false, sources = false)
        all(a -> all(isfinite, a), (st.fields.E..., st.fields.B...)) ||
            throw(ArgumentError("implicit EM initial E/B must be finite"))
        _implicit_em_stage!(st, species, zero(T))
        w = st.work
        foreach(
            copyto!,
            _implicit_em_field_arrays(w.endpoint),
            _implicit_em_field_arrays(st.fields),
        )
        _implicit_em_charge!(w.endpoint.rho_n, st, w.endpoint_species)
        copyto!(w.endpoint.rho_np1, w.endpoint.rho_n)
        _implicit_em_project!(w.endpoint.E, w.endpoint.rho_n, st.g)
        foreach(a -> fill!(a, zero(T)), (w.endpoint.J..., w.endpoint.Jraw...))
        _implicit_em_initial_constraints!(st, w.endpoint, w.endpoint_species)
        prepared, counts = _implicit_em_replacements(w.endpoint_species)
        bindings = _implicit_em_bindings(w.endpoint_species, w.mobile)
        return _implicit_em_commit!(
            st,
            prepared,
            counts,
            bindings,
            w.endpoint,
            zero(T),
            0,
            zero(T),
            nothing,
        )
    finally
        st.busy = false
    end
end
function step!(st::ImplicitEMPICStepper{D,T}, species::AbstractVector, dt::Real) where {D,T}
    _acquire_implicit_em!(st)
    try
        _implicit_em_binding(st, species)
        _implicit_em_boundary(st)
        h = _validated_step_dt(T, dt, 1; min_NB = 1, name = "implicit EM step!")
        iszero(h) &&
            !iszero(dt) &&
            throw(ArgumentError("implicit EM nonzero dt must survive conversion"))
        _implicit_em_stage!(st, species, h)
        _implicit_em_ready_constraints!(st)
        iszero(h) && return st
        time, count = _validated_step_clock(st.time[], st.step[], h, 1)
        _implicit_pic_solve!(st, T)
        # The shared driver has freshly rebuilt all endpoint data/gathers.
        copyto!(st.work.endpoint.rho_n, st.work.old.rho_n)
        report = try
            _implicit_em_report(st, time, count)
        catch err
            err isa _ImplicitEMTrialError || rethrow()
            throw(
                _implicit_em_failure(
                    st,
                    :endpoint_domain,
                    CapturedException(err, catch_backtrace()),
                ),
            )
        end
        prepared, counts = _implicit_em_replacements(st.work.endpoint_species)
        return _implicit_em_commit!(
            st,
            prepared,
            counts,
            st.source_bindings,
            st.work.endpoint,
            time,
            count,
            h,
            report,
        )
    finally
        st.busy = false
    end
end
