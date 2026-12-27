function _amv_frequency_bound(topology, hodge, speed_squared)
    # Bound the curl between the electric lower and magnetic upper
    # diagonals. Each constitutive path supplies its own exact comparison.
    electric_diagonal, inverse_electric_bound = _ayh_cfl_electric(hodge.electric)
    magnetic_diagonal, magnetic_bound = _ayh_cfl_magnetic(hodge.magnetic)
    rows = fill(zero(_CompositeQ), length(topology.edges))
    for (f, face) in enumerate(topology.faces)
        active = count(pair -> hodge.free_edges[pair.first], face.edges)
        for (e, _) in face.edges
            hodge.free_edges[e] || continue
            rows[e] += active * magnetic_diagonal[f]
        end
    end
    row_sum = maximum(i -> rows[i] / electric_diagonal[i], eachindex(rows))
    return speed_squared * inverse_electric_bound * magnetic_bound * row_sum
end

function _amv_leaf_values(profile, count, quantity)
    values = if profile isa AbstractVector
        collect(_ayt_values(profile, count))
    else
        profile isa Union{Integer,Rational,Float32,Float64} && isfinite(profile) || throw(
            ArgumentError(
                "adaptive Maxwell $(quantity) requires a finite scalar or one value per leaf",
            ),
        )
        fill(_exact_rational(profile), count)
    end
    return deepcopy(values)
end

function _amv_axis_value(value, quantity)
    value isa Union{Integer,Rational,Float32,Float64} && isfinite(value) && value > 0 ||
        throw(ArgumentError("adaptive Maxwell $(quantity) components must be finite and positive"))
    return deepcopy(_exact_rational(value))
end

function _amv_axis_profile(value, quantity)
    if value isa Tuple
        value isa NTuple{3,Real} || throw(
            ArgumentError("adaptive Maxwell $(quantity) needs three Cartesian diagonal components"),
        )
        return map(component -> _amv_axis_value(component, quantity), value)
    end
    scalar = _amv_axis_value(value, quantity)
    return (scalar, scalar, scalar)
end

function _amv_relative_profile(topology, profile, quantity)
    profile === nothing && return nothing
    count = length(topology.addresses)
    if profile isa Tuple
        components = _amv_axis_profile(profile, quantity)
        all(==(first(components)), components) || return fill(components, count)
        return isone(first(components)) ? nothing : fill(first(components), count)
    end
    if profile isa AbstractVector && !(eltype(profile) <: Real)
        Base.require_one_based_indexing(profile)
        length(profile) == count ||
            throw(DimensionMismatch("adaptive Maxwell $(quantity) needs one value per leaf"))
        if any(value -> value isa Tuple, profile)
            values = _AdaptiveYeeVector[_amv_axis_profile(value, quantity) for value in profile]
            all(components -> all(==(first(components)), components), values) || return values
            scalars = map(first, values)
            return all(isone, scalars) ? nothing : scalars
        end
    end
    values = _amv_leaf_values(profile, count, quantity)
    all(>(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Maxwell $(quantity) must be strictly positive"))
    return all(isone, values) ? nothing : values
end

_amv_reciprocal_profile(::Nothing) = nothing
_amv_reciprocal_profile(values::Vector{_CompositeQ}) = map(inv, values)
_amv_reciprocal_profile(values::Vector{_AdaptiveYeeVector}) = map(value -> map(inv, value), values)

function _amv_material_hodge(
    topology::AdaptiveYeeTopology,
    epsilon::_AdaptiveYeeConstitutiveProfile,
    inverse_mu::_AdaptiveYeeConstitutiveProfile,
    slab_moments::Bool,
)
    if !(epsilon isa Vector{_AdaptiveYeeVector}) && !(inverse_mu isa Vector{_AdaptiveYeeVector})
        return _amv_hodge(topology, epsilon, inverse_mu; slab_moments)
    end
    slab_moments && throw(ArgumentError("the slab moments metric requires scalar media"))
    geometry = _amv_hodge(topology, nothing, nothing)
    mesh = _ayt_topology_mesh(topology)
    tetrahedra = _ayc_tetrahedra(mesh, topology)
    electric = _ayh_fan_form(geometry.electric, tetrahedra, epsilon, Val(:electric))
    magnetic = _ayh_fan_form(geometry.magnetic, tetrahedra, inverse_mu, Val(:magnetic))
    return _AdaptiveYeeHodge(
        electric,
        magnetic,
        geometry.free_edges,
        geometry.free_faces,
        geometry.free_vertices,
    )
end

"""
    AdaptiveMaxwellVacuum(topology::AdaptiveYeeTopology; c=1,
                         permittivity=nothing, permeability=nothing, metric=:standard)

Source-free 3D Maxwell evolution of synchronized electric edge integrals and
magnetic face fluxes on fixed adaptive topology. Periodic seams and homogeneous
PEC walls use the topology's existing incidence. Optional relative permittivity
and relative permeability are positive scalars, Cartesian diagonal triples,
or vectors of these in canonical leaf address order. Each defaults to one.
Genuine diagonal media use the compatible Whitney/RT fan mass forms. The model
owns a detached topology and coefficients. Treat the topology as read-only.
Use `init!` to replace fields and `step_maxwell!` to advance at one fixed
positive timestep.

For scalar media, `metric=:slab_moments` selects a separate positive mass
form that matches the transverse quadratic magnetic load on a dyadic
slab. It requires local numbering and binds a distinct checkpoint policy.
The default `:standard` keeps the original field and restart conventions.
"""
mutable struct AdaptiveMaxwellVacuum{T<:Union{Float32,Float64}}
    const topology::AdaptiveYeeTopology{T}
    const c::T
    const metric::Symbol
    const electric::Vector{T}
    const magnetic::Vector{T}
    const _hodge::_AdaptiveYeeHodge
    const _speed_squared::_CompositeQ
    const _cfl::T
    const _busy::Threads.Atomic{Bool}
    time::T
    step::Int
    last_dt::T
    last_roundoff_work::_CompositeQ

    function AdaptiveMaxwellVacuum(
        topology::AdaptiveYeeTopology{T};
        c = 1,
        permittivity = nothing,
        permeability = nothing,
        metric = :standard,
    ) where {T}
        _amv_mode(T)
        metric === :standard ||
            metric === :slab_moments ||
            throw(ArgumentError("adaptive Maxwell metric must be :standard or :slab_moments"))
        slab_moments = metric === :slab_moments
        slab_moments &&
            topology.legacy_numbering &&
            throw(ArgumentError("the slab moments metric requires local numbering"))
        speed = _require_finite_positive_real("c", c, T)
        epsilon = _amv_relative_profile(topology, permittivity, "permittivity")
        mu = _amv_relative_profile(topology, permeability, "permeability")
        owned = deepcopy(topology)
        hodge = _amv_material_hodge(owned, epsilon, _amv_reciprocal_profile(mu), slab_moments)
        speed_squared = _exact_rational(speed)^2
        frequency_bound = _amv_frequency_bound(owned, hodge, speed_squared)
        cfl =
            iszero(frequency_bound) ? T(Inf) :
            _sqrt_from_exact(T, 4 / frequency_bound, Int128(0), RoundDown, false)
        model = new{T}(
            owned,
            speed,
            metric,
            zeros(T, length(owned.edges)),
            zeros(T, length(owned.faces)),
            hodge,
            speed_squared,
            cfl,
            Threads.Atomic{Bool}(false),
            zero(T),
            0,
            zero(T),
            zero(_CompositeQ),
        )
        _amv_check_constant_fields(model)
        return model
    end
end

function _amv_constitutive(model)
    epsilon = model._hodge.electric.scales
    inverse_mu = model._hodge.magnetic.scales
    epsilon === nothing && inverse_mu === nothing && return nothing
    mu = _amv_reciprocal_profile(inverse_mu)
    return (permittivity = epsilon, permeability = mu)
end

_amv_fan_medium(model) = model._hodge.electric isa _AdaptiveYeeFanForm

"""Strict conservative constant-step limit for the configured adaptive Maxwell medium."""
maxwell_cfl(model::AdaptiveMaxwellVacuum) = model._cfl

function _amv_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("adaptive vacuum already has an active operation"))
    return nothing
end

_amv_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

function _amv_mode(::Type{T}) where {T}
    Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(ArgumentError("adaptive vacuum requires nearest rounding and gradual underflow"))
    return nothing
end

function _amv_pec(hodge, electric, magnetic)
    all(i -> hodge.free_edges[i] || iszero(electric[i]), eachindex(hodge.free_edges)) &&
        all(i -> hodge.free_faces[i] || iszero(magnetic[i]), eachindex(hodge.free_faces)) ||
        throw(ArgumentError("adaptive vacuum PEC requires zero tangential E and normal B"))
    return nothing
end

function _amv_storage(model::AdaptiveMaxwellVacuum{T}) where {T}
    _amv_mode(T)
    length(model.electric) == length(model.topology.edges) &&
        length(model.magnetic) == length(model.topology.faces) ||
        throw(DimensionMismatch("adaptive vacuum field storage size differs"))
    Base.mightalias(model.electric, model.magnetic) &&
        throw(ArgumentError("adaptive vacuum electric and magnetic storage must be independent"))
    return nothing
end

function _amv_fields(model, electric, magnetic)
    e = _ayt_values(electric, length(model.topology.edges))
    b = _ayt_values(magnetic, length(model.topology.faces))
    _amv_pec(model._hodge, e, b)
    return e, b
end

function _amv_materialize(::Type{T}, values) where {T}
    stored = [_from_exact(T, value) for value in values]
    all(isfinite, stored) ||
        throw(ArgumentError("adaptive vacuum endpoint fields exceed represented range"))
    return stored
end

function _amv_publish!(model, electric, magnetic, time, step, dt, work)
    copyto!(model.electric, electric)
    copyto!(model.magnetic, magnetic)
    model.time, model.step, model.last_dt, model.last_roundoff_work = time, step, dt, work
    return model
end

"""Replace adaptive vacuum fields, validating their exact PEC values before rounding once."""
function init!(
    model::AdaptiveMaxwellVacuum{T},
    electric::AbstractVector,
    magnetic::AbstractVector,
) where {T}
    _amv_acquire(model)
    try
        _amv_storage(model)
        e, b = _amv_fields(model, electric, magnetic)
        return _amv_publish!(
            model,
            _amv_materialize(T, e),
            _amv_materialize(T, b),
            zero(T),
            0,
            zero(T),
            zero(_CompositeQ),
        )
    finally
        _amv_release(model)
    end
end

_amv_adjoint_curl_load(model, b) =
    _amv_adjoint_curl_rows(model, _ayh_apply(model._hodge.magnetic, b))

function _amv_adjoint_curl_load(model, b, ::Nothing)
    geometry = _ayh_geometry(model._hodge.magnetic)
    return _amv_adjoint_curl_rows(model, _ayh_apply(geometry, b, nothing))
end

function _amv_adjoint_curl_rows(model, magnetic_dual)
    hodge = model._hodge
    result = fill(zero(_CompositeQ), length(hodge.free_edges))
    for (f, face) in enumerate(model.topology.faces)
        for (e, sign) in face.edges
            hodge.free_edges[e] && (result[e] += sign * magnetic_dual[f])
        end
    end
    return result
end

function _amv_adjoint_curl(model, b)
    hodge = model._hodge
    return _ayh_inverse(hodge, _amv_adjoint_curl_load(model, b))
end

function _amv_energies(model, e, b, curl, h)
    electric = _ayh_square(model._hodge.electric, e) / 2
    magnetic = model._speed_squared * _ayh_square(model._hodge.magnetic, b) / 2
    correction = (h^2 * model._speed_squared / 8) * _ayh_square(model._hodge.magnetic, curl)
    return (electric = electric, magnetic = magnetic, modified = electric + magnetic - correction)
end

function _amv_phase(model, time, step, dt, work)
    T = typeof(model.c)
    time isa T &&
        dt isa T &&
        step isa Int &&
        isfinite(time) &&
        isfinite(dt) &&
        work isa _CompositeQ &&
        isfinite(work) || throw(ArgumentError("adaptive vacuum phase types or values differ"))
    if iszero(step)
        isequal(time, zero(T)) && isequal(dt, zero(T)) && iszero(work) ||
            throw(ArgumentError("unadvanced adaptive vacuum must retain its zero clock and work"))
    else
        step > 0 && 0 < dt <= time && (step != 1 || isequal(time, dt)) ||
            throw(ArgumentError("adaptive vacuum stored clock is inconsistent"))
        dt < maxwell_cfl(model) || throw(
            ArgumentError("adaptive vacuum stored duration exceeds the strict stability bound"),
        )
    end
    return nothing
end

# Only the standalone vacuum advances one fixed interval from zero.
# Its field storage is also used inside models with their own clock rules.
function _amv_fixed_clock(phase)
    isequal(phase.time, _fixed_step_replayed_time(phase.last_dt, phase.step)) ||
        throw(ArgumentError("adaptive vacuum clock differs from its fixed-step replay"))
    return nothing
end

function _amv_duration(model::AdaptiveMaxwellVacuum{T}, dt) where {T}
    _amv_phase(model, model.time, model.step, model.last_dt, model.last_roundoff_work)
    tau = _validated_nonnegative_dt(T, dt; name = "adaptive Maxwell")
    iszero(tau) &&
        !iszero(dt) &&
        throw(ArgumentError("nonzero adaptive Maxwell duration rounds to zero"))
    return tau
end

function _amv_positive_clock(model::AdaptiveMaxwellVacuum{T}, tau::T) where {T}
    iszero(model.step) ||
        isequal(tau, model.last_dt) ||
        throw(ArgumentError("adaptive Maxwell requires a fixed represented duration"))
    tau < maxwell_cfl(model) ||
        throw(ArgumentError("adaptive Maxwell duration exceeds the strict stability bound"))
    return _validated_step_clock(model.time, model.step, tau)
end

function _amv_subcycle_phase(model::AdaptiveMaxwellVacuum{T}, dt, count::Int) where {T}
    count >= 2 || throw(ArgumentError("adaptive Maxwell subcycling requires at least two segments"))
    Base.checked_add(model.step, count)
    duration = _amv_duration(model, dt)
    exact_h = _exact_rational(duration) / count
    h = _from_exact(T, exact_h)
    h > 0 && _exact_rational(h) == exact_h || throw(
        ArgumentError(
            "adaptive Maxwell duration must split into exact positive represented intervals",
        ),
    )
    return duration, h, _amv_positive_clock(model, h)
end

function _amv_electric_stage(
    model::AdaptiveMaxwellVacuum,
    e::Vector{_CompositeQ},
    half::Vector{_CompositeQ},
    h::_CompositeQ,
    ::Nothing,
    ::Nothing,
)
    next = e + (h * model._speed_squared) * _amv_adjoint_curl(model, half)
    return next, zero(_CompositeQ), nothing, zero(_CompositeQ)
end

function _amv_electric_stage(
    model::AdaptiveMaxwellVacuum,
    e::Vector{_CompositeQ},
    half::Vector{_CompositeQ},
    h::_CompositeQ,
    impulse::Union{Nothing,Vector{_CompositeQ}},
    conductivity::Union{Nothing,Vector{_CompositeQ}},
)
    hodge = model._hodge
    free = hodge.free_edges
    electric = hodge.electric
    load = _amv_adjoint_curl_load(model, half)
    scale = h * model._speed_squared
    for i in eachindex(load)
        free[i] || continue
        external = impulse === nothing ? zero(_CompositeQ) : impulse[i]
        load[i] = scale * load[i] - external
    end
    if conductivity === nothing
        next = e + _ayh_inverse(hodge, load)
        work = impulse === nothing ? zero(_CompositeQ) : _ayh_dot(impulse, e + next) / 2
        return next, work, nothing, zero(_CompositeQ)
    end
    electric isa _AdaptiveYeeFormHodge ||
        throw(ArgumentError("adaptive Maxwell fan diagonal media require zero conductivity"))
    # Solve for the electric midpoint so the same constitutive current
    # closes Ampère, nodal continuity and the discrete work equation.
    half_duration = h / 2
    combined = if electric.scales === nothing
        map(sigma -> 1 + half_duration * sigma, conductivity)
    else
        map((epsilon, sigma) -> epsilon + half_duration * sigma, electric.scales, conductivity)
    end
    midpoint_rhs = map((u, f) -> u + f / 2, _ayh_apply(electric, e), load)
    midpoint = _ayh_inverse(electric, free, midpoint_rhs, combined)
    next = 2 * midpoint - e
    ohmic = _ayh_apply(electric, midpoint, conductivity)
    for i in eachindex(ohmic)
        ohmic[i] = free[i] ? h * ohmic[i] : zero(_CompositeQ)
    end
    change = _ayh_apply(electric, next - e)
    all(i -> !free[i] || change[i] + ohmic[i] == load[i], eachindex(free)) || throw(
        ArgumentError("adaptive Maxwell Ohmic solve violates its original free Ampère equation"),
    )
    work = _ayh_dot(ohmic, midpoint)
    work >= 0 ||
        throw(ArgumentError("adaptive Maxwell Ohmic material produced negative Joule work"))
    external = impulse === nothing ? zero(_CompositeQ) : _ayh_dot(impulse, midpoint)
    return next, external + work, ohmic, work
end

function _amv_step_candidate(
    model::AdaptiveMaxwellVacuum{T},
    tau::T,
    e::Vector{_CompositeQ},
    b::Vector{_CompositeQ},
    impulse::Union{Nothing,Vector{_CompositeQ}} = nothing;
    clock::Tuple{T,Int} = _amv_positive_clock(model, tau),
    conductivity::Union{Nothing,Vector{_CompositeQ}} = nothing,
) where {T}
    time, step = clock
    h = _exact_rational(tau)
    curl0 = adaptive_yee_curl(model.topology, e)
    half = b - (h / 2) * curl0
    e_next, current_work, ohmic, joule_work =
        _amv_electric_stage(model, e, half, h, impulse, conductivity)
    curl1 = adaptive_yee_curl(model.topology, e_next)
    b_next = half - (h / 2) * curl1
    _amv_pec(model._hodge, e_next, b_next)
    before = _amv_energies(model, e, b, curl0, h).modified
    exact_next = _amv_energies(model, e_next, b_next, curl1, h).modified
    before - current_work == exact_next ||
        throw(ArgumentError("adaptive Maxwell exact modified-energy work identity failed"))

    electric = _amv_materialize(T, e_next)
    magnetic = _amv_materialize(T, b_next)
    stored_e, stored_b = _amv_fields(model, electric, magnetic)
    stored_curl = adaptive_yee_curl(model.topology, stored_e)
    stored_energy = _amv_energies(model, stored_e, stored_b, stored_curl, h).modified
    roundoff_work = stored_energy - exact_next
    candidate = (;
        electric,
        magnetic,
        electric_exact = e_next,
        electric_stored = stored_e,
        magnetic_stored = stored_b,
        time,
        step,
        roundoff_work,
        current_work,
        modified_before = before,
        modified_after = stored_energy,
        ohmic,
        joule_work,
    )
    return candidate
end

"""
    step_maxwell!(model::AdaptiveMaxwellVacuum, dt)

Advance a synchronized magnetic half-kick, reciprocal electric drift, and
magnetic half-kick. Candidate arithmetic is exact on the stored input and rounds
the finished fields once. All positive steps must keep the first represented
duration and lie strictly below `maxwell_cfl(model)`.
"""
function step_maxwell!(model::AdaptiveMaxwellVacuum{T}, dt::Real) where {T}
    _amv_acquire(model)
    try
        _amv_storage(model)
        tau = _amv_duration(model, dt)
        _amv_fixed_clock(model)
        e, b = _amv_fields(model, model.electric, model.magnetic)
        iszero(tau) && return model
        candidate = _amv_step_candidate(model, tau, e, b)
        return _amv_publish!(
            model,
            candidate.electric,
            candidate.magnetic,
            candidate.time,
            candidate.step,
            tau,
            candidate.roundoff_work,
        )
    finally
        _amv_release(model)
    end
end

step!(model::AdaptiveMaxwellVacuum, dt::Real) = step_maxwell!(model, dt)

function _amv_nodal_divergence(topology, displacement)
    charge = fill(zero(_CompositeQ), length(topology.vertices))
    for (i, edge) in enumerate(topology.edges)
        flux = displacement[i]
        tail, head = edge.vertices
        charge[tail] += flux
        charge[head] -= flux
    end
    return charge
end

_amv_electric_charge(model, displacement) = _amv_nodal_divergence(model.topology, displacement)

function _amv_check_constant_fields(model)
    # Check the geometric metric. A heterogeneous constitutive law can
    # produce interface charge or nonzero H curl even for constant E or B.
    hodge = model._hodge
    electric = _ayh_geometry(hodge.electric)
    magnetic = _ayh_geometry(hodge.magnetic)
    periodic = model.topology.periodic_axes
    for d = 1:3
        if all(j -> j == d || periodic[j], 1:3)
            e = [
                axis == d ? measure : zero(_CompositeQ) for
                (axis, measure) in zip(electric.directions, electric.measures)
            ]
            q = _amv_electric_charge(model, _ayh_apply(electric, e, nothing))
            all(iszero, adaptive_yee_curl(model.topology, e)) &&
                all(i -> !hodge.free_vertices[i] || iszero(q[i]), eachindex(q)) || throw(
                ArgumentError("adaptive vacuum constant E violates curl or Gauss consistency"),
            )
        end
        if periodic[d]
            b = [
                axis == d ? area : zero(_CompositeQ) for
                (axis, area) in zip(magnetic.directions, magnetic.measures)
            ]
            all(iszero, adaptive_yee_divergence(model.topology, b)) &&
                all(iszero, _amv_adjoint_curl_load(model, b, nothing)) || throw(
                ArgumentError("adaptive vacuum constant B violates Gauss or curl consistency"),
            )
        end
    end
    return nothing
end

function _amv_periods(model, displacement, magnetic)
    topology = model.topology
    periodic = topology.periodic_axes
    electric_periods = ntuple(3) do d
        all(j -> j == d || periodic[j], 1:3) || return nothing
        return sum(eachindex(topology.edges); init = zero(_CompositeQ)) do i
            edge = topology.edges[i]
            edge.axis == d || return zero(_CompositeQ)
            return (edge.upper[d] - edge.lower[d]) * displacement[i]
        end
    end
    return electric_periods, _amv_magnetic_periods(topology, magnetic)
end

function _amv_magnetic_periods(topology, magnetic)
    periodic = topology.periodic_axes
    lengths = map(_exact_rational, topology.L)
    return ntuple(3) do d
        periodic[d] || return nothing
        return sum(eachindex(topology.faces); init = zero(_CompositeQ)) do i
            face = topology.faces[i]
            return face.axis == d && face.lower[d] == lengths[d] ? magnetic[i] : zero(_CompositeQ)
        end
    end
end

"""Exact diagnostics of the represented energy, bulk Gauss quantities and boundary periods."""
function adaptive_maxwell_diagnostics(model::AdaptiveMaxwellVacuum)
    _amv_acquire(model)
    try
        _amv_fixed_clock(model)
        return _amv_diagnostics_locked(model)
    finally
        _amv_release(model)
    end
end

function _amv_diagnostics_locked(model)
    _amv_storage(model)
    _amv_phase(model, model.time, model.step, model.last_dt, model.last_roundoff_work)
    e, b = _amv_fields(model, model.electric, model.magnetic)
    curl = adaptive_yee_curl(model.topology, e)
    energy = _amv_energies(model, e, b, curl, _exact_rational(model.last_dt))
    displacement = _ayh_apply(model._hodge.electric, e)
    diagnostic = (
        time = model.time,
        step = model.step,
        last_dt = model.last_dt,
        electric_energy = energy.electric,
        magnetic_energy = energy.magnetic,
        modified_energy = energy.modified,
        last_roundoff_work = model.last_roundoff_work,
    )
    diagnostic = merge(diagnostic, _amv_gauss_diagnostics(model, displacement, b))
    constitutive = _amv_constitutive(model)
    constitutive === nothing && return diagnostic
    return merge(diagnostic, (constitutive = deepcopy(constitutive),))
end

function _amv_gauss_diagnostics(model, displacement, b)
    charge = _amv_electric_charge(model, displacement)
    bulk = findall(model._hodge.free_vertices)
    walls = findall(!, model._hodge.free_vertices)
    electric_periods, magnetic_periods = _amv_periods(model, displacement, b)
    return (
        electric_nodes = bulk,
        electric_gauss = charge[bulk],
        wall_nodes = walls,
        wall_charge = charge[walls],
        magnetic_gauss = adaptive_yee_divergence(model.topology, b),
        electric_closed_pairings = electric_periods,
        magnetic_seam_fluxes = magnetic_periods,
    )
end
