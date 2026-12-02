"""
    AdaptiveYeeEMPIC(coupling, species; c=1, background_density=0, electric=nothing, magnetic=nothing)

Own a fixed-topology CPU 3D3V nonrelativistic particle and electromagnetic
state. Periodic paths wind explicitly and particle centers on PEC axes
remain strictly interior. The field and particles commit at one synchronized
phase. The supplied particle arrays are copied into the model.
"""
mutable struct AdaptiveYeeEMPIC{T<:Union{Float32,Float64},R<:Tuple}
    const coupling::AdaptiveYeeCoupling{T,R}
    const _sourced::AdaptiveMaxwellSourced{T}
    const background_density::_CompositeQ
    const _background::Vector{_CompositeQ}
    const _paths::Vector{AdaptiveYeeTrajectory}
    _particles::Vector{_ElectrostaticHostParticle{3,T}}
    _candidate::Vector{_ElectrostaticHostParticle{3,T}}
    last_kinetic_change::_CompositeQ

    function AdaptiveYeeEMPIC(
        coupling::AdaptiveYeeCoupling{T,R},
        species::AbstractVector;
        c = 1,
        background_density::_AycScalar = 0,
        electric = nothing,
        magnetic = nothing,
    ) where {T,R}
        isfinite(background_density) ||
            throw(ArgumentError("adaptive EMPIC background density must be finite"))
        density = _exact_rational(background_density)
        model = new{T,R}(
            coupling,
            AdaptiveMaxwellSourced(coupling.topology; c),
            density,
            _aep_background(coupling, density),
            AdaptiveYeeTrajectory[],
            _ElectrostaticHostParticle{3,T}[],
            _ElectrostaticHostParticle{3,T}[],
            zero(_CompositeQ),
        )
        return init!(model, species; electric, magnetic)
    end
end

maxwell_cfl(model::AdaptiveYeeEMPIC) = maxwell_cfl(model._sourced)

function _aep_background(coupling, density)
    values = fill(zero(_CompositeQ), length(coupling.topology.vertices))
    if !iszero(density)
        for leaf in coupling.tetrahedra, tet in leaf, row in tet.nodal, (id, weight) in row
            values[id] += density * tet.volume * weight / 4
        end
        sum(values; init = zero(_CompositeQ)) ==
            density * sum(coupling.topology.cell_volumes; init = zero(_CompositeQ)) ||
            throw(ArgumentError("adaptive EMPIC uniform background lost nodal charge"))
    end
    return values
end

function _aep_copy(species, ::Type{T}) where {T}
    result = _ElectrostaticHostParticle{3,T}[]
    return _pic_prepare_species_stages!(result, species)
end

_aep_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

function _aep_validate_particles(coupling::AdaptiveYeeCoupling{T}, species) where {T}
    Base.require_one_based_indexing(species)
    arrays = Any[]
    for ps in species
        ps isa _ElectrostaticHostParticle{3,T} ||
            throw(ArgumentError("adaptive EMPIC requires ordinary 3D particle vectors at mesh precision"))
        _check_particle_storage_axes(ps)
        _validated_boris_factor(ps)
        for a in ps.v
            all(isfinite, a) || throw(ArgumentError("adaptive EMPIC velocity must be finite"))
        end
        all(w -> isfinite(w) && w >= 0, ps.weight) ||
            throw(ArgumentError("adaptive EMPIC weights must be finite and nonnegative"))
        for p in eachindex(ps.weight)
            x = ntuple(d -> ps.x[d][p], 3)
            all(isfinite, x) ||
                throw(ArgumentError("adaptive EMPIC position must be finite"))
            _camr_locate(coupling.mesh, map(_exact_rational, x))
        end
        append!(arrays, _aep_arrays(ps))
    end
    _yee_check_independent_arrays(arrays)
    return nothing
end

function _aep_charge(model, species)
    charge = copy(model._background)
    for ps in species, p in eachindex(ps.weight)
        q = _yee_macrocharge(ps, p, Val(true))
        iszero(q) && continue
        point = ntuple(d -> _exact_rational(ps.x[d][p]), 3)
        _ayc_nodal_charge!(charge, model.coupling, point, q)
    end
    return _ams_charge(model.coupling.topology, charge)
end

function _aep_initial_fields(field, charge, electric, magnetic)
    topology = field.topology
    b = magnetic === nothing ? fill(zero(_CompositeQ), length(topology.faces)) :
        _ayt_values(magnetic, length(topology.faces))
    if electric === nothing
        e = _ams_gauss_electric(field, charge)
    else
        e = _ayt_values(electric, length(topology.edges))
        measured = _amv_electric_charge(field, _ayh_apply(field._hodge.electric, e))
        free = field._hodge.free_vertices
        all(i -> !free[i] || measured[i] == charge[i], eachindex(free)) ||
            throw(ArgumentError("adaptive EMPIC initial electric field violates bulk Gauss"))
    end
    _amv_pec(field._hodge, e, b)
    return e, b
end

"""Replace the owned particle state and initialize its synchronized fields."""
function init!(
    model::AdaptiveYeeEMPIC{T},
    species::AbstractVector;
    electric = nothing,
    magnetic = nothing,
) where {T}
    sourced = model._sourced
    field = sourced._field
    _amv_acquire(field)
    try
        _ams_storage(sourced)
        _aep_validate_particles(model.coupling, species)
        particles = _aep_copy(species, T)
        candidate = _aep_copy(particles, T)
        charge = _aep_charge(model, particles)
        e, b = _aep_initial_fields(field, charge, electric, magnetic)
        _ams_initialize!(sourced, e, b, charge)
        model._particles, model._candidate = particles, candidate
        model.last_kinetic_change = zero(_CompositeQ)
        return model
    finally
        _amv_release(field)
    end
end

function _aep_clock(model)
    step = model._sourced._field.step
    _ams_work(step, model._sourced.last_current_work)
    _aep_kinetic_phase(step, model.last_kinetic_change)
    return nothing
end

function _aep_kinetic_phase(step, delta)
    delta isa _CompositeQ && isfinite(delta) && (!iszero(step) || iszero(delta)) ||
        throw(ArgumentError("adaptive EMPIC kinetic receipt differs from its clock"))
    return nothing
end

function _aep_gather(coupling, e, b, point)
    tet, weights = _ayc_point_tetrahedron(coupling, point)
    return _ayc_electric(tet, weights, e), _ayc_magnetic(tet, point, b)
end

function _aep_kick(coupling, e, b, point, velocity, factor, half)
    iszero(factor) && return velocity
    electric, magnetic = _aep_gather(coupling, e, b, point)
    result = _yee_particle_half_kick(velocity, electric, magnetic, factor, half)
    all(isfinite, result) ||
        throw(ArgumentError("adaptive EMPIC Boris kick exceeds represented range"))
    return result
end

function _aep_drift!(output, p, before, velocity, tau, h, lengths, periodic)
    exact = map(_exact_rational, before)
    return ntuple(3) do d
        ideal = _particle_coordinate(exact[d], _exact_rational(velocity[d]), h)
        if periodic[d]
            endpoint = _periodic_represented_lift(ideal, lengths[d])
            output.x[d][p] = endpoint.wrapped
            return endpoint.lifted
        end
        0 < ideal < _exact_rational(lengths[d]) ||
            throw(ArgumentError("adaptive EMPIC ideal drift touches or crosses a PEC wall"))
        position = _particle_coordinate(before[d], velocity[d], tau)
        0 < position < lengths[d] ||
            throw(ArgumentError("adaptive EMPIC represented drift touches or crosses a PEC wall"))
        output.x[d][p] = position
        return _exact_rational(position)
    end
end

function _aep_begin_particles!(model, e, b, tau, h, factors)
    coupling = model.coupling
    lengths, periodic = coupling.topology.L, coupling.topology.periodic_axes
    paths = empty!(model._paths)
    half = h / 2
    for (old, next, factor) in zip(model._particles, model._candidate, factors)
        for p in eachindex(old.weight)
            x = ntuple(d -> old.x[d][p], 3)
            point = map(_exact_rational, x)
            velocity = ntuple(d -> old.v[d][p], 3)
            kicked = _aep_kick(coupling, e, b, point, velocity, factor, half)
            finish = _aep_drift!(next, p, x, kicked, tau, h, lengths, periodic)
            for d = 1:3
                next.v[d][p] = kicked[d]
            end
            charge = _yee_macrocharge(old, p, Val(true))
            iszero(charge) || push!(paths, AdaptiveYeeTrajectory(point, finish, charge))
        end
    end
    return adaptive_yee_deposit_current(coupling, paths; stationary_charge = model._background)
end

function _aep_finish_particles!(model, e, b, half, factors)
    Q = _exact_rational
    change = zero(_CompositeQ)
    for (old, next, factor) in zip(model._particles, model._candidate, factors)
        half_mass = Q(old.m) / 2
        for p in eachindex(old.weight)
            point = ntuple(d -> Q(next.x[d][p]), 3)
            velocity = ntuple(d -> next.v[d][p], 3)
            kicked = _aep_kick(model.coupling, e, b, point, velocity, factor, half)
            delta_speed_squared = zero(_CompositeQ)
            for d = 1:3
                before, after = old.v[d][p], kicked[d]
                next.v[d][p] = after
                if !iszero(old.weight[p]) && before != after
                    u, v = Q(before), Q(after)
                    delta_speed_squared += (v - u) * (v + u)
                end
            end
            iszero(delta_speed_squared) ||
                (change += half_mass * Q(old.weight[p]) * delta_speed_squared)
        end
    end
    return change
end

"""
    step!(model::AdaptiveYeeEMPIC, dt)

Advance the owned particles and Maxwell cochains together. The represented
drift supplies the exact Whitney current for the same field step.
"""
function step!(model::AdaptiveYeeEMPIC, dt::Real)
    sourced = model._sourced
    field = sourced._field
    _amv_acquire(field)
    try
        _ams_storage(sourced)
        tau = _amv_duration(field, dt)
        _aep_clock(model)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, sourced._charge)
        if iszero(tau)
            isequal(_aep_charge(model, model._particles), charge) ||
                throw(ArgumentError("adaptive EMPIC particle and field charge differ"))
            return model
        end

        clock = _amv_positive_clock(field, tau)
        h = _exact_rational(tau)
        factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in model._particles]
        current = _aep_begin_particles!(model, e, b, tau, h, factors)
        after, impulse = _ams_transition(sourced, charge, current)
        candidate = _amv_step_candidate(field, tau, e, b, impulse; clock)
        _ams_verify_gauss(field, e, candidate.electric_exact, charge, after)
        delta = _aep_finish_particles!(
            model, candidate.electric_stored, candidate.magnetic_stored, h / 2, factors,
        )

        _amv_publish!(
            field,
            candidate.electric,
            candidate.magnetic,
            candidate.time,
            candidate.step,
            tau,
            candidate.roundoff_work,
        )
        _ams_publish_charge!(sourced, after, candidate.current_work)
        model._particles, model._candidate = model._candidate, model._particles
        model.last_kinetic_change = delta
        return model
    finally
        _amv_release(field)
    end
end

"""Return detached snapshots of the owned particle populations."""
function adaptive_yee_particles(model::AdaptiveYeeEMPIC{T}) where {T}
    field = model._sourced._field
    _amv_acquire(field)
    try
        return _aep_copy(model._particles, T)
    finally
        _amv_release(field)
    end
end

"""Return the represented field, charge and signed particle/field work ledger."""
function adaptive_maxwell_diagnostics(model::AdaptiveYeeEMPIC)
    field = model._sourced._field
    _amv_acquire(field)
    try
        _aep_clock(model)
        diagnostics = _ams_diagnostics_locked(model._sourced)
        kinetic = _kinetic_energy_rational(model._particles)
        particle_work_defect = model.last_kinetic_change - diagnostics.last_current_work
        return merge(
            diagnostics,
            (
                kinetic_energy = kinetic,
                last_kinetic_change = model.last_kinetic_change,
                particle_work_defect = particle_work_defect,
                last_modified_total_energy_defect = particle_work_defect + diagnostics.last_roundoff_work,
            ),
        )
    finally
        _amv_release(field)
    end
end
