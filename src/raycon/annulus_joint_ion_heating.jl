"""
    raycon_annulus_ion_heating(mesh, units, prob, receivers::Tuple;
        ion_power, deposition_scale, feedback, power_envelope=nothing,
        launch_energy=nothing, deposition=:midpoint, launch...)

Trace one managed launch from the accepted multi-ion profiles and deliver
each selected species' in-mesh absorption to its bound population. Use at
least two distinct `ray_species => population` receiver pairs drawn from
`feedback.ion_populations`. Each receiver has its own pending energy and
kinetic work. The calibration, power schedule and launch capacity apply
once to the full trace. Both deposition options of [`raycon_annulus_heating`](@ref)
apply to every receiver with its own absorption profile.
"""
function raycon_annulus_ion_heating(
    mesh::ToroidalAnnulusGrid{T},
    units::PlasmaUnits,
    prob::Raycon.RayconProblem,
    receivers::Tuple;
    ion_power::Real,
    deposition_scale::Real,
    feedback,
    power_envelope = nothing,
    launch_energy = nothing,
    deposition = :midpoint,
    launch...,
) where {T}
    _tah_geometry(mesh)
    geometry = _tah_rf_geometry(mesh, deposition)
    feedback isa NamedTuple && haskey(feedback, :ion_populations) || throw(
        ArgumentError("joint Raycon heating requires the complete live ion population mapping"),
    )
    pairs = _tah_ray_population_pairs(receivers)
    length(pairs) >= 2 ||
        throw(ArgumentError("joint Raycon heating requires at least two receivers"))
    first_species, first_population = first(pairs)
    power, capacity, scale, envelope, _, _ = _tah_raycon_ion_inputs(
        T,
        units,
        prob,
        first_species,
        first_population,
        ion_power,
        deposition_scale,
        power_envelope,
        launch_energy,
    )
    ray, projection = _tah_ion_feedback_context(
        mesh,
        units,
        prob,
        first_species,
        first_population,
        feedback,
        (; launch...),
    )
    _tah_joint_ion_rf_check_pairs(pairs, ray.ion_populations)
    bindings = Vector{_TAHIonRFBinding{T}}(undef, length(pairs))
    for (i, (species, population)) in enumerate(pairs)
        charge, mass = _tah_raycon_ion_species(T, units, prob, species)
        bindings[i] = _TAHIonRFBinding(species, population, charge, mass)
    end
    return _TAHJointIonRFHeating(
        geometry,
        bindings,
        power,
        scale,
        envelope,
        capacity === nothing ? nothing : capacity / power,
        ray,
        projection,
    )
end

function _tah_joint_ion_rf_check_pairs(pairs, mapping)
    length(pairs) >= 2 &&
        all(pair -> pair in mapping, pairs) &&
        all(i -> first(pairs[i-1]) < first(pairs[i]), 2:length(pairs)) &&
        allunique(last.(pairs)) || throw(
        ArgumentError("joint Raycon receivers must target distinct bound species and populations"),
    )
    return nothing
end

function _tah_ion_rf_bind_targets(heat::_TAHJointIonRFHeating, species)
    pairs = Tuple(receiver.ray_species => receiver.population for receiver in heat.receivers)
    _tah_joint_ion_rf_check_pairs(pairs, heat.ray.ion_populations)
    for receiver in heat.receivers
        _tah_ion_rf_bind_targets(receiver, species)
    end
    return nothing
end

function _tah_joint_ion_rf_bind_populations(
    ::Type{T},
    heat::_TAHJointIonRFHeating,
    units,
    problem,
    species,
) where {T}
    _tah_ion_rf_bind_targets(heat, species)
    first_receiver = first(heat.receivers)
    return _tah_multi_ion_rf_bind_populations(
        T,
        heat.ray,
        first_receiver.ray_species,
        first_receiver.population,
        units,
        problem,
        species,
    )
end

function _tah_ion_rf_bind_power(
    mesh::ToroidalAnnulusGrid{T},
    heat::_TAHJointIonRFHeating,
    species,
) where {T}
    ray = heat.ray
    units = PlasmaUnits(ray.units...)
    problem = _tah_rf_ray_problem(ray.problem)
    _tah_joint_ion_rf_bind_populations(T, heat, units, problem, species)
    return _tah_ion_rf_bind_context(mesh, heat, units, problem)
end

function _tah_joint_ion_ray_maps(mesh, prob, traced, heat, deposition = :midpoint)
    Q = _exact_rational
    receivers = heat.receivers
    powers = Vector{Matrix{_CompositeQ}}(undef, length(receivers))
    for i in eachindex(powers)
        powers[i] = zeros(_CompositeQ, mesh.n[1], mesh.n[2])
    end
    total, mapped = zeros(_CompositeQ, length(receivers)), zeros(_CompositeQ, length(receivers))
    absorbed = zero(_CompositeQ)
    for (ray, transport) in _tah_ray_absorption_paths(traced)
        sigma, y, dep = _tah_ray_absorption_history(ray, transport, length(prob.acharge))
        all(iszero, view(dep, :, 1)) ||
            throw(ArgumentError("joint Raycon absorption must start at zero"))
        for k = 2:length(sigma)
            sigma[k] >= sigma[k-1] ||
                throw(ArgumentError("joint Raycon absorption time must be ordered"))
            gain = false
            for j in axes(dep, 1)
                before, after = dep[j, k-1], dep[j, k]
                after >= before ||
                    throw(ArgumentError("joint Raycon absorption must be nondecreasing"))
                gain |= after > before
            end
            gain || continue
            sigma[k] > sigma[k-1] && min(y[1, k-1], y[1, k]) > 0 || throw(
                ArgumentError("joint Raycon absorption has an inadmissible trajectory segment"),
            )
            any(r -> dep[r.ray_species, k] > dep[r.ray_species, k-1], receivers) || continue
            if deposition === :resolved
                for (i, receiver) in enumerate(receivers)
                    j = receiver.ray_species
                    change = Q(dep[j, k]) - Q(dep[j, k-1])
                    iszero(change) && continue
                    mapped[i] += _tah_ray_resolved!(powers[i], mesh, sigma, y, dep, j, k, change)
                end
                continue
            end
            R = (Q(y[1, k-1]) + Q(y[1, k])) / 2
            Z = (Q(y[2, k-1]) + Q(y[2, k])) / 2
            stencil = _tah_ray_midpoint_stencil(mesh, R, Z)
            stencil === nothing && continue
            for (i, receiver) in enumerate(receivers)
                j = receiver.ray_species
                dep[j, k] > dep[j, k-1] || continue
                change = Q(dep[j, k]) - Q(dep[j, k-1])
                _tah_ray_scatter_midpoint!(powers[i], stencil, change)
                mapped[i] += change
            end
        end
        absorbed += sum(j -> Q(dep[j, end]), axes(dep, 1))
        for (i, receiver) in enumerate(receivers)
            total[i] += Q(dep[receiver.ray_species, end])
        end
    end
    other = absorbed - sum(total)
    other >= 0 && absorbed * heat.calibration <= 1 || throw(
        ArgumentError(
            "joint Raycon absorption exceeds the calibrated launch or counts a species twice",
        ),
    )
    conversion = heat.launch_power * heat.calibration
    per_sector = conversion / mesh.n[3]
    shares = Vector{_TAHReceiverRFShares}(undef, length(receivers))
    for i in eachindex(receivers)
        node_power = powers[i]
        0 <= mapped[i] <= total[i] && sum(node_power) == mapped[i] || throw(
            ArgumentError(
                "joint Raycon receiver's mapped absorption differs from its CIC partition",
            ),
        )
        for j in eachindex(node_power)
            node_power[j] *= per_sector
        end
        shares[i] = (mapped[i] * conversion, (total[i] - mapped[i]) * conversion)
    end
    return powers,
    _TAHJointIonRFPartition(shares, other * conversion, heat.launch_power - absorbed * conversion)
end

function _tah_joint_ion_rf_trace(mesh, heat, moments)
    isempty(moments) && return nothing, _tah_joint_ion_rf_zero_partition(length(heat.receivers))
    problem, trace = _tah_multi_ion_rf_trace(heat, moments)
    return _tah_joint_ion_ray_maps(mesh, problem, trace, heat, _tah_rf_deposition(heat))
end
