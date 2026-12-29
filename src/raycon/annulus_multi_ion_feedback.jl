function _tah_multi_ion_feedback_species(
    ::Type{T},
    prob,
    units,
    selected,
    receiver,
    input,
) where {T}
    charges = prob.acharge
    electron = findfirst(==(-1.0), charges)
    ions = findall(>(0), charges)
    electron !== nothing &&
        length(ions) >= 2 &&
        length(ions) + 1 == length(charges) &&
        isequal(units.e, prob.cnst.e) || throw(
        ArgumentError(
            "multi-ion Raycon feedback requires positive ion species, one electron and a common charge unit",
        ),
    )
    input isa Tuple && length(input) == length(ions) || throw(
        ArgumentError(
            "multi-ion Raycon feedback requires one species-to-population pair for each ion",
        ),
    )
    mapping = _tah_ray_population_pairs(input)
    first.(mapping) == Tuple(ions) &&
        sort!([last(pair) for pair in mapping]) == collect(eachindex(ions)) &&
        (selected => receiver) in mapping || throw(
        ArgumentError(
            "multi-ion Raycon feedback requires a bijection containing the selected receiver",
        ),
    )
    Q = _exact_rational
    represented = all(ions) do k
        charge, _ = _tah_raycon_ion_species(T, units, prob, k)
        Q(charge) == Q(charges[k]) &&
            isequal(prob.na[k], prob.na[electron]) &&
            isequal(prob.nb[k], prob.nb[electron])
    end
    represented || throw(
        ArgumentError(
            "multi-ion Raycon feedback requires represented charges and a common prescribed density shape",
        ),
    )
    neutrality = sum(k -> Q(charges[k]) * Q(prob.n0[k]), ions)
    isequal(
        _tah_round(Float64, neutrality, "multi-ion Raycon prescribed charge density"),
        prob.n0[electron],
    ) || throw(ArgumentError("multi-ion Raycon feedback baseline violates quasineutrality"))
    return electron, mapping
end

function _tah_ray_population_pairs(input::Tuple)
    valid_pairs = all(input) do pair
        pair isa Pair || return false
        all((pair.first, pair.second)) do x
            x isa Integer && !(x isa Bool) && 1 <= x <= typemax(Int)
        end
    end
    valid_pairs ||
        throw(ArgumentError("Raycon species and population indices must be positive integers"))
    return Tuple(sort!([Int(pair.first) => Int(pair.second) for pair in input]; by = first))
end

function _tah_multi_ion_rf_bind_populations(
    ::Type{T},
    heat::_TAHIonRFFeedback,
    units,
    problem,
    species,
) where {T}
    return _tah_multi_ion_rf_bind_populations(
        T,
        heat.ray,
        heat.ray_species,
        heat.population,
        units,
        problem,
        species,
    )
end

function _tah_multi_ion_rf_bind_populations(
    ::Type{T},
    ray,
    selected,
    receiver,
    units,
    problem,
    species,
) where {T}
    electron, mapping =
        _tah_multi_ion_feedback_species(T, problem, units, selected, receiver, ray.ion_populations)
    length(species) == length(mapping) &&
        electron == ray.electron_species &&
        isequal(mapping, ray.ion_populations) ||
        throw(ArgumentError("multi-ion Raycon feedback population order or electron differs"))
    for (k, population) in mapping
        p = species[population]
        isequal(_tah_raycon_ion_species(T, units, problem, k), (p.q, p.m)) || throw(
            ArgumentError(
                "multi-ion Raycon feedback population $population differs from ray species $k",
            ),
        )
    end
    return nothing
end

function _tah_multi_ion_rf_moment_storage(heat, columns)
    return zeros(_CompositeQ, 1 + 2length(heat.ray.ion_populations), columns)
end

function _tah_multi_ion_rf_sample_opening(st, heat)
    Q = _exact_rational
    mesh, opening = st.mesh, st._committed
    nr, np, nt = mesh.n
    indices = CartesianIndices((nr, np))
    inverse_volume = map(I -> inv(_tah_volume(mesh, CartesianIndex(I[1], I[2], 1))), indices)
    result = _tah_multi_ion_rf_moment_storage(heat, length(heat.projection))
    pressure = map(I -> sum(t -> Q(opening.pe[I[1], I[2], t]), 1:nt), indices)
    for (surface, row) in enumerate(heat.projection)
        result[1, surface] = sum(pair -> pair.second * pressure[pair.first], row) / nt
    end

    z = zero(_CompositeQ)
    moment_zero = ntuple(_ -> z, Val(5))
    moments = fill(moment_zero, mesh.n)
    means = fill((z, z), nr, np)
    for (i, (_, population)) in enumerate(heat.ray.ion_populations)
        pop = opening.species[population]
        mass = Q(pop.m)
        fill!(moments, moment_zero)
        _tah_ion_rf_deposit_thermal_moments!(moments, st, pop)
        for I in indices
            number = thermal = z
            for t = 1:nt
                cell = moments[I[1], I[2], t]
                number += first(cell)
                thermal += _tah_ion_rf_thermal_pressure(cell, mass)
            end
            inverse = inverse_volume[I]
            means[I] = (number * inverse, thermal * inverse)
        end
        for (surface, row) in enumerate(heat.projection)
            number = thermal = z
            for (node, weight) in row
                n, p = means[node]
                number += weight * n
                thermal += weight * p
            end
            result[2i, surface] = number / nt
            result[2i+1, surface] = thermal / nt
        end
    end
    return result
end

function _tah_ion_rf_check_samples(heat, moments::Matrix{_CompositeQ})
    size(moments) == (1 + 2length(heat.ray.ion_populations), length(heat.ray.labels)) &&
        all(i -> isassigned(moments, i), eachindex(moments)) &&
        all(q -> _sce_q_finite(q) && q > 0, moments) || throw(
        ArgumentError(
            "multi-ion Raycon samples require positive number and thermal pressure for every species",
        ),
    )
    return nothing
end

function _tah_ion_rf_charge_number(ray, moments, surface)
    charges, mapping = ray.problem.species.acharge, ray.ion_populations
    return sum(eachindex(mapping)) do i
        _exact_rational(charges[first(mapping[i])]) * moments[2i, surface]
    end
end

function _tah_ion_rf_si_samples(heat, moments::Matrix{_CompositeQ})
    Q = _exact_rational
    ray = heat.ray
    mapping = ray.ion_populations
    number_scale, temperature_scale = Q(ray.units[1]), ray.temperature
    return map(axes(moments, 2)) do surface
        charge_number = _tah_ion_rf_charge_number(ray, moments, surface)
        electrons = (
            number_density_m3 = _tah_round(
                Float64,
                charge_number * number_scale,
                "multi-ion Raycon electron density";
                preserve_nonzero = true,
            ),
            temperature_kev = _tah_round(
                Float64,
                moments[1, surface] / charge_number * temperature_scale,
                "multi-ion Raycon electron temperature";
                preserve_nonzero = true,
            ),
        )
        ions = map(eachindex(mapping)) do i
            ray_species, population = mapping[i]
            number = moments[2i, surface]
            return (;
                ray_species,
                population,
                number_density_m3 = _tah_round(
                    Float64,
                    number * number_scale,
                    "multi-ion Raycon ion density";
                    preserve_nonzero = true,
                ),
                temperature_kev = _tah_round(
                    Float64,
                    moments[2i+1, surface] / number * temperature_scale,
                    "multi-ion Raycon ion temperature";
                    preserve_nonzero = true,
                ),
            )
        end
        return (; electrons, ions)
    end
end

function _tah_ion_rf_trace_feedback(mesh, heat, moments::Matrix{_CompositeQ})
    isempty(moments) && return nothing, _tah_ion_rf_zero_partition(), zero(_CompositeQ)
    problem, trace = _tah_multi_ion_rf_trace(heat, moments)
    return _tah_raycon_ion_power_ledger(
        mesh,
        problem,
        trace,
        heat.ray_species,
        heat.launch_power,
        heat.calibration,
        true,
        _tah_rf_deposition(heat),
    )
end

function _tah_multi_ion_rf_trace(heat, moments)
    _tah_ion_rf_check_samples(heat, moments)
    ray = heat.ray
    base = _tah_rf_ray_problem(ray.problem)
    baseline = [Raycon.plasma_profiles(base, label) for label in ray.labels]
    samples = _tah_ion_rf_si_samples(heat, moments)
    electron = _tah_rf_profile_correction(
        ray,
        base,
        ray.electron_species,
        [(row.electrons.number_density_m3, row.electrons.temperature_kev) for row in samples];
        baseline,
    )
    ions = Raycon._RayFluxProfile[]
    for (i, (species, _)) in enumerate(ray.ion_populations)
        input = [(row.ions[i].number_density_m3, row.ions[i].temperature_kev) for row in samples]
        push!(ions, _tah_rf_profile_correction(ray, base, species, input; baseline))
    end
    problem = Raycon._with_flux_profiles(base, electron, Raycon._RayQuasineutralIonProfiles(ions))
    return problem, _tah_rf_run_trace(ray, problem)
end
