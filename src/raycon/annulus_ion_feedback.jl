function _tah_check_ion_feedback_species(prob, reference, ion_species, population)
    length(prob.acharge) == 2 && ion_species in (1, 2) && population == 1 ||
        throw(ArgumentError("annular ion feedback requires one ion and one electron channel"))
    electron = 3 - ion_species
    prob.acharge[ion_species] == 1 &&
        prob.acharge[electron] == -1 &&
        isequal(reference.e, prob.cnst.e) || throw(
        ArgumentError(
            "annular ion feedback requires opposite unit charges and a common charge reference",
        ),
    )
    all(values -> isequal(values[ion_species], values[electron]), (prob.n0, prob.na, prob.nb)) ||
        throw(
            ArgumentError("annular ion feedback requires a common prescribed quasineutral density"),
        )
    return electron
end

function _tah_ion_feedback_scales(units)
    Q = _exact_rational
    di = inertial_length(units)
    isfinite(di) && di > 0 ||
        throw(ArgumentError("annular ion feedback length scale is unrepresentable"))
    temperature = Q(units.B0)^2 / (1000Q(units.mu0) * Q(units.n0) * Q(units.e))
    _tah_round(
        Float64,
        temperature,
        "annular ion feedback temperature scale";
        preserve_nonzero = true,
    )
    return di, temperature
end

function _tah_raycon_ion_feedback(
    mesh::ToroidalAnnulusGrid{T},
    units,
    prob,
    ion_species,
    population,
    feedback,
    launch,
    source,
    geometry,
) where {T}
    ray, projection =
        _tah_ion_feedback_context(mesh, units, prob, ion_species, population, feedback, launch)
    launch_power, capacity, calibration, envelope, charge, mass = source
    return _TAHIonRFFeedback{T}(
        geometry,
        population,
        ion_species,
        charge,
        mass,
        launch_power,
        calibration,
        envelope,
        capacity === nothing ? nothing : capacity / launch_power,
        ray,
        projection,
    )
end

function _tah_ion_feedback_context(
    mesh::ToroidalAnnulusGrid{T},
    units,
    prob,
    ion_species,
    population,
    feedback,
    launch,
) where {T}
    options = (:flux_surfaces, :blend_span, :poloidal_samples)
    feedback isa NamedTuple ||
        throw(ArgumentError("annular ion feedback options must be a named tuple"))
    multi = haskey(feedback, :ion_populations)
    multi && (options = (options..., :ion_populations))
    length(feedback) == length(options) && all(key -> haskey(feedback, key), options) ||
        throw(ArgumentError("annular ion feedback requires $(join(options, ", "))"))
    labels, span, points = _tah_rf_surface_inputs(feedback)
    references = (units.n0, units.B0, units.mi, units.e, units.mu0, units.c)
    record = map(Float64, references)
    all(k -> isequal(record[k], references[k]), eachindex(record)) || throw(
        ArgumentError("annular ion feedback requires exactly representable Raycon reference units"),
    )
    native = PlasmaUnits(record...)
    di, temperature = _tah_ion_feedback_scales(native)
    problem = _tah_rf_ray_record(prob)
    baseline = _tah_rf_ray_problem(problem)
    mapping = nothing
    if multi
        electron, mapping = _tah_multi_ion_feedback_species(
            T,
            baseline,
            native,
            ion_species,
            population,
            feedback.ion_populations,
        )
    else
        electron = _tah_check_ion_feedback_species(baseline, native, ion_species, population)
    end
    for s in (span[1], labels..., span[2])
        profiles = Raycon.plasma_profiles(baseline, s)
        all(x -> isfinite(x) && x > 0, (profiles.n..., profiles.T...)) &&
            all(isfinite, profiles.dLNnds) &&
            all(isfinite, profiles.dLNnds2) || throw(
            ArgumentError("annular ion feedback needs positive baseline density and temperatures"),
        )
    end
    launch_record = _tah_feedback_launch(; launch...)
    projection = [_tah_rf_surface_projection(mesh, baseline.eq, s, points, di) for s in labels]
    ray = (;
        problem,
        units = record,
        di,
        temperature,
        electron_species = electron,
        labels,
        span,
        poloidal_samples = points,
        launch = launch_record,
    )
    multi && (ray = merge(ray, (; ion_populations = mapping)))
    return ray, projection
end

function _tah_ion_rf_bind_power(
    mesh::ToroidalAnnulusGrid{T},
    heat::_TAHIonRFFeedback,
    species,
) where {T}
    ray = heat.ray
    units = PlasmaUnits(ray.units...)
    problem = _tah_rf_ray_problem(ray.problem)
    if _tah_ion_rf_multi(heat)
        _tah_multi_ion_rf_bind_populations(T, heat, units, problem, species)
    else
        electron =
            _tah_check_ion_feedback_species(problem, units, heat.ray_species, heat.population)
        length(species) == 1 &&
            isone(heat.charge) &&
            electron == ray.electron_species &&
            isequal(
                _tah_raycon_ion_species(T, units, problem, heat.ray_species),
                (heat.charge, heat.mass),
            ) ||
            throw(ArgumentError("annular ion feedback requires its sole matching ion population"))
    end
    return _tah_ion_rf_bind_context(mesh, heat, units, problem)
end

function _tah_ion_rf_bind_context(mesh, heat, units, problem)
    ray = heat.ray
    length(heat.projection) == length(ray.labels) > 0 ||
        throw(ArgumentError("annular ion feedback has no matched flux surfaces"))
    isequal(_tah_ion_feedback_scales(units), (ray.di, ray.temperature)) &&
        isequal(_tah_feedback_launch(; _tah_rf_launch_inputs(ray.launch)...), ray.launch) ||
        throw(ArgumentError("annular ion feedback normalization or launch context changed"))
    _tah_rf_surface_inputs((
        flux_surfaces = ray.labels,
        blend_span = ray.span,
        poloidal_samples = ray.poloidal_samples,
    ))
    _tah_rf_check_projection(mesh, heat.projection)
    projection = [
        _tah_rf_surface_projection(mesh, problem.eq, s, ray.poloidal_samples, ray.di) for
        s in ray.labels
    ]
    projection == heat.projection ||
        throw(ArgumentError("annular ion feedback surface projections changed"))
    return nothing
end

function _tah_ion_rf_thermal_pressure(moments, mass)
    number, jx, jy, jz, second = moments
    pressure =
        iszero(number) ? zero(_CompositeQ) : mass * (second - (jx^2 + jy^2 + jz^2) / number) / 3
    number >= 0 && pressure >= 0 ||
        throw(ArgumentError("annular ion feedback has a negative number or thermal moment"))
    return pressure
end

function _tah_ion_rf_deposit_thermal_moments!(moments, st, population)
    Q = _exact_rational
    function marker_data(p)
        velocity = ntuple(d -> Q(population.v[d][p]), Val(3))
        return (one(_CompositeQ), velocity..., sum(abs2, velocity))
    end
    function accumulate(index, weight, terms)
        iszero(weight) && return nothing
        moments[index...] = map((old, value) -> old + weight * value, moments[index...], terms)
        return nothing
    end
    if st.material === nothing
        _foreach_exact_particle_contribution(
            accumulate,
            population,
            (population.weight,),
            st.mesh,
            CIC(),
            Val(:fold_x),
            marker_data,
        )
    else
        for p in eachindex(population.weight)
            number = Q(population.weight[p])
            iszero(number) && continue
            stencil = _tah_material_cic(st.mesh, ntuple(d -> population.x[d][p], Val(3)))
            terms = marker_data(p)
            for offset in CartesianIndices((2, 2, 2))
                index, weight = _tah_material_term(stencil, offset)
                accumulate(index, number * weight, terms)
            end
        end
    end
    return nothing
end

function _tah_ion_rf_sample_opening(st, heat)
    Q = _exact_rational
    mesh, opening = st.mesh, st._committed
    population = opening.species[heat.population]
    z = zero(_CompositeQ)
    moments = fill(ntuple(_ -> z, Val(5)), mesh.n)
    _tah_ion_rf_deposit_thermal_moments!(moments, st, population)
    means = fill((z, z, z), mesh.n[1], mesh.n[2])
    mass = Q(population.m)
    for I in CartesianIndices(moments)
        number = first(moments[I])
        pressure = _tah_ion_rf_thermal_pressure(moments[I], mass)
        volume = _tah_volume(mesh, I)
        node = (number / volume, pressure / volume, Q(opening.pe[I]))
        i, j = I[1], I[2]
        means[i, j] = map(+, means[i, j], node)
    end
    return map(heat.projection) do row
        number_pressure = (z, z, z)
        for (node, weight) in row
            number_pressure = map((a, value) -> a + weight * value, number_pressure, means[node])
        end
        map(q -> q / mesh.n[3], number_pressure)
    end
end

function _tah_ion_rf_check_samples(heat, moments::Vector{NTuple{3,_CompositeQ}})
    length(moments) == length(heat.ray.labels) &&
        all(i -> isassigned(moments, i), eachindex(moments)) &&
        all(sample -> all(q -> _sce_q_finite(q) && q > 0, sample), moments) || throw(
        ArgumentError("annular ion feedback samples require positive number and thermal pressures"),
    )
    return nothing
end

function _tah_ion_rf_si_samples(heat, moments::Vector{NTuple{3,_CompositeQ}})
    Q = _exact_rational
    number_scale, temperature_scale = Q(heat.ray.units[1]), heat.ray.temperature
    return map(moments) do (number, ion_pressure, electron_pressure)
        (
            _tah_round(
                Float64,
                number * number_scale,
                "ion feedback density";
                preserve_nonzero = true,
            ),
            _tah_round(
                Float64,
                ion_pressure / number * temperature_scale,
                "ion feedback ion temperature";
                preserve_nonzero = true,
            ),
            _tah_round(
                Float64,
                electron_pressure / number * temperature_scale,
                "ion feedback electron temperature";
                preserve_nonzero = true,
            ),
        )
    end
end

function _tah_ion_rf_trace_feedback(mesh, heat, moments::Vector{NTuple{3,_CompositeQ}})
    isempty(moments) && return nothing, _tah_ion_rf_zero_partition()
    _tah_ion_rf_check_samples(heat, moments)
    ray, k = heat.ray, heat.ray_species
    base = _tah_rf_ray_problem(ray.problem)
    samples = _tah_ion_rf_si_samples(heat, moments)
    electron = _tah_rf_profile_correction(
        ray,
        base,
        ray.electron_species,
        [(n, te) for (n, _, te) in samples],
    )
    ion = _tah_rf_profile_correction(ray, base, k, [(n, ti) for (n, ti, _) in samples])
    problem = Raycon._with_flux_profiles(base, electron, ion)
    trace = _tah_rf_run_trace(ray, problem)
    return _tah_raycon_ion_power(
        mesh,
        problem,
        trace,
        k,
        heat.launch_power,
        heat.calibration,
        _tah_rf_deposition(heat),
    )
end

include("annulus_multi_ion_feedback.jl")
