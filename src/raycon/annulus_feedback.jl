function _tah_rf_ray_record(prob::Raycon.RayconProblem)
    prob.electron_profile === nothing && prob.ion_profile === nothing ||
        throw(ArgumentError("annular Raycon feedback requires a prescribed baseline problem"))
    eq = prob.eq
    fields = (:b0, :r0, :q0, :iaspr, :elong, :psin)
    equilibrium = map(name -> getproperty(eq, name), fields)
    cnst = prob.cnst
    constants = (cnst.c, cnst.e, cnst.mp, cnst.eps0)
    all(x -> isfinite(x) && x > 0, (equilibrium..., constants...)) ||
        throw(ArgumentError("annular RF equilibrium and constants must be positive and finite"))
    reference = Raycon.SolovevEquilibrium(;
        b0 = eq.b0,
        r0 = eq.r0,
        q0 = eq.q0,
        iaspr = eq.iaspr,
        elong = eq.elong,
    )
    reference.psin == eq.psin ||
        throw(ArgumentError("annular RF equilibrium flux normalization differs"))
    prob.omega == 2π * prob.freq ||
        throw(ArgumentError("annular RF stored angular frequency differs from its frequency"))
    species = (
        amass = Tuple(prob.amass),
        acharge = Tuple(prob.acharge),
        n0 = Tuple(prob.n0),
        na = Tuple(prob.na),
        nb = Tuple(prob.nb),
        t0 = Tuple(prob.t0),
        ta = Tuple(prob.ta),
        tb = Tuple(prob.tb),
    )
    return (;
        equilibrium,
        constants,
        species,
        freq = prob.freq,
        kphi = prob.kphi,
        model = prob.model,
    )
end

function _tah_rf_ray_problem(record)
    species = map(collect, record.species)
    return Raycon.RayconProblem(;
        eq = Raycon.SolovevEquilibrium(record.equilibrium...),
        cnst = Raycon.RayconConstants(record.constants...),
        species...,
        freq = record.freq,
        kphi = record.kphi,
        model = record.model,
    )
end

function _tah_feedback_launch(;
    s::Real,
    theta::Real,
    kr::Real,
    kz::Real,
    m::Real = 0.0,
    sigma_span::Real = 5e-2,
    max_conversions::Integer = 3,
    rtol::Real = 1e-6,
    atol::Real = 1e-7,
    W0 = nothing,
    lnE20::Real = 0.0,
    phase0::Real = 0.0,
)
    values = map(Float64, (s, theta, kr, kz, m, sigma_span, rtol, atol, lnE20, phase0))
    s, theta, kr, kz, m, sigma_span, rtol, atol, lnE20, phase0 = values
    all(isfinite, values) &&
        0 < s <= 1 &&
        min(sigma_span, rtol, atol) > 0 &&
        0 <= max_conversions <= typemax(Int) ||
        throw(ArgumentError("invalid annular RF feedback launch"))
    focusing = if W0 === nothing
        nothing
    else
        W0 isa AbstractMatrix{<:Real} && size(W0) == (2, 2) ||
            throw(ArgumentError("annular RF focus must be a real 2-by-2 matrix"))
        matrix = Matrix{Float64}(W0)
        all(isfinite, matrix) && issymmetric(matrix) ||
            throw(ArgumentError("annular RF focus must be finite and symmetric"))
        Tuple(vec(matrix))
    end
    return (;
        s,
        theta,
        kr,
        kz,
        m,
        sigma_span,
        max_conversions = Int(max_conversions),
        rtol,
        atol,
        W0 = focusing,
        lnE20,
        phase0,
    )
end

# On a Solovev surface R dR dZ = R ρ/(ds/dρ) ds dθ. The toroidal angle
# factor and the poloidal quadrature step cancel when normalizing a shell.
function _tah_rf_surface_projection(mesh, eq, label, points, di)
    Q = _exact_rational
    weights = zeros(_CompositeQ, size(mesh.R))
    for j = 0:(points-1)
        theta = 2π * (j / points)
        here = Raycon.map_flux(eq, label, theta)
        derivatives = Raycon.solovev_flux(eq, here.rho, theta; order = 1)
        slope = derivatives.dsdr * cos(theta) - derivatives.dsdz * sin(theta)
        measure = here.r * here.rho / slope
        isfinite(measure) && measure > 0 ||
            throw(ArgumentError("annular RF Solovev surface has a nonpositive volume weight"))
        point = (Q(here.r / di), zero(_CompositeQ), Q(here.z / di))
        phase = _tah_material_phase(mesh, point)
        a, b, _ = _tah_material_cic(mesh, phase.logical)
        weight = Q(measure)
        for poloidal = 1:2, radial = 1:2
            weights[a.nodes[radial], b.nodes[poloidal]] +=
                weight * a.weights[radial] * b.weights[poloidal]
        end
    end
    volume = sum(weights)
    volume > 0 || throw(ArgumentError("annular RF Solovev surface has no sampling volume"))
    return [I => weights[I] / volume for I in CartesianIndices(weights) if weights[I] > 0]
end

function _tah_rf_surface_inputs(feedback)
    surfaces, span, points = feedback.flux_surfaces, feedback.blend_span, feedback.poloidal_samples
    (surfaces isa Tuple || surfaces isa AbstractVector) &&
        !isempty(surfaces) &&
        all(x -> x isa Real, surfaces) &&
        span isa NTuple{2,Real} &&
        points isa Integer &&
        4 <= points <= typemax(Int) ||
        throw(ArgumentError("invalid annular RF feedback surface sampling"))
    labels = Tuple(Float64(s) for s in surfaces)
    span = map(Float64, span)
    all(isfinite, labels) &&
        0 < span[1] < first(labels) <= last(labels) < span[2] <= 1 &&
        all(i -> labels[i] < labels[i+1], 1:(length(labels)-1)) || throw(
        ArgumentError("annular RF feedback surface labels must increase inside their blend span"),
    )
    return labels, span, Int(points)
end

function _tah_raycon_feedback(
    mesh::ToroidalAnnulusGrid{T},
    units,
    prob,
    feedback,
    launch;
    electron_species,
    electron_power,
    power_envelope,
    launch_energy,
    geometry,
) where {T}
    _tah_geometry(mesh)
    options = (:flux_surfaces, :blend_span, :poloidal_samples, :deposition_scale)
    feedback isa NamedTuple &&
        length(feedback) == length(options) &&
        all(key -> haskey(feedback, key), options) ||
        throw(ArgumentError("annular RF feedback requires $(join(options, ", "))"))
    1 <= electron_species <= length(prob.acharge) &&
        prob.acharge[electron_species] == -1.0 &&
        count(<(0), prob.acharge) == 1 &&
        all(!iszero, prob.acharge) ||
        throw(ArgumentError("annular RF feedback requires one singly charged negative species"))
    stored_power =
        _tah_initial_scalar("Raycon feedback launch power", electron_power, T; positive = true)
    power = _exact_rational(stored_power)
    envelope = _tah_rf_envelope(power_envelope, T)
    capacity = _tah_rf_launch_energy(launch_energy, T)
    stored_calibration = _tah_initial_scalar(
        "Raycon feedback deposition scale",
        feedback.deposition_scale,
        Float64;
        positive = true,
    )
    calibration = _exact_rational(stored_calibration)
    labels, span, points = _tah_rf_surface_inputs(feedback)
    units_record = map(Float64, (units.n0, units.B0, units.mi, units.e, units.mu0, units.c))
    native_units = PlasmaUnits(units_record...)
    di = inertial_length(native_units)
    temperature = native_units.mi * alfven_speed(native_units)^2 / (1000 * native_units.e)
    all(x -> isfinite(x) && x > 0, (di, temperature)) ||
        throw(ArgumentError("annular RF feedback length or temperature scale is unrepresentable"))
    problem = _tah_rf_ray_record(prob)
    baseline = _tah_rf_ray_problem(problem)
    for s in (span[1], labels..., span[2])
        local_profile = Raycon.plasma_profiles(baseline, s)
        all(
            x -> isfinite(x) && x > 0,
            (local_profile.n[electron_species], local_profile.T[electron_species]),
        ) || throw(
            ArgumentError("annular RF feedback needs positive baseline density and temperature"),
        )
    end
    launch_record = _tah_feedback_launch(; launch...)
    projection = map(s -> _tah_rf_surface_projection(mesh, prob.eq, s, points, di), collect(labels))
    ray = (;
        problem,
        units = units_record,
        di,
        temperature,
        labels,
        span,
        poloidal_samples = points,
        calibration,
        launch = launch_record,
    )
    heat = _AnnulusRFFeedback{T}(
        geometry,
        Int(electron_species),
        power,
        envelope,
        capacity === nothing ? nothing : capacity / power,
        ray,
        projection,
    )
    _tah_rf_validate_feedback(mesh, heat)
    return heat
end

function _tah_rf_validate_feedback(mesh, heat::_AnnulusRFFeedback)
    isequal(heat.geometry, _tah_rf_geometry(mesh, _tah_rf_deposition(heat))) &&
        _sce_q_finite(heat.electron_power) &&
        heat.electron_power > 0 &&
        _sce_q_finite(heat.ray.calibration) &&
        heat.ray.calibration > 0 &&
        1 <= heat.electron_species <= length(heat.ray.problem.species.acharge) &&
        heat.ray.problem.species.acharge[heat.electron_species] == -1.0 &&
        length(heat.projection) == length(heat.ray.labels) > 0 || throw(
        ArgumentError("annular RF feedback requires its original geometry and source context"),
    )
    _tah_rf_check_projection(mesh, heat.projection)
    _tah_rf_bind_envelope(heat.envelope)
    limit = heat.exposure_limit
    limit === nothing ||
        (_sce_q_finite(limit) && limit >= 0) ||
        throw(ArgumentError("invalid annular RF feedback launch reservoir"))
    return nothing
end

function _tah_rf_bind_feedback(mesh, heat::_AnnulusRFFeedback)
    _tah_rf_validate_feedback(mesh, heat)
    # The caller can edit projection arrays between preparation and binding.
    # Positive weights summing to one can still sample the wrong surface.
    ray = heat.ray
    eq = Raycon.SolovevEquilibrium(ray.problem.equilibrium...)
    for (surface, label) in zip(heat.projection, ray.labels)
        surface == _tah_rf_surface_projection(mesh, eq, label, ray.poloidal_samples, ray.di) ||
            throw(ArgumentError("annular RF feedback surface projections changed"))
    end
    return deepcopy(heat)
end

function _tah_rf_check_projection(mesh, projection)
    for surface in projection
        !isempty(surface) &&
            all(
                pair ->
                    checkbounds(Bool, mesh.R, pair.first) &&
                        _sce_q_finite(pair.second) &&
                        pair.second > 0,
                surface,
            ) &&
            sum(last, surface) == 1 ||
            throw(ArgumentError("invalid annular RF feedback surface projection"))
    end
    return nothing
end

function _tah_rf_sample_feedback(heat, n, pe)
    Q = _exact_rational
    toroidal_sum(field) =
        [_exact_float_sum(view(field, i, j, :)) for i in axes(field, 1), j in axes(field, 2)]
    density, pressure = toroidal_sum(n), toroidal_sum(pe)
    nt = size(n, 3)
    return map(heat.projection) do surface
        number = sum(pair -> pair.second * density[pair.first], surface)
        energy = sum(pair -> pair.second * pressure[pair.first], surface)
        number > 0 && energy > 0 ||
            throw(ArgumentError("annular RF feedback needs positive electron density and pressure"))
        density_si = _tah_round(
            Float64,
            number * Q(heat.ray.units[1]) / nt,
            "annular RF sampled density";
            preserve_nonzero = true,
        )
        temperature_kev = _tah_round(
            Float64,
            energy * Q(heat.ray.temperature) / number,
            "annular RF sampled temperature";
            preserve_nonzero = true,
        )
        (density_si, temperature_kev)
    end
end

function _tah_rf_profile_correction(ray, prob, species, samples; baseline = nothing)
    dn = Float64[0]
    dt = Float64[0]
    for (i, (label, (density, temperature))) in enumerate(zip(ray.labels, samples))
        reference = baseline === nothing ? Raycon.plasma_profiles(prob, label) : baseline[i]
        push!(dn, log(density) - log(reference.n[species]))
        push!(dt, log(temperature) - log(reference.T[species]))
    end
    push!(dn, 0.0)
    push!(dt, 0.0)
    lo, hi = ray.span
    return Raycon._RayFluxProfile(species, [lo, ray.labels..., hi], dn, dt)
end

_tah_rf_launch_inputs(launch) =
    merge(launch, (W0 = launch.W0 === nothing ? nothing : reshape(collect(launch.W0), 2, 2),))

function _tah_rf_run_trace(ray, prob)
    return Raycon.trace_rays(
        PlasmaUnits(ray.units...),
        prob;
        _tah_rf_launch_inputs(ray.launch)...,
        amplitude = true,
    )
end

function _tah_rf_trace_feedback(mesh, heat, samples)
    prob = _tah_rf_ray_problem(heat.ray.problem)
    k = heat.electron_species
    profile = _tah_rf_profile_correction(heat.ray, prob, k, samples)
    prob = Raycon._with_electron_profile(prob, profile)
    trace = _tah_rf_run_trace(heat.ray, prob)
    density, total, mapped = _tah_ray_absorption(mesh, prob, trace, k, _tah_rf_deposition(heat))
    total * heat.ray.calibration <= 1 ||
        throw(ArgumentError("Raycon feedback deposited more than the calibrated managed launch"))
    scale = heat.electron_power * heat.ray.calibration
    _tah_ray_power_density!(density, mesh, scale)
    return density, (mapped * scale, (total - mapped) * scale, heat.electron_power - total * scale)
end

# Existing feedback records store the exact deposited map and partition,
# without a version for the dispersion arithmetic. An earlier accepted trace
# may have chosen different adaptive steps near cyclotron resonance. Require
# a full exact match to one trace, never a mixture or a tolerance comparison.
function _tah_rf_replay_map(retrace, expected, mismatch, deposition = :midpoint)
    # Phase enters the adaptive error norm. Before the inverse Maslov
    # phase correction, steps could differ for either map. A changed
    # trajectory can also leave the domain or cross the launch limit.
    function attempt()
        try
            return retrace()
        catch err
            err isa Union{ArgumentError,DomainError,Raycon._RayHessianError} || rethrow()
            return nothing
        end
    end
    result = attempt()
    result == expected && return first(result)
    # Only resolved interpolation used the gap between incident and
    # converted samples to form derivatives on the two adjacent chords.
    if deposition === :resolved
        split = Base.ScopedValues.with(attempt, Raycon._legacy_split_replay => true)
        split == expected && return first(split)
    end
    # The first slope-based monitor could reject a narrow minimum
    # when the absolute ordinates rounded out of order.
    rounded = Base.ScopedValues.with(attempt, Raycon._rounded_monitor_replay => true)
    rounded == expected && return first(rounded)
    # Earlier trajectories could miss a minimum during warmup or
    # repeatedly change representation near an anisotropic focus.
    monitors = Base.ScopedValues.with(attempt, Raycon._legacy_monitor_replay => true)
    monitors == expected && return first(monitors)
    # The previous saddle iteration rejected unchanged zero coordinates.
    midplane = Base.ScopedValues.with(attempt, Raycon._legacy_midplane_replay => true)
    midplane == expected && return first(midplane)
    # This policy excluded the incident side but still admitted poles.
    saddle = Base.ScopedValues.with(attempt, Raycon._legacy_saddle_replay => true)
    saddle == expected && return first(saddle)
    # The preceding transmission search could return the incident
    # root with the current launch, conversion and damping arithmetic.
    old_transmission = Raycon._legacy_transmission_replay => true
    transmission = Base.ScopedValues.with(attempt, old_transmission)
    transmission == expected && return first(transmission)
    # One release checked the eigenvalue residual but still allowed
    # outward roots and used the original conversion quotient.
    branches = Base.ScopedValues.with(attempt, Raycon._legacy_branch_replay => true)
    branches == expected && return first(branches)
    # Before launch residual checks, a nearest-eigenvalue jump could
    # pass the scalar root search. Only replay an entire saved result.
    previous_launch = Raycon._legacy_launch_replay => true
    launch = Base.ScopedValues.with(attempt, previous_launch)
    launch == expected && return first(launch)
    # The previous solver integrated absolute log power and deposition
    # even for a nonunit launch or a converted branch. Its error norm
    # and therefore its accepted trajectory can differ from today's.
    absolute = Base.ScopedValues.with(attempt, previous_launch, Raycon._legacy_power_replay => true)
    absolute == expected && return first(absolute)
    historical =
        Base.ScopedValues.with(attempt, previous_launch, Raycon._legacy_maslov_replay => true)
    historical == expected && return first(historical)
    # Resolved maps were introduced after the historical Stix scheme.
    deposition === :resolved && throw(ArgumentError(mismatch))
    previous = Base.ScopedValues.with(attempt, previous_launch, Raycon._legacy_stix_replay => true)
    previous == expected || throw(ArgumentError(mismatch))
    return first(previous)
end

function _tah_rf_feedback_replay(mesh, heat, phase)
    isempty(phase.samples) && return nothing
    _tah_rf_replay_map(
        () -> _tah_rf_trace_feedback(mesh, heat, phase.samples),
        (phase.density, phase.power),
        "annular RF feedback replay differs from its deposited trace",
        _tah_rf_deposition(heat),
    )
    return nothing
end
