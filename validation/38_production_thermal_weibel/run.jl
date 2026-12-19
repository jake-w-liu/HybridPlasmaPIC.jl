#!/usr/bin/env julia

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_new_validation_attempt)
    include(joinpath(@__DIR__, "..", "attempts.jl"))
end
include("reference.jl")
include("history.jl")
using SHA, TOML

const _PWEIBEL_ID = "38_production_thermal_weibel"
const _PWEIBEL_SOURCE = "Kuldinow and Hara, J. Plasma Phys. (2025), Eq. (2.2), unmagnetized kinetic Vlasov–Maxwell"
const _PWEIBEL_GATES = (
    growth_relative = 0.18,
    absolute_frequency = 0.02,
    minimum_efolds = 1.5,
    phase_rms = 0.10,
    logamp_rms = 0.12,
    gamma_stderr = 0.01,
    half_window_difference = 0.02,
    cadence_difference = 0.005,
    paired_growth_relative = 0.12,
    electric_polarization = 0.24,
    current_polarization = 0.22,
    orthogonal_polarization = 0.02,
    longitudinal_field = 0.02,
    normalized_gauss = 1e-8,
    harmonic = 0.08,
    minimum_signal_over_seed = 0.5,
    seed_relative_error = 1e-12,
    charge_error = 1e-12,
    energy_drift = 1e-2,
    isotropic_peak_over_seed = 4.0,
)

function _pweibel_metric!(metrics, name, measured, expected, err, limit, path; kind = "absolute")
    push!(
        metrics,
        _result(;
            id = _PWEIBEL_ID,
            category = "production_dispersion",
            reference_kind = "independent_kinetic_dielectric",
            reference = _PWEIBEL_SOURCE,
            metric = name,
            measured,
            expected,
            error_kind = kind,
            error = err,
            tolerance = limit,
            artifact = path,
        ),
    )
    return nothing
end

function _pweibel_observe!(metrics, profile, history, reference, path)
    label = string(profile.name)
    g = _PWEIBEL_GATES
    metric(name, got, want, err, limit; kind = "absolute") =
        _pweibel_metric!(metrics, "$(label)_$(name)", got, want, err, limit, path; kind)
    seed = profile.magnetic_seed
    opening = abs(first(history.snapshots).B[3])
    metric(
        "opening_magnetic_amplitude",
        opening,
        seed,
        abs(opening - seed) / seed,
        g.seed_relative_error;
        kind = "relative",
    )
    metric("charge_accounting", history.charge_error, 0, history.charge_error, g.charge_error)
    metric(
        "represented_total_energy_drift",
        history.energy_drift,
        0,
        history.energy_drift,
        g.energy_drift,
    )
    if profile.isotropic
        peak = maximum(s -> abs(s.B[3]), history.snapshots) / seed
        metric("peak_over_seed", peak, 0, peak, g.isotropic_peak_over_seed; kind = "upper_limit")
        return nothing
    end
    fit = _pweibel_fit(history)
    f, coarse = fit.dense_fit, fit.coarse_fit
    gamma = imag(reference.omega)
    heldout = _pweibel_heldout(fit, reference)
    metric(
        "growth",
        f.gamma,
        gamma,
        abs(f.gamma - gamma) / gamma,
        g.growth_relative;
        kind = "relative",
    )
    efolds = f.gamma * f.duration
    metric(
        "growth_efolds",
        efolds,
        g.minimum_efolds,
        max(0.0, g.minimum_efolds - efolds),
        0;
        kind = "minimum",
    )
    signal = minimum(s -> abs(s.B[3]), fit.fine) / seed
    metric(
        "signal_over_seed",
        signal,
        g.minimum_signal_over_seed,
        max(0.0, g.minimum_signal_over_seed - signal),
        0;
        kind = "minimum",
    )
    metric("signed_frequency", f.omega, 0, abs(f.omega), g.absolute_frequency)
    for (name, measured, limit) in (
        ("phase_rms", f.phase_rms, g.phase_rms),
        ("log_amplitude_rms", f.logamp_rms, g.logamp_rms),
        ("conditional_growth_stderr", f.gamma_stderr, g.gamma_stderr),
        ("growth_half_window_difference", f.gamma_window_difference, g.half_window_difference),
        ("growth_cadence_difference", abs(f.gamma - coarse.gamma), g.cadence_difference),
    )
        metric(name, measured, 0, measured, limit)
    end
    for (name, value) in pairs(heldout)
        metric(string(name), value, 0, value, getproperty(g, name))
    end
    return (;
        label,
        profile.cells,
        profile.positions_per_cell,
        profile.dt,
        profile.longitudinal_nodes,
        profile.magnetic_seed,
        gamma = f.gamma,
        gamma_reference = gamma,
        f.omega,
        f.gamma_stderr,
        f.gamma_window_difference,
        coarse_gamma = coarse.gamma,
        f.logamp_rms,
        f.phase_rms,
        efolds,
        min_amplitude_over_seed = signal,
        heldout...,
        history.wave_cfl,
        history.charge_error,
        history.energy_drift,
        history.particles,
        longitudinal_variance = history.moments[1],
        transverse_variance = history.moments[2],
    )
end

function _pweibel_source_hashes()
    root = dirname(dirname(pathof(HybridPlasmaPIC)))
    validation = dirname(@__DIR__)
    paths = [
        joinpath(root, "Project.toml"),
        (
            joinpath(validation, file) for
            file in ("Project.toml", "common.jl", "attempts.jl", "mode_history.jl")
        )...,
    ]
    for (dir, _, files) in walkdir(joinpath(root, "src")), file in files
        endswith(file, ".jl") && push!(paths, joinpath(dir, file))
    end
    append!(paths, filter(isfile, readdir(@__DIR__; join = true)))
    return Dict(abspath(p) => bytes2hex(sha256(read(p))) for p in paths)
end

function _pweibel_provenance(profiles)
    environment = Dict{String,String}()
    project = Base.active_project()
    if project !== nothing && isfile(project)
        environment[project] = bytes2hex(sha256(read(project)))
        for file in ("Manifest.toml", "Manifest-v$(VERSION.major).$(VERSION.minor).toml")
            manifest = joinpath(dirname(project), file)
            isfile(manifest) && (environment[manifest] = bytes2hex(sha256(read(manifest))))
        end
    end
    return Dict{String,Any}(
        "status" => "running",
        "source_sha256" => _pweibel_source_hashes(),
        "environment_sha256" => environment,
        "julia_version" => string(VERSION),
        "machine" => Sys.MACHINE,
        "julia_threads" => Threads.nthreads(),
        "fftw_threads" => FFTW.get_num_threads(),
        "fit_window" => collect(_PWEIBEL_WINDOW),
        "cadences" => [_PWEIBEL_CADENCE, _PWEIBEL_COARSE_CADENCE],
        "profiles" => [
            Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(profile)) for
            profile in profiles
        ],
        "theory" => Dict(string(k) => v for (k, v) in pairs(_PWEIBEL_THEORY)),
        "quadrature" => [
            Dict("cutoff" => cutoff, "simpson_intervals" => intervals) for
            (cutoff, intervals) in _PWEIBEL_RULES
        ],
        "gates" => Dict(string(k) => v for (k, v) in pairs(_PWEIBEL_GATES)),
        "reference" => _PWEIBEL_SOURCE,
        "completed_profiles" => String[],
        "fit_failures" => Dict{String,String}(),
    )
end

function _pweibel_progress(dir, receipt, metrics, fits)
    isempty(fits) || _write_csv(joinpath(dir, "fits.csv"), keys(first(fits)), fits)
    _write_summary_csv(joinpath(dir, "validation_summary.csv"), metrics)
    path = joinpath(dir, "provenance.toml")
    receipt["artifact_sha256"] = Dict(
        basename(file) => bytes2hex(sha256(read(file))) for
        file in readdir(dir; join = true) if isfile(file) && file != path
    )
    _write_validation_evidence(path) do io
        TOML.print(io, receipt; sorted = true)
    end
    return nothing
end

function case_38_production_thermal_weibel(artifact_dir::AbstractString)
    root = abspath(artifact_dir)
    attempt = _new_validation_attempt(root)
    profiles = _pweibel_profiles()
    provenance = _pweibel_provenance(profiles)
    fits = NamedTuple[]
    metrics = ValidationResult[]
    _pweibel_progress(attempt, provenance, metrics, fits)
    try
        reference = _pweibel_reference()
        _write_csv(
            joinpath(attempt, "reference.csv"),
            ("rule", "gamma", "residual", "tail_bound"),
            (
                (name, pole.gamma, pole.residual, pole.tail) for
                (name, pole) in ((:coarse, reference.low), (:fine, reference.high))
            ),
        )
        provenance["quadrature_difference"] = reference.quadrature_difference
        for profile in profiles
            label = string(profile.name)
            provenance["active_profile"] = label
            _pweibel_progress(attempt, provenance, metrics, fits)
            path = joinpath(attempt, "$label.csv")
            history = _pweibel_history(path, profile, reference)
            row = try
                _pweibel_observe!(metrics, profile, history, reference, relpath(path, root))
            catch err
                err isa ArgumentError || rethrow()
                provenance["fit_failures"][label] = sprint(showerror, err)
                _pweibel_metric!(metrics, "$(label)_fit_available", 0, 1, 1, 0, relpath(path, root))
                nothing
            end
            row === nothing || push!(fits, row)
            push!(provenance["completed_profiles"], label)
        end
        paired = Dict(row.label => row.gamma for row in fits)
        for profile in profiles
            profile.isotropic && continue
            label = string(profile.name)
            label == "baseline" && continue
            change = abs(get(paired, label, NaN) - get(paired, "baseline", NaN))
            artifact = relpath(joinpath(attempt, "fits.csv"), root)
            _pweibel_metric!(
                metrics,
                "$(label)_paired_growth_change",
                change,
                0,
                change / imag(reference.omega),
                _PWEIBEL_GATES.paired_growth_relative,
                artifact;
                kind = "relative",
            )
        end
        _pweibel_source_hashes() == provenance["source_sha256"] ||
            error("Weibel validation source changed during the attempt")
        delete!(provenance, "active_profile")
        provenance["status"] = all(r -> r.status == "pass", metrics) ? "pass" : "fail"
    catch err
        provenance["status"] = "error"
        provenance["failure"] = sprint(showerror, err)
        _pweibel_progress(attempt, provenance, metrics, fits)
        rethrow()
    end
    _pweibel_progress(attempt, provenance, metrics, fits)
    _publish_validation_attempt(root, _PWEIBEL_ID, attempt)
    return metrics
end

VALIDATION_CASE = ValidationCase(
    id = _PWEIBEL_ID,
    default = false,
    description = "Production zero-guide electromagnetic bi-Maxwellian Weibel growth and phase.",
    runner = case_38_production_thermal_weibel,
)

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
