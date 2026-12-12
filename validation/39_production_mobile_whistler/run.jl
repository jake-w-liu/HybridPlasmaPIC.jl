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

const _MWH_ID = "39_production_mobile_whistler"
const _MWH_REFERENCE = "Parallel circular isotropic Vlasov–Maxwell dielectric with mobile ions"
const _MWH_GATES = (
    frequency_relative = 0.06,
    damping_relative = 0.45,
    minimum_efolds = 0.25,
    minimum_periods = 2.0,
    minimum_signal = 0.01,
    phase_rms = 0.18,
    logamp_rms = 0.22,
    omega_stderr = 0.025,
    gamma_stderr = 0.015,
    omega_window_difference = 0.08,
    gamma_window_difference = 0.045,
    omega_cadence = 0.015,
    gamma_cadence = 0.01,
    phase_step = pi / 3,
    electric = 0.40,
    current = 0.45,
    opposite_helicity = 0.10,
    longitudinal = 0.10,
    harmonic = 0.12,
    gauss = 1e-8,
    charge_error = 1e-12,
    energy_error = 0.02,
    omega_seed_span = 0.06,
    gamma_seed_span = 0.035,
    omega_refinement = 0.06,
    gamma_refinement = 0.035,
)

function _mwh_metric!(metrics, name, got, want, error, limit, path; kind = "absolute")
    push!(
        metrics,
        _result(;
            id = _MWH_ID,
            category = "production_dispersion",
            reference_kind = "independent_kinetic_dielectric",
            reference = _MWH_REFERENCE,
            metric = name,
            measured = got,
            expected = want,
            error_kind = kind,
            error,
            tolerance = limit,
            artifact = path,
        ),
    )
    return nothing
end

function _mwh_observe!(metrics, profile, history, fit, reference, path)
    label = _mwh_label(profile)
    gates = _MWH_GATES
    dense, coarse = fit.dense, fit.coarse
    omega, gamma = real(reference.omega), imag(reference.omega)
    heldout = _mwh_heldout(fit.samples, reference)
    efolds = -dense.gamma * dense.duration
    min_signal = minimum(s -> abs(_mwh_plus(s.B)), fit.samples) / profile.amplitude
    metric(name, value, expected, error, limit; kind = "absolute") =
        _mwh_metric!(metrics, "$(label)_$(name)", value, expected, error, limit, path; kind)
    metric(
        "signed_branch",
        Int(dense.omega < 0 && dense.gamma < 0),
        1,
        Int(!(dense.omega < 0 && dense.gamma < 0)),
        0,
    )
    metric(
        "omega",
        dense.omega,
        omega,
        abs(dense.omega - omega) / abs(omega),
        gates.frequency_relative;
        kind = "relative",
    )
    metric(
        "gamma",
        dense.gamma,
        gamma,
        abs(dense.gamma - gamma) / abs(gamma),
        gates.damping_relative;
        kind = "relative",
    )
    for (name, value, limit) in (
        ("periods", dense.periods, gates.minimum_periods),
        ("damping_efolds", efolds, gates.minimum_efolds),
        ("minimum_signal_over_seed", min_signal, gates.minimum_signal),
        ("velocity_spacing_horizon", history.recurrence_scale, _MWH_WINDOW[2]),
    )
        metric(name, value, limit, max(0.0, limit - value), 0; kind = "minimum")
    end
    omega_cadence, gamma_cadence = abs(dense.omega - coarse.omega), abs(dense.gamma - coarse.gamma)
    for (name, value) in pairs((;
        dense.phase_rms,
        dense.logamp_rms,
        dense.omega_stderr,
        dense.gamma_stderr,
        dense.omega_window_difference,
        dense.gamma_window_difference,
        omega_cadence,
        gamma_cadence,
        fit.phase_step,
        heldout...,
        history.charge_error,
        history.energy_error,
    ))
        metric(name, value, 0, value, getproperty(gates, name); kind = "upper_limit")
    end
    return (;
        label,
        profile...,
        omega = dense.omega,
        gamma = dense.gamma,
        omega_reference = omega,
        gamma_reference = gamma,
        omega_coarse = coarse.omega,
        gamma_coarse = coarse.gamma,
        dense.omega_stderr,
        dense.gamma_stderr,
        dense.omega_window_difference,
        dense.gamma_window_difference,
        dense.phase_rms,
        dense.logamp_rms,
        dense.periods,
        fit.phase_step,
        efolds,
        min_signal,
        heldout...,
        history.cfl,
        history.charge_error,
        history.energy_error,
        history.recurrence_scale,
        history.particles,
    )
end

function _mwh_campaign_comparisons!(metrics, fits, artifact)
    rows = Dict((r.mass, r.seed, r.refinement) => r for r in fits)
    ensemble = NamedTuple[]
    for mass in _MWH_MASSES
        baseline = [get(rows, (mass, seed, :baseline), nothing) for seed in _MWH_SEEDS]
        omega = [r === nothing ? NaN : r.omega for r in baseline]
        gamma = [r === nothing ? NaN : r.gamma for r in baseline]
        omega_span, gamma_span = maximum(omega) - minimum(omega), maximum(gamma) - minimum(gamma)
        push!(
            ensemble,
            (;
                mass,
                seeds = length(baseline),
                complete = all(isfinite, (omega..., gamma...)),
                omega_min = minimum(omega),
                omega_max = maximum(omega),
                gamma_min = minimum(gamma),
                gamma_max = maximum(gamma),
                omega_span,
                gamma_span,
            ),
        )
        for (name, value) in ((:omega_seed_span, omega_span), (:gamma_seed_span, gamma_span))
            _mwh_metric!(
                metrics,
                "mass$(mass)_$name",
                value,
                0,
                value,
                getproperty(_MWH_GATES, name),
                artifact;
                kind = "upper_limit",
            )
        end
        original = first(baseline)
        for refinement in (:grid, :time, :velocity, :amplitude)
            other = get(rows, (mass, first(_MWH_SEEDS), refinement), nothing)
            for field in (:omega, :gamma)
                difference =
                    original === nothing || other === nothing ? NaN :
                    abs(getproperty(original, field) - getproperty(other, field))
                limit = getproperty(_MWH_GATES, Symbol(field, "_refinement"))
                _mwh_metric!(
                    metrics,
                    "mass$(mass)_$(refinement)_$(field)_paired",
                    difference,
                    0,
                    difference,
                    limit,
                    artifact;
                    kind = "upper_limit",
                )
            end
        end
    end
    return ensemble
end

function _mwh_source_hashes()
    root = dirname(dirname(pathof(HybridPlasmaPIC)))
    validation = dirname(@__DIR__)
    paths = [joinpath(root, "Project.toml")]
    append!(
        paths,
        [
            joinpath(validation, x) for
            x in ("Project.toml", "common.jl", "attempts.jl", "mode_history.jl")
        ],
    )
    push!(
        paths,
        joinpath(validation, "37_production_electrostatic_kinetic_damping", "reference.jl"),
    )
    push!(paths, joinpath(validation, "reference_provenance.jl"))
    push!(paths, joinpath(validation, "reference_sources.toml"))
    for (dir, _, files) in walkdir(joinpath(root, "src")), file in files
        endswith(file, ".jl") && push!(paths, joinpath(dir, file))
    end
    append!(paths, filter(isfile, readdir(@__DIR__; join = true)))
    return Dict(abspath(p) => bytes2hex(sha256(read(p))) for p in paths)
end

function _mwh_provenance(profiles)
    files = Dict{String,String}()
    project = Base.active_project()
    if project !== nothing
        for path in (
            project,
            joinpath(dirname(project), "Manifest.toml"),
            joinpath(dirname(project), "Manifest-v$(VERSION.major).$(VERSION.minor).toml"),
        )
            isfile(path) && (files[path] = bytes2hex(sha256(read(path))))
        end
    end
    return Dict{String,Any}(
        "status" => "running",
        "source_sha256" => _mwh_source_hashes(),
        "environment_sha256" => files,
        "julia" => string(VERSION),
        "machine" => Sys.MACHINE,
        "julia_threads" => Threads.nthreads(),
        "fftw_threads" => FFTW.get_num_threads(),
        "fit_window" => collect(_MWH_WINDOW),
        "cadences" => [_MWH_DENSE, _MWH_COARSE],
        "duration" => _MWH_DURATION,
        "parameters" =>
            Dict("k" => _MWH_K, "c" => _MWH_C, "guide" => _MWH_GUIDE, "sigma_e" => _MWH_SIGMA),
        "quadrature" => [
            Dict("cutoff" => cutoff, "panels" => panels, "order" => order) for
            (cutoff, panels, order) in _MWH_RULES
        ],
        "gates" => Dict(string(k) => v for (k, v) in pairs(_MWH_GATES)),
        "profiles" => [
            Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(p)) for
            p in profiles
        ],
        "uncertainty" => "reference quadrature, conditional OLS, window, cadence, seed spans and paired refinement are separate",
        "completed_profiles" => String[],
        "fit_failures" => Dict{String,String}(),
    )
end

function _mwh_write_progress(attempt, provenance, metrics, fits)
    isempty(fits) || _write_csv(joinpath(attempt, "fits.csv"), keys(first(fits)), fits)
    _write_summary_csv(joinpath(attempt, "validation_summary.csv"), metrics)
    path = joinpath(attempt, "provenance.toml")
    provenance["artifact_sha256"] = Dict(
        basename(f) => bytes2hex(sha256(read(f))) for
        f in readdir(attempt; join = true) if isfile(f) && f != path
    )
    return _write_validation_evidence(io -> TOML.print(io, provenance; sorted = true), path)
end

function _mwh_write_reference(attempt, references)
    path = joinpath(attempt, "reference.csv")
    return _write_csv(
        path,
        (
            "mass",
            "rule",
            "sigma_e",
            "omega",
            "gamma",
            "residual",
            "derivative",
            "tail",
            "coarse_fine_pole_difference",
            "cold_omega",
            "electric_ratio_real",
            "electric_ratio_imag",
            "current_ratio_real",
            "current_ratio_imag",
            "polarization_residual",
        ),
        (
            (
                mass,
                rule,
                row.sigma,
                real(row.omega),
                imag(row.omega),
                row.residual,
                row.derivative,
                row.tail,
                ref.differences[j],
                ref.cold,
                real(-im * row.omega / _MWH_K),
                imag(-im * row.omega / _MWH_K),
                real((row.omega^2 - (_MWH_K * _MWH_C)^2) / _MWH_K),
                imag((row.omega^2 - (_MWH_K * _MWH_C)^2) / _MWH_K),
                rule == 2 && j == length(ref.differences) ? ref.polarization_residual : "",
            ) for mass in _MWH_MASSES for ref in (references[mass],) for
            (rule, rows) in enumerate(ref.paths) for (j, row) in enumerate(rows)
        ),
    )
end

function case_39_production_mobile_whistler(artifact_dir::AbstractString; crosscheck! = nothing)
    root = abspath(artifact_dir)
    attempt = _new_validation_attempt(root)
    profiles = _mwh_profiles()
    provenance = _mwh_provenance(profiles)
    provenance["external_comparison"] = !isnothing(crosscheck!)
    metrics, fits = ValidationResult[], NamedTuple[]
    _mwh_write_progress(attempt, provenance, metrics, fits)
    try
        rules = map(r -> _eskd_rule(r...), _MWH_RULES)
        references = Dict(mass => _mwh_reference(mass, rules) for mass in _MWH_MASSES)
        _mwh_write_reference(attempt, references)
        for profile in profiles
            label = _mwh_label(profile)
            provenance["active_profile"] = label
            path = joinpath(attempt, "$label.csv")
            reference = references[profile.mass]
            history = _mwh_history(path, profile, reference)
            fit = try
                _mwh_fit(history)
            catch err
                err isa ArgumentError || rethrow()
                provenance["fit_failures"][label] = sprint(showerror, err)
                _mwh_metric!(metrics, "$(label)_fit_available", 0, 1, 1, 0, relpath(path, root))
                nothing
            end
            if fit !== nothing
                push!(
                    fits,
                    _mwh_observe!(metrics, profile, history, fit, reference, relpath(path, root)),
                )
            end
            push!(provenance["completed_profiles"], label)
            _mwh_write_progress(attempt, provenance, metrics, fits)
        end
        ensemble =
            _mwh_campaign_comparisons!(metrics, fits, relpath(joinpath(attempt, "fits.csv"), root))
        _write_csv(joinpath(attempt, "ensembles.csv"), keys(first(ensemble)), ensemble)
        if !isnothing(crosscheck!)
            crosscheck!(root, attempt, provenance, metrics, fits, references)
        end
        _mwh_source_hashes() == provenance["source_sha256"] ||
            error("whistler validation source changed during the attempt")
        delete!(provenance, "active_profile")
        provenance["status"] = all(r -> r.status == "pass", metrics) ? "pass" : "fail"
    catch err
        provenance["status"] = "error"
        provenance["failure"] = sprint(showerror, err)
        _mwh_write_progress(attempt, provenance, metrics, fits)
        rethrow()
    end
    _mwh_write_progress(attempt, provenance, metrics, fits)
    _publish_validation_attempt(root, _MWH_ID, attempt)
    return metrics
end

VALIDATION_CASE = ValidationCase(
    id = _MWH_ID,
    default = false,
    description = "Production mobile-ion electromagnetic whistler frequencies and kinetic damping.",
    runner = case_39_production_mobile_whistler,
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
