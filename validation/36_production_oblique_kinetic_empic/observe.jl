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

const _KEMPIC_ID = "36_production_oblique_kinetic_empic"
const _KEMPIC_REFERENCE = "Finite-c Vlasov-Maxwell Gaussian orbit continuation of the warm Langmuir pole"
const _KEMPIC_GATES = (;
    frequency_relative = 0.08,
    damping_relative = 0.50,
    phase_rms = 0.25,
    logamp_rms = 0.25,
    half_window_omega = 0.18,
    half_window_gamma = 0.09,
    omega_stderr = 0.025,
    gamma_stderr = 0.025,
    cadence_omega = 0.02,
    cadence_gamma = 0.02,
    periods = 2.0,
    coarse_phase_step = pi / 3,
    electric_polarization = 0.60,
    magnetic_polarization = 0.60,
    normalized_gauss = 1e-8,
    normalized_divB = 1e-8,
    harmonic = 0.20,
    signal_floor = 0.005,
    seed_omega_span = 0.08,
    seed_gamma_span = 0.045,
    refinement_omega = 0.08,
    refinement_gamma = 0.045,
)

function _kempic_source_hashes()
    root = dirname(dirname(pathof(HybridPlasmaPIC)))
    source_paths = String[
        joinpath(root, "Project.toml"),
        joinpath(@__DIR__, "..", "common.jl"),
        joinpath(@__DIR__, "..", "mode_history.jl"),
    ]
    for (dir, _, files) in walkdir(joinpath(root, "src")), file in files
        endswith(file, ".jl") && push!(source_paths, joinpath(dir, file))
    end
    push!(source_paths, joinpath(@__DIR__, "..", "attempts.jl"))
    append!(source_paths, filter(isfile, readdir(@__DIR__; join = true)))
    return Dict(abspath(p) => bytes2hex(sha256(read(p))) for p in source_paths)
end

function _kempic_receipt(profiles)
    environment = Dict{String,String}()
    project = Base.active_project()
    if project !== nothing
        environment[project] = bytes2hex(sha256(read(project)))
        versioned = joinpath(dirname(project), "Manifest-v$(VERSION.major).$(VERSION.minor).toml")
        manifest = isfile(versioned) ? versioned : joinpath(dirname(project), "Manifest.toml")
        isfile(manifest) && (environment[manifest] = bytes2hex(sha256(read(manifest))))
    end
    format_profile(profile) = Dict(
        string(k) => (v isa Symbol ? string(v) : v isa Tuple ? collect(v) : v) for
        (k, v) in pairs(profile)
    )
    return Dict(
        "status" => "running",
        "julia_version" => string(VERSION),
        "machine" => Sys.MACHINE,
        "julia_threads" => Threads.nthreads(),
        "fftw_threads" => FFTW.get_num_threads(),
        "source_sha256" => _kempic_source_hashes(),
        "environment_sha256" => environment,
        "profiles" => format_profile.(profiles),
        "fit_window" => collect(_KEMPIC_WINDOW),
        "cadences" => [_KEMPIC_DENSE_CADENCE, _KEMPIC_COARSE_CADENCE],
        "duration" => _KEMPIC_DURATION,
        "gates" => Dict(string(k) => v for (k, v) in pairs(_KEMPIC_GATES)),
        "physics" => Dict(
            "frequency_unit" => "omega_pe=1",
            "velocity_unit" => "electron one-axis thermal standard deviation=1",
            "sign" => "exp(i*k*x - i*omega*t), gamma=Im(omega)",
            "guide" => _KEMPIC_GUIDE,
            "light_speed" => _KEMPIC_C,
            "wavenumber_unit" => _KEMPIC_WAVENUMBER_UNIT,
            "box" => "one wavelength per axis",
            "ion_response" => "immobile uniform neutralizing background",
            "reference" => _KEMPIC_REFERENCE,
            "quadrature_rules" => [collect(rule) for rule in _KEMPIC_RULES],
            "external_reference_status" => "no matched pinned NHDS replay or independently tabulated complex EPW root in this case",
        ),
        "uncertainty" => "conditional OLS, window/cadence sensitivity, independent seed spans and paired refinements are separate diagnostics",
        "completed_profiles" => String[],
        "fit_failures" => Dict{String,String}(),
    )
end

function _kempic_write_receipt(path, receipt)
    return _write_validation_evidence(path) do io
        TOML.print(io, receipt; sorted = true)
    end
end

function _kempic_write_references(dir, references)
    _write_csv(
        joinpath(dir, "continuation.csv"),
        ("mode_x", "mode_y", "rule", "guide", "omega_over_omega_pe", "gamma_over_omega_pe"),
        (
            (mode..., rule, row.guide, real(row.root), imag(row.root)) for mode in _KEMPIC_MODES for
            rule in (:low, :high) for row in getproperty(references[mode], rule)
        ),
    )
    return _write_csv(
        joinpath(dir, "polarizations.csv"),
        (
            "mode_x",
            "mode_y",
            "direction",
            "quadrature_shift",
            "null_defect",
            "tail_bound",
            "field",
            "component",
            "real",
            "imag",
        ),
        (
            (
                mode...,
                direction,
                references[mode].quadrature_shift,
                pole.null_defect,
                pole.tail,
                field,
                c,
                real(value),
                imag(value),
            ) for mode in _KEMPIC_MODES for
            (direction, pole) in ((1, references[mode].forward), (-1, references[mode].backward))
            for field in (:E, :B, :J, :start_E, :start_B) for
            (c, value) in enumerate(getproperty(pole, field))
        ),
    )
end

function _kempic_metric!(
    metrics,
    label,
    metric,
    measured,
    expected,
    error,
    tolerance,
    artifact;
    kind = "absolute",
    note = "",
)
    push!(
        metrics,
        _result(;
            id = _KEMPIC_ID,
            category = "production_dispersion",
            reference_kind = "independent_analytic_orbit_equations",
            reference = _KEMPIC_REFERENCE,
            metric = "$(label)_$(metric)",
            measured,
            expected,
            error_kind = kind,
            error,
            tolerance,
            artifact,
            notes = note,
        ),
    )
    return nothing
end

function _kempic_measure!(metrics, label, profile, history, fit, k, pole, path)
    g = _KEMPIC_GATES
    f, c = fit.fine_fit, fit.coarse_fit
    wref, gref = real(pole.omega), imag(pole.omega)
    heldout = _kempic_heldout(fit, profile, k, pole)
    _kempic_metric!(
        metrics,
        label,
        "frequency",
        f.omega,
        wref,
        abs(f.omega - wref) / abs(wref),
        g.frequency_relative,
        path;
        kind = "relative",
    )
    _kempic_metric!(
        metrics,
        label,
        "gamma",
        f.gamma,
        gref,
        abs(f.gamma - gref) / abs(gref),
        g.damping_relative,
        path;
        kind = "relative",
    )
    signed = Int(profile.direction * f.omega > 0 && f.gamma < 0)
    _kempic_metric!(metrics, label, "signed_damped_branch", signed, 1, 1 - signed, 0, path)
    _kempic_metric!(
        metrics,
        label,
        "periods",
        f.periods,
        g.periods,
        max(0.0, g.periods - f.periods),
        0,
        path;
        kind = "minimum",
    )
    _kempic_metric!(
        metrics,
        label,
        "signal_floor",
        heldout.signal_floor,
        g.signal_floor,
        max(0.0, g.signal_floor - heldout.signal_floor),
        0,
        path;
        kind = "minimum",
    )
    for (name, observed, limit) in (
        ("phase_rms", f.phase_rms, g.phase_rms),
        ("logamp_rms", f.logamp_rms, g.logamp_rms),
        ("half_window_omega", f.omega_window_difference, g.half_window_omega),
        ("half_window_gamma", f.gamma_window_difference, g.half_window_gamma),
        ("conditional_omega_stderr", f.omega_stderr, g.omega_stderr),
        ("conditional_gamma_stderr", f.gamma_stderr, g.gamma_stderr),
        ("cadence_omega", abs(f.omega - c.omega), g.cadence_omega),
        ("cadence_gamma", abs(f.gamma - c.gamma), g.cadence_gamma),
        ("coarse_phase_step", fit.max_phase_step, g.coarse_phase_step),
        ("electric_polarization", heldout.electric_polarization, g.electric_polarization),
        ("magnetic_polarization", heldout.magnetic_polarization, g.magnetic_polarization),
        ("normalized_gauss", heldout.gauss, g.normalized_gauss),
        ("normalized_divB", heldout.divB, g.normalized_divB),
        ("second_harmonic", heldout.harmonic, g.harmonic),
    )
        _kempic_metric!(metrics, label, name, observed, 0, observed, limit, path)
    end
    return (;
        label,
        mode_x = profile.mode[1],
        mode_y = profile.mode[2],
        profile.direction,
        profile.refinement,
        profile.seed,
        profile.n,
        profile.dt,
        profile.ppc,
        profile.amplitude,
        omega_over_omega_pe = f.omega,
        gamma_over_omega_pe = f.gamma,
        omega_reference = wref,
        gamma_reference = gref,
        coarse_omega = c.omega,
        coarse_gamma = c.gamma,
        f.phase_rms,
        f.logamp_rms,
        f.omega_stderr,
        f.gamma_stderr,
        f.omega_window_difference,
        f.gamma_window_difference,
        f.samples,
        fit_start = first(fit.fine).t,
        fit_end = last(fit.fine).t,
        fit.max_phase_step,
        heldout...,
        history.wave_cfl,
        history.max_speed,
        history.covariance_defect,
        history.particles,
    )
end

function _kempic_uncertainty!(metrics, data, path)
    g = _KEMPIC_GATES
    for mode in _KEMPIC_MODES, direction in (-1, 1)
        label = "k$(mode[1])-$(mode[2])_sign$(direction)"
        baseline =
            [get(data, (mode, direction, :baseline, seed), nothing) for seed in _KEMPIC_SEEDS]
        all_available = all(!isnothing, baseline)
        available = Int(all_available)
        _kempic_metric!(
            metrics,
            label,
            "seed_ensemble_available",
            available,
            1,
            1 - available,
            0,
            path,
        )
        if all_available
            for (field, limit) in (
                (:omega_over_omega_pe, g.seed_omega_span),
                (:gamma_over_omega_pe, g.seed_gamma_span),
            )
                low, high = extrema(getproperty(row, field) for row in baseline)
                _kempic_metric!(
                    metrics,
                    label,
                    "seed_span_$(field)",
                    high - low,
                    0,
                    high - low,
                    limit,
                    path;
                    note = "Range across three independent quiet-load seeds",
                )
            end
        end
        for refinement in (:grid, :time, :particles, :amplitude)
            trial = get(data, (mode, direction, refinement, first(_KEMPIC_SEEDS)), nothing)
            original = first(baseline)
            pair = Int(original !== nothing && trial !== nothing)
            prefix = "$(label)_$(refinement)"
            _kempic_metric!(metrics, prefix, "paired_fit_available", pair, 1, 1 - pair, 0, path)
            isone(pair) || continue
            for (field, limit) in (
                (:omega_over_omega_pe, g.refinement_omega),
                (:gamma_over_omega_pe, g.refinement_gamma),
            )
                change = getproperty(trial, field) - getproperty(original, field)
                _kempic_metric!(
                    metrics,
                    prefix,
                    "paired_change_$(field)",
                    change,
                    0,
                    abs(change),
                    limit,
                    path;
                    note = "Refinement minus baseline at the same seed",
                )
            end
        end
    end
    return nothing
end

function _kempic_write_progress(dir, receipt, metrics, data, profiles)
    path = joinpath(dir, "fits.csv")
    fits = [
        data[(p.mode, p.direction, p.refinement, p.seed)] for
        p in profiles if haskey(data, (p.mode, p.direction, p.refinement, p.seed))
    ]
    isempty(fits) || _write_csv(path, keys(first(fits)), fits)
    _write_summary_csv(joinpath(dir, "validation_summary.csv"), metrics)
    receipt_path = joinpath(dir, "provenance.toml")
    receipt["artifact_sha256"] = Dict(
        basename(file) => bytes2hex(sha256(read(file))) for
        file in readdir(dir; join = true) if isfile(file) && file != receipt_path
    )
    return _kempic_write_receipt(receipt_path, receipt)
end

function _kempic_run(dir::AbstractString; artifact_root = dir)
    profiles = _kempic_profiles()
    receipt = _kempic_receipt(profiles)
    receipt_path = joinpath(dir, "provenance.toml")
    _kempic_write_receipt(receipt_path, receipt)
    metrics = ValidationResult[]
    data = Dict{Tuple{Tuple{Int,Int},Int,Symbol,Int},NamedTuple}()
    try
        references = Dict(mode => _kempic_reference(mode) for mode in _KEMPIC_MODES)
        _kempic_write_references(dir, references)
        pole_of(profile) =
            getproperty(references[profile.mode], profile.direction == 1 ? :forward : :backward)
        history_path(profile) = joinpath(dir, "$(_kempic_label(profile)).csv")
        histories = Vector{Any}(undef, length(profiles))
        progress = ReentrantLock()
        # Every profile owns its state and file, so the profiles share only the receipt.
        Threads.@threads :greedy for i in eachindex(profiles)
            profile = profiles[i]
            histories[i] = _kempic_history(
                history_path(profile),
                profile,
                references[profile.mode].k,
                pole_of(profile),
            )
            @lock progress begin
                push!(receipt["completed_profiles"], _kempic_label(profile))
                _kempic_write_receipt(receipt_path, receipt)
            end
        end
        for (profile, history) in zip(profiles, histories)
            label = _kempic_label(profile)
            artifact = relpath(history_path(profile), artifact_root)
            fit = try
                _kempic_fit(history)
            catch err
                err isa ArgumentError || rethrow()
                message = sprint(showerror, err)
                receipt["fit_failures"][label] = message
                _kempic_metric!(
                    metrics,
                    label,
                    "fit_available",
                    0,
                    1,
                    1,
                    0,
                    artifact;
                    note = message,
                )
                nothing
            end
            if fit !== nothing
                row = _kempic_measure!(
                    metrics,
                    label,
                    profile,
                    history,
                    fit,
                    references[profile.mode].k,
                    pole_of(profile),
                    artifact,
                )
                data[(profile.mode, profile.direction, profile.refinement, profile.seed)] = row
            end
        end
        summary = isempty(data) ? "validation_summary.csv" : "fits.csv"
        _kempic_uncertainty!(metrics, data, relpath(joinpath(dir, summary), artifact_root))
        _kempic_source_hashes() == receipt["source_sha256"] ||
            error("oblique kinetic validation source changed during the run")
        receipt["metric_count"] = length(metrics)
        receipt["status"] = all(m -> m.status == "pass", metrics) ? "pass" : "fail"
    catch err
        receipt["status"] = "error"
        receipt["failure"] = sprint(showerror, err)
        _kempic_write_progress(dir, receipt, metrics, data, profiles)
        rethrow()
    end
    _kempic_write_progress(dir, receipt, metrics, data, profiles)
    return metrics
end

function _kempic_case(output::AbstractString)
    dir = abspath(output)
    # mkdir refuses evidence-directory reuse, including after a failed attempt.
    mkpath(dirname(dir))
    mkdir(dir)
    return any(m -> m.status == "fail", _kempic_run(dir)) ? 1 : 0
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    length(ARGS) == 1 || throw(ArgumentError("usage: observe.jl NEW_ARTIFACT_DIRECTORY"))
    exit(_kempic_case(only(ARGS)))
end
