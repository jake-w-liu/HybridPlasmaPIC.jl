#!/usr/bin/env julia
if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
using SHA, TOML
if !isdefined(@__MODULE__, :_eskd_reference)
    include(joinpath(@__DIR__, "reference.jl"))
end
if !isdefined(@__MODULE__, :_eskd_history)
    include(joinpath(@__DIR__, "history.jl"))
end

if !isdefined(@__MODULE__, :_ESKD_ID)
    const _ESKD_ID = "37_production_electrostatic_kinetic_damping"
    const _ESKD_REFERENCE_NAME = "Maxwellian electrostatic susceptibility with branch continuation"
    # Relative to the reference |omega_r| and |gamma| of the same branch.
    const _ESKD_FAMILY_GATES = (;
        langmuir = (; frequency_relative = 0.05, damping_relative = 0.35),
        ion_acoustic = (; frequency_relative = 0.08, damping_relative = 0.50),
    )
    # half_window_gamma is relative to |gamma_ref|. Cadence, seed-span and
    # refinement limits for both omega and gamma are relative to |omega_r ref|.
    const _ESKD_GATES = (;
        phase_rms = 0.25,
        logamp_rms = 0.25,
        half_window_omega = 0.1,
        half_window_gamma = 0.5,
        cadence = 0.02,
        coarse_phase_step = pi / 3,
        periods = 2.0,
        normalized_gauss = 1e-8,
        harmonic = 0.2,
        signal_floor = 0.005,
        recurrence = 0.25,
        seed_omega_span = 0.06,
        seed_gamma_span = 0.04,
        refinement_omega = 0.06,
        refinement_gamma = 0.04,
    )
end

_eskd_toml_value(x::NamedTuple) =
    Dict{String,Any}(string(k) => _eskd_toml_value(v) for (k, v) in pairs(x))
_eskd_toml_value(x::Tuple) = Any[_eskd_toml_value(v) for v in x]
_eskd_toml_value(x::Symbol) = string(x)
_eskd_toml_value(x) = x

_eskd_plasma_key(p) = (p.family, p.mode, p.ion_mass, p.temperature_ratio)
_eskd_data_key(p) = (_eskd_plasma_key(p)..., p.direction, p.refinement, p.seed)

function _eskd_source_hashes()
    root = dirname(dirname(pathof(HybridPlasmaPIC)))
    paths = String[
        joinpath(root, "Project.toml"),
        joinpath(@__DIR__, "..", "common.jl"),
        joinpath(@__DIR__, "..", "mode_history.jl"),
    ]
    for (dir, _, files) in walkdir(joinpath(root, "src")), file in files
        endswith(file, ".jl") && push!(paths, joinpath(dir, file))
    end
    append!(paths, filter(isfile, readdir(@__DIR__; join = true)))
    return Dict(abspath(p) => bytes2hex(sha256(read(p))) for p in paths)
end

function _eskd_receipt(profiles)
    project = Base.active_project()
    environment = Dict{String,String}()
    if project !== nothing
        environment[project] = bytes2hex(sha256(read(project)))
        manifest = joinpath(dirname(project), "Manifest-v$(VERSION.major).$(VERSION.minor).toml")
        isfile(manifest) || (manifest = joinpath(dirname(project), "Manifest.toml"))
        isfile(manifest) && (environment[manifest] = bytes2hex(sha256(read(manifest))))
    end
    return Dict{String,Any}(
        "status" => "running",
        "julia_version" => string(VERSION),
        "machine" => Sys.MACHINE,
        "julia_threads" => Threads.nthreads(),
        "fftw_threads" => FFTW.get_num_threads(),
        "source_sha256" => _eskd_source_hashes(),
        "environment_sha256" => environment,
        "profiles" => [_eskd_toml_value(p) for p in profiles],
        "gates" => _eskd_toml_value(merge(_ESKD_GATES, (; families = _ESKD_FAMILY_GATES))),
        "physics" => Dict{String,Any}(
            "units" => "epsilon0=1; electron density, |charge|, mass and one-axis thermal speed are 1, so omega_pe=lambda_De=1",
            "sign" => "exp(i*k*x - i*omega*t), gamma=Im(omega)",
            "box_length" => _ESKD_BOX_LENGTH,
            "signal" => "c_m=(2/n)*mode_amplitude(E_x,m), rho_m=-(2/n)*mode_amplitude(ne,m), harmonic=c_2m",
            "langmuir_ions" => "immobile uniform background_charge=1",
            "ion_acoustic_ions" => "Maxwellian q=+1, mass M, Ti/Te=$(_ESKD_TEMPERATURE_RATIO), equal marker counts and weights",
            "reference" => _ESKD_REFERENCE_NAME,
            "quadrature_rules" => [Float64[rule...] for rule in _ESKD_RULES],
            "external_reference_status" => "no tabulated or external kinetic root is frozen for these parameters",
        ),
        "uncertainty" => "conditional OLS errors, half-window and cadence sensitivity, seed spans and paired refinements are separate diagnostics, not confidence intervals",
        "references" => Dict{String,Any}(),
        "completed_profiles" => String[],
        "fit_failures" => Dict{String,String}(),
        "artifact_sha256" => Dict{String,String}(),
    )
end

# Rewritten after every profile so a partial run keeps verifiable evidence.
function _eskd_write_receipt(path, receipt)
    dir = dirname(path)
    receipt["artifact_sha256"] = Dict{String,String}(
        basename(file) => bytes2hex(sha256(read(file))) for
        file in readdir(dir; join = true) if isfile(file) && basename(file) != basename(path)
    )
    open(io -> TOML.print(io, receipt; sorted = true), path, "w")
    return nothing
end

function _eskd_write_references(dir, references)
    ordered = [references[key] for key in sort(collect(keys(references)))]
    _write_csv(
        joinpath(dir, "$(_ESKD_ID)_continuation.csv"),
        (
            "family",
            "mode",
            "ion_mass",
            "temperature_ratio",
            "rule",
            "parameter",
            "omega_real",
            "omega_imag",
            "relative_residual",
        ),
        (
            (
                ref.family,
                ref.mode,
                ref.ion_mass,
                ref.temperature_ratio,
                rule,
                row.parameter,
                real(row.omega),
                imag(row.omega),
                row.residual,
            ) for ref in ordered for rule in (:low, :high) for row in getproperty(ref, rule)
        ),
    )
    return _write_csv(
        joinpath(dir, "$(_ESKD_ID)_poles.csv"),
        (
            "family",
            "mode",
            "ion_mass",
            "temperature_ratio",
            "direction",
            "omega_real",
            "omega_imag",
            "relative_residual",
            "tail_bound",
            "gauss_defect",
            "quadrature_shift",
            "path_shift",
            "field_real",
            "field_imag",
            "species",
            "chi_real",
            "chi_imag",
            "density_real",
            "density_imag",
            "displacement_real",
            "displacement_imag",
            "velocity_real",
            "velocity_imag",
        ),
        (
            (
                ref.family,
                ref.mode,
                ref.ion_mass,
                ref.temperature_ratio,
                direction,
                real(pole.omega),
                imag(pole.omega),
                pole.residual,
                pole.tail,
                pole.gauss,
                ref.quadrature_shift,
                ref.path_shift,
                real(pole.E),
                imag(pole.E),
                species.name,
                real(moment.chi),
                imag(moment.chi),
                real(moment.dn),
                imag(moment.dn),
                real(moment.xi),
                imag(moment.xi),
                real(moment.u),
                imag(moment.u),
            ) for ref in ordered for
            (direction, pole) in ((1, ref.forward), (-1, ref.backward)) for
            (species, moment) in zip(ref.plasma, pole.moments)
        ),
    )
end

function _eskd_metric!(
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
            id = _ESKD_ID,
            category = "production_dispersion",
            reference_kind = "independent_kinetic_dispersion",
            reference = _ESKD_REFERENCE_NAME,
            metric = "$(label)_$(metric)",
            measured,
            expected,
            error_kind = kind,
            error,
            tolerance,
            # Relative to the case artifact directory: <run directory>/<file>.
            artifact = joinpath(basename(dirname(artifact)), basename(artifact)),
            notes = note,
        ),
    )
    return nothing
end

function _eskd_measure!(metrics, label, profile, history, fit, reference, path)
    g = _ESKD_GATES
    family = getproperty(_ESKD_FAMILY_GATES, profile.family)
    f, c = fit.fine_fit, fit.coarse_fit
    pole = profile.direction == 1 ? reference.forward : reference.backward
    wref, gref = real(pole.omega), imag(pole.omega)
    heldout = _eskd_heldout(fit, history, reference.k)
    recurrence = _eskd_recurrence(history, reference.k, f.omega)
    recurrence_ratio = profile.window_stop / recurrence.time
    relative(name, measured, expected, tolerance) = _eskd_metric!(
        metrics,
        label,
        name,
        measured,
        expected,
        abs(measured - expected) / abs(expected),
        tolerance,
        path;
        kind = "relative",
    )
    relative("frequency", f.omega, wref, family.frequency_relative)
    relative("gamma", f.gamma, gref, family.damping_relative)
    signed = Int(profile.direction * f.omega > 0 && f.gamma < 0)
    _eskd_metric!(metrics, label, "signed_damped_branch", signed, 1, 1 - signed, 0, path)
    for (name, observed, limit) in (
        ("periods", f.periods, g.periods),
        ("signal_floor", heldout.signal_floor, g.signal_floor),
    )
        _eskd_metric!(
            metrics,
            label,
            name,
            observed,
            limit,
            max(0.0, limit - observed),
            0,
            path;
            kind = "minimum",
        )
    end
    for (name, observed, limit, kind) in (
        ("phase_rms", f.phase_rms, g.phase_rms, "absolute"),
        ("logamp_rms", f.logamp_rms, g.logamp_rms, "absolute"),
        (
            "half_window_omega",
            f.omega_window_difference / abs(wref),
            g.half_window_omega,
            "relative",
        ),
        (
            "half_window_gamma",
            f.gamma_window_difference / abs(gref),
            g.half_window_gamma,
            "relative",
        ),
        ("cadence_omega", abs(f.omega - c.omega) / abs(wref), g.cadence, "relative"),
        ("cadence_gamma", abs(f.gamma - c.gamma) / abs(wref), g.cadence, "relative"),
        ("coarse_phase_step", fit.max_phase_step, g.coarse_phase_step, "absolute"),
        ("second_harmonic", heldout.harmonic, g.harmonic, "relative"),
        ("recurrence_window", recurrence_ratio, g.recurrence, "relative"),
    )
        _eskd_metric!(metrics, label, name, observed, 0, observed, limit, path; kind)
    end
    _eskd_metric!(
        metrics,
        label,
        "poisson_gauss_identity",
        heldout.gauss,
        0,
        heldout.gauss,
        g.normalized_gauss,
        path;
        kind = "relative",
        note = "Solver-consistency check only: E is the spectral Poisson solve of the published ne, so the defect is roundoff and not held-out physics evidence",
    )
    return (;
        label,
        family = string(profile.family),
        profile.mode,
        profile.ion_mass,
        profile.temperature_ratio,
        profile.direction,
        refinement = string(profile.refinement),
        profile.seed,
        profile.n,
        profile.dt,
        profile.ppc,
        profile.amplitude,
        profile.duration,
        profile.window_start,
        profile.window_stop,
        omega = f.omega,
        gamma = f.gamma,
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
        f.periods,
        f.samples,
        fit.max_phase_step,
        heldout...,
        recurrence.resonant_speed,
        resonant_spacing = recurrence.spacing,
        recurrence_time = recurrence.time,
        recurrence_ratio,
        history.particles,
    )
end

function _eskd_write_fits(path, profiles, data)
    rows = [data[_eskd_data_key(p)] for p in profiles if haskey(data, _eskd_data_key(p))]
    isempty(rows) && return nothing
    _write_csv(path, keys(first(rows)), (values(row) for row in rows))
    return nothing
end

function _eskd_uncertainty!(metrics, data, references, path)
    g = _ESKD_GATES
    for key in sort(collect(keys(references))), direction in (-1, 1)
        reference = references[key]
        pole = direction == 1 ? reference.forward : reference.backward
        scale = abs(real(pole.omega))
        label = _eskd_branch_label(key[1], key[2], key[3], direction)
        baseline =
            [get(data, (key..., direction, :baseline, seed), nothing) for seed in _ESKD_SEEDS]
        available = Int(all(!isnothing, baseline))
        _eskd_metric!(
            metrics,
            label,
            "seed_ensemble_available",
            available,
            1,
            1 - available,
            0,
            path,
        )
        if isone(available)
            for (field, limit) in ((:omega, g.seed_omega_span), (:gamma, g.seed_gamma_span))
                low, high = extrema(getproperty(row, field) for row in baseline)
                _eskd_metric!(
                    metrics,
                    label,
                    "seed_span_$(field)",
                    high - low,
                    0,
                    (high - low) / scale,
                    limit,
                    path;
                    kind = "relative",
                    note = "Range across three quiet-load seeds over |omega_r reference|",
                )
            end
        end
        original = first(baseline)
        for refinement in _ESKD_REFINEMENTS[2:end]
            trial = get(data, (key..., direction, refinement, first(_ESKD_SEEDS)), nothing)
            prefix = "$(label)_$(refinement)"
            pair = Int(original !== nothing && trial !== nothing)
            _eskd_metric!(metrics, prefix, "paired_fit_available", pair, 1, 1 - pair, 0, path)
            isone(pair) || continue
            for (field, limit) in ((:omega, g.refinement_omega), (:gamma, g.refinement_gamma))
                change = getproperty(trial, field) - getproperty(original, field)
                _eskd_metric!(
                    metrics,
                    prefix,
                    "paired_change_$(field)",
                    change,
                    0,
                    abs(change) / scale,
                    limit,
                    path;
                    kind = "relative",
                    note = "Refinement minus baseline at the same seed over |omega_r reference|",
                )
            end
        end
    end
    return nothing
end

# Electron Landau damping scales with sqrt(m_e/M): the measured seed-mean
# gamma/|omega| ordering between the two ion masses must match the reference.
function _eskd_trend!(metrics, data, references, path)
    light, heavy = _ESKD_ION_MASSES
    key(mass) = (:ion_acoustic, _ESKD_ACOUSTIC_MODE, mass, _ESKD_TEMPERATURE_RATIO)
    for direction in (-1, 1)
        label = _eskd_branch_label(:ion_acoustic, _ESKD_ACOUSTIC_MODE, light, direction)
        label *= "_vs_M$(round(Int, heavy))"
        rows(mass) =
            [get(data, (key(mass)..., direction, :baseline, s), nothing) for s in _ESKD_SEEDS]
        a, b = rows(light), rows(heavy)
        available = Int(all(!isnothing, a) && all(!isnothing, b))
        _eskd_metric!(metrics, label, "trend_available", available, 1, 1 - available, 0, path)
        isone(available) || continue
        measured(set) = sum(row.gamma / abs(row.omega) for row in set) / length(set)
        function expected(mass)
            pole = direction == 1 ? references[key(mass)].forward : references[key(mass)].backward
            return imag(pole.omega) / abs(real(pole.omega))
        end
        measured_difference = measured(a) - measured(b)
        reference_difference = expected(light) - expected(heavy)
        agree = Int(
            !iszero(reference_difference) &&
            sign(measured_difference) == sign(reference_difference),
        )
        _eskd_metric!(
            metrics,
            label,
            "mass_ratio_damping_trend",
            measured_difference,
            reference_difference,
            1 - agree,
            0,
            path;
            note = "Seed-mean gamma/|omega| difference between ion masses; only its sign is gated",
        )
    end
    return nothing
end

function _eskd_reference_summary(reference)
    return Dict{String,Any}(
        "k" => reference.k,
        "omega_real" => real(reference.forward.omega),
        "omega_imag" => imag(reference.forward.omega),
        "quadrature_shift" => reference.quadrature_shift,
        "path_shift" => reference.path_shift,
        "forward_residual" => reference.forward.residual,
        "backward_residual" => reference.backward.residual,
        "tail_bound" => max(reference.forward.tail, reference.backward.tail),
    )
end

_eskd_latest_run_path(root) = joinpath(root, "$(_ESKD_ID)_latest_run.txt")

# Name the run directory of the latest attempt that reached pass or fail. The
# pointer is staged and renamed so a reader never sees a partial name.
function _eskd_record_latest_run(root, dir)
    pointer = _eskd_latest_run_path(root)
    staged = pointer * ".partial"
    write(staged, basename(dir) * "\n")
    mv(staged, pointer; force = true)
    return pointer
end

function _eskd_case(artifact_dir::AbstractString, profiles)
    root = abspath(artifact_dir)
    mkpath(root)
    # Every attempt, including one after a failure, writes into its own new
    # subdirectory, so evidence is never reused or overwritten. The shared
    # runners delete top-level *.csv and *.pdf files of the case directory
    # before each run; they do not descend into this subdirectory.
    stamp = Dates.format(now(UTC), dateformat"yyyymmddTHHMMSS")
    dir = mktempdir(root; prefix = "run_$(stamp)_", cleanup = false)
    receipt_path = joinpath(dir, "$(_ESKD_ID)_provenance.toml")
    receipt = _eskd_receipt(profiles)
    _eskd_write_receipt(receipt_path, receipt)
    metrics = ValidationResult[]
    data = Dict{Tuple{Symbol,Int,Float64,Float64,Int,Symbol,Int},NamedTuple}()
    fits_path = joinpath(dir, "$(_ESKD_ID)_fits.csv")
    try
        references = Dict{Tuple{Symbol,Int,Float64,Float64},Any}()
        for p in profiles
            key = _eskd_plasma_key(p)
            haskey(references, key) && continue
            reference = _eskd_reference(
                p.family,
                p.mode;
                ion_mass = p.ion_mass,
                temperature_ratio = p.temperature_ratio,
            )
            references[key] = reference
            label = _eskd_plasma_label(p.family, p.mode, p.ion_mass)
            receipt["references"][label] = _eskd_reference_summary(reference)
        end
        _eskd_write_references(dir, references)
        _eskd_write_receipt(receipt_path, receipt)
        for profile in profiles
            label = _eskd_label(profile)
            receipt["active_profile"] = label
            _eskd_write_receipt(receipt_path, receipt)
            reference = references[_eskd_plasma_key(profile)]
            path = joinpath(dir, "$(_ESKD_ID)_$(label).csv")
            history = _eskd_history(path, profile, reference)
            fit = try
                _eskd_fit(history, profile)
            catch err
                err isa ArgumentError || rethrow()
                message = sprint(showerror, err)
                receipt["fit_failures"][label] = message
                _eskd_metric!(metrics, label, "fit_available", 0, 1, 1, 0, path; note = message)
                nothing
            end
            if fit !== nothing
                data[_eskd_data_key(profile)] =
                    _eskd_measure!(metrics, label, profile, history, fit, reference, path)
                _eskd_write_fits(fits_path, profiles, data)
            end
            push!(receipt["completed_profiles"], label)
            _eskd_write_receipt(receipt_path, receipt)
        end
        _eskd_uncertainty!(metrics, data, references, fits_path)
        _eskd_trend!(metrics, data, references, fits_path)
        _eskd_source_hashes() == receipt["source_sha256"] ||
            error("kinetic damping validation source changed during the run")
        delete!(receipt, "active_profile")
        receipt["metric_count"] = length(metrics)
        receipt["status"] = all(m -> m.status == "pass", metrics) ? "pass" : "fail"
        _eskd_write_receipt(receipt_path, receipt)
    catch err
        # Preserve partial raw data and the cause; this boundary never hides failure.
        receipt["status"] = "error"
        receipt["failure_type"] = string(typeof(err))
        receipt["failure_cause"] = sprint(showerror, err)
        _eskd_write_receipt(receipt_path, receipt)
        rethrow()
    end
    _eskd_record_latest_run(root, dir)
    return metrics
end

case_37_production_electrostatic_kinetic_damping(artifact_dir::AbstractString) =
    _eskd_case(artifact_dir, _eskd_profiles())

VALIDATION_CASE = ValidationCase(
    id = "37_production_electrostatic_kinetic_damping",
    default = false,
    description = "Production Langmuir Landau and mobile-ion ion-acoustic damping histories against an independent kinetic dispersion root.",
    runner = case_37_production_electrostatic_kinetic_damping,
)
if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
