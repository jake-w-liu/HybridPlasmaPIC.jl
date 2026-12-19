#!/usr/bin/env julia
# This opt-in comparison uses the same production histories and admission gates
# as case 39. No fitted value is used to initialize or select an NHDS root.
include("run.jl")
if !isdefined(@__MODULE__, :ReferenceProvenance)
    include(joinpath(@__DIR__, "..", "reference_provenance.jl"))
end

const _MWH_ANGLES = (0.1, 0.05, 0.025)
const _MWH_NHDS_LIMITS = (
    determinant = 1e-6,
    circular = 1e-3,
    longitudinal = 0.05,
    angular_shift = 1e-6,
    parallel_difference = 1e-5,
)

function _mwh_deck(attempt, mass)
    electron, ion = _mwh_plasma(mass)
    di = _MWH_C / sqrt(_mwh_plasma2(ion))
    k = _MWH_K * di
    gyro = _mwh_gyro(ion)
    va_c = di * gyro / _MWH_C
    # epsilon0 = 1 here, so magnetic pressure is (c B₀)^2/2.
    beta(s) = 2 * s.n * s.m * (s.sigma / (_MWH_GUIDE * _MWH_C))^2
    # The cold branch identifies the polarization. A small downward displacement
    # starts the complex secant iteration on the damped side of the real axis.
    seed = complex(_mwh_cold(mass), -1e-3) / gyro
    deck = "mass$mass.in"
    angles = "mass$mass.dat"
    open(joinpath(attempt, angles), "w") do io
        for angle in _MWH_ANGLES
            println(io, k, " ", angle)
        end
    end
    write(
        joinpath(attempt, deck),
        """
        &species
          numspec=2
        /
        &parameters
          initial_guess=($(real(seed)),$(imag(seed)))
          det_D_threshold=$(_MWH_NHDS_LIMITS.determinant)
          output_warning=T
          kth_file=T, kth_filename='$angles', ksteps=$(length(_MWH_ANGLES))
          charge=1,-1
          density=1,1
          mass=1,$(electron.m / ion.m)
          alpha=1,1
          beta=$(beta(ion)),$(beta(electron))
          vdrift=0,0
          vAc=$va_c
          output_mom=F, output_EB=F, output_df=F
        /
        """,
    )
    return (; deck, k, gyro)
end

function _mwh_nhds_root(file, k, gyro)
    lines = filter(line -> !isempty(line) && !startswith(line, "#"), strip.(readlines(file)))
    length(lines) == length(_MWH_ANGLES) || error("incomplete NHDS angular scan in $file")
    limits = _MWH_NHDS_LIMITS
    poles = map(lines, collect(_MWH_ANGLES)) do line, theta
        row = parse.(Float64, split(line))
        length(row) == 12 && all(isfinite, row) || error("invalid NHDS wave row in $file")
        # NHDS uses its own rounded pi constant for the two wavevector components.
        row[1] ≈ k && row[2] == theta && row[3] ≈ k * sind(theta) && row[4] ≈ k * cosd(theta) ||
            error("NHDS wavevector mismatch in $file")
        pole = complex(row[5], row[6]) * gyro
        _mwh_inside(pole) && imag(pole) < 0 || error("wrong NHDS whistler branch in $file")
        # Cyclically permuting the guide from +x to +z maps F₊ to Fx+i*Fy.
        abs(complex(row[7], row[8]) + im) <= limits.circular &&
            abs(complex(row[9], row[10])) <= limits.longitudinal ||
            error("NHDS polarization mismatch in $file")
        0 <= row[12] <= limits.determinant || error("NHDS determinant too large in $file")
        return pole
    end
    # The warm tensor contains 1/kperp². At fixed |k| a gyrotropic branch is
    # even in the tilt, so remove the quadratic term with two successive pairs.
    coarse = (4 * poles[2] - poles[1]) / 3
    fine = (4 * poles[3] - poles[2]) / 3
    _mwh_inside(fine) && imag(fine) < 0 || error("invalid NHDS parallel limit in $file")
    return (; omega = real(fine), gamma = imag(fine), angular_shift = abs(fine - coarse))
end

function _mwh_nhds!(root, attempt, provenance, metrics, fits, references)
    provenance["nhds_angles_deg"] = collect(_MWH_ANGLES)
    provenance["nhds_limits"] = Dict(string(k) => v for (k, v) in pairs(_MWH_NHDS_LIMITS))
    reference = ReferenceProvenance.ensure_reference("nhds")
    receipt = joinpath(attempt, "nhds_build.toml")
    cp(reference.provenance, receipt)
    record = TOML.parsefile(receipt)
    binary_path = joinpath("build", "src", "NHDS")
    executable = joinpath(dirname(reference.provenance), binary_path)
    digest = record["files"][binary_path]["sha256"]
    revision = record["identity"]["source"]["revision"]
    env = Dict{String,String}(record["identity"]["environment"])
    log = joinpath(attempt, "nhds.log")
    rows = NamedTuple[]
    for mass in _MWH_MASSES
        (; deck, k, gyro) = _mwh_deck(attempt, mass)
        ReferenceProvenance._digest(executable) == digest || error("changed NHDS executable")
        open(log, "a") do io
            ReferenceProvenance._run_logged(`$executable $deck`, attempt, env, io, log)
        end
        wave = joinpath(attempt, "output_$(deck)_wave.dat")
        pole = _mwh_nhds_root(wave, k, gyro)
        delta = abs(complex(pole.omega, pole.gamma) - references[mass].omega)
        push!(rows, (; mass, k_di = k, omega_i = gyro, pole..., parallel_difference = delta))
        _write_csv(joinpath(attempt, "nhds.csv"), keys(first(rows)), rows)
        function metric(name, got, want, limit; relative = false)
            difference = abs(got - want)
            push!(
                metrics,
                _result(;
                    id = _MWH_ID,
                    category = "production_dispersion",
                    reference_kind = "external_plasma_code",
                    reference = "NHDS $revision, parallel limit, mass ratio $mass",
                    metric = name,
                    measured = got,
                    expected = want,
                    error_kind = relative ? "relative" : "absolute",
                    error = relative ? difference / abs(want) : difference,
                    tolerance = limit,
                    artifact = relpath(wave, root),
                ),
            )
        end
        limits = _MWH_NHDS_LIMITS
        metric("mass$(mass)_nhds_angle", pole.angular_shift, 0, limits.angular_shift)
        metric("mass$(mass)_nhds_dielectric", delta, 0, limits.parallel_difference)
        for fit in fits
            fit.mass == mass || continue
            for (field, gate) in ((:omega, :frequency_relative), (:gamma, :damping_relative))
                metric(
                    "$(fit.label)_nhds_$field",
                    getproperty(fit, field),
                    getproperty(pole, field),
                    getproperty(_MWH_GATES, gate);
                    relative = true,
                )
            end
        end
    end
    ReferenceProvenance._digest(executable) == digest || error("changed NHDS executable")
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    options = _parse_single_artifact_args(
        ARGS;
        default_artifact_dir = joinpath(@__DIR__, "artifacts", "nhds"),
    )
    results = case_39_production_mobile_whistler(options.artifact_dir; crosscheck! = _mwh_nhds!)
    _print_results(results)
    exit(any(r -> r.status != "pass", results) ? 1 : 0)
end
