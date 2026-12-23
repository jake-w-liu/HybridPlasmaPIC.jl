module ElectrostaticKineticReferenceTests
using HybridPlasmaPIC, LinearAlgebra, Random, Test
const CASE = joinpath(@__DIR__, "..", "37_production_electrostatic_kinetic_damping")
include(joinpath(@__DIR__, "..", "mode_history.jl"))
include(joinpath(CASE, "reference.jl"))
include(joinpath(CASE, "history.jl"))

const RULES = map(setting -> _eskd_rule(setting...), _ESKD_RULES)
const HIGH = last(RULES)

# Independent entire power series (call at BigFloat precision 256):
# Z(zeta) = i*sqrt(pi)*exp(-zeta^2) - 2*zeta*sum_n (-2*zeta^2)^n/(2n+1)!!.
function plasma_z(zeta::Complex{BigFloat})
    z2 = zeta^2
    term = one(Complex{BigFloat})
    total = term
    n = 0
    while abs(term) > 1e-60 * max(1, abs(total))
        n += 1
        n <= 4000 || error("plasma dispersion series did not converge")
        term *= -2 * z2 / (2n + 1)
        total += term
    end
    exponential = exp(-real(z2)) * complex(cos(imag(z2)), -sin(imag(z2)))
    return im * sqrt(big(pi)) * exponential - 2 * zeta * total
end

function series_response(omega, k, speed)
    zeta = Complex{BigFloat}(omega) / (sqrt(BigFloat(2)) * BigFloat(k) * BigFloat(speed))
    Z = plasma_z(zeta)
    return (; zeta, Z, W = 1 + zeta * Z)
end

function check_reference(ref)
    forward, backward = ref.forward, ref.backward
    @test ref.quadrature_shift <= 5e-10
    @test imag(forward.omega) < 0 < real(forward.omega)
    @test backward.omega == -conj(forward.omega)
    for pole in (forward, backward)
        @test pole.residual <= 1e-9
        @test pole.tail <= 1e-13
        @test pole.projection <= 1e-9
        @test isapprox(pole.moments[ref.reference_species].dn, 1; atol = 1e-12)
    end
    setprecision(BigFloat, 256) do
        D = one(Complex{BigFloat})
        for species in ref.plasma
            response = series_response(forward.omega, ref.k, species.speed)
            D += species.plasma2 / (ref.k * species.speed)^2 * response.W
        end
        @test abs(ComplexF64(D)) <= 1e-9 * forward.scale
    end
    # The load of each direction excites its own root and not that of the other one.
    for (pole, other) in ((forward, backward), (backward, forward))
        own, silent = (numerator_series(ref, pole, root.omega) for root in (pole, other))
        @test silent <= 1e-9 * own
    end
    return nothing
end

# |sum_s q_s*integral (dn_s + u_s*v/v_s^2)*f_s/(omega - k*v) dv| from the series of Z.
function numerator_series(ref, pole, omega)
    return setprecision(BigFloat, 256) do
        total = sum(zip(ref.plasma, pole.moments)) do (species, moment)
            response = series_response(omega, ref.k, species.speed)
            a = ref.k * species.speed
            density = -moment.dn * response.Z / (sqrt(big(2)) * a)
            species.charge * (density - moment.u / species.speed * response.W / a)
        end
        return Float64(abs(total))
    end
end

@testset "Quadrature susceptibility matches an independent plasma dispersion series" begin
    # Damped, growing and negative-frequency points, and a slow species.
    cases = (
        (0.5, 1.0, 1.4 - 0.15im),
        (0.5, 1.0, 0.7 + 0.2im),
        (0.5, 1.0, -1.2 - 0.1im),
        (0.3, 0.2, 0.13 - 0.02im),
    )
    setprecision(BigFloat, 256) do
        for (k, speed, omega) in cases
            species = _eskd_species("probe", -1, 1, 1, speed)
            a = k * speed
            series = series_response(omega, k, speed)
            @test abs(series.zeta) <= 3
            @test -0.3 <= imag(omega) <= 0.2
            W = ComplexF64(series.W)
            factor = species.plasma2 / a^2
            # d(1 + zeta*Z)/domega = (Z + zeta*Z')/(sqrt(2)*a), Z' = -2*(1 + zeta*Z).
            derivative = (series.Z - 2 * series.zeta * series.W) / (sqrt(BigFloat(2)) * a)
            dchi = factor * ComplexF64(derivative)
            for rule in RULES
                response = _eskd_response(species, k, omega, rule)
                @test abs(1 + im * omega * response.G - W) <= 1e-11
                # Z'(zeta) = 2i*(k*v)^2*G'(omega) by the time-integral representation.
                @test abs(2im * a^2 * response.dG + 2W) <= 1e-11
                @test abs(response.chi - factor * W) <= 1e-11 * factor
                @test abs(response.dchi - dchi) <= 1e-10 * max(1, abs(dchi))
            end
        end
    end
end

@testset "Cold susceptibility limit" begin
    omega = 1.1 + 0.2im
    k = 0.5
    species = _eskd_species("cold", 1, 1, 1, 0.1 / k)
    response = _eskd_response(species, k, omega, HIGH)
    x = (k * species.speed)^2 / omega^2
    normalized = response.chi * omega^2 / species.plasma2
    # chi -> -omega_p^2/omega^2 * (1 + 3x + 15x^2 + ...), x = (k*v/omega)^2.
    @test abs(normalized + 1) <= 4abs(x)
    @test abs(normalized + 1 + 3x) <= 40abs2(x)
end

@testset "Weakly damped Langmuir asymptote" begin
    k = _ESKD_LANGMUIR_START
    roots = map(rule -> last(_eskd_langmuir_path(k, rule)).omega, RULES)
    omega = last(roots)
    @test abs(omega - first(roots)) <= 5e-10 * abs(omega)
    @test abs(real(omega)^2 - (1 + 3k^2)) <= 15k^4
    asymptote = -sqrt(pi / 8) * k^-3 * exp(-1 / (2k^2) - 3 / 2)
    @test imag(omega) < 0
    @test abs(imag(omega) - asymptote) <= 0.3 * abs(asymptote)
end

@testset "Mirror symmetry and production branch roots" begin
    # Frequencies stay within a few thermal transit rates of each species set.
    # One damped and one growing frequency per species set.
    cases = (
        (_eskd_plasma(:langmuir, 0, 0), (1.3 - 0.1im, 0.9 + 0.05im)),
        (_eskd_plasma(:ion_acoustic, 25.0, 0.1), (0.07 - 0.005im, 0.05 + 0.01im)),
    )
    k = 0.5
    for (plasma, frequencies) in cases, omega in frequencies
        forward = _eskd_dispersion(plasma, k, omega, HIGH)
        backward = _eskd_dispersion(plasma, k, -conj(omega), HIGH)
        # D(-conj(omega)) = conj(D(omega)), so D'(-conj(omega)) = -conj(D'(omega)).
        @test abs(backward.D - conj(forward.D)) <= 1e-12 * forward.scale
        @test abs(backward.dD + conj(forward.dD)) <= 1e-12 * max(1, abs(forward.dD))
    end
    for mode in _ESKD_LANGMUIR_MODES
        ref = _eskd_reference(:langmuir, mode)
        check_reference(ref)
        @test 0.8 < real(ref.forward.omega) < 2
        @test length(ref.plasma) == 1
    end
    acoustic = Dict(
        mass => _eskd_reference(
            :ion_acoustic,
            _ESKD_ACOUSTIC_MODE;
            ion_mass = mass,
            temperature_ratio = _ESKD_TEMPERATURE_RATIO,
        ) for mass in _ESKD_ION_MASSES
    )
    for (mass, ref) in acoustic
        check_reference(ref)
        fluid = ref.k * sqrt((1 + 3 * _ESKD_TEMPERATURE_RATIO) / mass) / sqrt(1 + ref.k^2)
        @test abs(real(ref.forward.omega) / fluid - 1) <= 0.2
    end
    # Electron Landau damping scales with sqrt(m_e/M) at fixed Ti/Te.
    ratio(ref) = imag(ref.forward.omega) / real(ref.forward.omega)
    light, heavy = _ESKD_ION_MASSES
    @test ratio(acoustic[light]) < ratio(acoustic[heavy]) < 0
    @test_throws ArgumentError _eskd_reference(:langmuir, 1)
    @test_throws ArgumentError _eskd_reference(:langmuir, 4; ion_mass = 25.0)
    @test_throws ArgumentError _eskd_reference(:ion_acoustic, 3; ion_mass = 25.0)
    @test_throws ArgumentError _eskd_reference(:beam, 3)
end

@testset "Frozen production profile matrix" begin
    profiles = _eskd_profiles()
    @test length(profiles) == 56
    @test allunique(_eskd_label.(profiles))
    @test count(p -> p.refinement === :baseline, profiles) == 24
    for p in profiles
        clock = _eskd_clock(p)
        @test clock.steps * p.dt == p.duration
        @test 0 < 2 * p.mode < p.n / 2
        k = _eskd_k(p.mode)
        transit =
            p.family === :langmuir ? 2.4 / k : 3 / (k * sqrt(p.temperature_ratio / p.ion_mass))
        @test p.window_start >= (1 - 1e-12) * transit
    end
end

@testset "Beams of a quiet Maxwellian and initial Gauss" begin
    beams = _eskd_beams(MersenneTwister(37101), 64)
    # The moments of a Maxwellian on a uniform lattice, up to the density beyond the last beam.
    for (power, moment) in ((0, 1), (1, 0), (2, 1), (3, 0), (4, 3))
        @test isapprox(sum(beams.weights .* beams.speeds .^ power), moment; atol = 1e-7)
    end
    @test all(x -> isapprox(x, beams.spacing; rtol = 1e-12), diff(beams.speeds))
    @test all(x -> 0 <= x < 1, beams.offsets)
    @test beams == _eskd_beams(MersenneTwister(37101), 64)
    @test beams != _eskd_beams(MersenneTwister(37103), 64)
    @test_throws ArgumentError _eskd_beams(MersenneTwister(1), 8)

    reference = _eskd_reference(
        :ion_acoustic,
        _ESKD_ACOUSTIC_MODE;
        ion_mass = 25.0,
        temperature_ratio = _ESKD_TEMPERATURE_RATIO,
    )
    template = (;
        family = :ion_acoustic,
        mode = _ESKD_ACOUSTIC_MODE,
        ion_mass = 25.0,
        temperature_ratio = _ESKD_TEMPERATURE_RATIO,
        direction = 1,
        refinement = :baseline,
        seed = 37101,
        n = 16,
        dt = 1 / 8,
        beams = 32,
        ion_beams = 24,
        amplitude = 0.01,
        duration = 8.0,
        window_start = 0.0,
        window_stop = 8.0,
        dense_cadence = 1.0,
        coarse_cadence = 1.0,
    )
    k = reference.k
    # The quiet load and the seeded mode in each propagation direction.
    for (amplitude, direction) in ((0.0, 1), (0.01, 1), (0.01, -1))
        profile = merge(template, (; amplitude, direction))
        setup = _eskd_initialize(profile, reference)
        n, L, rng = profile.n, setup.grid.L[1], MersenneTwister(profile.seed)
        @test length(setup.species) == 2
        for (particles, kind, moment, count) in
            zip(setup.species, reference.plasma, setup.pole.moments, (32, 24))
            beams = _eskd_beams(rng, count)
            @test nparticles(particles) == n * count
            @test particles.q == kind.charge && particles.m == kind.mass
            @test sum(particles.weight) ≈ kind.density * L
            @test all(c -> all(iszero, particles.v[c]), 2:3)
            home = vec([(i - 1 + offset) * L / n for i = 1:n, offset in beams.offsets])
            speeds = repeat(kind.speed .* beams.speeds; inner = n)
            wave(z) = real.(amplitude * z .* cis.(k .* home))
            @test maximum(abs, particles.v[1] .- speeds .- wave(moment.u)) <= 1e-14
            shift = particles.x[1] .- home .- wave(moment.xi)
            @test maximum(x -> abs(rem(x, L, RoundNearest)), shift) <= 1e-13
        end
        snapshot = _eskd_snapshot(setup.es, profile.mode, 0.0)
        @test abs(im * k * snapshot.c - snapshot.rho) <= 1e-12
        @test iszero(amplitude) ? abs(snapshot.rho) <= 1e-14 : abs(snapshot.rho) > 1e-6
        @test abs(electrostatic_diagnostics(setup.es, setup.species).net_charge) <= 128eps() * L
        @test all(component -> all(isfinite, component), setup.es.E)
    end
    @test_throws ArgumentError _eskd_initialize(merge(template, (; direction = 0)), reference)
    @test_throws ArgumentError _eskd_initialize(merge(template, (; ion_beams = 15)), reference)
    @test_throws ArgumentError _eskd_initialize(merge(template, (; ion_mass = 100.0)), reference)
    @test_throws ArgumentError _eskd_initialize(merge(template, (; amplitude = NaN)), reference)
    @test_throws ArgumentError _eskd_clock(merge(template, (; dt = 0.3)))
    @test_throws ArgumentError _eskd_clock(merge(template, (; window_stop = 7.5)))

    langmuir = _eskd_reference(:langmuir, 4)
    profile =
        merge(template, (; family = :langmuir, mode = 4, ion_mass = 0.0, temperature_ratio = 0.0))
    setup = _eskd_initialize(profile, langmuir)
    @test length(setup.species) == 1
    net = electrostatic_diagnostics(setup.es, setup.species).net_charge
    @test abs(net) <= 64eps() * 2 * _ESKD_BOX_LENGTH
    snapshot = _eskd_snapshot(setup.es, profile.mode, 0.0)
    @test abs(im * langmuir.k * snapshot.c - snapshot.rho) <= 1e-12
    @test abs(snapshot.rho) > 0
end

@testset "Window extraction, held-out observables and recurrence on exact data" begin
    k = _eskd_k(4)
    omega = 1.3 - 0.07im
    profile = (;
        dt = 1 / 16,
        duration = 32.0,
        dense_cadence = 1 / 8,
        coarse_cadence = 1 / 2,
        window_start = 6.0,
        window_stop = 22.0,
    )
    snapshots = _ESKD_Snapshot[]
    for step = 0:256
        t = step / 8
        c = 0.01 * exp(-im * omega * t)
        push!(snapshots, _ESKD_Snapshot((t, c, im * k * c, 1e-4 * c^2)))
    end
    history = (; snapshots, field_amplitude = 0.01)
    fit = _eskd_fit(history, profile)
    @test length(fit.fine) == 129
    @test first(fit.fine).t == 6.0 && last(fit.fine).t == 22.0
    for result in (fit.fine_fit, fit.coarse_fit)
        @test isapprox(result.omega, real(omega); rtol = 1e-10)
        @test isapprox(result.gamma, imag(omega); rtol = 1e-10)
    end
    @test isapprox(fit.max_phase_step, real(omega) / 2; rtol = 1e-12)
    heldout = _eskd_heldout(fit, history, k)
    @test heldout.gauss == 0
    @test isapprox(heldout.signal_floor, exp(imag(omega) * 22); rtol = 1e-12)
    rms = sqrt(sum(s -> abs2(s.c), fit.fine) / length(fit.fine))
    @test heldout.harmonic ≈ 1e-4 * maximum(s -> abs2(s.c), fit.fine) / rms
    @test_throws ErrorException _eskd_fit((; snapshots = snapshots[1:100]), profile)

    # The lattice of the second species is the widest.
    @test _eskd_recurrence_time((; spacings = [0.01, 0.02]), 0.5) ≈ 2pi / (0.5 * 0.02)
end

end

module ElectrostaticKineticCaseTests
using Test, TOML
include(joinpath(@__DIR__, "..", "37_production_electrostatic_kinetic_damping", "run.jl"))

const RECEIPT = "$(_ESKD_ID)_provenance.toml"
run_dirs(root) = filter(isdir, readdir(root; join = true))
file_hash(path) = bytes2hex(sha256(read(path)))

@testset "Case 37 run directories, receipts and visible failures" begin
    template = first(_eskd_profiles())
    @test template.family === :langmuir && template.mode == 4 && template.direction == -1
    mktempdir() do root
        # dt = 0.3 does not divide the frozen clock, so the first profile fails.
        bad = merge(template, (; dt = 0.3))
        @test_throws ArgumentError _eskd_case(root, [bad])
        first_run = only(run_dirs(root))
        receipt_path = joinpath(first_run, RECEIPT)
        receipt = TOML.parsefile(receipt_path)
        @test receipt["status"] == "error"
        @test receipt["failure_type"] == "ArgumentError"
        @test !isempty(receipt["failure_cause"])
        @test receipt["active_profile"] == _eskd_label(bad)
        @test isempty(receipt["completed_profiles"])
        for name in ("$(_ESKD_ID)_continuation.csv", "$(_ESKD_ID)_poles.csv")
            @test receipt["artifact_sha256"][name] == file_hash(joinpath(first_run, name))
        end
        @test !ispath(_validation_attempt_pointer(root, _ESKD_ID))
        before = read(receipt_path)
        # The shared runners' cleanup must not reach the run evidence.
        _clean_generated_artifacts!(root)
        @test isfile(joinpath(first_run, "$(_ESKD_ID)_poles.csv"))
        @test_throws ArgumentError _eskd_case(root, [bad])
        @test length(run_dirs(root)) == 2
        @test read(receipt_path) == before
    end

    mktempdir() do root
        tiny = merge(
            template,
            (; n = 32, beams = 64, duration = 8.0, window_start = 2.0, window_stop = 6.0),
        )
        label = _eskd_label(tiny)
        metrics = _eskd_case(root, [tiny])
        run_dir = only(run_dirs(root))
        @test strip(read(_validation_attempt_pointer(root, _ESKD_ID), String)) == basename(run_dir)
        receipt = TOML.parsefile(joinpath(run_dir, RECEIPT))
        # One profile cannot form a seed ensemble, refinement pairs or the mass trend.
        @test receipt["status"] == "fail"
        @test receipt["completed_profiles"] == [label]
        @test !haskey(receipt, "active_profile")
        @test receipt["metric_count"] == length(metrics)
        @test any(
            m -> m.metric == "langmuir_m4_sign-1_seed_ensemble_available" && m.status == "fail",
            metrics,
        )
        @test all(m -> dirname(m.artifact) == basename(run_dir), metrics)
        raw = joinpath(run_dir, "$(_ESKD_ID)_$(label).csv")
        @test countlines(raw) == 1 + 65
        @test receipt["artifact_sha256"][basename(raw)] == file_hash(raw)
        fits = joinpath(run_dir, "$(_ESKD_ID)_fits.csv")
        if haskey(receipt["fit_failures"], label)
            @test !ispath(fits)
            @test any(m -> m.metric == "$(label)_fit_available" && m.status == "fail", metrics)
        else
            @test countlines(fits) == 2
            @test receipt["artifact_sha256"][basename(fits)] == file_hash(fits)
            @test any(
                m -> m.metric == "$(label)_poisson_gauss_identity" && m.status == "pass",
                metrics,
            )
        end
    end
end
end
