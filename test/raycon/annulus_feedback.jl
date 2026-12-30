# Rays that are traced again in every step through the profiles of the plasma that they heat.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../models/support/saved_states.jl")

# One electron species with the density of its ions in the field of C-Mod. The wave is resonant
# with deuterium on the magnetic axis. Every ion has a mass, a charge and a part of the density.
function setup(ions...; T = Float64, temperature = 3.0, shaping...)
    masses, charges, parts = first.(ions), map(ion -> ion[2], ions), last.(ions)
    count = length(ions) + 1
    prob = H.Raycon.RayconProblem(;
        eq = H.Raycon.cmod_parameters().eq,
        amass = [1 / 1836; masses...],
        acharge = [-1.0; charges...],
        n0 = [1e20; 1e20 .* parts...],
        na = fill(0.9, count),
        nb = fill(1.0, count),
        t0 = fill(temperature, count),
        ta = fill(0.9, count),
        tb = fill(1.0, count),
        freq = 60e6,
        kphi = -10.0,
    )
    # The unit of the density is the prescribed one on the sampled surface.
    base = H.Raycon.plasma_profiles(prob, 0.4)
    units = PlasmaUnits(base.n[1], 1.0, 2prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    di = inertial_length(units)
    shape = (R0 = 0.67 / di, r_inner = 0.04 / di, r_outer = 0.14 / di, elongation = 1.6)
    mesh = ToroidalAnnulusGrid((3, 5, 3); shape..., shaping..., T)
    direction = (s = 0.4, theta = 0.001, kr = -31.5 * di, kz = 0.0)
    launch = (; direction..., sigma_span = 8e-3, max_conversions = 0)
    # The model measures the temperature in this unit.
    return (; prob, units, mesh, launch, base)
end
const DEUTERIUM = (2.0, 1.0, 1.0)
const HALVES = fill((2.0, 1.0, 0.5), 2)
const SURFACE = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
const PAIRS = (2 => 1, 3 => 2)
const POWER = 1 / 4

# A source for the electrons, for one ion species, for one of several species or for all of them.
function electrons((; prob, units, mesh, launch); feedback = SURFACE, scale = 1, options...)
    feedback === nothing || (feedback = (; feedback..., deposition_scale = scale))
    selected = (; electron_species = 1, electron_power = POWER, feedback)
    return raycon_annulus_heating(mesh, units, prob; selected..., launch..., options...)
end
function ions((; prob, units, mesh, launch); feedback = SURFACE, scale = 1, options...)
    receiver = (ion_species = 2, population = 1, ion_power = POWER, deposition_scale = scale)
    selected = (; receiver..., feedback, launch...)
    return raycon_annulus_ion_heating(mesh, units, prob; selected..., options...)
end
one_of(case; pairs = PAIRS, options...) =
    ions(case; feedback = (; SURFACE..., ion_populations = pairs), options...)
function joint((; prob, units, mesh, launch); pairs = PAIRS, scale = 1, options...)
    feedback = (; SURFACE..., ion_populations = pairs)
    selected = (; ion_power = POWER, deposition_scale = scale, feedback)
    return raycon_annulus_ion_heating(mesh, units, prob, pairs; selected..., launch..., options...)
end

@testset "A sample is the average over the volume of a flux surface" begin
    # Linear weights reproduce the radius, so they must give its average over the Solovev
    # surface. The values come from a separate quadrature of the enclosed volume with mpmath,
    # and their sums over 64 points agree to 1e-14.
    shifted = (radial_shift = 1 / 16, vertical_shift = 1 / 8)
    for (shaping, average) in (
        ((;), 0.0890929191921823724),
        (shifted, 0.0903292951016078349),
        ((; shifted..., triangularity = 1 / 8), 0.0911041011266728807),
    )
        case = setup(DEUTERIUM; shaping...)
        for source in (electrons(case), ions(case))
            radius = sum(w * (5I[1] - 1) for (I, w) in only(source.projection)) / 100
            @test Float64(radius) ≈ average rtol = 1e-12
        end
    end
end

const PLAIN = setup(DEUTERIUM)
# The temperature in keV of a pressure of one unit with the density one.
const KELVIN = ions(PLAIN).ray.temperature
const HEAT = PLAIN.base.T

@testset "The earlier launch search is confined to complete historical maps" begin
    prob = H.Raycon.cmod_parameters()
    sampled = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(sampled.n[1], sampled.T[1])]
    for deposition in (:midpoint, :resolved)
        heat = electrons((; PLAIN..., prob); theta = 2.0, sigma_span = 1e-5, deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_launch_replay => true)
        current = run()
        @test first(old) != first(current) && last(old) != last(current)
        replay(saved) = H._tah_rf_replay_map(run, saved, "launch mismatch", deposition)
        @test replay(old) == first(old)
        @test replay(current) == first(current)
        @test_throws "launch mismatch" replay((first(old), last(current)))
        @test !H.Raycon._legacy_launch_replay[]
    end
end

@testset "An outward launch can only replay its complete earlier map" begin
    prob = H.Raycon.cmod_parameters(; kphi = -30.0)
    sampled = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(sampled.n[1], sampled.T[1])]
    for deposition in (:midpoint, :resolved)
        launch = (; theta = 2.0, m = -2, sigma_span = 1e-5, deposition)
        heat = electrons((; PLAIN..., prob); launch...)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_branch_replay => true)
        @test !iszero(first(last(old)))
        @test_throws ArgumentError run()
        replay(saved) = H._tah_rf_replay_map(run, saved, "map mismatch", deposition)
        @test replay(old) == first(old)
        @test_throws "map mismatch" replay((first(old), reverse(last(old))))
        @test !H.Raycon._legacy_branch_replay[]
    end
end

@testset "A saved transmission uses the launch and damping rules of its own solver" begin
    prob = H.Raycon.cmod_parameters(; kphi = 1.0)
    sampled = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(sampled.n[1], sampled.T[1])]
    launch = (; s = 0.67, theta = 4.3, sigma_span = 0.0106828 + 0.001, max_conversions = 1)
    for deposition in (:midpoint, :resolved)
        heat = electrons((; PLAIN..., prob); launch..., deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        older = Base.ScopedValues.with(run, H.Raycon._legacy_branch_replay => true)
        previous = Base.ScopedValues.with(run, H.Raycon._legacy_transmission_replay => true)
        current = run()
        @test last(previous) != last(current)
        replay(saved) = H._tah_rf_replay_map(run, saved, "transmission mismatch", deposition)
        for saved in (current, previous, older)
            @test replay(saved) == first(saved)
        end
        @test_throws "transmission mismatch" replay((first(previous), reverse(last(previous))))
        @test !H.Raycon._legacy_transmission_replay[]
        @test run() == current
    end
end

@testset "Saved 3 by 3 conversions retain an entire power partition" begin
    base = H.Raycon.cmod_parameters(; model = :cld3x3, kphi = 1.0)
    fields = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :kphi, :model)
    prob = H.Raycon.RayconProblem(; (n => getfield(base, n) for n in fields)..., freq = 62e6)
    sampled = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(sampled.n[1], sampled.T[1])]
    W0 = [0.0 0.0; 0.0 -900.0] .* inertial_length(PLAIN.units)^2
    launch = (; s = 0.55, theta = 0.0, W0, sigma_span = 0.012, max_conversions = 1)
    for deposition in (:midpoint, :resolved)
        heat = electrons((; PLAIN..., prob); launch..., deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_midplane_replay => true)
        current = run()
        @test first(current) != first(old) && last(current) != last(old)
        replay(saved) = H._tah_rf_replay_map(run, saved, "conversion mismatch", deposition)
        @test replay(old) == first(old)
        @test replay(current) == first(current)
        @test_throws "conversion mismatch" replay((first(old), last(current)))
        @test !H.Raycon._legacy_midplane_replay[]
    end
end

@testset "A failed historical retrace can neither validate a map nor block its replay" begin
    saved = ([1, 2], (3, 4, 5))
    failed() = throw(H.Raycon._RayHessianError(0.1))
    before_split() = H.Raycon._legacy_split_replay[] ? saved : failed()
    @test H._tah_rf_replay_map(before_split, saved, "bad map", :resolved) == first(saved)
    @test_throws "bad map" H._tah_rf_replay_map(before_split, saved, "bad map", :midpoint)
    @test !H.Raycon._legacy_split_replay[]
    first_monitor() = H.Raycon._rounded_monitor_replay[] ? saved : failed()
    @test H._tah_rf_replay_map(first_monitor, saved, "bad map", :resolved) == first(saved)
    @test !H.Raycon._rounded_monitor_replay[]
    retrace() = H.Raycon._legacy_stix_replay[] ? saved : failed()
    @test H._tah_rf_replay_map(retrace, saved, "map mismatch") == first(saved)
    @test_throws "map mismatch" H._tah_rf_replay_map(failed, saved, "map mismatch")
    @test_throws "unexpected" H._tah_rf_replay_map(() -> error("unexpected"), saved, "map mismatch")
    @test !H.Raycon._legacy_stix_replay[]
end

@testset "Replay a split with the previous polarization convention" begin
    prob = H.Raycon.cmod_parameters(; model = :cld3x3)
    # Keep the wave powered through the crossing. With the usual warm
    # ions the electron map can be unchanged beyond this split.
    prob.t0 .= (1.1, 0.0, 0.0)
    base = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(base.n[1], base.T[1])]
    policy = H.Raycon._legacy_midplane_replay
    for deposition in (:midpoint, :resolved)
        launch = (; sigma_span = 0.02, max_conversions = 1, deposition)
        heat = electrons((; PLAIN..., prob); launch...)
        profile = H._tah_rf_profile_correction(heat.ray, prob, 1, samples)
        plasma = H.Raycon._with_electron_profile(prob, profile)
        trace() = H._tah_rf_run_trace(heat.ray, plasma)
        previous = only(Base.ScopedValues.with(trace, policy => true).conversions)
        current = only(trace().conversions)
        @test previous.conversion.saddle == current.conversion.saddle
        @test previous.conversion.eta2 != current.conversion.eta2
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, policy => true)
        new = run()
        @test first(old) != first(new) && last(old) != last(new)
        replay(saved) = H._tah_rf_replay_map(run, saved, "split mismatch", deposition)
        @test replay(old) == first(old)
        @test replay(new) == first(new)
        @test_throws "split mismatch" replay((first(old), last(new)))
        @test !policy[]
    end
end

@testset "Replay of the earlier equatorial conversion monitor" begin
    record = H._tah_rf_ray_record(H.Raycon.cmod_parameters())
    prob = H._tah_rf_ray_problem((; record..., freq = 62e6, kphi = 0.0))
    base = H.Raycon.plasma_profiles(prob, 0.4)
    samples = [(base.n[1], base.T[1])]
    front = [0.0 0.0; 0.0 -900.0] .* inertial_length(PLAIN.units)^2
    launch = (; s = 0.55, theta = 0.3, sigma_span = 0.012, max_conversions = 1, W0 = front)
    for deposition in (:midpoint, :resolved)
        heat = electrons((; PLAIN..., prob); launch..., deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_monitor_replay => true)
        current = run()
        @test first(old) != first(current) && last(old) != last(current)
        @test H._tah_rf_replay_map(run, old, "monitor mismatch", deposition) == first(old)
        mixed = (first(old), last(current))
        @test_throws "monitor mismatch" H._tah_rf_replay_map(
            run,
            mixed,
            "monitor mismatch",
            deposition,
        )
        @test !H.Raycon._legacy_monitor_replay[] && run() == current
    end
end

@testset "Feedback across a deuterium resonance" begin
    # First accepted opening samples of benchmark/raycon_feedback.jl.
    samples = [(8.857154873092955e19, 2.4818443749673045)]
    heat = electrons(PLAIN; rtol = 1e-9, atol = 1e-10)
    profile = H._tah_rf_profile_correction(heat.ray, PLAIN.prob, 1, samples)
    prob = H.Raycon._with_electron_profile(PLAIN.prob, profile)
    trace = H._tah_rf_run_trace(heat.ray, prob)
    ray, wave = only(trace.rays), only(trace.amplitude)
    @test ray.status == wave.status == :end_of_span
    @test last(ray.sigma) == last(wave.sigma) == 0.008
    @test sum(wave.dep[:, end]) + exp(last(wave.lnP)) ≈ 1 atol = 1e-12

    # The three-component tensor retains longitudinal coupling. Its
    # original determinant Hessian failed inside the deuterium crossing.
    record = H._tah_rf_ray_record(PLAIN.prob)
    full = H._tah_rf_ray_problem((; record..., model = :cld3x3))
    base = [(PLAIN.base.n[1], PLAIN.base.T[1])]
    function absorbed(tol)
        source = electrons((; PLAIN..., prob = full); rtol = tol, atol = tol / 10)
        density, power = H._tah_rf_trace_feedback(PLAIN.mesh, source, base)
        @test sum(power) == POWER && minimum(power) > 0
        @test H._tah_rf_integrated_power(PLAIN.mesh, density) == first(power)
        return Float64(sum(power[1:2]) / POWER)
    end
    @test absorbed(1e-6) ≈ absorbed(1e-9) atol = 1e-5
    # This short ray starts just within the pole treatment. The old
    # determinant still completes here with a different deposition map.
    for deposition in (:midpoint, :resolved)
        options = (; theta = 1.5025, sigma_span = 1e-5, rtol = 1e-7, atol = 1e-8, deposition)
        source = electrons((; PLAIN..., prob = full); options...)
        pole_trace() = H._tah_rf_trace_feedback(PLAIN.mesh, source, base)
        previous = Base.ScopedValues.with(pole_trace, H.Raycon._legacy_branch_replay => true)
        replayed = H._tah_rf_replay_map(pole_trace, previous, "pole mismatch", deposition)
        @test replayed == first(previous)
        @test !H.Raycon._legacy_branch_replay[]
    end

    # Without ion damping the deposition is still active past the resonance.
    # Earlier checkpoints used the determinant derivatives for the entire path.
    case = setup(DEUTERIUM)
    case.prob.t0[2] = 0
    cold = electrons(case; sigma_span = 0.0079)
    run() = H._tah_rf_trace_feedback(case.mesh, cold, samples)
    old = Base.ScopedValues.with(run, H.Raycon._legacy_stix_replay => true)
    current = run()
    @test first(old) != first(current) && last(old) != last(current)
    replay(density, power) = H._tah_rf_feedback_replay(case.mesh, cold, (; samples, density, power))
    @test replay(old...) === nothing
    @test replay(current...) === nothing
    @test_throws "resolved mismatch" H._tah_rf_replay_map(run, old, "resolved mismatch", :resolved)
    @test_throws "replay differs" replay(first(current), last(old))
    # Roundoff can put a gain calibrated to the old ray just over budget
    # with the new ray. Exercise the recovery regardless of which ray has
    # larger absorption on a particular platform.
    limited() =
        H.Raycon._legacy_stix_replay[] ? run() :
        throw(ArgumentError("current ray exceeds the calibrated launch"))
    @test H._tah_rf_replay_map(limited, old, "stale receipt") == first(old)
    @test_throws "stale receipt" H._tah_rf_replay_map(limited, current, "stale receipt")
    @test_throws "unrelated failure" H._tah_rf_replay_map(
        () -> error("unrelated failure"),
        old,
        "stale receipt",
    )
    @test run() == current
end

@testset "Both maps can replay a receipt from the original inverse phase" begin
    # This wave front switches twice. The inverse phase changes the adaptive
    # error norm, and hence the sampled positions and deposited power.
    case = setup(DEUTERIUM)
    samples = [(8.857154873092955e19, 2.4818443749673045)]
    W0 = inertial_length(case.units)^2 .* [110.0 0.0; 0.0 3100.0]
    for deposition in (:midpoint, :resolved)
        heat = electrons(case; W0, deposition, rtol = 1e-7, atol = 1e-10)
        run() = H._tah_rf_trace_feedback(case.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_maslov_replay => true)
        current = run()
        @test first(old) != first(current) && last(old) != last(current)
        replay(density, power) =
            H._tah_rf_feedback_replay(case.mesh, heat, (; samples, density, power))
        @test replay(current...) === nothing
        @test replay(old...) === nothing
        @test_throws "replay differs" replay(first(old), last(current))
        @test !H.Raycon._legacy_maslov_replay[]
    end
end

@testset "Both maps replay the original absolute tube power" begin
    samples = [(PLAIN.base.n[1], HEAT[1])]
    for deposition in (:midpoint, :resolved)
        heat = electrons(PLAIN; lnE20 = -32, scale = exp(32), sigma_span = 1e-20, deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        old = Base.ScopedValues.with(run, H.Raycon._legacy_power_replay => true)
        current = run()
        @test iszero(last(old)[1]) && last(current)[1] > 0
        replay(density, power) =
            H._tah_rf_feedback_replay(PLAIN.mesh, heat, (; samples, density, power))
        @test replay(current...) === nothing
        @test replay(old...) === nothing
        @test_throws "replay differs" replay(first(old), last(current))
        @test !H.Raycon._legacy_power_replay[]
    end
end

@testset "Unchanged profiles repeat the prescribed source" begin
    # Both traces agree within the tolerance 1e-6 of the integration.
    electron_trace(T) =
        H._tah_rf_trace_feedback(PLAIN.mesh, electrons(PLAIN), [(PLAIN.base.n[1], T)])
    density, shares = electron_trace(HEAT[1])
    fixed, absorbed = electrons(PLAIN; feedback = nothing), shares[1] + shares[2]
    @test sum(shares) == POWER && minimum(shares) > 0
    @test shares[1] / absorbed ≈ fixed.annulus_power / fixed.electron_power rtol = 1e-6
    part(power, total) = Float64.(power ./ total)
    @test part(density, absorbed) ≈ part(fixed.density, fixed.electron_power) rtol = 1e-6

    ion_trace(T) = H._tah_ion_rf_trace_feedback(
        PLAIN.mesh,
        ions(PLAIN),
        [(Q(1), Q(T) / KELVIN, Q(HEAT[1]) / KELVIN)],
    )
    nodes, partition = ion_trace(HEAT[2])
    fixed = raycon_annulus_ion_heating(
        PLAIN.mesh,
        PLAIN.units,
        PLAIN.prob;
        ion_species = 2,
        population = 1,
        ion_power = POWER,
        deposition_scale = 1,
        PLAIN.launch...,
    )
    @test sum(partition) == POWER && minimum(partition) > 0
    @test partition[1] ≈ fixed.annulus_power rtol = 1e-6
    @test Float64.(nodes) ≈ Float64.(fixed.node_power) rtol = 1e-6

    # Parts of the launch that a separate Python program with the tolerance 1e-9 finds, for the
    # prescribed temperature and for twice this temperature on the sampled surface.
    taken(power) = Float64(sum(power[1:2]) / POWER)
    @test taken(shares) ≈ 0.6661846 atol = 1e-5
    @test taken(last(electron_trace(2HEAT[1]))) ≈ 0.9228238 atol = 1e-5
    @test taken(partition) ≈ 0.3338154 atol = 1e-5
    @test taken(last(ion_trace(2HEAT[2]))) ≈ 0.3486897 atol = 1e-5

    # Two equal species with half the density are the same plasma. The absorbed power of each
    # species enters the control of the step, so only the totals can be compared.
    case = setup(HALVES...)
    row = [Q(1 // 2), Q(HEAT[2]) / KELVIN / 2]
    moments = reshape([Q(HEAT[1]) / KELVIN; row; row], 5, 1)
    half_nodes, half, other = H._tah_ion_rf_trace_feedback(case.mesh, one_of(case), moments)
    @test sum(half) == POWER && half[3] > other
    @test 2taken(half) ≈ taken(partition) rtol = 1e-5
    @test (other - half[1] - half[2]) / POWER ≈ taken(shares) rtol = 1e-5
    maps, ledger = H._tah_joint_ion_rf_trace(case.mesh, joint(case), moments)
    @test maps[1] == half_nodes && ledger.receivers[1] == half[1:2]
    @test Float64.(maps[2]) ≈ Float64.(maps[1]) rtol = 1e-9
    @test sum(sum, ledger.receivers) + ledger.other + ledger.unallocated == POWER
end

function plasma((; mesh), species, pe; options...)
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    fields = (; beta0, pe0 = fill(pe, mesh.n), pressure_reservoir = (pe, pe))
    return init!(ToroidalAnnulusHybridPIC(mesh, species; fields..., options...), species), species
end
# Two opposed beams in every cell, which give the ions a temperature.
function beams((; mesh), q, m, number_density, temperature)
    T = typeof(mesh.R0)
    p = ParticleSet{3,T}(2^2 * 2 * 5 * 3; q, m)
    loading = (; number_density = T(number_density), particles_per_cell = (2, 1, 2))
    load_toroidal_annulus_cold!(p, mesh; loading...)
    # The direction changes twice in every cell along the torus.
    direction = (-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3])
    foreach(v -> v .= sqrt(T(temperature / m)) .* direction, p.v)
    return p
end
const STEP = 1 / 1024

@testset "Ions of unequal charge share one launch by their own absorption" begin
    case = setup((2.0, 1.0, 1 / 2), (4.0, 2.0, 1 / 4))
    # Deuterium is the second population and helium the first one.
    source(scale) = joint(case; pairs = (2 => 2, 3 => 1), scale)
    heat = source(1 / 2)
    # Relative to the prescribed profiles the sampled surface has the temperatures 5/4, 3/2 and
    # 3/4 of electrons, deuterium and helium, and the densities 5/4 and 1/2 of the ions.
    unit = Q(case.base.T[1]) / heat.ray.temperature
    pe = 7 // 8 * 5 // 4 * unit
    row = [pe, 5 // 8, 5 // 8 * 3 // 2 * unit, 1 // 8, 1 // 8 * 3 // 4 * unit]
    moments = reshape(Q.(row), 5, 1)

    # The density of the electrons and its logarithmic derivatives on both sides of the surface.
    # The values are derivatives of the sum of the ion profiles with mpmath.
    problem, _ = H._tah_multi_ion_rf_trace(heat, moments)
    for (s, expected...) in (
        (0.2, 0.92185285060604349, -1.3170715602172593, -6.3713279101270622),
        (0.55, 0.66412309766062297, -0.53628727818191244, 3.459532772050051),
    )
        profiles = H.Raycon.plasma_profiles(problem, s)
        found = [profiles.n[1] / 1e20, profiles.dLNnds[1], profiles.dLNnds2[1]]
        @test found ≈ collect(expected) rtol = 1e-12
    end

    # Parts of the launch from the Python program. Its electrons absorb 0.812 if their density
    # ignores the ions.
    _, ledger = H._tah_joint_ion_rf_trace(case.mesh, heat, moments)
    taken(power) = Float64(2power / POWER)
    @test taken(ledger.other) ≈ 0.6730101 atol = 1e-5
    @test taken(sum(ledger.receivers[1])) ≈ 0.3269607 atol = 1e-5
    @test taken(sum(ledger.receivers[2])) ≈ 2.927e-5 rtol = 1e-2

    function mixture(; options...)
        helium = beams(case, 2, 2, 1 / 8, 3 / 4 * Float64(unit))
        deuterium = beams(case, 1, 1, 5 / 8, 3 / 2 * Float64(unit))
        # No helium is near the first nodes along the torus.
        half = case.mesh.dx[3] / 2
        helium.weight[.!(half .< helium.x[3] .< case.mesh.L[3] - half)] .= 0
        return plasma(case, [helium, deuterium], Float64(pe); options...)
    end
    (st, species), (_, cold) = mixture(; ion_rf_heating = heat), mixture()
    opening = deepcopy(cold)
    step!(st, species, STEP)
    result = toroidal_annulus_diagnostics(st, species).ion_rf_heating
    @test result.last_debit == Q(STEP) * POWER
    @test [receiver.population for receiver in result.receivers] == [2, 1]
    for receiver in result.receivers
        arrived = [Q(STEP) * receiver.gain_one_node_power[i, j] for i = 1:3, j = 1:5, _ = 1:3]
        taken = iszero.(receiver.pending_energy)
        @test receiver.pending_energy == ifelse.(taken, 0, arrived)
        @test receiver.last_work.ideal == sum(arrived[taken]) > 0
        # Without helium the energy waits at the first nodes.
        if receiver.population == 1
            @test receiver.pending_energy[:, :, 1] == arrived[:, :, 1]
            @test sum(arrived[:, :, 1]) > 0
        end
    end
    @test map(p -> p.weight, species) == map(p -> p.weight, opening)

    # A calibration that spends more than the launch refuses the step.
    greedy = mixture(; ion_rf_heating = source(2))
    check_rejected(() -> step!(greedy..., STEP), "exceeds the calibrated launch", greedy...)
end

const WALLS = (
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 1 / 2),
        outer = (law = :thermal, temperature = 1 / 32, seed = 9),
    ),
)

@testset "A one-step live supply must appear in every ring retaining heat" begin
    pe = Float64(Q(HEAT[1]) / KELVIN)
    heat = ions(PLAIN; launch_energy = POWER * STEP)
    function fresh()
        p = beams(PLAIN, 1, 1, 1, pe)
        half = PLAIN.mesh.dx[3] / 2
        p.weight[.!(half .< p.x[3] .< PLAIN.mesh.L[3] - half)] .= 0
        return plasma(PLAIN, [p], pe; ion_rf_heating = heat)
    end
    function change(saved)
        history = saved.ion_rf_phase
        phase = history.receiver
        @test phase.opening_pending == phase.pending
        prior = history.opening[1]
        # Every ring retains a positive balance in its vacant sector.
        # Their peaks imply only half the mapped energy. Assigning the
        # rest to released work would require another delivery.
        pending = zeros(Q, size(phase.pending))
        pending[:, :, 1] .= prior / (2length(pending))
        changed = put(pending, :ion_rf_phase, :receiver, :opening_pending)(saved)
        changed = put(copy(pending), :ion_rf_phase, :receiver, :pending)(changed)
        return put(prior - sum(pending), :ion_rf_phase, :receiver, :opening_work, :ideal)(changed)
    end
    function advance(st, species)
        step!(st, species, STEP)
        step!(st, species, STEP)
    end
    check_restart(fresh, advance; refused = ["more release intervals" => change])
end

@testset "Empty feedback reservoirs reproduce the unheated trajectory" begin
    pe = Float64(Q(HEAT[1]) / KELVIN)
    fresh(; kwargs...) = plasma(PLAIN, [beams(PLAIN, 1, 1, 1, pe)], pe; kwargs...)
    control = fresh()
    silent = fresh(;
        rf_heating = electrons(PLAIN; launch_energy = 0),
        ion_rf_heating = ions(PLAIN; launch_energy = 0),
    )
    physical(st, particles) = contents(st.beta, st.fields, particles, st.time, st.step)
    for dt in (0, STEP, STEP / 2)
        for run in (control, silent)
            step!(run..., dt)
        end
        @test isempty(differences(physical(control...), physical(silent...)))
        report = toroidal_annulus_diagnostics(silent...)
        @test isempty(report.rf_heating.opening_density_and_temperature)
        @test isempty(report.ion_rf_heating.opening_density_and_temperatures)
        @test iszero(report.accounting_defect)
    end
end

@testset "Live ramp pressure gives the correct ion impulse" begin
    # For g(t) = t/h, 1/2 or 1-t/h the integral of cumulative heat over
    # one step is h² times 1/6, 1/4 or 1/3. The three final exposures agree.
    # Start each run at the same plasma and subtract its unheated motion.
    pe = Float64(Q(HEAT[1]) / KELVIN)
    function advance(gains; launch_energy = nothing)
        profile = (times = (0, STEP), gains = gains)
        heat = electrons(PLAIN; power_envelope = profile, launch_energy)
        run = plasma(PLAIN, [beams(PLAIN, 1, 1, 1, pe)], pe; rf_heating = heat)
        step!(run..., STEP)
        d = toroidal_annulus_diagnostics(run...)
        @test iszero(d.accounting_defect)
        return vcat(only(last(run)).v...), d.rf_heating
    end
    quiet, _ = advance((0, 0))
    rising, a = advance((0, 1))
    steady, b = advance((1 / 2, 1 / 2))
    falling, c = advance((1, 0))
    @test a.cumulative_work == b.cumulative_work == c.cumulative_work > 0
    @test a.gain_one_power_density == b.gain_one_power_density == c.gain_one_power_density
    reference = steady - quiet
    magnitude(v) = sqrt(sum(abs2, v))
    @test magnitude(reference) > 0
    @test magnitude(rising - quiet - 2reference / 3) < 0.01magnitude(reference)
    @test magnitude(falling - quiet - 4reference / 3) < 0.01magnitude(reference)
    # Full supply exactly through the endpoint retains the ramp.
    # A launch exhausted inside the step uses the specified mean gain.
    exact, _ = advance((0, 1); launch_energy = POWER * STEP / 2)
    clipped, _ = advance((0, 2); launch_energy = POWER * STEP / 2)
    @test exact == rising
    @test clipped == steady
end

@testset "Proposed Raycon steps resolve knots and finite exposure" begin
    for T in (Float32, Float64)
        case = setup(HALVES...; T)
        h = T(STEP)
        profile = (times = (0, 3h / 4, h), gains = (0, 0, 2))
        heat = electrons(case; power_envelope = profile)
        ion = joint(case; launch_energy = POWER * h / 4)
        pe = T(Q(case.base.T[1]) / ion.ray.temperature)
        new() = plasma(
            case,
            [beams(case, 1, 1, 1 / 2, pe) for _ = 1:2],
            pe;
            rf_heating = heat,
            ion_rf_heating = ion,
        )
        run = new()
        st = first(run)
        start = saved_state(run...)
        for dt in (0, -1, Inf, NaN)
            @test_throws ArgumentError raycon_annulus_timestep(st, dt)
        end
        @test raycon_annulus_timestep(st, h / 8) === h / 8
        @test raycon_annulus_timestep(st, h) === h / 4
        @test isempty(differences(start, saved_state(run...)))
        step!(run..., h / 4)
        @test raycon_annulus_timestep(st, h) === h / 2
        mktempdir() do dir
            for (save, read) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
                file = joinpath(dir, "knot")
                save(file, run...)
                copy = new()
                read(copy..., file)
                @test raycon_annulus_timestep(first(copy), h) === h / 2
                step!(copy..., h / 2)
                @test raycon_annulus_timestep(first(copy), h) === h / 4
                @test iszero(toroidal_annulus_diagnostics(copy...).accounting_defect)
            end
        end
        # For a linear ramp g = t/h, the budget h/4 runs out at
        # h / sqrt(2). The last fully supplied step ends just below it.
        ramp = (times = (0, h), gains = (0, 1))
        finite = electrons(case; power_envelope = ramp, launch_energy = POWER * h / 4)
        plasma0 = plasma(case, [beams(case, 1, 1, 1, pe)], pe; rf_heating = finite)
        t = raycon_annulus_timestep(first(plasma0), h)
        @test 2Q(t)^2 < Q(h)^2 < 2Q(nextfloat(t))^2
        step!(plasma0..., t)
        @test raycon_annulus_timestep(first(plasma0), h) == eps(t)
        step!(plasma0..., eps(t))
        @test raycon_annulus_timestep(first(plasma0), h) == h
        report = toroidal_annulus_diagnostics(plasma0...)
        @test iszero(report.rf_heating.launch_reservoir.remaining_energy)
        @test iszero(report.accounting_defect)
    end
end

@testset "Live receivers share the plasma reference units" begin
    # Doubling B0 leaves the inertial length and sampling points
    # unchanged but multiplies the inferred temperature by four.
    u = PLAIN.units
    wrong = PlasmaUnits(u.n0, 2u.B0, u.mi, u.e, u.mu0, u.c)
    electron = electrons((; PLAIN..., units = wrong))
    ion = ions(PLAIN)
    @test electron.projection == ion.projection
    @test electron.ray.temperature == 4electrons(PLAIN).ray.temperature
    pe = Float64(Q(HEAT[1]) / KELVIN)
    pop = [beams(PLAIN, 1, 1, 1, pe)]
    @test_throws "require common reference units" plasma(
        PLAIN,
        pop,
        pe;
        rf_heating = electron,
        ion_rf_heating = ion,
        WALLS...,
    )
end

@testset "Two receivers see one opening pressure and density" begin
    # Both positive samples are rounded independently. A power of two
    # has an asymmetric cell and the two halfway ties belong to it.
    matches = H._tah_rf_pressure_matches
    for x in (nextfloat(0.0), floatmin(Float64), 1.0, nextfloat(1.0), floatmax(Float64))
        lo = (Q(prevfloat(x)) + Q(x)) / 2
        hi = Q(x) + Q(eps(x)) / 2
        even = iseven(reinterpret(UInt64, x))
        @test matches((x, x), Q(x)^2)
        @test matches((x, x), lo^2) == even
        @test matches((x, x), hi^2) == even
        @test !matches((x, x), 3lo^2 / 4)
        @test !matches((x, x), 5hi^2 / 4)
    end
    # The ion moment need not be exactly equal to a rounded nodal
    # density. Use a scale that maps each represented density to one.
    for T in (Float32, Float64), x in (nextfloat(zero(T)), one(T), floatmax(T))
        number = Q(x) + Q(eps(x)) / 3
        unit = inv(Q(x))
        @test H._tah_rf_density_matches(T, 1.0, number, unit)
        @test !H._tah_rf_density_matches(T, 3.0, number, unit)
    end
    # The density bound lies strictly below one. The pressure agrees
    # with both rounded samples but requires a density of at least one.
    for T in (Float32, Float64)
        unit = Q(1)
        cap = unit - Q(eps()) / 8
        number = (cap - Q(nextfloat(zero(T))) / 2) / (1 + Q(eps(T)) / 2)
        pressure = unit + Q(eps()) / 2
        @test matches((1.0, 1.0), pressure)
        @test H._tah_rf_density_matches(T, 1.0, number, unit)
        @test H._tah_rf_density_matches(T, 1.0, number, unit, (1.0, unit))
        @test !H._tah_rf_density_matches(T, 1.0, number, unit, (1.0, pressure))
    end
    # A short ray outside the profile blend gives exactly the same
    # trace even after changing the opening pressure by ten percent.
    for (T, parts) in ((Float64, 1), (Float32, 2))
        base = setup((parts == 1 ? [DEUTERIUM] : HALVES)...; T)
        case = (; base..., launch = (; base.launch..., s = 0.62, sigma_span = 1e-5))
        sample = (; SURFACE..., blend_span = (0.1, 0.50))
        e = electrons(case; feedback = sample)
        config = parts == 1 ? sample : (; sample..., ion_populations = PAIRS)
        ion = ions(case; feedback = config)
        pe = T(Q(case.base.T[1]) / ion.ray.temperature)
        populations = [beams(case, 1, 1, 1 / parts, pe) for _ = 1:parts]
        run = plasma(case, populations, pe; rf_heating = e, ion_rf_heating = ion)
        step!(run..., STEP)
        @test !isempty(first(run).rf_feedback.samples)
        @test e.projection == ion.projection
        corrupt = if parts == 1
            put(x -> x * (11 // 10), :ion_rf_phase, :moments, 1, 3)
        else
            put(x -> vcat(11 // 10 .* x[1:1, :], x[2:end, :]), :ion_rf_phase, :moments)
        end
        # Halving temperature while doubling density preserves the
        # pressure exactly. The ion moments still rule out that density.
        wrong_number = if parts == 1
            put(x -> 2x, :ion_rf_phase, :moments, 1, 1)
        else
            put(x -> vcat(x[1:1, :], 2 .* x[2:2, :], x[3:end, :]), :ion_rf_phase, :moments)
        end
        check_damage(
            run,
            "disagree on opening electron pressure" => corrupt,
            "disagree on opening electron pressure" =>
                put(x -> x * 1.1, :rf_feedback, :samples, 1, 2),
            "disagree on opening electron density" => wrong_number,
            "disagree on opening electron density" =>
                put(x -> (2x[1], x[2] / 2), :rf_feedback, :samples, 1),
        )
    end
end

@testset "Opening samples cannot consume more than the entire plasma" begin
    # A ray outside the blend never sees the changed profiles. Scaling
    # both records together also preserves the cross-receiver checks.
    for (T, parts) in ((Float64, 1), (Float32, 2))
        base = setup((parts == 1 ? [DEUTERIUM] : HALVES)...; T)
        case = (; base..., launch = (; base.launch..., s = 0.62, sigma_span = 1e-5))
        sample = (; SURFACE..., blend_span = (0.1, 0.50))
        electron = electrons(case; feedback = sample)
        ion =
            parts == 1 ? ions(case; feedback = sample) :
            joint(case; feedback = (; sample..., ion_populations = PAIRS))
        pe = T(Q(case.base.T[1]) / ion.ray.temperature)
        populations = [beams(case, 1, 1, 1 / parts, pe) for _ = 1:parts]
        walls = parts == 1 ? (;) : WALLS
        run = plasma(case, populations, pe; rf_heating = electron, ion_rf_heating = ion, walls...)
        step!(run..., T(STEP))
        # Hold pressure fixed when changing the density. In the last
        # fault, keep both the density and the electron pressure fixed.
        change(what) = function (saved)
            altered = deepcopy(saved)
            data = altered.rf_feedback.samples
            n, t = only(data)
            what === :density && (data[1] = (64n, t / 64))
            what === :pressure && (data[1] = (n, 64t))
            m = altered.ion_rf_phase.moments
            if m isa Matrix
                what === :density && (m[2:2:end, 1] .*= 64)
                what === :pressure && (m[1, 1] *= 64)
                what === :thermal && (m[3:2:end, 1] .*= 64)
            else
                i = what === :density ? 1 : what === :thermal ? 2 : 3
                m[1] = Base.setindex(m[1], 64m[1][i], i)
            end
            return altered
        end
        check_damage(
            run,
            "opening density exceeds the total charge" => change(:density),
            "opening pressure exceeds the electron energy" => change(:pressure),
            "opening ion pressure exceeds kinetic energy" => change(:thermal),
        )
    end
end

@testset "Distinct flux surfaces draw on the same opening plasma" begin
    # Summing the two surface stencils before dividing by the ring
    # volumes limits the sum of sampled densities to 2.7431 times the
    # uniform density. The individual limits are 2.6759 and 2.4343.
    # Doubling both samples passes those limits and needs 1.4995 times
    # the available particles. The launch stays outside both blends.
    case = (; PLAIN..., launch = (; PLAIN.launch..., s = 0.62, sigma_span = 1e-5))
    rows(labels) = (; SURFACE..., flux_surfaces = labels, blend_span = (0.1, 0.57))
    both = rows((0.35, 0.52))
    for mode in (:electron, :ion, :separate)
        e = electrons(case; feedback = mode === :separate ? rows((0.35,)) : both)
        ion = ions(case; feedback = mode === :separate ? rows((0.52,)) : both)
        pe = Float64(Q(case.base.T[1]) / ion.ray.temperature)
        run = plasma(
            case,
            [beams(case, 1, 1, 1, pe)],
            pe;
            rf_heating = mode === :ion ? nothing : e,
            ion_rf_heating = mode === :electron ? nothing : ion,
        )
        step!(run..., STEP)
        function change(what)
            return function (saved)
                edited = deepcopy(saved)
                if mode !== :ion
                    samples = edited.rf_feedback.samples
                    for (i, (n, t)) in enumerate(samples)
                        samples[i] = what === :number ? (2n, t / 2) : (n, 2t)
                    end
                end
                if mode !== :electron
                    moments = edited.ion_rf_phase.moments
                    k = what === :number ? 1 : what === :pressure ? 3 : 2
                    for (i, row) in enumerate(moments)
                        moments[i] = Base.setindex(row, 2row[k], k)
                    end
                end
                return edited
            end
        end
        check_damage(
            run,
            "opening density exceeds" => change(:number),
            "opening pressure exceeds" => change(:pressure),
        )
        if mode === :ion
            check_damage(run, "opening ion pressure exceeds" => change(:thermal))
        end
    end
end

@testset "Two nearby flux surfaces constrain changes in opening plasma" begin
    case = (; PLAIN..., launch = (; PLAIN.launch..., s = 0.62, sigma_span = 1e-5))
    samples(labels) = (; SURFACE..., flux_surfaces = labels, blend_span = (0.1, 0.5))
    both = samples((0.4, 0.401))
    for mode in (:electron, :ion, :separate)
        e = electrons(case; feedback = mode === :separate ? samples((0.4,)) : both)
        ion = ions(case; feedback = mode === :separate ? samples((0.401,)) : both)
        pe = Float64(Q(case.base.T[1]) / ion.ray.temperature)
        run = plasma(
            case,
            [beams(case, 1, 1, 1, pe)],
            pe;
            rf_heating = mode === :ion ? nothing : e,
            ion_rf_heating = mode === :electron ? nothing : ion,
        )
        step!(run..., STEP)
        function change(what)
            return function (saved)
                edited = deepcopy(saved)
                if mode === :ion
                    moments = edited.ion_rf_phase.moments
                    k = what === :number ? 1 : what === :pressure ? 3 : 2
                    row = moments[1]
                    moments[1] = Base.setindex(row, row[k] / 2, k)
                else
                    entries = edited.rf_feedback.samples
                    n, t = entries[1]
                    entries[1] = what === :number ? (n / 2, 2t) : (n, t / 2)
                end
                return edited
            end
        end
        check_damage(
            run,
            "opening density contrast" => change(:number),
            "opening pressure contrast" => change(:pressure),
        )
        if mode === :ion
            check_damage(run, "opening ion pressure contrast" => change(:thermal))
        end
    end
end

@testset "Opposite ion pressure changes share one kinetic energy" begin
    for (T, source, deposition) in ((Float32, joint, :resolved), (Float64, ions, :midpoint))
        base = setup(HALVES...; T)
        case = (; base..., launch = (; base.launch..., s = 0.62, sigma_span = 1e-5))
        feedback = (;
            SURFACE...,
            flux_surfaces = (0.4, 0.401),
            blend_span = (0.1, 0.5),
            ion_populations = PAIRS,
        )
        heat = source(case; feedback, deposition)
        pe = T(Q(case.base.T[1]) / heat.ray.temperature)
        populations = [beams(case, 1, 1, 0.5, pe) for _ = 1:2]
        run = plasma(case, populations, pe; ion_rf_heating = heat)
        step!(run..., T(STEP))
        # Both edits preserve every summed thermal pressure. Moving 1/40
        # passes each species' separate bound but needs over 120% together.
        function move(divisor)
            return function (saved)
                edited = deepcopy(saved)
                m = edited.ion_rf_phase.moments
                amount = m[3, 1] / divisor
                m[3, 1] -= amount
                m[5, 1] += amount
                return edited
            end
        end
        check_damage(
            run,
            "opening ion pressure contrast" => move(2),
            "opening ion pressure contrast" => move(40),
        )
    end
end

@testset "Low opening pressures must respect overlapping surface weights" begin
    case = (; PLAIN..., launch = (; PLAIN.launch..., s = 0.62, sigma_span = 1e-5))
    feedback = (; SURFACE..., flux_surfaces = (0.4, 0.401), blend_span = (0.1, 0.5))
    heat = electrons(case; feedback)
    pe = Float64(Q(HEAT[1]) / KELVIN)
    run = plasma(case, [beams(case, 1, 1, 1, pe)], pe; rf_heating = heat)
    step!(run..., STEP)
    # A uniform pressure scaled to p/128 and p/64 gives a jump of
    # p/128, below 0.01604p. The largest ratio of row weights is 1.0924.
    function change(saved)
        edited = deepcopy(saved)
        samples = edited.rf_feedback.samples
        for (j, (n, t)) in enumerate(samples)
            samples[j] = (n, j * t / 128)
        end
        return edited
    end
    # A 1/64 rise passes both the difference and ratio bounds. But
    # p2 - 127p1/128 would require 0.0234375 times the mean pressure,
    # above 0.0183 times the mean at every single ring.
    function tilt(saved)
        edited = deepcopy(saved)
        samples = edited.rf_feedback.samples
        n, t = samples[2]
        samples[2] = (n, 65t / 64)
        return edited
    end
    check_damage(run, "opening pressure contrast" => change, "opening pressure contrast" => tilt)
end

@testset "An edited opening sample cannot replace a readable checkpoint" begin
    pe = Float64(Q(HEAT[1]) / KELVIN)
    run = plasma(PLAIN, [beams(PLAIN, 1, 1, 1, pe)], pe; rf_heating = electrons(PLAIN))
    st = first(run)
    step!(run..., STEP)
    before = saved_state(run...)
    in_directory() do directory
        for (writer, reader) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
            target = joinpath(directory, "current")
            writer(target, run...)
            intact = read(target)
            n, temperature = only(st.rf_feedback.samples)
            st.rf_feedback.samples[1] = (n, 1.01temperature)
            for operation in (
                () -> writer(target, run...),
                () -> step!(run..., zero(STEP)),
                () -> step!(run..., STEP),
                () -> toroidal_annulus_diagnostics(run...),
            )
                @test_throws "differs from the accepted trace" operation()
            end
            @test read(target) == intact
            reader(run..., target)
            @test isempty(differences(saved_state(run...), before))
        end
    end
end

@testset "An ion refusal rolls back the earlier electron trace and both material halves" begin
    pe = Float64(Q(HEAT[1]) / KELVIN)
    schedule = (times = (0, 3STEP / 2, 2STEP), gains = (0, 0, 1))
    electron = electrons(PLAIN; launch_energy = 2STEP * POWER)
    ion = ions(PLAIN; scale = 8, power_envelope = schedule)
    function prepared()
        p = beams(PLAIN, 1, 1, 1, pe)
        run = plasma(PLAIN, [p], pe; rf_heating = electron, ion_rf_heating = ion, WALLS...)
        step!(run..., STEP)
        return run
    end
    trial, control = prepared(), prepared()
    report = toroidal_annulus_diagnostics(trial...)
    @test report.rf_heating.last_work > 0
    @test iszero(report.ion_rf_heating.cumulative_partition.launched)
    check_rejected(() -> step!(trial..., STEP), "exceeds the managed launch", trial...)
    in_directory() do directory
        occupied = mkdir(joinpath(directory, "occupied"))
        for writer in (save_checkpoint, archive_run)
            check_rejected(() -> writer(occupied, trial...), "regular file", trial...)
        end
        @test readdir(directory) == ["occupied"] && isempty(readdir(occupied))
    end
    for run in (trial, control)
        step!(run..., STEP / 2)
    end
    @test isempty(differences(saved_state(trial...), saved_state(control...)))
end

scaled(q) = q * (101 // 100)
const ELECTRONS = [
    "RF feedback phase differs" => put(nothing, :rf_feedback),
    "partition differs from its launch" => put(raise, :rf_feedback, :total, 1),
    "samples or gain-one power differ" => put(rows -> rows[1:0], :rf_feedback, :samples),
    "profile lost absorbed power" => put(nothing, :rf_feedback, :density),
    "differs from its deposited trace" => put(x -> 1.01x, :rf_feedback, :samples, 1, 2),
]
const IONS = [
    "launch partition differs from exposure" => put(raise, :ion_rf_phase, :total, 1),
    "require positive number" => put(rows -> rows[1:0], :ion_rf_phase, :moments),
    "map differs from its calibrated ray power" => put(nothing, :ion_rf_phase, :node_power),
    "mapped power differs from trace replay" => put(scaled, :ion_rf_phase, :moments, 1, 2),
]
const ONE_OF = [
    "launch partition differs from exposure" => put(raise, :ion_rf_phase, :total, 1),
    "differs from its full launch ledger" => put(raise, :ion_rf_phase, :total_other),
    "samples require positive number" => put(-, :ion_rf_phase, :moments),
    "mapped power differs from trace replay" => put(m -> scaled.(m), :ion_rf_phase, :moments),
]
# Move a small amount of energy between two parts that both miss the receivers.
move(p) = H._TAHJointIonRFPartition(p.receivers, p.other / 2, p.unallocated + p.other / 2)
const JOINT = [
    "phase count differs" => put(rows -> rows[1:1], :ion_rf_phase, :receivers),
    "do not share one exposure clock" => put(raise, :ion_rf_phase, :receivers, 2, :elapsed),
    "does not close its launch balance" => put(raise, :ion_rf_phase, :total, :other),
    "residuals differ from the delivered interval" => put(move, :ion_rf_phase, :total),
    "samples require positive number" => put(-, :ion_rf_phase, :moments),
    "differ from their receiver count" => put(nothing, :ion_rf_phase, :node_power),
    "power map or exposure ledger differs" => put(m -> 2m, :ion_rf_phase, :node_power, 1),
    "launch partition differ from trace replay" =>
        put(m -> scaled.(m), :ion_rf_phase, :moments),
]

@testset "A limited launch pays for its rays and restarts, $name in $T" for (
    name,
    T,
    parts,
    source,
    refused,
    walls,
) in (
    ("electrons", Float64, 1, electrons, ELECTRONS, WALLS),
    ("ions", Float64, 1, ions, IONS, (;)),
    ("one of two species", Float64, 2, one_of, ONE_OF, (;)),
    ("two species", Float64, 2, joint, JOINT, WALLS),
    ("two species", Float32, 2, joint, Pair[], (;)),
)
    case = setup((parts == 1 ? [DEUTERIUM] : HALVES)...; T)
    # The launch has energy for one and a half steps.
    heat = source(case; launch_energy = T(3STEP / 2 * POWER))
    key = name == "electrons" ? :rf_heating : :ion_rf_heating
    pe = T(Q(HEAT[1]) / KELVIN)
    function fresh()
        species = [beams(case, 1, 1, 1 / parts, pe) for _ = 1:parts]
        for p in species
            isempty(walls) && break
            # The first particle reaches the inner wall and the last one the outer wall.
            gap, width = T(2)^-16, case.mesh.L[1]
            for (slot, xi, wall, far) in ((1, gap, 0, width), (120, width - gap, width, 0))
                p.x[1][slot] = xi
                angles = (p.x[2][slot], p.x[3][slot])
                place(x) = to_cartesian(case.mesh, (T(x), angles...))
                ray = place(wall) .- place(far)
                foreach((v, c) -> v[slot] = c / (4 * hypot(ray...)), p.v, ray)
            end
        end
        return plasma(case, species, pe; key => heat, walls...)
    end
    report(run) = getproperty(toroidal_annulus_diagnostics(run...), key)
    function debit(r)
        key == :rf_heating && return r.last_launch_energy
        return source === joint ? r.last_debit : r.last_partition.launched
    end
    samples(r) =
        key == :rf_heating ? r.opening_density_and_temperature : r.opening_density_and_temperatures
    run = fresh()
    step!(run..., T(STEP))
    before = saved_state(run...)
    @test step!(run..., zero(T)) === first(run)
    @test isempty(differences(before, saved_state(run...)))
    first_report = report(run)
    @test debit(first_report) == Q(STEP) * POWER
    if key == :ion_rf_heating
        # Positive moments can still describe a different opening plasma.
        phase = first(run).ion_rf_phase
        original = phase.moments[1]
        phase.moments[1] = parts == 1 ? map(scaled, original) : scaled(original)
        @test_throws "differs from the accepted receipt" step!(run..., zero(T))
        phase.moments[1] = original
        if source === joint
            # The two histories have disjoint ownership. Changing only
            # the second one must invalidate the entire shared launch.
            pending = phase.receivers[2].pending
            old = pending[1]
            pending[1] = old + 1
            @test_throws "differs from the accepted receipt" step!(run..., T(STEP))
            pending[1] = old
        end
        @test isempty(differences(before, saved_state(run...)))
    end
    if !isempty(walls)
        wall = toroidal_annulus_diagnostics(run...).material.last_wall
        @test wall.count == (parts, parts)
    end
    # The pressure of the electrons is uniform, and with it density times temperature.
    sample = only(samples(first_report))
    electron = parts == 1 ? Tuple(sample) : Tuple(sample.electrons)
    rtol = T === Float64 ? 1e-14 : eps(T)
    @test electron[1] * last(electron) ≈ PLAIN.base.n[1] * HEAT[1] rtol = rtol
    step!(run..., T(STEP))
    @test debit(report(run)) == Q(STEP) * POWER / 2
    @test iszero(report(run).launch_reservoir.remaining_energy)
    # An empty launch traces nothing.
    step!(run..., T(STEP))
    @test iszero(debit(report(run))) && isempty(samples(report(run)))
    check_restart(fresh, (st, species) -> step!(st, species, T(STEP)); refused)
end

@testset "First ion impulses draw on separate masses and one kinetic budget" for T in
                                                                                 (Float32, Float64)
    case = setup(HALVES...; T)
    power, h = T(512), T(STEP)
    heat = joint(case; ion_power = power, launch_energy = T(1.5) * h * power)
    pe = T(Q(case.base.T[1]) / heat.ray.temperature)
    run = plasma(case, [beams(case, 1, 1, 1 / 2, pe) for _ = 1:2], pe; ion_rf_heating = heat)
    for _ = 1:2
        step!(run..., h)
    end
    saved = H._checkpoint_state(run...)
    a, b = saved.species
    m = Q(a.m) * sum(Q, a.weight)
    @test m == Q(b.m) * sum(Q, b.weight) > 0
    @test all(r -> r.opening_work.ideal > 0, saved.ion_rf_phase.receivers)
    # Choose even marker ticks below the pooled two-mass bound. The
    # first edit exceeds the entire energy budget on one receiver.
    # In the second, each receiver separately fits but the sum cannot.
    tick = Q(a.m) * Q(a.weight[1])
    bound = 2 * (Q(eps(T)) / 2)^2 * saved.last_report.before[1] + 6m * Q(floatmin(T))^2
    impulse(scale) = tick * Q(T(scale * sqrt(Float64(m * bound)) / Float64(tick)))
    dp, dq = impulse(1.25), impulse(0.75)
    @test m * bound < dp^2 <= 2m * bound
    @test dq^2 < m * bound < 2dq^2
    edit(i, p) = put((p, Q(0), Q(0)), :ion_rf_phase, :receivers, i, :opening_work, :momentum)
    message = "first momentum exceeds"
    check_damage(run, message => (edit(1, dp) ∘ edit(2, 0)), message => (edit(1, dq) ∘ edit(2, dq)))
end

@testset "Resolved launch policies, release and continuation" begin
    pe = Float64(Q(HEAT[1]) / KELVIN)
    function fresh(deposition)
        electron = electrons(PLAIN; deposition)
        ion = ions(PLAIN; deposition)
        return plasma(
            PLAIN,
            [beams(PLAIN, 1, 1, 1, pe)],
            pe;
            rf_heating = electron,
            ion_rf_heating = ion,
        )
    end
    run, midpoint = fresh(:resolved), fresh(:midpoint)
    step!(run..., STEP)
    report = toroidal_annulus_diagnostics(run...)
    @test report.rf_heating.deposition == report.ion_rf_heating.deposition == :resolved_chord_cic_v1
    @test report.rf_heating.last_launch_energy ==
          report.ion_rf_heating.last_partition.launched ==
          POWER * STEP
    @test report.ion_rf_heating.total_pending + report.ion_rf_heating.last_work.ideal ==
          report.ion_rf_heating.last_partition.mapped_absorption
    @test iszero(report.accounting_defect)
    @test !hasproperty(toroidal_annulus_diagnostics(midpoint...).rf_heating, :deposition)
    opening = saved_state(midpoint...)
    in_directory() do directory
        destinations = []
        for (writer, reader) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
            file = joinpath(directory, "resolved")
            writer(file, run...)
            @test_throws "boundary policy differs" reader(midpoint..., file)
            @test isempty(differences(opening, saved_state(midpoint...)))
            restored = fresh(:resolved)
            reader(restored..., file)
            @test isempty(differences(saved_state(run...), saved_state(restored...)))
            push!(destinations, restored)
        end
        step!(run..., STEP / 2)
        for restored in destinations
            step!(restored..., STEP / 2)
            @test isempty(differences(saved_state(run...), saved_state(restored...)))
        end
    end
    # Each receiver uses its own cubic, including a single receiver
    # selected from the same multiple-species trace.
    case = setup(HALVES...)
    unit = Q(HEAT[1]) / KELVIN
    moments = reshape([unit, Q(1 // 2), unit / 2, Q(1 // 2), unit / 2], 5, 1)
    single = one_of(case; deposition = :resolved)
    together = joint(case; deposition = :resolved)
    nodes, shares, _ = H._tah_ion_rf_trace_feedback(case.mesh, single, moments)
    maps, ledger = H._tah_joint_ion_rf_trace(case.mesh, together, moments)
    @test maps[1] == nodes && ledger.receivers[1] == shares[1:2]
    @test sum(sum, ledger.receivers) + ledger.other + ledger.unallocated == POWER
    # Launch construction rejects a shifted grid before its first step,
    # even when the reservoir is empty.
    shifted = setup(DEUTERIUM; radial_shift = 1 / 16)
    @test_throws "unshifted" electrons(shifted; deposition = :resolved, launch_energy = 0)
    @test_throws "deposition must be" joint(case; deposition = :invalid)
end

@testset "Refused sources" begin
    # Moving one sample to a valid node retains positivity and unit sum.
    edited = electrons(PLAIN)
    weights = only(edited.projection)
    original, weight = first(weights)
    weights[1] = CartesianIndex(mod1(original[1] + 1, PLAIN.mesh.n[1]), original[2]) => weight
    @test_throws "surface projections changed" plasma(
        PLAIN,
        [beams(PLAIN, 1, 1, 1, 1)],
        1.0;
        rf_heating = edited,
    )
    three, two = setup(HALVES...), setup((4.0, 2.0, 1 / 2))
    cold = setup(DEUTERIUM; temperature = 0.0)
    denser = merge(PLAIN, (; prob = setup((2.0, 1.0, 1 / 2)).prob))
    lost = Base.structdiff(SURFACE, (; blend_span = 0))
    surface(; changes...) = (; SURFACE..., changes...)
    check_inputs(
        # Both kinds of receivers share the checks of the surfaces and of the launch.
        "feedback surface sampling" =>
            () -> electrons(PLAIN; feedback = surface(; poloidal_samples = 3)),
        "must increase inside their blend span" =>
            () -> electrons(PLAIN; feedback = surface(; flux_surfaces = (0.4, 0.4))),
        "must increase inside their blend span" =>
            () -> electrons(PLAIN; feedback = surface(; blend_span = (0.5, 0.7))),
        "invalid annular RF feedback launch" => () -> electrons(PLAIN; sigma_span = 0),
        "invalid annular RF feedback launch" => () -> electrons(PLAIN; max_conversions = -1),
        "must be a real 2-by-2 matrix" => () -> electrons(PLAIN; W0 = zeros(2, 3)),
        "must be finite and symmetric" => () -> electrons(PLAIN; W0 = [1 2; 3 4]),
        "requires flux_surfaces, blend_span" => () -> electrons(PLAIN; feedback = lost),
        "requires flux_surfaces, blend_span" => () -> ions(PLAIN; feedback = lost),
        "one singly charged negative species" => () -> electrons(PLAIN; electron_species = 2),
        "scale must be positive" => () -> electrons(PLAIN; scale = 0),
        "feedback needs positive baseline density" => () -> electrons(cold),
        "feedback needs positive baseline density" => () -> ions(cold),
        "must be a named tuple" => () -> ions(PLAIN; feedback = (0.4, 64)),
        "one ion and one electron channel" => () -> ions(three),
        "opposite unit charges" => () -> ions(two),
        "common prescribed quasineutral density" => () -> ions(denser),
        "one species-to-population pair for each ion" => () -> one_of(three; pairs = (2 => 1,)),
        "requires a bijection" => () -> one_of(three; pairs = (2 => 1, 3 => 1)),
        "must be positive integers" => () -> one_of(three; pairs = (2 => 1, 3 => 0)),
        "baseline violates quasineutrality" =>
            () -> one_of(setup((2.0, 1.0, 1 / 2), (2.0, 1.0, 1 / 4))),
        "requires at least two receivers" => () -> joint(three; pairs = (2 => 1,)),
        "complete live ion population mapping" => () -> joint(three; feedback = SURFACE),
        "must target distinct bound species" =>
            () -> joint(
                three;
                pairs = (2 => 1, 3 => 1),
                feedback = (; SURFACE..., ion_populations = PAIRS),
            ),
        # A plasma must have the populations for which the source was made.
        "sole matching ion population" =>
            () -> plasma(
                PLAIN,
                [beams(PLAIN, 1, 1, 1 / 2, 1) for _ = 1:2],
                1.0;
                ion_rf_heating = ions(PLAIN),
            ),
        "population order or electron differs" =>
            () -> plasma(
                three,
                [beams(three, 1, 1, 1 / 2, 1) for _ = 1:3],
                1.0;
                ion_rf_heating = one_of(three),
            ),
        "population 2 differs from ray species 3" =>
            () -> plasma(
                three,
                [beams(three, 1, m, 1 / 2, 1) for m = 1:2],
                1.0;
                ion_rf_heating = one_of(three),
            ),
    )
end
