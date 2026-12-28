using LinearAlgebra, HybridPlasmaPIC, Test, Serialization
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const R = H.Raycon
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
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

const PLAIN = setup(DEUTERIUM)
@testset "Replay earlier conversion maps" begin
    for model in (:cld3x3,), deposition in (:midpoint, :resolved), theta in (0.0,)
        base = R.cmod_parameters(; model, kphi = 1.0)
        fields = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :kphi, :model)
        prob = R.RayconProblem(; (n => getfield(base, n) for n in fields)..., freq = 62e6)
        sampled = R.plasma_profiles(prob, 0.4)
        samples = [(sampled.n[1], sampled.T[1])]
        launch = (;
            s = 0.55,
            theta,
            W0 = [0.0 0.0; 0.0 -900.0] .* inertial_length(PLAIN.units)^2,
            sigma_span = 0.012,
            max_conversions = 1,
        )
        heat = electrons((; PLAIN..., prob); launch..., deposition)
        run() = H._tah_rf_trace_feedback(PLAIN.mesh, heat, samples)
        file = joinpath(@__DIR__, "actual-$model-$deposition-$theta.bin")
        current = run()
        @show model deposition theta Float64.(last(current))
        @test sum(last(current)) == POWER
        if "write" in ARGS
            serialize(file, current)
        else
            saved = deserialize(file)
            @show Float64.(last(saved)) first(saved) != first(current) last(saved) != last(current)
            @test first(saved) != first(current) && last(saved) != last(current)
            @test_throws "midplane mismatch" H._tah_rf_replay_map(
                run,
                (first(saved), last(current)),
                "midplane mismatch",
                deposition,
            )
            @test Base.ScopedValues.with(run, R._legacy_midplane_replay => true) == saved
            replay(rec) = H._tah_rf_replay_map(run, rec, "midplane mismatch", deposition)
            @test replay(saved) == first(saved)
            @test replay(current) == first(current)
            @test_throws "midplane mismatch" replay((first(saved), reverse(last(saved))))
            @test !R._legacy_midplane_replay[]
            @test run() == current
        end
    end
end
