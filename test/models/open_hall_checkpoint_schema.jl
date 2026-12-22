# The format number of a saved open Hall model, which tells what its file holds.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Because these fields have no fixed types, all models share the same compiled code.
const Thermal = @NamedTuple{conduction, bath, thermostat, planar_donor}
const Model = @NamedTuple{thermal, shape, model, ion_boundary}

function number(thermal; shape = CIC(), de2 = 0.0, η = 0.0, walls = nothing)
    return H._open_hall_checkpoint_schema(Model((thermal, shape, (; de2, η), walls)))
end

# Files stay readable only as long as each model keeps the number that is listed in
# docs/OPEN_HALL_HYBRID.md, here for linear and for quadratic ions.
@testset "Every kind of electron pressure keeps its documented number" begin
    plane = MixedShockOperators((3, 2), (2.0, 2.0))
    graph = H._open_hall_pressure_graph(plane)
    witness = Ref{Union{Nothing,H._OpenHallMultidimDonorWitness{2,Float64}}}(nothing)
    mixed = H._OpenHallMultidimDonor{2,Float64,typeof(graph)}(graph, witness)
    aligned = (parallel = 1, perpendicular = 0, reference_temperature = 1, magnetic_scale = 1)
    cap = (electron_mass = 1, alpha = 1)
    limited, capped = merge(aligned, cap), merge((; scalar = 1), cap)
    fixed, steady = (coefficient = 1, temperature = 1), (; outward_flux = 1)
    rising = (; outward_flux = (intercept = 1, slope = 1))
    relaxing = (coefficient = 1, temperature = (initial = 1, asymptote = 2, timescale = 1))
    finite = merge(fixed, (; heat_capacity = 1))
    # Most rows combine an option with weaker ones, which must not change the number.
    centered = [
        (nothing, nothing) => (2, 9),
        (1, nothing) => (3, 10),
        (1, (fixed, nothing)) => (4, 11),
        (1, (fixed, steady)) => (5, 12),
        ((1, 0), (fixed, steady)) => (6, 13),
        (aligned, (fixed, steady)) => (7, 14),
        (aligned, (steady, rising)) => (15, 16),
        (aligned, (relaxing, rising)) => (17, 18),
        (limited, (relaxing, rising)) => (19, 20),
        (limited, (finite, relaxing)) => (21, 22),
    ]
    in_a_row = [
        (nothing, nothing) => (66, 73),
        (1, nothing) => (67, 74),
        (capped, nothing) => (67 + 256, 74 + 256),
        (1, (finite, nothing)) => (85, 86),
    ]
    in_a_plane = [
        (nothing, nothing) => (514, 521),
        (1, nothing) => (515, 522),
        (capped, nothing) => (515 + 256, 522 + 256),
        (1, (finite, nothing)) => (533, 534),
        (aligned, nothing) => (1539, 1546),
        (limited, nothing) => (1539 + 256, 1546 + 256),
        (aligned, (nothing, finite)) => (1557, 1558),
    ]
    schemes = (
        (nothing, (;), centered),
        (Ref(nothing), (; planar = true), in_a_row),
        (mixed, (; donor_graph = graph), in_a_plane),
    )
    for (donor, options, rows) in schemes, ((κ, faces), expected) in rows
        conduction = H._open_hall_make_conduction(plane, κ; options...)
        bath = H._open_hall_make_bath(faces, Float64; donor = donor !== nothing)
        thermal = Thermal((conduction, bath, nothing, donor))
        @test (number(thermal), number(thermal; shape = TSC())) == expected
    end
    @test number(Thermal((nothing, nothing, (rate = 1, temperature = 1), nothing))) == 2 + 32
end

@testset "Shapes, walls, inertia and resistivity add their own numbers" begin
    wall(policy; options...) = H._open_hall_ion_boundary(policy, Float64, 8; options...)
    @test (number(nothing), number(nothing; shape = TSC())) == (1, 8)
    @test number(nothing; shape = PCS()) == 1 + 2048
    @test number(nothing; de2 = 1.0) == 1 + 8192
    @test number(nothing; η = 1.0) == 1 + 32768
    @test number(nothing; walls = wall((:absorbing, :absorbing))) == 1
    @test number(nothing; walls = wall((:specular, :absorbing))) == 1 + 128
    @test number(nothing; walls = wall((1 / 2, :absorbing))) == 1 + 128 + 4096
    sheath = wall((:absorbing, :absorbing); sheath_potential = (1.0, 0.0))
    @test number(nothing; walls = sheath) == 1 + 128 + 16384
end
