# The format number of a saved open Hall model and the names of the laws in its settings.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Because these fields have no fixed types, all models share the same compiled code.
const Thermal = @NamedTuple{conduction, bath, thermostat, planar_donor, faces, rtol, atol}
const Model = @NamedTuple{thermal, shape, model, ion_boundary, work}
const PLANE = MixedShockOperators((3, 2), (2.0, 2.0))
heat(conduction, bath, thermostat, donor) =
    Thermal((conduction, bath, thermostat, donor, (1, 1), 0, 0))

function number(
    thermal;
    shape = CIC(),
    de2 = 0.0,
    η = 0.0,
    walls = nothing,
    friction = nothing,
    faces = nothing,
    pressure_force = :pressure_gradient,
)
    work = (; inertia = (; friction), hall = (; faces, pressure_force))
    return H._open_hall_checkpoint_schema(Model((thermal, shape, (; de2, η), walls, work)))
end

# Files stay readable only as long as each model keeps its laws' names and the number that is
# listed in docs/OPEN_HALL_HYBRID.md, here for linear and for quadratic ions.
@testset "Every kind of electron pressure keeps its documented number and its names" begin
    graph = H._open_hall_pressure_graph(PLANE)
    witness = Ref{Union{Nothing,H._OpenHallMultidimDonorWitness{2,Float64}}}(nothing)
    mixed = H._OpenHallMultidimDonor{2,Float64,typeof(graph)}(graph, witness)
    aligned = (parallel = 1, perpendicular = 0, reference_temperature = 1, magnetic_scale = 1)
    cap = (electron_mass = 1, alpha = 1)
    limited, capped = merge(aligned, cap), merge((; scalar = 1), cap)
    fixed, steady = (coefficient = 1, temperature = 1), (; outward_flux = 1)
    rising = (; outward_flux = (intercept = 1, slope = 1))
    relaxing = (coefficient = 1, temperature = (initial = 1, asymptote = 2, timescale = 1))
    finite = merge(fixed, (; heat_capacity = 1))
    scalar, tensor = :insulated_mixed_graph_scalar, :insulated_mixed_graph_monotone_tensor
    row, capping = :insulated_planar_scalar, :_hot_donor_cap_ssp43
    # Most rows combine an option with weaker ones, which must not change the number. Each row
    # names the law that it adds, and the entry of a limited heat flow.
    centered = [
        (nothing, nothing, :conservative_enthalpy_upwind_sbp_v1) => (2, 9),
        (1, nothing, :insulated_orthogonal_edges_v1) => (3, 10),
        (1, (fixed, nothing), :local_robin_sbp_face_v1) => (4, 11),
        (1, (fixed, steady), :mixed_prescribed_robin_sbp_face_v1) => (5, 12),
        ((1, 0), (fixed, steady), :insulated_diagonal_conductivity_edges_v1) => (6, 13),
        (aligned, (fixed, steady), :insulated_spitzer_entropy_edges_v1) => (7, 14),
        (aligned, (steady, rising), :affine_prescribed_robin_sbp_face_v1) => (15, 16),
        (aligned, (relaxing, rising), :relaxing_robin_sbp_face_v1) => (17, 18),
        (limited, (relaxing, rising), :insulated_limited_spitzer_entropy_edges_v1) => (19, 20),
        (limited, (finite, relaxing), :finite_capacity_robin_sbp_face_v1) => (21, 22),
    ]
    in_a_row = [
        (nothing, nothing, :planar_sbp_donor_ssp43_v1) => (66, 73),
        (1, nothing, :insulated_planar_scalar_ssp43_v1) => (67, 74),
        (capped, nothing, (Symbol(row, capping, :_v1), :planar_heat_flux_limit)) => (323, 330),
        (1, (finite, nothing), :finite_capacity_robin_planar_ssp43_v1) => (85, 86),
    ]
    in_a_plane = [
        (nothing, nothing, :mixed_graph_donor_ssp43_v1) => (514, 521),
        (1, nothing, :insulated_mixed_graph_scalar_ssp43_v2) => (515, 522),
        (capped, nothing, (Symbol(scalar, capping, :_v2), :mixed_heat_flux_limit)) =>
            (771, 778),
        (1, (finite, nothing), :finite_capacity_robin_mixed_donor_ssp43_v2) => (533, 534),
        (aligned, nothing, Symbol(tensor, :_ssp43_v2)) => (1539, 1546),
        (limited, nothing, (Symbol(tensor, capping, :_v2), :mixed_tensor_heat_flux_limit)) =>
            (1795, 1802),
        (aligned, (nothing, finite), :finite_capacity_robin_mixed_donor_ssp43_v2) =>
            (1557, 1558),
    ]
    schemes = (
        (nothing, (;), centered),
        (Ref(nothing), (; planar = true), in_a_row),
        (mixed, (; donor_graph = graph), in_a_plane),
    )
    for (donor, options, rows) in schemes, ((κ, faces, names), expected) in rows
        conduction = H._open_hall_make_conduction(PLANE, κ; options...)
        bath = H._open_hall_make_bath(faces, Float64; donor = donor !== nothing)
        thermal = heat(conduction, bath, nothing, donor)
        @test (number(thermal), number(thermal; shape = TSC())) == expected
        settings = H._open_hall_thermal_config(thermal)
        listed = Any[keys(settings)..., values(settings)...]
        @test all(in(listed), names isa Symbol ? (names,) : names)
    end
    relaxed = heat(nothing, nothing, (rate = 1, temperature = 1), nothing)
    @test number(relaxed) == 2 + 32
    law = H._open_hall_thermal_config(relaxed).thermostat_policy
    @test law == :stage_volumetric_temperature_relaxation_v1
end

@testset "Shapes, walls, inertia and resistivity add their own numbers and names" begin
    wall(policy; options...) = H._open_hall_ion_boundary(policy, Float64, 8; options...)
    @test (number(nothing), number(nothing; shape = TSC())) == (1, 8)
    @test number(nothing; shape = PCS()) == 1 + 2048
    @test number(nothing; de2 = 1.0) == 1 + 8192
    @test number(nothing; η = 1.0) == 1 + 32768
    @test number(nothing; η = 1.0, friction = 1) == 1 + 32768 + 65536
    @test number(nothing; walls = wall((:absorbing, :absorbing))) == 1
    @test number(nothing; walls = wall((:specular, :absorbing))) == 1 + 128
    @test number(nothing; walls = wall((1 / 2, :absorbing))) == 1 + 128 + 4096
    @test number(nothing; faces = 1) == 1 + 131072
    @test number(nothing; pressure_force = :enthalpy_gradient) == 1 + 524288
    sheath = wall((:absorbing, :absorbing); sheath_potential = (1.0, 0.0))
    @test number(nothing; walls = sheath) == 1 + 128 + 16384
    # The shape gives its name to the deposit and to the interpolation.
    for (shape, name) in ((CIC(), "_cic_"), (TSC(), "_tsc_"), (PCS(), "_pcs_"))
        model, none = (; de2 = 0.0, η = 0.0), ntuple(_ -> (), 6)
        (; moments, gather) = H._open_hall_configuration(PLANE, model, none..., shape)
        @test occursin(name, String(moments)) && occursin(name, String(gather))
    end
end
