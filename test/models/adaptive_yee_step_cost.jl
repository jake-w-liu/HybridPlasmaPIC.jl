# Temporary measurement: the cost of one step of the adaptive Yee hybrid model.
using HybridPlasmaPIC, Test, Main.TestSupport
import Profile
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const DENSITY, YEE_DT = 4, 1 / 64

ion(x, v; q = 4.0) = (position = x, velocity = v, charge = q, mass = 4.0)
yee_mesh(refinements = ()) =
    CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), refinements; periodic = true)
function flux(topology, field)
    return map(topology.faces) do face
        area = prod(face.upper[d] - face.lower[d] for d = 1:3 if d != face.axis)
        return Q(field(face.lower)[face.axis]) * area
    end
end
function yee(field, ions, density = DENSITY; mesh = yee_mesh(), max_iterations = 40, kwargs...)
    magnetic = flux(AdaptiveYeeTopology(mesh), field)
    fields = (dt = YEE_DT, edge_atol = 1e-8, face_atol = 1e-8, max_iterations)
    orbits = (position_atol = 1e-12, velocity_atol = 1e-12, max_orbit_iterations = 40)
    return AdaptiveYeeHybridPIC(mesh, magnetic, ions, density; fields..., orbits..., kwargs...)
end
lattice(velocity) =
    [ion((i + 0.25, j + 0.375, k + 0.6875), velocity(i)) for k = 0:1 for j = 0:1 for i = 0:1]
shear(x) = (1.0, iszero(x[1]) ? 0.25 : -0.25, 0.0)
const MOVING = lattice(i -> (0.0, iseven(i) ? 0.25 : -0.25, 0.0))
const RESTING = [ion((0.3125, 0.4375, 0.65625), (0.0, 0.0, 0.0))]
const PATH = AdaptiveYeePathIonDensity(DENSITY)
const REFINED = yee_mesh(((0, (1, 1, 1)),))
line(items...) = println(stderr, "COST ", join(items, " "))
digits2(x) = ndigits(numerator(x); base = 2) + ndigits(denominator(x); base = 2)

const CASES = (
    resting = () -> yee(_ -> (0.5, 0.25, 1.0), RESTING),
    resting_heat = () ->
        yee(_ -> (0.5, 0.25, 1.0), RESTING; electron_heat = 1, electron_diffusivity = 1),
    resting_refined = () -> yee(_ -> (0.5, 0.25, 1.0), RESTING; mesh = REFINED),
    moving = () -> yee(shear, MOVING),
    moving_resistive = () -> yee(shear, MOVING; resistivity = 1 / 16, electron_heat = 0),
    moving_path = () -> yee(shear, MOVING, PATH),
    barotropic = () -> yee(shear, MOVING, PATH; electron_pressure = 1 // 4),
    entropy = () -> yee(shear, MOVING, PATH; electron_entropy = [Q(8 + i, 4) for i = 1:8]),
    refined_path = () -> yee(shear, MOVING, PATH; mesh = REFINED),
)

@testset "costs" begin
    for name in keys(CASES)
        build = CASES[name]
        step!(build())
        construction = @elapsed model = build()
        steps = [@elapsed(step!(model)) for _ = 1:3]
        state = adaptive_yee_hybrid_state(model)
        line(
            name,
            "construction", round(construction; digits = 3),
            "steps", round.(steps; digits = 3),
            "iterations", state.receipt.iterations,
            "bits of the flux", maximum(digits2, state.magnetic),
            "bits of the energy", digits2(state.receipt.magnetic_energy_after),
            "bits of the residual", digits2(state.receipt.max_edge_residual),
        )
        flush(stderr)
    end
    for name in (:moving_path, :resting)
        model = CASES[name]()
        step!(model)
        Profile.clear()
        Profile.init(; n = 10^7, delay = 0.002)
        Profile.@profile step!(model)
        line("PROFILE", name)
        io = IOContext(stderr, :displaysize => (4000, 200))
        Profile.print(io; format = :tree, mincount = 60, maxdepth = 45, noisefloor = 2)
        flush(stderr)
    end
    @test true
end
