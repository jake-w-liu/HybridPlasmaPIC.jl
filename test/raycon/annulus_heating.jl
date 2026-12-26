# Power that rays lose inside an annulus, and its arrival at the electrons and ions there.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

annulus(; shape...) =
    ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64, shape...)
const MESH = annulus()
const PROBLEM = H.Raycon.cmod_parameters()
const UNITS = PlasmaUnits(1e20, 1.0, PROBLEM.cnst.mp, PROBLEM.cnst.e, 4e-7 * pi, PROBLEM.cnst.c)

# One ray with the places (R, Z) and the energy that each species has taken before each place.
function path(places, dep; sigma = float.(0:(length(places)-1)), status = :end_of_span)
    y = reduce(hcat, [[place..., 0.0, 0.0] for place in places])
    return (; sigma, y, dep, status)
end
trace(paths...) = (rays = [(; p.status) for p in paths], amplitude = collect(paths))
# The first segment has its middle at r = 0.35 in the outer midplane. The second one lies outside.
const PLACES = [(2.3, 0.0), (2.4, 0.0), (2.9, 0.0)]
const TAKEN = [0.0 0.1 0.15; 0.0 0.2 0.3; 0.0 0.05 0.05]
const ORDINARY = trace(path(PLACES, TAKEN), (; status = :parent_absorbed))

electrons(mesh, traced = ORDINARY; electron_species = 1, electron_power = 3, options...) =
    raycon_annulus_heating(mesh, PROBLEM, traced; electron_species, electron_power, options...)
function ions(mesh, traced = ORDINARY; options...)
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4, deposition_scale = 1)
    return raycon_annulus_ion_heating(mesh, UNITS, PROBLEM, traced; receiver..., options...)
end
# One launch with two receivers.
const RECEIVERS = ((ray_species = 2,), (ray_species = 3,))
const JOINT = (receivers = RECEIVERS, launch_power = Q(1 // 4), calibration = 1)
joint(traced) = H._tah_joint_ion_ray_maps(MESH, PROBLEM, traced, JOINT)

@testset "Each species takes its part of the launch" begin
    source = electrons(MESH)
    @test source.annulus_power == 3 * Q(0.1) / Q(0.15)
    heating = ions(MESH)
    power = heating.node_power
    @test heating.annulus_power == Q(0.2) / 4 == 3 * sum(power)
    @test heating.outside_power == (Q(0.3) - Q(0.2)) / 4
    powers, shares = joint(ORDINARY)
    @test powers[1] == power && 3 * sum(powers[2]) == Q(0.05) / 4
    @test shares.receivers == [(heating.annulus_power, heating.outside_power), (Q(0.05) / 4, 0)]
    @test shares.other == Q(0.15) / 4
    @test shares.unallocated == (1 - Q(0.3) - Q(0.05) - Q(0.15)) / 4
end

@testset "The nodes around a segment share its power, $name" for (name, shape) in (
    ("circular", (;)),
    ("elongated", (; elongation = 1.5)),
    ("shifted", (; elongation = 1.5, Z0 = 1 / 8, vertical_shift = 1 / 16, radial_shift = 1 / 32)),
    ("triangular", (; radial_shift = 1 / 32, triangularity = 1 / 8)),
)
    # Linear weights reproduce the coordinates of the middle of the segment.
    mesh, (xi, turn) = annulus(; shape...), (0.1, 0.3)
    R, _, Z = to_cartesian(mesh, (xi, turn, 0.0))
    power = ions(mesh, trace(path([(R, Z), (R, Z)], [0 0.1; 0 0.2; 0 0]))).node_power
    @test 3 * sum(power) == Q(0.2) / 4
    middle = [sum(power .* node) for node in (0:2, (0:4)')] ./ sum(power) .* mesh.dx[1:2]
    @test Float64.(middle) ≈ [xi, turn] atol = 1e-14
end

@testset "The plasma takes the power of the rays" begin
    # The plasma rests in equilibrium, so its kinetic energy is the work on the ions.
    h, rate = 1 / 1024, Q(1 // 1024)
    function heated(; source...)
        p = ParticleSet{3,Float64}(2^3 * 2 * 5 * 3; q = 1, m = 2)
        load_toroidal_annulus_cold!(p, MESH; number_density = 1, particles_per_cell = (2, 2, 2))
        beta0 = toroidal_annulus_vacuum_flux(MESH; strength = 1.0)
        plasma = (; beta0, pe0 = fill(1 / 8, MESH.n), pressure_reservoir = (1 / 8, 1 / 8))
        st = init!(ToroidalAnnulusHybridPIC(MESH, [p]; plasma..., source...), [p])
        step!(st, [p], h)
        return p, toroidal_annulus_diagnostics(st, [p])
    end
    source, heating = electrons(MESH), ions(MESH)
    _, d = heated(; rf_heating = source)
    @test d.rf_heating.cumulative_work == rate * source.annulus_power
    p, d = heated(; ion_rf_heating = heating)
    mapped, receipt = rate * heating.annulus_power, d.ion_rf_heating
    @test iszero(receipt.total_pending) && receipt.cumulative_work.ideal == mapped
    @test receipt.cumulative_partition.mapped_absorption == mapped
    energy = sum(i -> p.weight[i] * sum(v -> v[i]^2, p.v), eachindex(p.weight))
    @test energy ≈ Float64(mapped) rtol = 1e-10
    # Equilibrium velocities near 1e-14 times the mass 15 bound the momentum.
    @test maximum(v -> abs(sum(p.weight .* v)), p.v) <= 1e-12
end

@testset "Refused traces and options" begin
    absent = trace(path(PLACES, zero(TAKEN)))
    along(dep; places = PLACES, options...) = trace(path(places, dep; options...))
    falling, early = [0 0.2 0.1; 0 0 0; 0 0 0], [0.1 0.2 0.3; 0 0 0; 0 0 0]
    instant = (; sigma = [0.0, 0.0, 1.0])
    inverse = [(-0.1, 0.0), (2.4, 0.0), (2.9, 0.0)]
    hidden = trace(path(PLACES, TAKEN), path(PLACES, TAKEN; status = :parent_absorbed))
    root = trace((; status = :parent_absorbed))
    source(traced; options...) = () -> electrons(MESH, traced; options...)
    receiver(traced = ORDINARY; options...) = () -> ions(MESH, traced; options...)
    check_inputs(
        "with amplitude transport" => source((; rays = [])),
        "one amplitude trajectory per ray" => source((rays = [], amplitude = [])),
        "complete ray and amplitude result" => source(along(TAKEN; status = :max_steps)),
        "launch ray cannot have an absorbed parent" => receiver(root),
        "absorbed parent must have no history" => source(hidden),
        "absorbed parent must have no history" => receiver(hidden),
        "absorbed parent must have no history" => () -> joint(hidden),
        "invalid Raycon trajectory" => source(along(TAKEN .* NaN)),
        "invalid Raycon trajectory" => source(along(TAKEN[1:2, :])),
        "no positive deposited history" => source(absent),
        "invalid Raycon selected deposition" => source(along(early)),
        "ordered, nondecreasing absorption" => source(along(falling)),
        "ordered, nondecreasing absorption" => source(along(TAKEN; instant...)),
        "nonpositive major radius" => source(along(TAKEN; places = inverse)),
        "select a negative-charge channel" => source(ORDINARY; electron_species = 2),
        "electron_power must be positive" => source(ORDINARY; electron_power = 0),
        "one-based species and population" => receiver(; ion_species = 0),
        "one-based species and population" => receiver(; population = 0),
        "positive finite species charge" => receiver(; ion_species = 1),
        "exceeds the managed launch" => receiver(; deposition_scale = 4),
        "absorption must start at zero" => () -> joint(along(early)),
        "time must be ordered" => () -> joint(along(TAKEN; sigma = [0.0, 2.0, 1.0])),
        "absorption must be nondecreasing" => () -> joint(along(falling)),
        "inadmissible trajectory segment" => () -> joint(along(TAKEN; instant...)),
        "exceeds the calibrated launch" => () -> joint(along(4 .* TAKEN)),
    )
end
