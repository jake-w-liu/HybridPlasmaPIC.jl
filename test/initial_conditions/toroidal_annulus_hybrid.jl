# Quiet ion loads of the toroidal annulus and the magnetic fluxes that belong to them.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# This shape uses every term of the map R = R0 + r*(a + cos(t) + d*sin(t)^2),
# Z = Z0 + r*(b + k*sin(t)).
const SHAPE = (; elongation = 1.5, vertical_shift = 0.25, radial_shift = 0.25, triangularity = 0.25)
const POINTS = 2 * 5 * 3

annulus(T = Float64; n = (3, 5, 3), shape...) =
    ToroidalAnnulusGrid(n; R0 = 3.0, r_inner = 0.5, r_outer = 1.0, Z0 = 0.5, T, shape...)

function ions(count, T = Float64; q = 2, m = 1)
    p = ParticleSet{3,T}(count; q, m)
    p.id .= 100 .+ (1:count)
    p.tag .= 7
    return p
end

@testset "The cold load gives each marker the volume of its cell in $T" for T in (Float32, Float64)
    mesh = annulus(T)
    p = ions(2POINTS, T)
    velocity = (0.5, -0.25, 1.0)
    options = (; velocity, particles_per_cell = [2, 1, 1])
    @test load_toroidal_annulus_cold!(p, mesh; number_density = 0.75, options...) === p
    @test sort(unique(p.x[1])) == [1, 3, 5, 7] / 16
    @test sort(unique(p.x[2])) ≈ 0.1:0.2:0.9 && sort(unique(p.x[3])) ≈ [1, 3, 5] / 6
    @test all(c -> all(==(velocity[c]), p.v[c]), 1:3)
    @test p.id == 100 .+ (1:2POINTS) && all(==(7), p.tag)
    for i in eachindex(p.weight)
        # On a circular section the volume element is r dr dt R dp.
        r = 0.5 + p.x[1][i]
        volume = (2pi)^2 * r * (3 + r * cospi(2 * Float64(p.x[2][i]))) / (8 * 5 * 3)
        @test p.weight[i] ≈ 0.75 * volume rtol = 4eps(T)
    end
    # The shaped section r encloses the volume V(r). The midpoint rule in r has an error from
    # the part of dV/dr that is quadratic in r. The sums over the angles are exact.
    shaped = annulus(T; n = (3, 7, 3), SHAPE...)
    cold = load_toroidal_annulus_cold!(ions(2 * 7 * 3, T), shaped; number_density = 1)
    slope = 0.25 + 0.25 / 4
    V(r) = 2pi^2 * 1.5 * r^2 * (3 + slope * r)
    missed = pi^2 * 1.5 * slope * 0.5 * 0.25^2 / 2
    @test sum(Float64, cold.weight) ≈ V(1) - V(0.5) - missed rtol = 8eps(T)
end

unit_load(mesh) = load_toroidal_annulus_cold!(ions(POINTS), mesh; number_density = 1)

# The thermal loads place 27 markers at each point of the cold load.
group(point) = 27 * (point - 1) .+ (1:27)

# Number, place, velocity moments and largest radial speed of one group. The velocity components
# point along e_R, e_phi and e_Z.
function moments(p, mesh, point)
    markers = group(point)
    x, y, Z = to_cartesian(mesh, ntuple(d -> p.x[d][first(markers)], 3))
    R, w = hypot(x, y), p.weight[markers]
    vx, vy, vz = map(v -> v[markers], p.v)
    v = hcat((x * vx + y * vy) / R, (x * vy - y * vx) / R, vz)
    number = sum(w)
    mean = v' * w / number
    spread = (v .- mean')' * (w .* (v .- mean')) / number
    fourth, fastest = sum(w .* vz .^ 4) / number, maximum(v[:, 1])
    return (; number, R, Z, mean, spread, fourth, fastest)
end

# The major radius and the height of a mesh node.
node(mesh, i, j) = (mesh.R[i, j], 0.5 + mesh.r[i] * (0.25 + 1.5 * sinpi(2 * (j - 1) / 5)))

const ROTATING = (;
    number_density = 0.75,
    ion_temperature = 1 / 16,
    electron_temperature = 1 / 32,
    angular_velocity = 1 / 8,
)
rotating!(p, mesh; change...) = load_toroidal_annulus_rotating!(p, mesh; ROTATING..., change...)

@testset "The rotating load balances the centrifugal force by the pressure" begin
    mesh = annulus(; SHAPE...)
    cold, p = unit_load(mesh), ions(27POINTS; m = 3)
    pressure = rotating!(p, mesh)
    # With m = 3 and q = 2, 3*omega^2*R*n = d/dR[(Ti + 2*Te)*n], and n = 3/4 at R = 3.
    density(R) = 0.75 * exp(3 / 64 * (R^2 - 9) / (2 * (1 / 16 + 2 / 32)))
    tolerance = 64eps()
    for point = 1:POINTS
        s = moments(p, mesh, point)
        @test all(d -> p.x[d][group(point)] == fill(cold.x[d][point], 27), 1:3)
        @test s.number ≈ density(s.R) * cold.weight[point] rtol = tolerance
        @test s.mean ≈ [0, s.R / 8, 0] atol = tolerance
        @test s.spread ≈ I / 48 atol = tolerance
        # The three-point rule also carries the fourth moment of the Maxwellian.
        @test s.fourth ≈ 3 / 48^2 rtol = tolerance
    end
    for I in CartesianIndices(pressure)
        @test pressure[I] ≈ density(mesh.R[I[1], I[2]]) / 16 rtol = tolerance
    end
    @test all(iszero, rotating!(p, mesh; electron_temperature = 0.0))
end

# Bilinear interpolation reproduces this flux exactly. The heights are in descending order.
flux(R, Z) = R / 4 + Z / 8 + R * Z / 16 + 1 / 2
function table(psi = flux; R = collect(1.5:0.5:4.5), Z = collect(3.0:-0.5:-2.0), F = 3.0)
    return (; R, Z, psi = [psi(a, b) for a in R, b in Z], F)
end
const CANONICAL = (;
    equilibrium = table(),
    ion_density = (psi = [-10.0, 10.0], values = [0.75, 3.25]),
    ion_temperature = 0.02,
    electron_temperature = 0.01,
)
canonical!(p, mesh; change...) = load_toroidal_annulus_canonical!(p, mesh; CANONICAL..., change...)

@testset "The canonical load carries flow and potential" begin
    mesh = annulus(; SHAPE...)
    cold, p = unit_load(mesh), ions(27POINTS)
    omega, Ti = 1 / 16, 0.02
    potential = (psi = [10.0, -10.0], values = [-0.3125, 0.3125])
    pressure = canonical!(p, mesh; angular_velocity = omega, electrostatic_potential = potential)
    # With m = 1 and q = 2 the density is N(psi_star)*exp(-(H - omega*P)/Ti), where
    # psi_star = psi + R*v_phi/2, N = 2 + psi_star/8 and the potential is -psi/32. The sum over
    # the Maxwellian leaves N at the mean label. Its slope moves the mean toroidal velocity.
    # The exponential is one at the first node.
    R0, Z0 = node(mesh, 1, 1)
    function expected(R, Z)
        label = 2 + (flux(R, Z) + omega * R^2 / 2) / 8
        work = omega^2 * (R^2 - R0^2) / 2 + 2 * (omega + 1 / 32) * (flux(R, Z) - flux(R0, Z0))
        return label * exp(work / Ti), R * Ti / (16 * label)
    end
    # The exponent multiplies the rounding of the flux by 2*(omega + 1/32)/Ti = 9.
    tolerance = 256eps()
    for point = 1:POINTS
        s = moments(p, mesh, point)
        density, shift = expected(s.R, s.Z)
        @test s.number ≈ density * cold.weight[point] rtol = tolerance
        @test s.mean ≈ [0, omega * s.R + shift, 0] atol = tolerance
        @test s.spread ≈ Diagonal([Ti, Ti - shift^2, Ti]) atol = tolerance
        # The points of the three-point rule lie along e_R, e_phi and e_Z.
        @test s.fastest ≈ sqrt(3Ti) rtol = tolerance
    end
    for I in CartesianIndices(pressure)
        density, _ = expected(node(mesh, I[1], I[2])...)
        @test pressure[I] ≈ 0.02 * density rtol = tolerance
    end
    # Beyond either end of its table the density can keep the value of the end.
    below, above = (psi = [5.0, 6.0], values = [1.5, 2.0]), (psi = [0.0, 0.5], values = [1.0, 1.5])
    for ion_density in (1.5, below, above)
        pressure = canonical!(p, mesh; ion_density, density_exterior = :edge_constant)
        @test all(==(0.02 * 1.5), pressure)
        numbers = [sum(p.weight[group(point)]) for point = 1:POINTS]
        @test numbers ≈ 1.5 * cold.weight rtol = tolerance
    end
end

@testset "Exponents beyond the floating-point range keep full precision" begin
    mesh = annulus(; SHAPE...)
    cold, p = unit_load(mesh), ions(27POINTS)
    # The flux is psi = R. The potential vanishes at the first node, R = 3.625. All markers have
    # the exponent 2100 or -2100, and the density brings their weights back into range.
    function load(sign; density)
        values = -sign * 2100 / 128 .* [1, 1, 0, 1, 1]
        return canonical!(
            p,
            mesh;
            equilibrium = table((R, Z) -> R),
            ion_density = density,
            ion_temperature = 1 / 64,
            electron_temperature = 0.0,
            electrostatic_potential = (; psi = [1.0, 3.6, 3.625, 3.65, 5.0], values),
        )
    end
    for sign in (1, -1)
        scale = Q(2)^(-3000sign)
        pressure = load(sign; density = (psi = [-20.0, 20.0], values = [scale, scale]))
        factor = Float64(scale * exp(big(2100.0) * sign))
        numbers = [sum(p.weight[group(point)]) for point = 1:POINTS]
        @test numbers ≈ factor * cold.weight rtol = 8eps()
        @test all(iszero, pressure)
        @test_throws "particle weight is outside" load(sign; density = 1.0)
    end
    # Bounds with too few bits for the rounding are refined.
    coarse = H._tah_canonical_exponential_bounds(Q(2100), 4)
    weight = H._tah_canonical_materialize(Float64, Q(2)^-3000, coarse, "weight")
    @test weight == Float64(big(2.0)^-3000 * exp(big(2100.0)))
    # Scaled values keep the smallest and the largest binade.
    @test H._tah_round_scaled_load(Float64, Q(3 // 4), -1074) == nextfloat(0.0)
    @test H._tah_round_scaled_load(Float64, Q(3 // 4), 1024) == ldexp(0.75, 1024)
end

@testset "Vacuum and imported fluxes give the documented field" begin
    mesh = annulus(; n = (3, 7, 3), SHAPE...)
    metric = H._tah_metric(mesh)
    # The physical field at a node, from the metric that test/meshes compares with the map.
    function field(beta, I)
        section, turn = H._tah_node(metric, H._ExactNumber(), I)
        flux = ntuple(d -> Q(beta[d][I]) / section.J, 3)
        return collect(Float64, H._tah_cartesian(section.primal, turn, flux))
    end
    # B = grad(psi) x grad(phi) + F*grad(phi) for psi = R/4 + Z/8 and F = 2 + psi/4. This psi is
    # linear in r and has two harmonics, so its discrete derivatives are exact.
    linear(R, Z) = R / 4 + Z / 8
    profile = (psi = [10.0, -10.0], values = [4.5, -0.5])
    imported = (; table(linear; F = profile)..., pressure = CANONICAL.ion_density)
    seed = H._tah_axisymmetric_equilibrium_seed(mesh, imported)
    vacuum = toroidal_annulus_vacuum_flux(mesh; strength = 3)
    for I in CartesianIndices(mesh.n)
        x, y, Z = to_cartesian(mesh, ntuple(d -> mesh.op.coordinates[d][I[d]], 3))
        R = hypot(x, y)
        psi = linear(R, Z)
        along, around = [x / R, y / R, 0], [-y / R, x / R, 0]
        @test field(vacuum, I) ≈ 3 * around / R rtol = 64eps()
        B = ([0, 0, 1 / 4] - along / 8 + (2 + psi / 4) * around) / R
        @test field(seed.beta, I) ≈ B rtol = 64eps()
        @test seed.pressure[I] ≈ 2 + psi / 8 rtol = 4eps()
    end
    # A constant flux leaves the vacuum field, and adding one changes nothing. The extrema of
    # this flux are -1/2 and 1/2.
    flux_of(psi; options...) =
        H._tah_axisymmetric_equilibrium_seed(mesh, table(psi; options...)).beta
    slab(R, Z) = clamp(Z - 1 / 2, -1 / 2, 1 / 2)
    @test flux_of((R, Z) -> 0.5) == vacuum
    @test flux_of((R, Z) -> slab(R, Z) + 2.0^40) == flux_of(slab)
    # A wall on a flux surface has no normal field.
    for slope in (1, 3, 5)
        radial = first(flux_of((R, Z) -> slope * max(R - 3.75, 0); R = [0.0, 3.75, 4.5]))
        @test all(iszero, radial[1, :, :]) && !all(iszero, radial[2, :, :])
    end
end

@testset "Loads and tables outside their range change nothing" begin
    mesh, few, p = annulus(; SHAPE...), ions(POINTS), ions(27POINTS)
    cold!(p; number_density = 1.0, options...) =
        load_toroidal_annulus_cold!(p, mesh; number_density, options...)
    zeroed() = ntuple(_ -> zeros(POINTS), 3)
    function stored(x, weight)
        labels = zeros(UInt64, POINTS), zeros(UInt32, POINTS)
        return ParticleSet{3,Float64}(x, zeroed(), weight, labels..., 1.0, 1.0)
    end
    line = zeros(POINTS)
    borrowed = unsafe_wrap(Vector{Float64}, pointer(mesh.op.temp), POINTS)
    fast = ions(27POINTS; m = nextfloat(0.0))
    cool = (; angular_velocity = 1 / 8, ion_temperature = 1e-36, electron_temperature = 0.0)
    thin_gas = (; ion_density = nextfloat(0.0), electron_temperature = 0.0)
    offset, thin, strength = Base.IdentityUnitRange(2:4), annulus(; R0 = 100.0), nextfloat(0.0)
    seed(mesh, equilibrium) = H._tah_axisymmetric_equilibrium_seed(mesh, equilibrium)
    slight = (; table()..., pressure = (psi = [-1.0, 10.0], values = [0.0, strength]))
    bent = annulus(; SHAPE...)
    bent.r[2] += 1
    contents(p) = (p.x..., p.v..., p.weight, p.id, p.tag)
    before = map(copy, (contents(few)..., contents(p)...))
    check_inputs(
        "number_density must be a finite real" => () -> cold!(few; number_density = NaN),
        "number_density must be finite" => () -> cold!(few; number_density = big"1e400"),
        "must not disappear" => () -> cold!(few; number_density = big"1e-400"),
        "number_density must be positive" => () -> cold!(few; number_density = 0.0),
        "number weight is outside" => () -> cold!(few; number_density = 1e308),
        "requires three components" => () -> cold!(few; velocity = (1.0, 1.0)),
        "velocity[2] must be a finite" => () -> cold!(few; velocity = (1.0, Inf, 1.0)),
        "positive retained charge and mass" => () -> cold!(ions(POINTS; q = 0)),
        "positive retained charge and mass" => () -> cold!(ions(POINTS; m = 0)),
        "offset arrays" => () -> cold!(few; velocity = offset),
        "offset arrays" => () -> cold!(few; particles_per_cell = offset),
        "radius cache changed" => () -> load_toroidal_annulus_cold!(few, bent; number_density = 1),
        "radius cache changed" => () -> toroidal_annulus_vacuum_flux(bent),
        "vacuum primary flux is outside" => () -> toroidal_annulus_vacuum_flux(thin; strength),
        "imported primary flux is outside" =>
            () -> seed(thin, table((R, Z) -> 1.0; R = [90.0, 110.0], F = strength)),
        "imported electron pressure is outside" => () -> seed(mesh, slight),
        "requires three counts" => () -> cold!(few; particles_per_cell = (1, 1)),
        "particles_per_cell[3]" => () -> cold!(few; particles_per_cell = (1, 1, 0)),
        "requires 60 existing particles" => () -> cold!(few; particles_per_cell = (2, 1, 1)),
        "roles overlap" => () -> cold!(stored((line, line, copy(line)), copy(line))),
        "overlaps mesh or operator" => () -> cold!(stored(zeroed(), borrowed)),
        "require grid-precision ordinary 3D host" =>
            () -> cold!(stored(map(a -> view(a, :), zeroed()), line)),
        "number_density must be positive" => () -> rotating!(p, mesh; number_density = 0.0),
        "ion_temperature must be positive" => () -> rotating!(p, mesh; ion_temperature = 0.0),
        "ion_temperature must be positive" => () -> canonical!(p, mesh; ion_temperature = 0.0),
        "must be nonnegative" => () -> rotating!(p, mesh; electron_temperature = -1.0),
        "exceeds its represented range" => () -> rotating!(p, mesh; angular_velocity = 100.0),
        "density is outside" => () -> rotating!(p, mesh; angular_velocity = 7.0),
        "density is outside" =>
            () -> rotating!(p, mesh; angular_velocity = 1.0, number_density = strength),
        "rotation electron pressure is outside" =>
            () -> rotating!(p, mesh; electron_temperature = strength, number_density = 0.1),
        "speed must be finite" => () -> rotating!(fast, mesh; ion_temperature = 1e308),
        "velocities collapse" =>
            () -> rotating!(p, mesh; ion_temperature = 1e-40, electron_temperature = 1.0),
        "must be :strict or" => () -> canonical!(p, mesh; density_exterior = :linear),
        "must be nonnegative" => () -> canonical!(p, mesh; electron_temperature = -1.0),
        "ion_density must be positive" => () -> canonical!(p, mesh; ion_density = 0.0),
        "potential must be a finite" => () -> canonical!(p, mesh; electrostatic_potential = NaN),
        "profile must be nonnegative" =>
            () -> canonical!(p, mesh; ion_density = (psi = [-10.0, 10.0], values = [-1.0, 1.0])),
        "node is outside the imported ion density flux" =>
            () -> canonical!(p, mesh; ion_density = (psi = [0.0, 0.5], values = [1.0, 1.5])),
        # The nodes reach less far inward than the markers between them.
        "marker is outside the imported R domain" =>
            () -> canonical!(p, mesh; equilibrium = table(; R = collect(extrema(mesh.R)))),
        "speed must be finite" => () -> canonical!(fast, mesh; ion_temperature = 1e308),
        "particle weight is outside" => () -> canonical!(p, mesh; thin_gas...),
        "particle weight is outside" =>
            () -> canonical!(p, mesh; thin_gas..., angular_velocity = 1 / 8),
        "rotating canonical velocities collapse" => () -> canonical!(p, mesh; cool...),
    )
    @test isequal((contents(few)..., contents(p)...), before)

    admit(; change...) = () -> H._tah_equilibrium_table(merge(CANONICAL.equilibrium, change))
    psi = CANONICAL.equilibrium.psi
    single, uneven = (psi = [1.0], values = [1.0]), (psi = [0.0, 1.0], values = [1.0])
    shifted = view([psi; psi], Base.IdentityUnitRange(2:(size(psi, 1)+1)), :)
    check_inputs(
        "requires R, Z, psi and F" => () -> H._tah_equilibrium_table((; R = 1, Z = 1, psi = 1)),
        "requires R, Z, psi and F" => admit(; extra = 1),
        "needs at least two ordinates" => admit(; Z = [1.0]),
        "must be strictly monotone" => admit(; R = [1.5, 2.0, 2.0, 3.0, 3.5, 4.0, 4.5]),
        "ordinates must be nonnegative" => admit(; R = collect(-1.0:5.0)),
        "must be a matrix indexed by R and Z" => admit(; psi = permutedims(psi)),
        "flux must be a finite real sample" => admit(; psi = fill(NaN, size(psi))),
        "offset arrays" => admit(; Z = offset),
        "offset arrays" => admit(; psi = shifted),
        "offset arrays" => admit(; F = (psi = [0.0, 1.0, 2.0], values = offset)),
        "F requires a (psi, values) table" => admit(; F = nothing),
        "F flux axis needs at least two" => admit(; F = single),
        "F requires one value per flux ordinate" => admit(; F = uneven),
        "electron pressure must be nonnegative" =>
            admit(; pressure = (psi = [0.0, 1.0], values = [0.0, -1.0])),
    )
end
