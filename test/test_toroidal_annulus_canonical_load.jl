module ToroidalAnnulusCanonicalLoadTests
using Test
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Manufactured flux psi(R,Z) = ALPHA*R + BETA*Z + GAMMA. Bilinear interpolation
# reproduces it exactly, so every sampled label has an exact rational oracle.
const ALPHA, BETA, GAMMA = Q(1, 4), Q(1, 8), Q(1, 2)
# Linear density N(psi) = DENSITY_A + DENSITY_B*psi on labels [-10, 10].
const DENSITY_A, DENSITY_B = Q(2), Q(1, 8)
const DENSITY_TABLE = (psi = [-10.0, 10.0], values = [0.75, 3.25])
const CHARGE, MASS = 2.0, 1.0
const TI, TE = 0.02, 0.01
const NUMERATORS = (1, 4, 1)

linear_flux(R, Z) = ALPHA * Q(R) + BETA * Q(Z) + GAMMA
linear_density(psi) = DENSITY_A + DENSITY_B * psi

function flux_table(R_data, Z_data)
    psi = [linear_flux(R, Z) for R in R_data, Z in Z_data]
    return (R = R_data, Z = Z_data, psi = psi, F = 3)
end
wide_table() = flux_table(collect(1.5:0.5:4.5), collect(-2.0:0.5:2.0))

annulus(kappa) =
    ToroidalAnnulusGrid((5, 5, 5); R0 = 3, r_inner = 0.5, r_outer = 1, elongation = kappa)

function population(mesh; missing_markers = 0)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3] * 27 - missing_markers
    p = ParticleSet{3,Float64}(count; q = CHARGE, m = MASS)
    p.id .= UInt64.(1:count)
    fill!(p.tag, UInt32(7))
    return p
end

# The represented node height uses the documented Z = kappa*r*sin(theta) rule.
node_height(mesh, i, j) = H._from_exact(
    Float64,
    Q(mesh.elongation) * Q(mesh.r[i]) * Q(H._tah_poloidal(mesh, j)[1]),
)

# One spatial point per logical cell (particles_per_cell = (1,1,1)), in the
# loader's cell order. Returns the stored point, its geometry and the exact
# physical subcell volume J(point)*prod(logical widths).
function load_points(mesh, p)
    cells = (mesh.n[1] - 1, mesh.n[2], mesh.n[3])
    points = []
    for (g, cell) in enumerate(CartesianIndices(cells))
        group = (27*(g-1)+1):(27*g)
        point = ntuple(d -> p.x[d][first(group)], 3)
        @test all(d -> all(==(point[d]), p.x[d][group]), 1:3)
        widths = ntuple(3) do d
            lo = Q(mesh.op.coordinates[d][cell[d]])
            hi = d == 1 || cell[d] < mesh.n[d] ? Q(mesh.op.coordinates[d][cell[d]+1]) : Q(1)
            @test lo < Q(point[d]) < hi
            hi - lo
        end
        geo = H._tah_point_geometry(mesh, point)
        push!(points, (; group, point, geo, volume = geo.J * prod(widths)))
    end
    return points
end

marker_flux(mesh, geo) = linear_flux(
    geo.R,
    H._from_exact(Float64, Q(mesh.elongation) * Q(geo.r) * Q(geo.trig[1])),
)

stored_rounding(weights) = sum(w -> Q(eps(w)), weights) / 2

function snapshot(p)
    return (map(copy, p.x), map(copy, p.v), copy(p.weight), copy(p.id), copy(p.tag))
end
unchanged(p, s) =
    isequal(p.x, s[1]) &&
    isequal(p.v, s[2]) &&
    isequal(p.weight, s[3]) &&
    isequal(p.id, s[4]) &&
    isequal(p.tag, s[5])

function rejects(f, ::Type{E}, fragment) where {E}
    try
        f()
    catch err
        return err isa E && occursin(fragment, sprint(showerror, err))
    end
    return false
end

@testset "Canonical load: linear moments in a manufactured field" begin
    for kappa in (1.0, 1.6)
        mesh = annulus(kappa)
        p = population(mesh)
        pe = H.load_toroidal_annulus_canonical!(
            p,
            mesh;
            equilibrium = wide_table(),
            ion_density = DENSITY_TABLE,
            ion_temperature = TI,
            electron_temperature = TE,
        )
        @test p.id == UInt64.(1:length(p.weight))
        @test all(==(UInt32(7)), p.tag)
        @test all(w -> isfinite(w) && w > 0, p.weight)
        points = load_points(mesh, p)
        @test 27 * length(points) == length(p.weight)
        gyration = Q(MASS) / Q(CHARGE)
        for entry in points
            group, geo, volume = entry.group, entry.geo, entry.volume
            # Stored velocities come in exact opposite pairs (a,b,c) <-> (4-a,4-b,4-c).
            for k = 1:27, d = 1:3
                @test p.v[d][group[k]] == -p.v[d][group[28-k]]
            end
            weights = p.weight[group]
            bound = stored_rounding(weights)
            # (1) Zeroth moment: the paired labels cancel for linear N.
            @test abs(sum(Q, weights) - linear_density(marker_flux(mesh, geo)) * volume) <= bound

            # (2) Toroidal angular momentum: sum w*L = b*(m/q)*sum(vol*n_k/216*L^2)
            # up to weight rounding, and that equals b*R^2*Ti*vol/q (the
            # canonical-Maxwellian n*u_phi = Ti*R*N'/q) to quadrature accuracy.
            X = H._tah_cartesian_point(mesh, geo)
            L = [X[1] * Q(p.v[2][m]) - X[2] * Q(p.v[1][m]) for m in group]
            numerators = [prod(NUMERATORS[s[c]] for c = 1:3) for s in CartesianIndices((3, 3, 3))]
            stored = sum(Q(weights[k]) * L[k] for k = 1:27)
            exact = DENSITY_B * gyration * volume / 216 * sum(numerators[k] * L[k]^2 for k = 1:27)
            @test abs(stored - exact) <=
                  sum(Q(eps(weights[k])) * abs(L[k]) for k = 1:27) / 2
            analytic = DENSITY_B * (X[1]^2 + X[2]^2) * Q(TI) * volume / Q(CHARGE)
            @test abs(exact - analytic) <= abs(analytic) / BigInt(10)^12
        end
        # Node pressure: the symmetric speed pair leaves N(psi_node) exactly.
        for i = 1:mesh.n[1], j = 1:mesh.n[2]
            psi = linear_flux(mesh.R[i, j], node_height(mesh, i, j))
            expected = H._from_exact(Float64, Q(CHARGE) * Q(TE) * linear_density(psi))
            @test all(==(expected), pe[i, j, :])
        end
    end
end

@testset "Canonical load: constant density reduction" begin
    for kappa in (1.0, 1.6)
        mesh = annulus(kappa)
        p = population(mesh)
        pe = H.load_toroidal_annulus_canonical!(
            p,
            mesh;
            equilibrium = wide_table(),
            ion_density = 1.5,
            ion_temperature = TI,
            electron_temperature = TE,
        )
        expected = H._from_exact(Float64, Q(CHARGE) * Q(TE) * Q(1.5))
        @test size(pe) == mesh.n
        @test all(==(expected), pe)
        for entry in load_points(mesh, p)
            weights = p.weight[entry.group]
            @test abs(sum(Q, weights) - Q(1.5) * entry.volume) <= stored_rounding(weights)
        end
        # A constant table clamped at both ends is the same constant density.
        clamped = population(mesh)
        pe_clamped = H.load_toroidal_annulus_canonical!(
            clamped,
            mesh;
            equilibrium = wide_table(),
            ion_density = (psi = [0.8, 1.7], values = [1.5, 1.5]),
            ion_temperature = TI,
            electron_temperature = TE,
            density_exterior = :edge_constant,
        )
        @test pe_clamped == pe
        @test clamped.weight == p.weight
        @test clamped.x == p.x
        @test clamped.v == p.v
    end
end

@testset "Canonical load: axisymmetric pressure and imported node samples" begin
    for kappa in (1.0, 1.6)
        mesh = annulus(kappa)
        table = wide_table()
        psi, toroidal, pressure_profile = H._tah_equilibrium_flux_samples(mesh, table)
        @test pressure_profile === nothing
        @test all(==(Q(3)), toroidal)
        for i = 1:mesh.n[1], j = 1:mesh.n[2]
            @test psi[i, j] == linear_flux(mesh.R[i, j], node_height(mesh, i, j))
        end
        seed = H._tah_axisymmetric_equilibrium_seed(
            mesh,
            merge(table, (pressure = DENSITY_TABLE,)),
        )
        @test all(b -> size(b) == mesh.n && all(isfinite, b), seed.beta)
        for i = 1:mesh.n[1], j = 1:mesh.n[2]
            expected = H._from_exact(Float64, linear_density(psi[i, j]))
            @test all(==(expected), seed.pressure[i, j, :])
        end
        p = population(mesh)
        pe = H.load_toroidal_annulus_canonical!(
            p,
            mesh;
            equilibrium = table,
            ion_density = DENSITY_TABLE,
            ion_temperature = TI,
            electron_temperature = 0,
        )
        @test all(iszero, pe)
        for i = 1:mesh.n[1], j = 1:mesh.n[2]
            @test all(==(pe[i, j, 1]), pe[i, j, :])
        end
    end
end

@testset "Canonical load: rejection publishes nothing" begin
    mesh = annulus(1.0)
    p = population(mesh)
    H.load_toroidal_annulus_canonical!(
        p,
        mesh;
        equilibrium = wide_table(),
        ion_density = 1.0,
        ion_temperature = TI,
        electron_temperature = TE,
    )
    before = snapshot(p)
    call(; kwargs...) = H.load_toroidal_annulus_canonical!(
        p,
        mesh;
        merge(
            (
                equilibrium = wide_table(),
                ion_density = DENSITY_TABLE,
                ion_temperature = TI,
                electron_temperature = TE,
            ),
            values(kwargs),
        )...,
    )

    # The node labels lie inside [0.8, 1.7], but their canonical shifts do not.
    narrow = (psi = [0.8, 1.7], values = [1.0, 2.0])
    @test rejects(() -> call(ion_density = narrow), ArgumentError, "ion density flux")
    @test unchanged(p, before)

    # A table that covers exactly the node major radii misses interior markers.
    nodes_only = flux_table([minimum(mesh.R), maximum(mesh.R)], [-2.0, 2.0])
    @test H._tah_equilibrium_flux_samples(mesh, nodes_only) isa Tuple
    @test rejects(
        () -> call(equilibrium = nodes_only),
        ArgumentError,
        "marker is outside the imported R domain",
    )
    @test unchanged(p, before)

    negative = (psi = [-10.0, 10.0], values = [-1.0, 2.0])
    @test rejects(() -> call(ion_density = negative), ArgumentError, "nonnegative")
    @test unchanged(p, before)
    @test rejects(() -> call(ion_density = 0.0), ArgumentError, "positive")
    @test unchanged(p, before)
    @test rejects(() -> call(electron_temperature = -TE), ArgumentError, "nonnegative")
    @test unchanged(p, before)
    @test rejects(() -> call(ion_temperature = 0.0), ArgumentError, "positive")
    @test unchanged(p, before)
    @test rejects(() -> call(density_exterior = :linear), ArgumentError, "density_exterior")
    @test unchanged(p, before)
    @test rejects(
        () -> call(equilibrium = (R = [2.0, 4.0], Z = [-1.0, 1.0], psi = zeros(2, 2))),
        ArgumentError,
        "requires R, Z, psi and F",
    )
    @test unchanged(p, before)

    # The edge-constant extension accepts the label range the strict call rejected.
    pe = call(ion_density = narrow, density_exterior = :edge_constant)
    @test all(x -> isfinite(x) && x > 0, pe)
    @test all(w -> isfinite(w) && w > 0, p.weight)
    @test p.id == before[4]
    @test p.tag == before[5]

    short = population(mesh; missing_markers = 27)
    short_before = snapshot(short)
    @test_throws DimensionMismatch H.load_toroidal_annulus_canonical!(
        short,
        mesh;
        equilibrium = wide_table(),
        ion_density = 1.0,
        ion_temperature = TI,
        electron_temperature = TE,
    )
    @test unchanged(short, short_before)
end
end
