# Bilinear finite elements for div(D) = rho with D = -ε*grad(φ) on refined rectangles and boxes.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Three cells of width 1 per axis. The middle one is split.
square(; options...) = CartesianAMRHierarchy((3, 3), (3.0, 3.0), ((0, (2, 2)),); options...)
operator(mesh, material = nothing; gradient = (0, 0, 0), corners = nothing, flux = nothing) =
    H._acq_data(mesh, gradient, corners, H._acq_material_regions(mesh, material), flux)

# Integral over cell k. Simpson's rule is exact for a cubic polynomial of each coordinate.
function integral(f, mesh, k)
    axes = map(mesh.lower[k], mesh.upper[k]) do l, u
        ((l, 1 // 6), ((l + u) / 2, 2 // 3), (u, 1 // 6))
    end
    return mesh.volumes[k] * sum(p -> prod(last, p) * f(first.(p)), Iterators.product(axes...))
end

# Charge of each master for a density that is at most quadratic in each coordinate.
function load(density, mesh)
    total = zeros(Rational{BigInt}, length(mesh.masters))
    for k in eachindex(mesh.addresses), v in mesh.corners[k]
        width = mesh.upper[k] .- mesh.lower[k]
        shape(p) = prod(1 .- abs.(p .- mesh.vertices[v]) ./ width)
        charge = integral(p -> density(p) * shape(p), mesh, k)
        for (i, w) in mesh.rows[v]
            total[i] += w * charge
        end
    end
    return total
end

@testset "A bilinear potential has its exact field at points and in boxes" begin
    mesh = square()
    field((x, y)) = (-2 - 5y, -3 - 5x, 0)
    raw = [1 + 2x + 3y + 5x * y for (x, y) in mesh.vertices]
    for (k, (lower, upper)) in enumerate(zip(mesh.lower, mesh.upper))
        point = (3 .* lower .+ upper) ./ 4
        @test H._acq_field(mesh, raw, k, point) == field(point)
    end
    # The mean of a linear field is its value at the center. The box covers parts of coarse and
    # of fine cells.
    lower, upper = Q.((0.5, 1.25)), Q.((1.75, 2.5))
    @test H._acq_box_field(mesh, raw, lower, upper) == field((lower .+ upper) ./ 2)
    @test_throws "must have positive volume" H._acq_box_field(mesh, raw, lower, lower)
end

@testset "The stiffness is the integral of the gradients times the permittivity" begin
    mesh = square()
    masters = eachindex(mesh.masters)
    unit(i) = Q.(masters .== i)
    # Fields of the function of each master at a point of cell k, one per column.
    fields(k, point) = reduce(
        hcat,
        [collect(H._acq_field(mesh, H._acq_expand(mesh, unit(i)), k, point)[1:2]) for i in masters],
    )
    # The cells take these permittivities in turn: numbers, principal values and full tensors.
    for (kinds, tensors) in (
        [1] => [[1 0; 0 1]],
        [1, 5 // 2] => [[1 0; 0 1], [5//2 0; 0 5//2]],
        [3, (2, 1 // 2)] => [[3 0; 0 3], [2 0; 0 1//2]],
        [(2, 1.5f0), ((2, 1), (1, 3)), [2.0 -0.5; -0.5 1.0]] =>
            [[2 0; 0 3//2], [2 1; 1 3], [2 -1//2; -1//2 1]],
    )
        turn(k) = mod1(k, length(kinds))
        data = operator(mesh, [kinds[turn(k)] for k in eachindex(mesh.addresses)])
        stiffness = sum(eachindex(mesh.addresses)) do k
            integral(mesh, k) do point
                E = fields(k, point)
                E' * tensors[turn(k)] * E
            end
        end
        @test reduce(hcat, [H._acq_apply(data, unit(i)) for i in masters]) == stiffness
        @test data.diagonal == [stiffness[i, i] for i in mesh.free]
    end
end

@testset "The error of a smooth potential falls with the square of the cell size" begin
    # The product of two parabolas vanishes on the grounded sides of the unit square.
    parabola(x) = x * (1 - x)
    function solution(n, split)
        mesh = CartesianAMRHierarchy((n, n), (1.0, 1.0), split)
        source, data = load(p -> 2 * sum(parabola, p), mesh), operator(mesh)
        # A charge on a grounded side changes nothing.
        source[first(mesh.boundary)] = 1
        phi, report = H._acq_solve(data, source, 1e-12, 1e-14, 0)
        largest = maximum(abs, source[mesh.free])
        @test report.solved && report.source_norm == largest && report.iterations <= 2 * length(phi)
        @test report.tolerance == Q(1e-14) + Q(1e-12) * largest >= report.max_residual
        exact = [prod(parabola, mesh.vertices[mesh.masters[i]]) for i in mesh.free]
        return maximum(abs, phi - exact), 1 // 90 - H._acq_energy(data, phi)
    end
    # The energy of the exact field is 1/90. The finite elements miss the energy of their error.
    (coarse, lost), (fine, less) = solution(4, ((0, (2, 2)),)), solution(8, ((0, (2, 2)),))
    @test coarse / fine ≈ 4 rtol = 0.05
    @test lost / less ≈ 4 rtol = 0.05
    # Splitting all of four cells gives the same mesh as sixteen cells.
    all_split = ((0, (1, 1)), (0, (2, 1)), (0, (1, 2)), (0, (2, 2)))
    @test all(solution(2, (all_split..., (1, (2, 2)))) .≈ (coarse, lost))
end

@testset "A layered capacitor has the same displacement in both layers" begin
    # One volt over widths of 1 with permittivities 1 and 3 gives D = -3/4 everywhere.
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (2, 1)),); neumann = (false, true))
    layers = [x < 1 ? 1 : 3 for (x, _) in mesh.lower]
    data = operator(mesh, layers; gradient = (0.5, 0.0))
    empty = zeros(Rational{BigInt}, length(mesh.masters))
    phi, _ = H._acq_solve(data, empty, 64eps(), 0.0, 0)
    @test H._acq_means(data, mesh, phi)[1] ≈ -0.75 ./ layers rtol = 1e-13
    # Half of the work of the source at one volt is stored: 3/2 is the charge of a plate of
    # length 2.
    @test H._acq_energy(data, phi) ≈ 3 / 4 rtol = 1e-13
    @test H._acq_electrode_energy(data, phi, empty) ≈ -3 / 2 rtol = 1e-13
end

@testset "Prescribed voltages, charge and flux give a multilinear potential" begin
    # Multilinear functions belong to the finite elements, so that the solution is exact.
    # With φ = 1 + 2x/3 - y + 4xy/9, the corners have 1, 3, -2 and 4 volts.
    mesh, corners = square(), (1.0f0, 3.0f0, -2.0f0, 4.0f0)
    exact = [1 + 2x / 3 - y + 4x * y / 9 for (x, y) in mesh.vertices]
    # In vacuum, this voltage needs no charge. Its energy is the integral of (2/3 + 4y/9)^2/2
    # and (4x/9 - 1)^2/2, which is 26/3 + 7/6.
    data = operator(mesh; corners)
    @test H._acq_raw_potential(data, zeros(5)) == exact && data.electrode.field_energy == 59 // 6
    # The cross terms of the permittivity need the charge density -2*1*4/9.
    data = operator(mesh, ((2, 1), (1, 3)); corners)
    phi, _ = H._acq_solve(data, load(_ -> -8 // 9, mesh), 64eps(Float32), 0.0f0, 0)
    @test eltype(phi) === Float32
    @test H._acq_raw_potential(data, phi) ≈ exact rtol = 1024eps(Float32)
    # The mean field of a cell is the field at its center.
    centers = [(lower .+ upper) ./ 2 for (lower, upper) in zip(mesh.lower, mesh.upper)]
    means = H._acq_means(data, mesh, phi)
    @test means[1] ≈ [-2 / 3 - 4y / 9 for (_, y) in centers] rtol = 1024eps(Float32)
    @test means[2] ≈ [1 - 4x / 9 for (x, _) in centers] rtol = 1024eps(Float32)

    # A box with insulated sides, the potential x - 2y - xyz and a full tensor.
    ε = [3 1 1//2; 1 2 -1; 1//2 -1 4]
    mesh = CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), ((0, (2, 2, 2)),); neumann = true)
    @test H._acq_tensor_determinant(H._acq_material_entry(ε, Val(3))) == 31 // 2
    slope((x, y, z)) = [1 - y * z, -2 - x * z, -x * y]
    density((x, y, z)) = 2 * (ε[1, 2] * z + ε[1, 3] * y + ε[2, 3] * x)
    # Outward flux at the corners of each side, with the lower tangential axis first.
    flux = ntuple(3) do d
        ntuple(2) do side
            ntuple(4) do i
                s, t = 2 * ((i - 1) % 2), 2 * ((i - 1) ÷ 2)
                w = 2 * (side - 1)
                corner = d == 1 ? (w, s, t) : d == 2 ? (s, w, t) : (s, t, w)
                (-1)^(side - 1) * sum(ε[d, :] .* slope(corner))
            end
        end
    end
    data = operator(mesh, ε; flux = H._ace_neumann_configuration(mesh, flux))
    phi, _ = H._acq_solve(data, load(density, mesh), 64eps(), 0.0, 0)
    exact = [x - 2y - x * y * z for (x, y, z) in mesh.vertices]
    @test H._acq_raw_potential(mesh, phi) ≈ exact rtol = 1e-12
    energy = sum(eachindex(mesh.addresses)) do k
        integral(p -> slope(p)' * ε * slope(p) / 2, mesh, k)
    end
    @test H._acq_energy(data, phi) ≈ energy rtol = 1e-12

    # The flux through a side that closes around the axis y can only depend on z.
    axes = (; periodic = (false, true, false), neumann = (true, false, true))
    tube = CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), ((0, (2, 2, 2)),); axes...)
    configure(side) = H._ace_neumann_configuration(tube, ((side, 0), (0, 0), (0, 0)))
    @test configure((1, 1, 2, 2)) == (((1, 1, 2, 2), 0), (0, 0), (0, 0))
    @test_throws "must match across periodic seams" configure((1, 2, 1, 2))
end

@testset "Materials keep their simplest form and their borders" begin
    # Another cell of the same mesh is split.
    mesh = square()
    moved = CartesianAMRHierarchy((3, 3), (3.0, 3.0), ((0, (3, 3)),))
    regions(material) = H._acq_material_regions(mesh, material)
    everywhere(ε) = Dict((0, (i, j)) => ε for i = 1:3 for j = 1:3)
    @test regions(nothing) === regions(1) === regions(fill(1.0f0, 12)) === nothing
    @test regions(2) == regions((2, 2.0)) == regions([2 0; 0 2]) == everywhere(2)
    @test regions([2 0; 0 3]) == regions((2, 3)) == everywhere((2, 3))
    # A split without a border inside is forgotten, and a new split inherits the material.
    column(mesh) = [1 + floor(Int, x) for (x, _) in mesh.lower]
    @test regions(column(mesh)) == Dict((0, (i, j)) => i for i = 1:3 for j = 1:3)
    @test H._acq_material_coefficients(moved, regions(column(mesh))) == column(moved)
    # One coarse cell cannot hold a border.
    border = regions([address == (1, (3, 3)) ? 5 : 2 for address in mesh.addresses])
    @test border[(1, (3, 3))] == 5 && length(border) == 12
    @test_throws "merge distinct dielectric regions" H._acq_material_coefficients(moved, border)

    refuse(ε) = () -> regions(ε)
    check_inputs(
        "relative permittivity must be finite and positive" => refuse(0),
        "requires one value per leaf" => refuse([1, 2]),
        "requires a diagonal or square tensor" => refuse((1, 2, 3)),
        "shape must match mesh dimension" => refuse([1 0 0; 0 1 0; 0 0 1]),
        "entries must be finite real values" => refuse(((1, Inf), (Inf, 1))),
        "must be symmetric" => refuse(((1, 0), (1, 1))),
        "strictly positive definite" => refuse(((1, 2), (2, 1))),
        # The determinant is -7/16, while the minors of order one and two are positive.
        "strictly positive definite" =>
            () -> H._acq_material_entry([1 1//2 1//2; 1//2 1 -3//4; 1//2 -3//4 1], Val(3)),
    )
end

@testset "A failed solve, a lost range and a changed operator are refused" begin
    mesh, insulated = square(), square(; neumann = true)
    data, thin = operator(mesh), operator(mesh, 1 // 1000)
    changed, altered = operator(mesh), operator(mesh)
    changed.diagonal[1] += 1
    altered.integers.stencils[1][1] += 1
    source = load(_ -> 1, mesh)
    solve(charge, on = data; rtol = 0.0, atol = 1.0, maxiter = 0) =
        () -> H._acq_solve(on, charge, rtol, atol, maxiter)
    # Charges that are x times the largest diagonal at the corners of the split cell and y times
    # at its center, which is the third unknown. The diagonals are 17/6 and 8/3 there.
    function charge(x, y)
        q = zeros(Rational{BigInt}, length(mesh.masters))
        q[mesh.free] .= data.scale .* Q.((x, x, y, x, x))
        return q
    end
    huge = floatmax()
    check_inputs(
        "failed original residual/status admission" =>
            solve(source; rtol = 1e-14, atol = 0.0, maxiter = 1),
        "must equal the prescribed outward flux" => solve(source, operator(insulated)),
        "scaled tolerance exceeds" => solve(source, thin; atol = huge),
        "scaled source exceeds" => solve(source * big(10)^400),
        "preconditioner exceeds" => solve(charge(0.0, 0.95huge)),
        "matvec exceeds" => solve(charge(-0.85huge, 0.85huge)),
        "mean electric field exceeds" =>
            () -> H._acq_means(data, mesh, [huge, -huge, -huge, -huge, huge]),
        "free potential length differs" => () -> H._acq_raw_potential(mesh, [1.0]),
        "mesh binding changed" => () -> H._acq_validate(data, square(), (0, 0)),
        "operator cache changed" => () -> H._acq_validate(changed, mesh, (0, 0, 0)),
        "operator cache changed" => () -> H._acq_validate(altered, mesh, (0, 0, 0)),
        "operator cache changed" => () -> H._acq_validate(data, mesh, (1, 0)),
    )
    # The third component of a gradient has no meaning in the plane.
    for gradient in ((0, 0, 0), (0, 0))
        @test H._acq_validate(data, mesh, gradient) === nothing
    end
end
