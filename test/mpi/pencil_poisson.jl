# The periodic electrostatic field of a charge density that is divided between 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")

vector(grid) = ntuple(_ -> distributed_field(grid), 3)

@testset "The field of a wave is k*sin(k*x)/k^2 for the density cos(k*x)" begin
    n, lengths, modes = (6, 5, 4), (3, 5, 7), (1, -2, 1)
    k = 2pi .* modes ./ lengths
    phase(cell) = 2pi * sum(modes .* cell ./ n) + 0.3
    # The mean and the shortest wave, which has no resolved derivative, add no field.
    density(cell) = cos(phase(cell)) + 1 / 8 + cospi(cell[1])
    for T in (Float32, Float64)
        grid = distributed_fourier_grid(n, T.(lengths))
        rho, E = fill_cells!(density, distributed_field(grid)), vector(grid)
        result = distributed_poisson_field!(E, rho, grid; neutrality = :neutralize)
        for d = 1:3
            field(cell) = k[d] / sum(abs2, k) * sin(phase(cell))
            @test largest_error(field, E[d]) <= 32eps(T)
        end
        stored = [Rational{BigInt}(T(density(Tuple(I) .- 1))) for I in CartesianIndices(n)]
        charge = sum(stored) * prod(Rational{BigInt}, grid.dx)
        @test (result.source_charge, result.neutralizing_charge) == (charge, -charge)
        @test result.E === E
    end
end

@testset "A neutral density can be overwritten by the field" begin
    # At four cells, cos(2pi*z) is 1, 0, -1 and 0, which adds up to exactly zero.
    grid = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0))
    rho, E = fill_cells!(cell -> cospi(cell[3] / 2), distributed_field(grid)), vector(grid)
    result = distributed_poisson_field!((E[1], E[2], rho), rho, grid)
    @test (result.source_charge, result.neutralizing_charge) == (0, 0)
    @test largest_error(cell -> sinpi(cell[3] / 2) / 2pi, rho) <= 4eps()
    @test all(iszero, parent(E[1])) && all(iszero, parent(E[2]))
    # Two cells along each axis resolve no derivative at all.
    grid = distributed_fourier_grid((2, 2, 2), (1.0, 1.0, 1.0))
    rho, E = fill_cells!(cell -> cospi(sum(cell)), distributed_field(grid)), vector(grid)
    foreach(field -> fill!(parent(field), 7), E)
    distributed_poisson_field!(E, rho, grid)
    @test all(field -> all(iszero, parent(field)), E)
end

@testset "A refused density changes no field on any rank" begin
    grid = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0))
    rho, charged, infinite = vector(grid)
    RANK == 1 && (parent(charged)[1] = 1)
    RANK == 1 && (parent(infinite)[1] = Inf)
    # The field of a strong wave in a wide box exceeds the largest number.
    wide = distributed_fourier_grid((4, 4, 4), (1e200, 1e200, 1e200))
    strong = fill_cells!(cell -> 1e200 * cospi(cell[3] / 2), distributed_field(wide))
    E, unbounded = vector(grid), vector(wide)
    outputs = map(parent, (E..., unbounded...))
    foreach(output -> fill!(output, 7), outputs)
    solve(E, rho; options...) = distributed_poisson_field!(E, rho, grid; options...)
    function solve_without_subnormals()
        set_zero_subnormals(RANK == 1)
        try
            solve(E, rho)
        finally
            set_zero_subnormals(false)
        end
    end
    check_inputs(
        "requires exact neutral charge" => () -> solve(E, charged),
        on_rank(1, "input values must be finite") => () -> solve(E, infinite),
        "input values must be finite" => () -> distributed_poisson_field!(unbounded, strong, wide),
        on_rank(1, "must be :require or :neutralize") =>
            () -> solve(E, rho; neutrality = faulty(:ignore, :require)),
        on_rank(1, "configuration differs") =>
            () -> solve(E, rho; neutrality = faulty(:neutralize, :require)),
        on_rank(1, "nearest rounding and gradual underflow") => solve_without_subnormals,
        on_rank(1, "charge density must be") => () -> solve(E, faulty(zeros(4, 4, 4), rho)),
        on_rank(1, "must be a three-tuple") => () -> solve(faulty(E[1:2], E), rho),
        on_rank(1, "must be independent") => () -> solve(faulty((E[1], E[1], E[2]), E), rho),
    )
    @test all(output -> all(==(7), output), outputs)
end
