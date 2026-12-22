# Exact solution of positive definite linear systems.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
matrix(rows...) = [Dict{Int,Q}(row...) for row in rows]
solve(rows, load) = H._exact_linear_solve(H._exact_linear_blocks(rows), convert(Vector{Q}, load))
product(rows, x) = [sum((v * x[j] for (j, v) in row); init = Q(0)) for row in rows]

@testset "A chosen solution is found" begin
    # Two interleaved chains. The seventh unknown has no equation and stays zero.
    n = 13
    rows = [Dict{Int,Q}() for _ = 1:n]
    for i in setdiff(1:n, 7)
        rows[i][i] = 5 + 1 // (i + 2)
        foreach(j -> rows[i][j] = -2 // (i + j), intersect((i - 2, i + 2), setdiff(1:n, 7)))
    end
    blocks = H._exact_linear_blocks(rows)
    @test sort([b.unknowns for b in blocks]) == [[1, 3, 5], [2, 4, 6, 8, 10, 12], [9, 11, 13]]
    x = Q[(-1)^i * (i - 4) // (3i + 1) for i = 1:n]
    x[2], x[7], x[9], x[12] = 0.1, 0, Q(2)^300 // 7, -1 // (Q(10)^60 + 7)
    load = product(rows, x)
    load[7] = 5
    @test solve(rows, load) == x
    @test solve(rows, zeros(n)) == zeros(n)
end

@testset "A matrix can be singular modulo the first prime" begin
    p = H._EXACT_LIFT_PRIME
    @test solve(matrix((1 => p,)), [3]) == [3 // p]
    rows = matrix((1 => 1, 2 => 1), (1 => 1, 2 => 1 + p))
    @test solve(rows, product(rows, [2 // 3, -5])) == [2 // 3, -5]
end

@testset "Other matrices are refused" begin
    blocks(rows...) = () -> H._exact_linear_blocks(matrix(rows...))
    check_inputs(
        "must be symmetric" => blocks((1 => 1, 2 => 1), ()),
        "must be symmetric" => blocks((1 => 2, 2 => 1), (1 => 3, 2 => 2)),
        "needs a positive diagonal" => blocks((2 => 1,), (1 => 1, 2 => 1)),
        "is not positive definite" => blocks((1 => 1, 2 => 1), (1 => 1, 2 => 1)),
    )
end
