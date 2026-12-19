module TestExactLinearSolve
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

solve(rows, rhs) = H._exact_linear_solve(H._exact_linear_blocks(rows), convert(Vector{Q}, rhs))
product(rows, x) = [sum((v * x[j] for (j, v) in row); init = zero(Q)) for row in rows]

@testset "Exact lifting returns the chosen rational solution" begin
    # Two interleaved chains, so the unknowns form separate blocks. Unknown 7
    # has an empty row and is held at zero.
    n = 13
    rows = [Dict{Int,Q}() for _ = 1:n]
    for i = 1:n
        i == 7 && continue
        rows[i][i] = 5 + 1 // (i + 2)
        for j in (i - 2, i + 2)
            1 <= j <= n && j != 7 && (rows[i][j] = -2 // (i + j))
        end
    end
    blocks = H._exact_linear_blocks(rows)
    @test sort([b.unknowns for b in blocks]) == [[1, 3, 5], [2, 4, 6, 8, 10, 12], [9, 11, 13]]
    # Signs, zeros, exact stored floats and a wide range of sizes.
    chosen = Q[(-1)^i * (i - 4) // (3i + 1) for i = 1:n]
    chosen[2], chosen[9], chosen[7] = Q(0.1), Q(big(2)^300 + 1) // 7, 0
    chosen[12] = -1 // Q(big(10)^60 + 7)
    rhs = product(rows, chosen)
    @test solve(rows, rhs) == chosen
    @test all(iszero, solve(rows, zeros(Q, n)))
    @test solve(rows, 2 .* rhs) == 2 .* chosen
end

@testset "Exact lifting handles singular residues and rejects other matrices" begin
    prime = H._EXACT_LIFT_PRIME
    # These matrices are singular modulo the first prime but regular over Q.
    @test solve([Dict{Int,Q}(1 => prime)], [3]) == [3 // prime]
    rows = [Dict{Int,Q}(1 => 1, 2 => 1), Dict{Int,Q}(1 => 1, 2 => 1 + prime)]
    @test solve(rows, product(rows, [2 // 3, -5])) == [2 // 3, -5]
    for rows in (
        [Dict{Int,Q}(1 => 1, 2 => 1), Dict{Int,Q}()],
        [Dict{Int,Q}(1 => 2, 2 => 1), Dict{Int,Q}(1 => 3, 2 => 2)],
        [Dict{Int,Q}(2 => 1), Dict{Int,Q}(1 => 1, 2 => 1)],
        [Dict{Int,Q}(1 => 1, 2 => 1), Dict{Int,Q}(1 => 1, 2 => 1)],
    )
        @test_throws ArgumentError H._exact_linear_blocks(rows)
    end
end
end
