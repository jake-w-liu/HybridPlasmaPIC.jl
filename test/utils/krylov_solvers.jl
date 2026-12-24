# Iterative solution of linear systems from products with their matrix.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC

# The second differences of a line, shifted to be well conditioned, and with a drift.
line(T, n) = Matrix{T}(SymTridiagonal(fill(5 // 2, n), fill(-1 // 1, n - 1)))
drifting(T, n) = Matrix{T}(Tridiagonal(fill(-3 // 2, n - 1), fill(3 // 1, n), fill(-1 // 2, n - 1)))
chosen(T, n) = T[(-1)^i * (1 + i / 4) for i = 1:n]

@testset "Conjugate gradients find a chosen solution, $T" for T in (Float32, Float64)
    n = 20
    A, x = line(T, n), chosen(T, n)
    b = A * x
    atol = 64eps(T) * norm(b)
    solver = H._ConjugateGradients(T, n)
    # The inverse of A is at most two.
    @test norm(H._conjugate_gradients!(solver, A, b; atol) - x) <= 4atol
    @test solver.solved && !solver.curvature_lost
    @test 1 < solver.iterations <= n
    @test H._solver_status(solver) == "residual within tolerance"

    # The inverse as a preconditioner needs a single iteration.
    solver = H._ConjugateGradients(T, n; preconditioned = true)
    M = inv(A)
    @test H._conjugate_gradients!(solver, A, b; M, atol = zero(T), rtol = sqrt(eps(T))) ≈ x
    @test (solver.solved, solver.iterations) == (true, 1)

    @test iszero(H._conjugate_gradients!(solver, A, zero(b); M, atol = zero(T)))
    @test (solver.solved, solver.iterations) == (true, 0)
end

@testset "Conjugate gradients need one iteration for each eigenvalue" begin
    A = Matrix(Diagonal(repeat([1.0, 2.0, 5.0], 4)))
    solver, b = H._ConjugateGradients(Float64, 12), ones(12)
    @test H._conjugate_gradients!(solver, A, b; atol = 1e-13) ≈ b ./ diag(A) rtol = 1e-13
    @test solver.iterations == 3
    H._conjugate_gradients!(solver, A, b; atol = 1e-13, itmax = 2)
    @test (solver.solved, solver.iterations) == (false, 2)
    @test H._solver_status(solver) == "maximum number of iterations reached"
end

@testset "A matrix that is not positive definite is noticed" begin
    solver = H._ConjugateGradients(Float64, 2; preconditioned = true)
    for A in ([1.0 0; 0 -1], [1.0 0; 0 -4], [NaN 0; 0 1])
        H._conjugate_gradients!(solver, A, [1.0, 1.0]; atol = 1e-9)
        @test (solver.solved, solver.curvature_lost, solver.iterations) == (false, true, 0)
        @test H._solver_status(solver) == "direction without positive curvature"
    end
    M, A = [1.0 0; 0 -4], [1.0 0; 0 1]
    solve() = H._conjugate_gradients!(solver, A, [1.0, 1.0]; M, atol = 1e-9)
    check_inputs("preconditioner is not positive definite" => solve)
end

@testset "GMRES finds a chosen solution, $T" for T in (Float32, Float64)
    n = 20
    A, x = drifting(T, n), chosen(T, n)
    b = A * x
    atol = 64eps(T) * norm(b)
    # The symmetric part of A is at least one, and so its inverse is at most one.
    for memory in (4, 100)
        solver, count = H._RestartedGMRES(T, n, memory), Ref(0)
        tick = () -> count[] += 1
        @test norm(H._gmres!(solver, A, b; atol, itmax = 200, tick) - x) <= 2atol
        @test length(solver.V) == min(memory, n)
        @test memory < n ? solver.iterations > memory : solver.iterations <= n
        @test count[] == solver.iterations

        # A solution as the first guess needs no iteration.
        @test H._gmres!(solver, A, b, x; atol, itmax = 200) == x
        @test solver.iterations == 0
        # A budget ends a pass early, and its result is still the best of its space.
        first_guess = zeros(T, n)
        partial = copy(H._gmres!(solver, A, b, first_guess; atol, itmax = 3))
        @test solver.iterations == 3
        space = hcat(b, A * b, A * (A * b))
        best = space * ((A * space) \ b)
        @test partial ≈ best rtol = 1e4eps(T)
    end
    @test iszero(H._gmres!(H._RestartedGMRES(T, n, 4), A, zero(b); atol = zero(T), itmax = 9))
end

@testset "A right preconditioner keeps the residual of the rows" begin
    n = 20
    A, x = drifting(Float64, n), chosen(Float64, n)
    b = A * x
    solver = H._RestartedGMRES(Float64, n, 5; right_preconditioned = true)
    @test H._gmres!(solver, A, b; N = inv(A), atol = 1e-12, itmax = 9) ≈ x rtol = 1e-13
    @test solver.iterations == 1
    N = Matrix(Diagonal(1 .+ (1:n) ./ n))
    y = H._gmres!(solver, A, b; N, atol = 1e-10, itmax = 1000)
    @test norm(b - A * y) <= 2e-10
    @test H._validate_gmres_layout(solver, n; right_preconditioned = true) === nothing
    check_inputs("GMRES workspace dimensions differ" => () -> H._validate_gmres_layout(solver, n))
end

# A preconditioner that is another matrix for each vector in the last rows.
struct Changing
    fixed::Diagonal{Float64,Vector{Float64}}
    calls::Base.RefValue{Int}
end
function LinearAlgebra.mul!(out::Vector, N::Changing, x::Vector)
    N.calls[] += 1
    mul!(out, N.fixed, x)
    out[13:20] .*= 1 + 1 / N.calls[]
    return out
end

@testset "The last rows of a preconditioner may change" begin
    n = 20
    A, x = drifting(Float64, n), chosen(Float64, n)
    b, N = A * x, Changing(Diagonal(1 .+ (1:n) ./ n), Ref(0))
    solver = H._RestartedGMRES(Float64, n, 7; right_preconditioned = true, variable_rows = 8)
    y = H._gmres!(solver, A, b; N, atol = 1e-10, itmax = 1000)
    @test norm(b - A * y) <= 2e-10
    @test solver.iterations > 7
    layout(rows) =
        H._validate_gmres_layout(solver, n; right_preconditioned = true, variable_rows = rows)
    @test layout(8) === nothing
    check_inputs("GMRES workspace dimensions differ" => () -> layout(0))
    check_inputs("GMRES workspace dimensions differ" => () -> layout(9))
end

@testset "GMRES stops at an invariant space" begin
    # The second unknown has no equation. The first row is solved, and the rest cannot be.
    solver = H._RestartedGMRES(Float64, 2, 2)
    @test H._gmres!(solver, [2.0 0; 0 0], [3.0, 0]; atol = 0.0, itmax = 9) == [1.5, 0]
    @test solver.iterations == 1
    @test H._gmres!(solver, [2.0 0; 0 0], [3.0, 1]; atol = 1e-9, itmax = 9)[1] ≈ 1.5
    @test solver.iterations == 2
end

@testset "A rotation removes the second number" begin
    for a in (0.0, -3.0, 0.5, 1e200), b in (0.0, 4.0, -1e-3)
        c, s, r = H._symmetric_rotation(a, b)
        @test r ≈ hypot(a, b)
        @test c * a + s * b ≈ r
        @test abs(s * a - c * b) <= 4eps() * r
        @test c^2 + s^2 ≈ 1
    end
end
