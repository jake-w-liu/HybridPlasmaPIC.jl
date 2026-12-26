# Projection onto fields without divergence and without normal field or current at both walls.
using HybridPlasmaPIC, Random, Test, Main.TestSupport

const H = HybridPlasmaPIC

# Product of two fields in which the nodes at the walls have half the weight.
function product(a, b)
    weight(I) = I[1] in (1, size(a[1], 1)) ? 0.5 : 1.0
    return sum(weight(I) * a[c][I] * b[c][I] for c = 1:3 for I in CartesianIndices(a[c]))
end
largest(a) = maximum(c -> maximum(abs, c), a)
distance(a, b) = largest(map(-, a, b))

@testset "The projection removes a known correction" begin
    # The wave y + z between the walls satisfies all conditions. The input also has a constant
    # normal field and a wave with divergence and with a normal current at the right wall.
    for nx in (3, 4)
        op = MixedShockOperators((nx, 4, 4), (nx - 1.0, 2pi, 2pi))
        wave = [sinpi((y + z - 2) / 2) / 8 for x = 1:nx, y = 1:4, z = 1:4]
        inside = [1 < x < nx for x = 1:nx, y = 1:4, z = 1:4]
        right = [x == nx for x = 1:nx, y = 1:4, z = 1:4]
        exact = (zero(wave), inside .* wave, .-inside .* wave)
        change = 2 .* right .* wave
        input = (fill(1 / 16, op.n), exact[2] .+ wave .- change, exact[3] .+ wave .+ change)
        work = MixedHallProjectionWorkspace(op)
        out, rate = map(similar, input), map(similar, input)
        report = project_mixed_field!(out, input, op, work)
        @test distance(out, exact) <= 128eps()
        @test Float64(report.energy_before) ≈ product(input, input) / 2
        @test Float64(report.energy_after) ≈ product(exact, exact) / 2
        removed = map(-, input, exact)
        @test Float64(report.correction_energy) ≈ product(removed, removed) / 2
        @test distance(report.correction, removed) <= 128eps()
        # The projection of a rate keeps its product with a field that satisfies the conditions.
        report = project_mixed_rate!(rate, input, exact, op, work)
        @test distance(rate, exact) <= 128eps()
        @test abs(report.power_change) <= 128eps()
        @test Float64(report.state_norm_squared) ≈ product(exact, exact)
        @test Float64(report.actual_correction_norm_squared) ≈ product(removed, removed)
    end
end

@testset "A rate keeps the solved correction when componentwise rounding breaks orthogonality" begin
    op = MixedShockOperators((3, 4), (2.0, 2π))
    work = MixedHallProjectionWorkspace(op)
    B, rate = ntuple(_ -> ntuple(_ -> zeros(op.n), 3), 2)
    out = map(similar, rate)
    sine, cosine = [0, 1, 0, -1], [1, 0, -1, 0]
    B[1][2, :] .= cosine
    B[2][1, :] .= -sine
    B[2][3, :] .= sine
    # For a left sine of amplitude t, a correction with middle cosine a has left and right
    # sine amplitudes t-a and a. Minimizing 2a²+(t-a)²+a² gives a=t/4. The right sine rounds
    # away on subtraction from 3/2, so the represented change would have nonzero work.
    t = eps() / 4
    rate[2][1, :] .= t .* sine
    rate[2][3, :] .= 3 / 2
    report = project_mixed_rate!(out, rate, B, op, work)
    @test report.solve.equation.passed && report.solve.constraints.passed
    @test report.correction[1][2, :] ≈ t / 4 .* cosine rtol = 16eps()
    @test report.correction[2][1, :] ≈ 3t / 4 .* sine rtol = 16eps()
    @test report.correction[2][3, :] ≈ t / 4 .* sine rtol = 16eps()
    @test Float64(report.solve.subtraction_defect) ≈ 3t / 4 rtol = 16eps()
    @test report.solve.constraints.divergence == t
    @test out == rate && iszero(report.actual_correction_norm_squared)
    @test report.work_passed && iszero(report.power_change)

    # At t = 3eps/2 the right sine still rounds away. But 3t²/4 now exceeds u² times the
    # projected norm squared, u²(9/2+t²/4), so the identity is no longer an admissible rounding.
    old = map(copy, out)
    rate[2][1, :] .= 3eps() / 2 .* sine
    @test_throws MixedHallProjectionError project_mixed_rate!(out, rate, B, op, work)
    @test out == old
end

@testset "Properties of the projection on $n cells in $T" for T in (Float32, Float64),
    n in ((17, 6), (9, 4, 5), (3, 1))

    op = MixedShockOperators(n, ntuple(d -> T(d == 1 ? (n[1] - 1) / 8 : d), length(n)))
    work, rng = MixedHallProjectionWorkspace(op), Xoshiro(7)
    noise() = ntuple(_ -> randn(rng, T, n), 3)
    function project(field)
        projected = map(similar, field)
        project_mixed_field!(projected, field, op, work)
        return projected
    end
    input, feasible = noise(), project(noise())
    out = project(input)
    # The result satisfies all conditions.
    divergence, current = zeros(T, n), map(similar, out)
    mixed_divergence!(divergence, out, op)
    mixed_curl!(current, out, op)
    @test maximum(abs, divergence) <= 200eps(T) / op.dx[1]
    for i in (1, n[1])
        @test all(iszero, selectdim(out[1], 1, i))
        @test maximum(abs, selectdim(current[1], 1, i)) <= 200eps(T) / op.dx[1]
    end
    # What it removes is orthogonal to every field that satisfies them.
    removed = map(-, input, out)
    scale = sqrt(product(feasible, feasible) * product(removed, removed))
    @test abs(product(feasible, removed)) <= 100eps(T) * scale
    @test distance(project(out), out) <= 100eps(T)
    # Scaling by a power of two is exact.
    @test project(map(a -> ldexp.(a, 40), input)) == map(a -> ldexp.(a, 40), out)
    rate = map(similar, input)
    project_mixed_rate!(rate, input, out, op, work)
    @test rate == out
end

# Sums of the divergence over every second node are related. Rounding can break such a relation.
# The complete system then has no solution, but its independent rows have one.
@testset "Rounding that contradicts itself does not disturb the solution" begin
    op = MixedShockOperators((5, 4, 4), (4.0, 2pi, 2pi))
    feasible, tiny = ntuple(_ -> zeros(op.n), 3), 2.0^-53
    sine(i) = sinpi((i - 1) / 2)
    cosine(i) = cospi((i - 1) / 2)
    for y = 1:4, z = 1:4
        feasible[1][2, y, z] = cosine(y)
        feasible[2][1, y, z] = -sine(y)
        feasible[2][3, y, z] = sine(y) / 2
    end
    input = map(copy, feasible)
    for z = 1:4
        input[1][4, 1, z] = tiny * cosine(z)
        input[3][3, 1, z] = -tiny / 2 * sine(z)
        input[3][5, 1, z] = tiny * sine(z)
    end
    out = map(similar, input)
    report = project_mixed_field!(out, input, op, MixedHallProjectionWorkspace(op))
    @test !report.solve.full_equation.passed
    @test distance(out, feasible) <= 16tiny
end

@testset "Exact sums and maxima of the reports in $T" for T in (Float32, Float64)
    Q, rng, op = Rational{BigInt}, Xoshiro(83), MixedShockOperators((5, 4), (T(1), T(2)))
    noise(scale) = ntuple(_ -> scale .* randn(rng, T, op.n), 3)
    exact(f) = sum(
        (I[1] in (1, 5) ? 1 // 2 : 1 // 1) * f(c, I) for c = 1:3 for I in CartesianIndices(op.n)
    )
    for small in (eps(T), T(8)), whole in (false, true)
        old, beta, field = noise(one(T)), noise(small), noise(T(3))
        # Integers of this size subtract without rounding.
        whole && foreach(a -> a .= round.(8 .* a), (old..., beta...))
        new = map(-, old, beta)
        change(c, I) = Q(new[c][I]) - Q(old[c][I])
        @test H._mixed_qdot(field, old, op) == exact((c, I) -> Q(field[c][I]) * Q(old[c][I]))
        work, norm = exact((c, I) -> Q(field[c][I]) * change(c, I)), exact((c, I) -> change(c, I)^2)
        @test H._mixed_actual_difference(field, new, old, op) == (work, norm)
        defect =
            maximum(abs(change(c, I) + Q(beta[c][I])) for c = 1:3 for I in CartesianIndices(op.n))
        @test H._mixed_subtraction_defect(old, new, beta) == defect
        @test iszero(defect) == whole
        source, image = vec(old[1]), vec(new[1])
        error(row) = abs(Q(source[row]) - Q(image[row]))
        size(row) = abs(Q(source[row]))
        rows, odd = eachindex(source), 1:2:length(source)
        maxima = H._mixed_equation_maxima(source, row -> image[row], isodd)
        @test maxima[1:2] == (maximum(error, odd), maximum(size, odd))
        @test maxima[3:4] == (maximum(error, rows), maximum(size, rows))
    end
end

@testset "A projection that misses a tolerance changes nothing" begin
    op = MixedShockOperators((5, 4), (2.0, 3.0))
    work, rng = MixedHallProjectionWorkspace(op), Xoshiro(1)
    input, out, feasible = ntuple(_ -> ntuple(_ -> randn(rng, op.n), 3), 3)
    project_mixed_field!(feasible, input, op, work)
    old = map(copy, out)
    field(; options...) = () -> project_mixed_field!(out, input, op, work; options...)
    rate(B = feasible; options...) = () -> project_mixed_rate!(out, input, B, op, work; options...)
    check_inputs(
        "field equation/constraint/work/energy gate" => field(; rtol = 1e-30),
        "field equation/constraint/work/energy gate" => field(; work_rtol = 1e-30),
        "rate equation/constraint/power gate" => rate(; rtol = 1e-30),
        "rate equation/constraint/power gate" => rate(; work_rtol = 1e-30),
        "input B state constraint gate" => rate(map(copy, input)),
        "input B state constraint gate" => rate(; state_rtol = 1e-30),
        "projection_rtol must be finite and non-negative" => field(; rtol = -1),
        "projection_atol must be finite and non-negative" => field(; atol = -1),
        "projection relative tolerance must be below one" => field(; rtol = 1),
        "projection needs a positive tolerance" => field(; rtol = 0),
        "projection work_rtol must be" => field(; work_rtol = NaN),
        "projection state_atol must be" => rate(; state_atol = -1),
        "storage roles must be independent" => () -> project_mixed_field!(input, input, op, work),
        "storage roles must be independent" =>
            () -> project_mixed_field!(out, work.candidate, op, work),
        "mixed input crosses a finite" => rate(map(a -> a ./ 0, input)),
    )
    @test out == old
    # Absolute tolerances serve instead of relative ones.
    options = (rtol = 0, atol = 1e-12, work_rtol = 0, work_atol = 1e-12)
    @test project_mixed_field!(out, input, op, work; options...).work_passed
    @test out == feasible
    options = (; options..., state_rtol = 0, state_atol = 1e-12)
    project_mixed_rate!(out, input, feasible, op, work; options...)
    @test out == feasible
end
