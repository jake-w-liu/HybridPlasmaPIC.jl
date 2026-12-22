# Korteweg-de Vries waves: u_t + c0*u_x + a*u*u_x + b*u_xxx = 0.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "The soliton has its known height, width and speed" begin
    # The width sqrt(12b/(a*A)) is 1 and the speed c0 + a*A/3 is 3, so the crest moves from 17
    # to 23, which is 3 in the periodic box.
    heights = kdv_soliton(2, 1, 3, 0.5, [3, 4, 19, 13], 2, 17, 20)
    @test heights ≈ 2 .* sech.([0, 1, 4, 10]) .^ 2 rtol = 8eps()
end

@testset "A resolved soliton is followed with fourth order in time" begin
    n, box, wave = 512, 40.0, (1.0, 0.5, 6.0, 1.0)
    x = box / n .* (0:n-1)
    exact(t) = kdv_soliton(wave..., x, t, 38, box)
    step(h, count; options...) = kdv_solve(exact(0), box, wave[2:4]..., h, count; options...)
    # The local error of one step is of fifth order.
    errors = map(h -> maximum(abs, step(h, 1) - exact(h)), (0.005, 0.0025))
    @test errors[1] / errors[2] ≈ 32 rtol = 0.1
    # The spectrum falls like exp(-pi*k/2) and is below rounding where the filter starts, so
    # the filter does not change this wave. The mean value is conserved.
    unfiltered = step(0.005, 3; dealias = false)
    @test unfiltered ≈ step(0.005, 3) rtol = 1e-13
    @test sum(unfiltered) ≈ sum(exact(0)) rtol = 1e-13
end

@testset "A linear wave moves at its phase speed for any time step" begin
    # u = cos(k*x - (c0*k - b*k^3)*t), but the highest mode of an even grid has no first
    # derivative and stays. The filter must not touch linear waves.
    for n in (15, 16), dealias in (true, false)
        x = 2pi / n .* (0:n-1)
        highest = iseven(n) ? cospi.(0:n-1) : zeros(n)
        moved = kdv_solve(cos.(7 .* x) .+ highest, 2pi, 2, 0, 0.1, 1.5, 2; dealias)
        @test moved ≈ cos.(7 .* x .- (2 * 7 - 0.1 * 7^3) * 3) .+ highest rtol = 1e-12
    end
end

@testset "The filter removes the aliased products of the quadratic term" begin
    # The rate of change -u*u_x of one step, from a central difference in time.
    function rate(u; options...)
        h = 1e-5
        forward, backward = (kdv_solve(u, 2pi, 0, 1, 0, s, 1; options...) for s in (h, -h))
        return (forward .- backward) ./ 2h
    end
    # Modes m with 3m < n are kept. The product of two neighbors m and m - 1 has the mode 1
    # with the rate sin(x)/2, and its other modes lie outside the band.
    for (n, m, kept) in ((24, 7, true), (24, 8, false), (25, 8, true), (25, 9, false))
        x = 2pi / n .* (0:n-1)
        u = cos.(m .* x) .+ cos.((m - 1) .* x)
        @test rate(u) ≈ kept .* sin.(x) ./ 2 atol = 1e-6
    end
    # Without the filter the mode 16 of cos(8x)^2 appears as the mode -8 on 24 points.
    x = 2pi / 24 .* (0:23)
    @test rate(cos.(8 .* x); dealias = false) ≈ 2 .* sin.(8 .* x) atol = 1e-6
end

@testset "Input is copied, may start at any index and is checked" begin
    u = [1.0, 0.5, -0.25, 0.125]
    shifted = view([NaN; u; NaN], Base.IdentityUnitRange(2:5))
    solve(field = u; Ld = 1, c0 = 1, a = 1, b = 1, dt = 0.01, steps = 2) =
        kdv_solve(field, Ld, c0, a, b, dt, steps)
    @test solve(shifted) == solve()
    unchanged = solve(shifted; steps = 0)
    @test unchanged == u && unchanged isa Vector{Float64}
    check_inputs(
        "u0 must be non-empty" => () -> solve(Float64[]),
        "u0[2] must be finite" => () -> solve([1.0, Inf]),
        "Ld must be finite and positive" => () -> solve(; Ld = 0),
        "Ld must be finite and positive" => () -> solve(; Ld = Inf),
        "c0 must be finite" => () -> solve(; c0 = NaN),
        "α must be finite" => () -> solve(; a = NaN),
        "β must be finite" => () -> solve(; b = NaN),
        "dt must be finite" => () -> solve(; dt = NaN),
        "nsteps must be non-negative" => () -> solve(; steps = -1),
        "nsteps must fit in Int" => () -> solve(; steps = big(typemax(Int)) + 1),
        "nsteps must be an integer" => () -> solve(; steps = 1.5),
    )
end
