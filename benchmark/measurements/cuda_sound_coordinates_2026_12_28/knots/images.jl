function image_kernel!(status, result, shape, z, low, L, dx, n)
    i = cu._ch_index()
    if i <= length(result)
        chart = (coordinate = z, residual = low, width = L[i])
        @inbounds result[i] = only(cu._cx_stencil(status, shape, (chart,), i, (dx[i],), (n[i],)))
    end
    return nothing
end
function independent_image(shape, s, k)
    t = abs(s - k)
    shape isa NGP && return Int(-1 // 2 <= s - k < 1 // 2)
    shape isa CIC && return max(0, 1 - t)
    shape isa TSC && return t <= 1 // 2 ? 3 // 4 - t^2 : max(0, 3 // 2 - t)^2 / 2
    return t < 1 ? (4 - 6t^2 + 3t^3) / 6 : max(0, 2 - t)^3 / 6
end
function test_images(shape, m)
    Q = Rational{BigInt}
    nvec = Int[]
    Lvec = Float32[]
    dvec = Float32[]
    xs = Float32[]
    rs = Float64[]
    for (n, L, k) in (
        (8, 8.0f0, 3),
        (2, 2.0f0, 1),
        (17, 1.0f0, 9),
        (19, 3.0f0, 15),
        (2047, 0.25f0, 832),
        (2^24, 2.0f0^24, 2^24 - 4),
        (2^24, 2.0f0^24, 0),
        (17, 1.0f0, 0),
        (4, 4.0f0, 0),
        (8, 8.0f0, 1),
    )
        d = L / n
        knot = (shape isa TSC || shape isa NGP) ? k + 0.5 : Float64(k)
        for sign in (-1, 1),
            delta in (
                0.0,
                2.0^-100,
                2.0^-60,
                2.0^-55,
                2.0^-52,
                2.0^-51 + 2.0^-60,
                2.0^-44,
                2.0^-32,
                2.0^-30,
                2.0^-26,
            )

            exact = knot * Float64(d)
            x = Float32(exact + sign * delta)
            r = (exact - Float64(x)) + sign * delta
            if k == 0 && sign < 0
                x = 0.0f0
                r = -(shape isa NGP || shape isa TSC ? 0.5 : 0.0) - delta
            end
            0 <= x < L && HybridPlasmaPIC._espic_drift_inside(x, r, L) || continue
            push!(nvec, n)
            push!(Lvec, L)
            push!(dvec, d)
            push!(xs, x)
            push!(rs, r)
        end
    end
    deviceargs = map(device, (xs, rs, Lvec, dvec, nvec))
    status = device(zeros(Int64, 3))
    result = device(fill((0, ntuple(_ -> 0.0, m)), length(xs)))
    CUDA.@cuda threads = 128 blocks = cld(length(xs), 128) image_kernel!(
        status,
        result,
        shape,
        deviceargs...,
    )
    @test all(iszero, Array(status))
    total = 0
    failed = 0
    worst = 0.0
    for (i, (base, w)) in enumerate(Array(result))
        x, r, L, d, n = xs[i], rs[i], Lvec[i], dvec[i], nvec[i]
        s = (Q(iszero(x) && r < 0 ? L : x) + Q(r)) / Q(d)
        j0 = floor(Int, s)
        for node = j0-3:j0+3
            total += 1
            actual = sum((w[o] for o in eachindex(w) if (base + o - 1 - node) % n == 0); init = 0.0)
            expected = sum(
                (Float64(independent_image(shape, s, j)) for j = j0-3:j0+3 if (j - node) % n == 0);
                init = 0.0,
            )
            if !isapprox(actual, expected; rtol = 8eps(Float64), atol = 0.0)
                failed += 1
                failed <= 4 && println((; shape, n, L, d, x, r, base, w, node, expected, actual))
            end
            if !iszero(expected)
                worst = max(worst, abs(actual / expected - 1) / eps(Float64))
            end
        end
    end
    println((; shape, total, failed, worst))
    @test failed == 0
end
@testset "Independent knot and seam weights" begin
    for (shape, m) in ((NGP(), 1), (CIC(), 2), (TSC(), 3), (PCS(), 4))
        test_images(shape, m)
    end
end
