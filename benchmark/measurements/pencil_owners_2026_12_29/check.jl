using HybridPlasmaPIC, Random, Test, Statistics
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()
const old = only(ARGS) == "original"
function cuts(n, ab, r, point)
    dec = PencilDecomposition3D(n, ab)
    a, b = ab
    ia, ib = mod1(r, a), cld(r, a)
    errors = 0
    for (o, split) in ((:x, (2, 3)), (:y, (1, 3)), (:z, (1, 2)))
        bounds = pencil_bounds(dec, r, o)
        for (d, m, j) in zip(split, ab, (ia, ib))
            lo = fld(big(j - 1) * n[d], m) + 1
            hi = fld(big(j) * n[d], m)
            errors += first(bounds[d]) != lo || last(bounds[d]) != hi
        end
        coords = map(split, ab) do d, m
            i = mod1(big(point[d]), n[d])
            cld(i * m, n[d])
        end
        expected = (coords[2] - 1) * a + coords[1]
        x = try
            pencil_owner(dec, point, o)
        catch err
            err isa ArgumentError || rethrow()
            0
        end
        errors += x != expected
    end
    return errors
end
function check()
    rng = Xoshiro(81)
    limit = typemax(Int)
    bad = small = 0
    for i = 1:1024
        ab = (rand(rng, 1:100000), rand(rng, 1:10000))
        r = rand(rng, 1:prod(ab))
        n = ntuple(_ -> limit - rand(rng, 0:65535), 3)
        point = ntuple(_ -> rand(rng, (typemin(Int), typemax(Int), -1, 0, 1)), 3)
        bad += cuts(n, ab, r, point)
        small += cuts((9, 11, 15), (3, 4), mod1(r, 12), point)
    end
    println((; bad, small))
    @test iszero(small)
    @test old ? bad > 0 : iszero(bad)
end
function sumowners(d, points)
    total = 0
    for x in points
        total += pencil_owner(d, x)
    end
    return total
end
function bench()
    rng = Xoshiro(431)
    pts = [ntuple(_ -> rand(rng, -4096:4096), 3) for i = 1:65536]
    dec = PencilDecomposition3D((127, 147, 237), (13, 8))
    sumowners(dec, pts)
    values = [@timed sumowners(dec, pts) for i = 1:33]
    @test all(x -> iszero(x.bytes) && x.value == values[1].value, values)
    @show values[1].value median([x.time * 1e6 for x in values]) maximum(x.bytes for x in values)
end
@testset "Near-limit and ordinary ownership" begin
    check()
    bench()
end
