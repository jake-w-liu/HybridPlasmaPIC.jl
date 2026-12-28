function parity_sets()
    par(x, y) = mod.(x .+ y, 2)
    masks(a) = sum(1 << (p + 2t) for (p, t) in a)
    compose(a, b) = Set(par(x, y) for x in a for y in b)
    previous = [Set([mod.(self([n]), 2)]) for n = 0:128]
    nchecks = 0
    # Independent dynamic program, adding one cell at a time.
    for cells = 2:8
        next = [Set{Tuple{Int,Int}}() for _ = 0:128]
        for n = 0:128
            for j = 0:n
                here = self([j])
                for x in previous[n-j+1]
                    push!(next[n+1], par(x, here))
                end
            end
            @assert masks(next[n+1]) == _des_self_parities(n, cells)
            nchecks += 1
        end
        previous = next
    end
    allsets = [Set((p, t) for p = 0:1 for t = 0:1 if !iszero(m & (1 << (p + 2t)))) for m = 1:15]
    for a in allsets
        for b in allsets
            @assert masks(compose(a, b)) == _des_add_parities(masks(a), masks(b))
            nchecks += 1
        end
        reachable = Set([(0, 0)])
        for k = 1:16
            reachable = compose(reachable, a)
            for p = 0:1, t = 0:1
                @assert _des_parity_fits(masks(a), p, t, k) == ((p, t) in reachable)
                nchecks += 1
            end
        end
    end
    return nchecks
end
@testset "Extra self populations and intervals" begin
    @test parity_sets() == 2088
    @test_throws "cross Coulomb counts" inventory(
        3,
        (3, 3, 3),
        (true, true, true),
        :matched,
        2,
        (4, 1, 3),
        (4, 1, 2),
    )
end
