using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

# One unit-weight electron and one resting ion at each node. The
# additional colocated pair has the same velocity in both populations.
# Its contribution vanishes component by component, leaving (-1,1,-1).
function uniform(T, D, shape, heavy)
    cells = ntuple(_ -> 3, D)
    grid = FourierGrid(cells, map(T, cells))
    n = prod(cells) + 1
    e, i = [ParticleSet{D,T}(n; q, m = 1) for q in (-1, 1)]
    i.id .= (n+1):2n
    for ps in (e, i)
        for (p, I) in enumerate(CartesianIndices(cells)), d = 1:D
            ps.x[d][p] = I[d] - 1
        end
        for d = 1:D
            ps.x[d][end] = T(d / 8)
        end
        ps.weight[end] = heavy ? ldexp(one(T), precision(T) + 6) : one(T)
    end
    for (c, sign) in enumerate((1, -1, 1))
        e.v[c] .= sign
        i.v[c][end] = sign
    end
    st = PairedEMPICStepper(grid, [e, i]; shape, pair_weight = 1, pair_capacity = 0, pair_rate = 0)
    init!(st)
    work = st.work
    for (mid, ps) in zip(work.midpoints, work.staged)
        foreach(copyto!, mid, ps.x)
    end
    current = H._empic_collection_current!(work.stage, work)
    err =
        maximum(maximum(abs, field .- expected) for (field, expected) in zip(current, (-1, 1, -1)))
    println((; T, D, shape, heavy, err))
    @test err <= (shape isa PCS ? 16eps(T) : zero(T))
end

@testset "Prescribed midpoint populations" begin
    for T in (Float32, Float64),
        D = 1:3,
        shape in (NGP(), CIC(), TSC(), PCS()),
        heavy in (false, true)

        uniform(T, D, shape, heavy)
    end
end
