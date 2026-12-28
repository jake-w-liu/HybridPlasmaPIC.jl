using HybridPlasmaPIC, Random, Test
import CUDA
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
CUDA.allowscalar(false)
println(VERSION, " ", pkgversion(CUDA), " ", CUDA.name(CUDA.device()))
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(x) = CUDA.CuArray{eltype(x),1,CUDA.DeviceMemory}(x)
function randommoves(rng, shape, n, lo, hi, L, M)
    dx = L / n
    geo = (; n = (n,), L = (L,), dx = (dx,))
    x0 = Float64[]
    while length(x0) < M
        x = (lo - 1 + rand(rng) * (hi - lo + 1)) * dx
        if 0 <= x < L && lo <= K._dcp_restart_cell(x, geo) <= hi
            push!(x0, x)
        end
    end
    for (i, xx) in pairs((prevfloat(L), 0.0, -0.0, prevfloat(hi * dx), (lo - 1) * dx))
        if 0 <= xx < L && lo <= K._dcp_restart_cell(xx, geo) <= hi
            x0[i] = xx
        end
    end
    v0 = dx .* (rand(rng, M) .- 0.5)
    v0[1:3] = [0.0, -dx / 4, dx / 4]
    x = dev(x0)
    v = dev(v0)
    field = dev(zeros(hi - lo + 1))
    xx = similar(x)
    vv = similar(v)
    mask = ntuple(_ -> dev(zeros(Int32, M)), 3)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda threads = 128 blocks = cld(M, 128) fastmath = false K._dcp_drift!(
        status,
        xx,
        vv,
        mask,
        x,
        v,
        field,
        0.0,
        1.0,
        L,
        dx,
        n,
        lo,
        hi,
        shape,
        (0.0, 0.0),
        M,
    )
    @test all(iszero, Array(status))
    final_x = Array(xx)
    @test isequal(Array(vv), v0)
    expected = ntuple(_ -> zeros(Int32, M), 3)
    Q = Rational{BigInt}
    for i = 1:M
        # h = 1. Round once after reducing the exact sum by the period.
        y = Float64(mod(Q(x0[i]) + Q(v0[i]), Q(L)))
        y = y >= L ? 0.0 : y
        @test final_x[i] == y
        cell = K._dcp_restart_cell(y, geo)
        if lo <= cell <= hi
            expected[1][i] = 1
        else
            start = K._dcp_restart_cell(x0[i], geo)
            edge = start == lo && v0[i] < 0 ? -1 : start == hi && v0[i] > 0 ? 1 : 0
            @test edge != 0 && mod1(start + edge, n) == cell
            expected[edge < 0 ? 2 : 3][i] = 1
        end
    end
    @test map(Array, mask) == expected
    ids = [typemax(UInt64) - UInt64(i) for i = 1:M]
    tag = [UInt32(i) for i = 1:M]
    send = ntuple(i -> dev(zeros(UInt64, 7 * sum(expected[i+1]))), 2)
    scan = map(m -> accumulate(+, m), mask)
    CUDA.@cuda threads = 128 blocks = cld(M, 128) fastmath = false K._dcp_pack!(
        status,
        send,
        mask,
        scan,
        xx,
        vv,
        x,
        v,
        x,
        dev(ids),
        dev(tag),
        M,
    )
    @test all(iszero, Array(status))
    arrival_ids = UInt64[]
    for lane in (2, 1)
        append!(arrival_ids, Array(send[lane])[6:7:end])
    end
    @test arrival_ids == vcat(ids[expected[3].==1], ids[expected[2].==1])
    return nothing
end
@testset "Unambiguous side at periodic edge and packed order" begin
    rng = MersenneTwister(98317)
    for (shape, n, lo, hi) in (
        (CIC(), 2, 1, 1),
        (CIC(), 2, 2, 2),
        (CIC(), 3, 2, 3),
        (CIC(), 7, 1, 6),
        (CIC(), 13, 2, 13),
        (CIC(), 17, 6, 10),
        (CIC(), 23, 15, 15),
        (TSC(), 4, 1, 2),
        (TSC(), 4, 3, 4),
        (TSC(), 19, 8, 15),
    )
        for power in (-420, 0, 420), M in (127, 128, 129, 513)
            randommoves(rng, shape, n, lo, hi, ldexp(0.125 + rand(rng), power), M)
        end
    end
end
@show Sys.maxrss()
