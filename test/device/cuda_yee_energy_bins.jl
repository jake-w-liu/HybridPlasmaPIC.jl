module CUDAYeeEnergyBins

using HybridPlasmaPIC, Test, Random
import CUDA

CUDA.functional() || error("The Yee energy ledger requires an NVIDIA GPU")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const N = X._CYV_BIN_COUNT
const Q = Rational{BigInt}

function reference(digits, slot)
    return sum(BigInt(digits[(slot-1)*N+i]) << (24 * (i - 1)) for i = 1:N) // (big(1) << 2148)
end

@testset "Full-width bin totals, carry and headroom" begin
    rng = Xoshiro(4815)
    d = zeros(Int64, 8N)
    for bound in (X._cyv_bin_headroom(65), X._cyv_bin_headroom(1 << 30, 4), typemax(Int64))
        for k = 1:5
            for i in eachindex(d)
                d[i] =
                    k == 1 ? 0 :
                    k == 2 ? bound :
                    k == 3 ? (i % N in (0, 1) ? bound : 0) :
                    k == 4 ? rand(rng, 0:bound) : rand(rng, (0, 1, 2^24, min(bound, 2^32 + 1)))
            end
            old = copy(d)
            for i = 1:8
                @test X._cyv_decode_binary_sum(d, i, bound) == reference(d, i)
            end
            @test d == old
        end
    end
    for j in (1, N ÷ 2, N), bad in (-1, 2^47 + 1)
        fill!(d, 0)
        d[j+N] = bad
        @test iszero(X._cyv_decode_binary_sum(d, 1, 2^47))
        @test_throws "bin bound" X._cyv_decode_binary_sum(d, 2, 2^47)
    end
end

@testset "Physical electric, magnetic and signed current receipts" begin
    n = 96
    fields = ntuple(
        a -> [
            i == 1 || i == n + 1 ? 0.0 : ldexp((-1.0)^(i + a), mod(23i + a, 61) - 30) for
            i = 1:(n+1)
        ],
        2,
    )
    j = ntuple(
        a -> [i == 1 || i == n + 1 ? 0.0 : ldexp((-1.0)^a, mod(7i + a, 21) - 10) for i = 1:(n+1)],
        2,
    )
    dev(v) = CUDA.CuArray{Float64,1,CUDA.DeviceMemory}(v)
    st = cuda_yee_em_stepper(
        (n,),
        (Float64(n),);
        dt = 1 / 16,
        boundaries = (:pec,),
        conductive_layer = (cells = ((8, 8),), peak_rate = ((1.0, 2.0),)),
        prescribed_current = true,
        E = fields,
    )
    source = map(dev, j)
    for _ = 1:3
        step!(st; current_impulse = source)
        layers = st.layer
        for (k, f) in enumerate((layers.opening, layers.predamped, layers.middle, st.fields))
            for (i, row) in enumerate((f.E, f.B))
                energy = sum(sum(x -> Q(x)^2, Array(v)) for v in row)
                @test reference(layers.receipt, 2k - 2 + i) == energy
            end
        end
        before, after = map(Array, layers.predamped.E), map(Array, layers.middle.E)
        work = sum(Q(j[a][i]) * (Q(before[a][i]) + Q(after[a][i])) for a = 1:2, i = 1:(n+1)) / 2
        @test work == layers.phase.last_source_work
        pos, neg = map(i -> reference(st.current.receipt, i), (1, 2))
        @test pos > 0 && neg > 0
        @test work == (pos - neg) / 2
    end
end

end
