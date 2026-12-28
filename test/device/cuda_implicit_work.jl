# Include grids with fewer cells than digit positions.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

function scan_work(n, rows)
    height = size(rows, 2)
    rho = CUDA.zeros(Float64, n)
    status = CUDA.zeros(Int64, 7)
    digits = CUDA.CuArray(vec(rows))
    CUDA.@cuda fastmath = false threads = 64 blocks = cld(n, 64) K._ciy_endpoint_constraints!(
        status,
        rho,
        rho,
        rho,
        rho,
        1.0,
        1e-13,
        1e-12,
        digits,
        n,
    )
    flags = Array(status)
    @test all(iszero, flags[1:5])
    occupied = findall(k -> any(!iszero, view(rows, :, k)), 1:height)
    if isempty(occupied)
        @test flags[6:7] == [0, 0]
        return
    end
    lo, hi = first(occupied), last(occupied)
    @test flags[6:7] == [height + 1 - lo, hi]
    body = Array(view(digits, (5lo-4):(5hi)))
    for d = 1:5
        numerator = sum(BigInt(rows[d, k]) << (24 * (k - 1)) for k = 1:height)
        expected = numerator // (BigInt(1) << 1074)
        @test K._ciy_digit_sum(body, d, 5, lo - 1) == expected
    end
end

@testset "Occupied work bins retain the absolute exponent of every row" begin
    nslots = K._CYP_BINS
    for n in (2, 13, 257)
        rows = zeros(Int64, 5, nslots)
        scan_work(n, rows)
        for k = 1:nslots
            fill!(rows, 0)
            rows[mod1(k, 5), k] = isodd(k) ? -(Int64(1) << 61) : (Int64(1) << 61) - 1
            scan_work(n, rows)
        end
        fill!(rows, 0)
        rows[1, 1] = 1
        rows[4, end] = -1
        rows[2, 44] = 1 << 24
        rows[2, 45] = -1
        rows[3, 88] = typemax(Int64)
        rows[5, 2] = typemin(Int64)
        scan_work(n, rows)
    end
end
