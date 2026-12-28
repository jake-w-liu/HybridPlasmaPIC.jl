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

using Serialization: serialize
include("support/cuda_implicit_yee_em.jl")

@testset "The receipt sums represented work independently of reduction order" begin
    n = 4096
    p = ParticleSet{1,Float64}(n; q = -1, m = 1)
    p.x[1] .= (0:(n-1)) .+ 0.25
    p.v[2] .= 0.01 .* sinpi.(2 .* p.x[1] ./ n)
    p.weight .= 1
    st = init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            resident(p);
            dt = 1 / 8,
            c = 2.0,
            background_charge = 1.0,
        ),
    )
    step!(st)
    s = snapshot(st)
    @test s.latest.work_reduction === :signed_binary64_rows_v1
    arrays = (only(st.motion).work..., st.field_work...)
    for d = 1:5
        @test s.latest.work[d] == sum(Rational{BigInt}, Array(arrays[d]))
    end
    mktempdir() do dir
        file = joinpath(dir, "state")
        save_checkpoint(file, st)
        @test isequal(snapshot(load_checkpoint!(st, file)), s)
        damaged = Base.setindex(s.latest.work, s.latest.work[1] + 1 // (big(1) << 1074), 1)
        for change in ((; work_reduction = :unknown), (; work = damaged))
            serialize(file, merge(s, (; latest = merge(s.latest, change))))
            @test_throws ArgumentError load_checkpoint!(st, file)
            @test isequal(snapshot(st), s)
        end
    end
end
