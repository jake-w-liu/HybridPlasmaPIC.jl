# Device arithmetic against a 256-bit pressure integral's point values.
using HybridPlasmaPIC, Test, Random, Statistics
import CUDA
CUDA.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
const Ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))

function power_kernel!(out, ok, n, laws)
    i = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= length(out)
        @inbounds begin
            value, valid = Ext._ch_pressure_result(laws[i], n[i], Ext._CUDARNOps())
            out[i] = value
            ok[i] = valid
        end
    end
    return
end

function evaluate(n, laws)
    x, p = dev(n), dev(laws)
    y = similar(x)
    ok = similar(x, Bool)
    CUDA.@cuda threads = 256 blocks = cld(length(x), 256) power_kernel!(y, ok, x, p)
    return Array(y), Array(ok)
end

function stress(T)
    rng = Xoshiro(728)
    powers = exponent(floatmin(T)):exponent(floatmax(T))
    positive(e) = ldexp(T(1) + rand(rng, T), e)
    # Reject a rounded mantissa of two so a sample at the largest
    # exponent is still finite.
    function sample(e)
        m = positive(e)
        return isfinite(m) ? m : floatmax(T)
    end
    count = 32768
    rows = map(1:count) do i
        gamma = (
            nextfloat(one(T)),
            T(4 / 3),
            T(3 / 2),
            T(5 / 3),
            T(2),
            T(2.75),
            T(3),
            one(T) + 2rand(rng, T),
        )[mod1(i, 8)]
        e, r = rand(rng, powers), rand(rng, powers)
        b =
            iseven(i) ? clamp(round(Int, (r - e) * gamma), first(powers), last(powers)) :
            rand(rng, powers)
        (; n = sample(e), pe0 = sample(b), n0 = sample(r), gamma)
    end
    y, ok = evaluate(getproperty.(rows, :n), map(Ext._cx_power_law, rows))
    errors = Float64[]
    rejected = 0
    rescued = 0
    mismatches = 0
    maxcase = nothing
    worst = 0.0
    for (i, row) in enumerate(rows)
        (; n, pe0, n0, gamma) = row
        ref = T(BigFloat(pe0) * (BigFloat(n) / BigFloat(n0))^BigFloat(gamma))
        valid = isfinite(ref) && ref >= floatmin(T)
        if valid != ok[i]
            mismatches += 1
            mismatches <= 4 && println((; T, i, row, ref, actual = y[i], valid, reported = ok[i]))
        end
        if valid
            direct = pe0 * (n / n0)^gamma
            rescued += !isfinite(direct) || iszero(direct)
            ulps = abs(Float64((y[i] - ref) / eps(ref)))
            push!(errors, ulps)
            if ulps > worst
                worst = ulps
                maxcase = (; i, row, ref, value = y[i])
            end
        else
            rejected += 1
        end
    end
    println((; T, count, rejected, rescued, mismatches, median = median(errors), worst, maxcase))
    @test mismatches == 0
    @test maximum(errors) <= 3
    @test rescued > 0
end

@testset "Device power with large cancelling exponents $T" for T in (Float32, Float64)
    stress(T)
end
