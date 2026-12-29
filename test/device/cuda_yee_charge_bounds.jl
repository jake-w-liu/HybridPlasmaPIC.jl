module CUDAChargeIntervals

using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
const H = HybridPlasmaPIC
const X = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
const Q = Rational{BigInt}

function expected(a, b, k, delta)
    if k == 2 && iszero(a) && iszero(b)
        v = H._from_exact(Float64, delta)
        return v, v
    end
    radius = big(k) // (2^53 - k)
    return H._from_exact(Float64, Q(a) + delta - radius * (abs(Q(a)) + abs(delta))),
    H._from_exact(Float64, Q(b) + delta + radius * (abs(Q(b)) + abs(delta)))
end

function compare(terms, a, b)
    slow = Vector{H._DyadicSum}(undef, 1)
    accumulator = X._CYENodeCharge(H._dyadic_parts(first(terms))...)
    scratch = BigInt(0)
    for x in Iterators.drop(terms, 1)
        accumulator = X._cye_charge_accumulate!(slow, 1, accumulator, scratch, x)
    end
    interval = X._cye_node_bounds(a, b, length(terms), accumulator, slow, 1)
    target = expected(a, b, length(terms), sum(Q, terms))
    @test isequal(interval, target)
end

@testset "Exact charge intervals across exponent ranges" begin
    for sign in (-1.0, 1.0)
        for bias in (0.0, 1.0, -1.0, floatmax(Float64), -floatmin(Float64))
            for terms in (
                (1.0, eps() / 2),
                (1.0, eps(), eps() / 2),
                (floatmax(Float64), floatmax(Float64)),
                (1.0, ldexp(1.0, -72), ldexp(1.0, -73)),
                (floatmin(Float64), nextfloat(0.0), floatmin(Float64)),
                (floatmin(Float64), 1.0, 1.0, ldexp(1.0, 600)),
            )
                compare(sign .* terms, bias, bias)
            end
        end
    end
    # Force both sides of the 73-bit cut and the largest possible
    # count of nonzero atomic increments. Check exact ties and overflow.
    slow = Vector{H._DyadicSum}(undef, 1)
    for bits in (72, 73, 74),
        sign in (-1, 1),
        k in (2, 3, 4, 4 * Int(typemax(Int32))),
        e in (-1074, -72, 0, 950, 952)

        integer = sign * ((Int128(1) << bits) - 1)
        s = X._CYENodeCharge(integer, e)
        delta = Q(integer) * Q(2)^e
        a = ldexp(Float64(sign), e + 71)
        lo, hi = minmax(0.0, a)
        @test isequal(X._cye_node_bounds(lo, hi, k, s, slow, 1), expected(lo, hi, k, delta))
    end
    rng = Xoshiro(813)
    for spread in (2, 16, 20, 24, 90, 800), _ = 1:32
        sign = rand(rng, Bool) ? 1.0 : -1.0
        terms = [sign * ldexp(1 + rand(rng), rand(rng, -spread:spread)) for _ = 1:rand(rng, 2:24)]
        x = -sum(terms)
        compare(terms, prevfloat(x), nextfloat(x))
    end
end

@testset "Bounds after a physical deposit with narrow and wide nodes" begin
    device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
    for T in (Float32, Float64), shape in (CIC(), TSC(), PCS())
        p = ParticleSet{1,T}(16; q = 1, m = 1)
        p.x[1] .= repeat(T.(0:7), 2)
        p.weight .= vcat(ones(T, 8), T[isodd(i) ? ldexp(1.0, -80) : 0.125 for i = 1:8])
        owner = ParticleSet{1,T}(
            map(device, p.x),
            map(device, p.v),
            device(p.weight),
            device(p.id),
            device(p.tag),
            p.q,
            p.m,
        )
        st = init!(
            cuda_yee_em_stepper(
                (8,),
                (T(8),),
                owner;
                shape,
                dt = 1 / 32,
                background_charge = -1.0625,
            ),
        )
        state = cuda_yee_em_host_snapshot(st)
        @test iszero(X._cye_charge_mismatch(state, st, nothing, state.fields.rho))
        wrong = copy(state.fields.rho)
        wrong[4] += T(1 / 64)
        @test X._cye_charge_mismatch(state, st, nothing, wrong) == 4
        mktempdir() do dir
            raw = joinpath(dir, "replay")
            save_checkpoint(raw, st)
            load_checkpoint!(st, raw)
            @test isequal(cuda_yee_em_host_snapshot(st), state)
        end
    end
end
end
