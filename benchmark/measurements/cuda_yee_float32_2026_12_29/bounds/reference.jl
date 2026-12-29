using HybridPlasmaPIC, Test, Random, LinearAlgebra
import CUDA
@assert VERSION >= v"1.13" && CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION pathof(H) pkgversion(CUDA) CUDA.name(CUDA.device())
function compare!(rng, slow, scratch, span)
    k = rand(rng, 2:24)
    sign = rand(rng, Bool) ? 1.0 : -1.0
    exp = rand(rng, -1022:1023-span)
    value() = sign * ldexp(1 + rand(rng), exp + rand(rng, 0:span))
    a = value()
    s = X._CYENodeCharge(H._dyadic_parts(a)...)
    delta = Q(a)
    for i = 2:k
        x = value()
        s = X._cye_charge_accumulate!(slow, 1, s, scratch, x)
        delta += Q(x)
    end
    picks = (0.0, -a, sign * floatmax(Float64), nextfloat(0.0), -floatmin(Float64), a, -value())
    lo, hi = minmax(rand(rng, picks), rand(rng, picks))
    result = X._cye_node_bounds(lo, hi, k, s, slow, 1)
    # All finite binary64 operands span at most 2,098 bit positions.
    # The integer numerator needs under 2,160 bits, the extra odd
    # denominator at most 53. Exact ties are dyadic.
    f(v) = Float64(BigFloat(v; precision = 3072))
    factor = big(k) // (2^53 - k)
    target =
        k == 2 && lo == 0 && hi == 0 ? (f(delta), f(delta)) :
        (
            f(Q(lo) + delta - factor * (abs(Q(lo)) + abs(delta))),
            f(Q(hi) + delta + factor * (abs(Q(hi)) + abs(delta))),
        )
    @assert isequal(result, target) (s, lo, hi, k, result, target)
    return s === X._CYE_WIDE_CHARGE
end
function check()
    rng = Xoshiro(4594)
    slow = Vector{H._DyadicSum}(undef, 1)
    scratch = BigInt(0)
    for span in (0, 3, 12, 16, 19, 20, 21, 24, 72, 2045)
        promoted = count(_ -> compare!(rng, slow, scratch, span), 1:4000)
        println((; span, promoted, matched = 4000))
        flush(stdout)
    end
end
check()
