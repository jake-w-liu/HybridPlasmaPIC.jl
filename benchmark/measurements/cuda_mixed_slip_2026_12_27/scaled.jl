# Direct device check of the drift and the shifted mean for two species.
# Use density d for the perturbed population and 2d for the reference.
using HybridPlasmaPIC, Test
import CUDA
@assert CUDA.functional()
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
CUDA.allowscalar(false)
function scalar_check!(out, xx, ref)
    i = Int(CUDA.threadIdx().x)
    @inbounds begin
        f, d, g, n = xx[i, 1], xx[i, 2], xx[i, 3], xx[i, 4]
        v = CUDA.div_rn(f, d)
        u = CUDA.mul_rn(g, CUDA.div_rn(one(n), n))
        delta, resolved = X._ch_relative_velocity(f, d, g, n, v, u)
        out[i, 1] = delta
        out[i, 2] = resolved
        X._ch_center!(ref, i, 3, d, f, true)
        X._ch_center!(ref, i, 3, n, g, false)
        out[i, 3] = ref.shift[3][i]
        out[i, 4] = X._ch_mixed_velocity(ref, i, 3, f, d, f + g, d + n, v, u)[1]
        out[i, 5] = X._ch_mixed_velocity(ref, i, 3, g, n, f + g, d + n, u, u)[1]
    end
    return
end
@testset "Scaled determinant against represented rationals" for (T, power) in
                                                                ((Float32, 90), (Float64, 850))
    rows = NTuple{4,T}[]
    for e in (-power, 0, power),
        x in (5, 7, 11),
        r in (3, 25),
        side in (-1, 1),
        perturb in (prevfloat, identity, nextfloat)

        k = ldexp(one(T), e)
        f = side * x * k
        d = r * k
        push!(rows, (perturb(f), d, 2 * f, 2 * d))
    end
    values = CUDA.CuArray(reduce(vcat, map(t -> collect(t)', rows)))
    out = CUDA.zeros(T, length(rows), 5)
    buf() = CUDA.zeros(T, length(rows))
    ref = (
        density = buf(),
        weight = buf(),
        flux = ntuple(k -> buf(), 3),
        shift = ntuple(k -> buf(), 3),
    )
    CUDA.@cuda threads = length(rows) blocks = 1 scalar_check!(out, values, ref)
    result = Array(out)
    Q(x) = Rational{BigInt}(x)
    for (i, (f, d, g, n)) in enumerate(rows)
        delta = Q(f) / Q(d) - Q(g) / Q(n)
        @test result[i, 2] == 1
        @test isapprox(result[i, 3], T(delta / 3); rtol = 4eps(T))
        @test isapprox(result[i, 4], T(2delta / 3); rtol = 4eps(T))
        @test isapprox(result[i, 5], T(-delta / 3); rtol = 4eps(T))
        @test isapprox(result[i, 1], T(delta); rtol = 4eps(T))
    end
end
