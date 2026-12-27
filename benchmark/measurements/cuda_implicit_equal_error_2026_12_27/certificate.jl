# Independent rational Rodrigues rotation and a native CUDA comparison.
using HybridPlasmaPIC, Test, Random, LinearAlgebra
import CUDA
CUDA.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
const H = HybridPlasmaPIC
const C = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
const Q = Rational{BigInt}
function check_kernel!(result, values, radii, accepted, native)
    p = C._ch_index()
    if p <= length(result)
        @inbounds data = result[p]
        v, e, b, q, m, dt = data
        out, ok = C._cye_local_kick(v, e, b, q, m, dt)
        qm = C._cye_point(q) / C._cye_point(m)
        words = first(
            H._boris_kick_parts(map(C._cye_point, (v..., e..., b...))..., qm, C._cye_point(dt)),
        )
        plain = first(H._boris_kick_parts(v..., e..., b..., CUDA.div_rn(q, m), dt, C._CUDARNOps()))
        @inbounds begin
            values[p] = out
            radii[p] = map(w -> w.radius, words)
            accepted[p] = ok
            native[p] = plain
        end
    end
    return nothing
end
function inputs(rng, i)
    # Random mantissas and cancellations, including products near the
    # smallest normal and fields with a very large dynamic range.
    mantissa() = copysign(1 + rand(rng), randn(rng))
    vec(e) = ntuple(_ -> ldexp(mantissa(), e), 3)
    e = rand(rng, -960:930)
    v = vec(e)
    q, m = mantissa(), 1 + rand(rng)
    dt = ldexp(1 + rand(rng), rand(rng, -14:-1))
    E = vec(e)
    B = vec(rand(rng, -8:3))
    case = mod(i, 8)
    if case == 0
        v = (0.0, 0.0, 0.0)
        q = ldexp(q, -90)
    elseif case == 1
        E = ntuple(j -> -2 * m * v[j] / (dt * q), 3)
    elseif case == 2
        B = vec(601)
    elseif case == 3
        B = vec(-650)
        E = vec(-930)
    elseif case == 4
        E = vec(rand(rng, -960:930))
    elseif case == 5
        q = ldexp(q, -400)
        m = ldexp(m, 200)
        B = vec(601)
    end
    return (v, E, B, q, m, dt)
end
function exact(data)
    velocity, E, B, q, m, dt = data
    v = Q.(collect(velocity))
    h = Q(q) * Q(dt) / (2Q(m))
    e = h .* Q.(collect(E))
    t = h .* Q.(collect(B))
    u = v + e
    t2 = dot(t, t)
    # Closed-form rotation, independent of the staged Boris expression.
    endpoint = e + ((1 - t2) .* u + 2 .* cross(u, t) + 2dot(u, t) .* t) ./ (1 + t2)
    return endpoint, max(dot(v, v), dot(e, e))
end
function trial(n)
    rng = Xoshiro(199732)
    data = [inputs(rng, i) for i = 1:n]
    samples = CUDA.CuArray(data)
    output = CUDA.CuArray{NTuple{3,Float64}}(undef, n)
    error = similar(output)
    native = similar(output)
    accepted = CUDA.CuArray{Bool}(undef, n)
    CUDA.@cuda fastmath = false threads = 256 blocks = cld(n, 256) check_kernel!(
        samples,
        output,
        error,
        accepted,
        native,
    )
    out, bounds, values, ok = map(Array, (output, error, native, accepted))
    cases = zeros(Int, 8)
    incorrect = out_of_bounds = mismatches = 0
    for i = 1:n
        ok[i] || continue
        cases[1+mod(i, 8)] += 1
        mismatches += !isequal(out[i], values[i])
        reference, scale2 = exact(data[i])
        # floor(log2(sqrt(scale2))) by integer comparisons.
        a, b = numerator(scale2), denominator(scale2)
        k = ndigits(a; base = 2) - ndigits(b; base = 2)
        two = Q(2)
        k -= scale2 < two^k
        ulp = two^(max(-1022, fld(k, 2)) - 52)
        for j = 1:3
            distance = abs(Q(out[i][j]) - reference[j])
            out_of_bounds += distance > Q(bounds[i][j])
            incorrect += distance > 4ulp
        end
    end
    println((; n, cases, accepted = count(ok), mismatches, out_of_bounds, incorrect))
    @test count(ok) > n ÷ 2
    @test cases[3] == 0
    @test all(>(0), cases[[1, 2, 4, 5, 6, 7, 8]])
    @test mismatches == 0
    @test out_of_bounds == 0
    @test incorrect == 0
end
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Native four-ulp certificate with exact rational reference" begin
    trial(16384)
end
