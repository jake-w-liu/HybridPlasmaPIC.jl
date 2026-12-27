# Independent bounds on represented Lorentz products, Yee curls and sums.
using HybridPlasmaPIC, Random, Test
import CUDA
CUDA.functional() || error("physical NVIDIA device required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const Q = Rational{BigInt}
const COUNT = 2048
dev(x) = CUDA.CuArray(x)

function evaluate!(output, E0, E, B0, B, I, coeff, loads)
    i = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    i > COUNT && return nothing
    l, r = (i == 1 ? COUNT : i - 1), (i == COUNT ? 1 : i + 1)
    @inbounds begin
        f = coeff[i]
        b, e = ntuple(j -> B[j][i], 3), ntuple(j -> I[j][i], 3)
        output[i, 1] = X._ciy_lorentz_bound(E0, E, i, e, e, b, f, nothing)
        for j = 1:3
            output[i, 1+j] = X._ciy_maxwell_bound(E0, B0, E, B, I, j, i, l, r, f, -f)
        end
        density, tail, lo, hi = 0.0, 0.0, 0.0, 0.0
        for j in axes(loads, 2)
            density, lost = X._cx_two_sum(density, loads[i, j])
            tail, rest = X._cx_two_sum(tail, lost)
            lo, hi = CUDA.add_rm(lo, rest), CUDA.add_rp(hi, rest)
        end
        val, ok = X._ciy_charge_total(density, tail, lo, hi, abs(f), 1.0e-13, 1.0e-11)
        output[i, 5], output[i, 6] = val, Float64(ok)
    end
    return nothing
end

# Use the identical retry marker and bins as the production code.
# Preserve all rows already accepted by the first pass.
function add_terms!(digits, rho, terms)
    i = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= COUNT && isnan(rho[i])
        for j in axes(terms, 2)
            X._cyp_bin_add!(digits, COUNT, i, terms[i, j])
        end
    end
    return nothing
end

function check()
    rng = Xoshiro(0xc1aae)
    value() = ldexp(rand(rng, Bool) ? 1 + rand(rng) : -1 - rand(rng), rand(rng, -320:320))
    make() = ntuple(_ -> [value() for _ = 1:COUNT], 3)
    E0, E, B0, B, I = ntuple(_ -> make(), 5)
    coeff = [value() for _ = 1:COUNT]
    loads = [value() for i = 1:COUNT, j = 1:25]
    for i = 1:2:COUNT
        loads[i, 14:25] .= -loads[i, 2:13]
    end
    out = CUDA.zeros(Float64, COUNT, 6)
    args = map(row -> map(dev, row), (E0, E, B0, B, I))
    CUDA.@sync CUDA.@cuda threads = 128 blocks = cld(COUNT, 128) evaluate!(
        out,
        args...,
        dev(coeff),
        dev(loads),
    )
    a = Array(out)
    @test all(isfinite, a)
    accepted = 0
    for i = 1:COUNT
        f = Q(coeff[i])
        left, right = mod1(i - 1, COUNT), mod1(i + 1, COUNT)
        mid(A, D, j, k) = (Q(A[j][k]) + Q(D[j][k])) / 2
        v(j) = mid(E0, E, j, i)
        for j = 1:3
            p, q = mod1(j + 1, 3), mod1(j + 2, 3)
            rot = v(p) * Q(B[q][i]) - v(q) * Q(B[p][i])
            de = Q(E[j][i]) - Q(E0[j][i])
            db = Q(B[j][i]) - Q(B0[j][i])
            se, sb = max(1, abs(Q(E0[j][i]))), max(1, abs(Q(B0[j][i])))
            @test abs(de - f * (Q(I[j][i]) + rot)) <= Q(a[i, 1]) * se
            if j != 1
                d = 5 - j
                factor = j == 2 ? -f : f
                de -= factor * (mid(B0, B, d, i) - mid(B0, B, d, left))
                db -= factor * (mid(E0, E, d, right) - mid(E0, E, d, i))
            end
            @test abs(de + Q(I[j][i])) <= Q(a[i, 1+j]) * se
            @test abs(db) <= Q(a[i, 1+j]) * sb
        end
        if a[i, 6] == 1
            accepted += 1
            measured = Q(a[i, 5])
            exact = sum(Q, view(loads, i, :))
            scale = max(1, abs(f * measured))
            @test abs(f * (measured - exact)) <= Q(16eps()) * scale
        end
    end
    @test accepted >= COUNT ÷ 2
    println((; rows = COUNT, accepted, refused = COUNT - accepted))
    rho = dev([a[i, 6] == 1 ? a[i, 5] : NaN for i = 1:COUNT])
    digits = CUDA.zeros(Int64, X._CYP_BINS * COUNT)
    status = CUDA.zeros(Int64, 5)
    CUDA.@sync CUDA.@cuda threads = 128 blocks = cld(COUNT, 128) add_terms!(digits, rho, dev(loads))
    CUDA.@sync CUDA.@cuda threads = 128 blocks = cld(COUNT, 128) X._ciy_charge_finish!(
        status,
        rho,
        digits,
        0,
        1.0,
        1.0e-13,
        1.0e-11,
        COUNT,
    )
    @test all(iszero, Array(status))
    recovered = Array(rho)
    for i = 1:COUNT
        if a[i, 6] == 1
            @test recovered[i] === a[i, 5]
        else
            exact = sum(Q, view(loads, i, :))
            @test recovered[i] === Float64(BigFloat(exact; precision = 1024))
        end
    end
    println((; recovered = COUNT - accepted, retained = accepted))
end
println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "Compare physical device bounds with exact represented inputs" begin
    check()
end
