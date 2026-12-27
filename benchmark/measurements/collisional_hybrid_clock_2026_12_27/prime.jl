# Independent linear-mode propagation for case 48, in a unit guide field.
# Compare the usual Euler prime and joined kick separately on the same grid.
using LinearAlgebra
const c = sqrt(0.5)
const Ω = (1.0, 0.5)
const A = ComplexF64[
    im im*c/3 im*2c/3
    im*c -im*(1-c^2/3)-0.4 im*2c^2/3+0.4
    im*c/2 im*c^2/6+0.1 -im*(1-2c^2/3)/2-0.1
]
const ref = [exp(t * A)[1, 2] for t = 1:8]
current(u) = c * (u[1] + 2u[2]) / 3
drift(b, u) = c * (b + current(u))
function cayley(u, e, τ)
    return e .+ (u .- e) .* cis.(-2 .* atan.(Ω .* (τ / 2)))
end
line(u, e, τ) = u .+ (im * τ) .* Ω .* (e .- u)
function damp(u, h)
    loss = -expm1(-h / 4) * (u[1] - u[2]) / 5
    return (u[1] - 4loss, u[2] + loss)
end
function history(mean, prime, joined, reverse)
    steps = mean .* (reverse ? (2 / 3, 4 / 3) : (4 / 3, 2 / 3))
    b, u, old = 0.0im, (1.0 + 0im, 0.0im), 0.0
    e = drift(b, u)
    return map(1:8) do _
        for _ = 1:round(Int, 1 / (2mean)), h in steps
            v = damp(cayley(u, e, old / 2), h)
            force = drift(b, v)
            if iszero(old) && prime
                midpoint = cayley(line(v, force, -h / 2), force, h)
            elseif !iszero(old) && joined
                midpoint = cayley(cayley(v, force, -old / 2), force, (h + old) / 2)
            else
                midpoint = cayley(v, force, h / 2)
            end
            j = current(midpoint)
            for _ = 1:4
                rate(z) = im * (z + j)
                f1 = rate(b)
                f2 = rate(b + h * f1 / 8)
                f3 = rate(b + h * f2 / 8)
                f4 = rate(b + h * f3 / 4)
                b += h * (f1 + 2(f2 + f3) + f4) / 24
            end
            guess = drift(b, line(midpoint, drift(b, midpoint), h / 2))
            endpoint = damp(cayley(midpoint, guess, h / 2), h)
            u = cayley(endpoint, drift(b, endpoint), -h / 2)
            e = drift(b, line(u, drift(b, u), h / 2))
            old = h
        end
        b
    end
end
for reverse in (false, true), prime in (true, false), joined in (true, false)
    levels = (1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32)
    errs = map(levels) do h
        norm(history(h, prime, joined, reverse) - ref) / norm(ref)
    end
    slope = log2.(errs[1:end-1] ./ errs[2:end])
    println((; reverse, prime, joined, errs, slope))
    !reverse && prime && joined && @assert abs(errs[2] - 0.020415595907888825) < 1e-12
    !reverse && !prime && !joined && @assert abs(errs[2] - 0.009265993421784918) < 1e-12
end
