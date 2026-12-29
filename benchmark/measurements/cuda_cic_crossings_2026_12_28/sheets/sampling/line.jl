# Independent 1D sheet. Positive number density gives a' = n - 1.
using LinearAlgebra, Test
const L = 8.0
const A = 1 / 16
const K = 2pi / L
const SHAPES = (:CIC, :TSC, :PCS)
const MESH = (8, 16, 32, 64, 128, 256)
const LOADING = ((1, 2, 4, 8, 16, 32, 64), (1, 2, 4, 8), (1, 2))
const LIMIT = (1.7, 2.2)
pass(p) = all(first(LIMIT) .< p .< last(LIMIT))
orders(a, b) = log2.(a ./ b)
function labels(m, P, offset = 0.5)
    a = ((0:m*P-1) .+ offset) .* (L / (m * P))
    return a, A .* cospi.(2 .* a ./ L)
end

# Cumulative truncated powers make up the three centered clouds.
@inline function cloud(p, x)
    t = (p + 1) / 2 - abs(x)
    t <= 0 && return 0.0
    p == 1 && return t
    b = max(0.0, t - 1)
    p == 2 && return (t^2 - 3b^2) / 2
    return (t^3 - 4b^3) / 6
end
function stencil!(G, a, x, h, p)
    for i in eachindex(x)
        r = (a[i] + x[i]) / h
        b = floor(Int, r - (p + 1) / 2)
        G.starts[i] = b
        for j = 1:p+1
            G.weights[j, i] = cloud(p, r - (b + j))
        end
    end
end
function scatter!(rho, G, P)
    fill!(rho, 0)
    for i in eachindex(G.starts), j in axes(G.weights, 1)
        rho[mod(G.starts[i] + j, length(rho))+1] += G.weights[j, i] / P
    end
end
function gather!(force, G, field)
    fill!(force, 0)
    for i in eachindex(force), j in axes(G.weights, 1)
        force[i] += G.weights[j, i] * field[mod(G.starts[i] + j, length(field))+1]
    end
end

function green(m)
    col = [2 / (m * K) * sum(sinpi(2j * l / m) / l for l = 1:(m÷2-1)) for j = 0:m-1]
    return [col[mod(i - j, m)+1] for i = 1:m, j = 1:m]
end
function line(m, P, p; N = 128, offset = 0.5, on_step = nothing)
    @assert p in 1:3 && iseven(m) && m >= 8
    a, q = labels(m, P, offset)
    G = (; weights = zeros(p + 1, length(a)), starts = zeros(Int, length(a)))
    rho, field, force = zeros(m), zeros(m), zero(a)
    H = green(m)
    x, v = zero(a), copy(q)
    for n = 1:N
        @. x += v / N
        stencil!(G, a, x, L / m, p)
        scatter!(rho, G, P)
        mul!(field, H, rho)
        gather!(force, G, field)
        isnothing(on_step) || on_step(n, a, x, force, H)
        @. v += force / (n == N ? 2N : N)
    end
    X = x - q * sin(1)
    V = v - q * cos(1)
    err = (maximum(abs, X), maximum(abs, V)) ./ A
    return (; x, v, err)
end
