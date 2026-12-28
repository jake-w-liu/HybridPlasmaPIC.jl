# Analytic charged-cell control. No package collision routines or random draws.
using LinearAlgebra
using Statistics
using Test
const SPAN = 1 / 16
const LEVELS = (2, 4, 8, 16)
const PLANES = (-1, 0, 1)
const MASS = [1.0, 1.0, 1.0, 2.0, 2.0]
const ACC = [-1.0, -1.0, -1.0, 0.5, 0.5]
const BEAM = [1.0, 1.0, -0.5, -1.0, -0.25]
const SIDE = [0.25, -0.25, 0.25, -0.25, 0.125]
const RATE = (0.125, 0.1875, 0.125)
const EMAX = 16 / pi
const PERMS = [(i, j, 6 - i - j) for i = 1:3 for j = 1:3 if i != j]
const NVAR = 56
units(n) = Matrix{Float64}(I, n, n)
initial() = vcat(1.0, BEAM, vec(BEAM * BEAM'), vec(SIDE * SIDE'))
function unpack(y)
    return y[1], view(y, 2:6), reshape(view(y, 7:31), 5, 5), reshape(view(y, 32:56), 5, 5)
end
# Compare longitudinal drift and variance between and within the two species
# and separately track transverse energy and the cross covariance.
function outputs(y)
    _, u, G, H = unpack(y)
    return [
        mean(u[1:3]) - mean(u[4:5]),
        mean(diag(G)[1:3]) - mean(G[1:3, 1:3]),
        mean(diag(G)[4:5]) - mean(G[4:5, 4:5]),
        mean(diag(H)[1:3]),
        mean(diag(H)[4:5]),
        mean(G[1:3, 4:5]),
    ]
end
function legendre_integrals(s, n)
    h = 12.0 / n
    z = ((1:n) .- 0.5) .* h
    c = (1 .- s .* z .^ 2) ./ (1 .+ s .* z .^ 2)
    w = h .* sqrt(2 / pi) .* exp.(-z .^ 2 ./ 2)
    return (dot(c, w), dot((3 .* c .^ 2 .- 1) ./ 2, w))
end
function moments(s)
    @assert 0 < s < 1
    p = legendre_integrals(s, 8192)
    @assert maximum(abs, p .- legendre_integrals(s, 4096)) < 1e-12
    return p
end
# G = E[u*u'] for longitudinal velocity u. H sums the two transverse
# velocity Gram matrices. For g = v_i - v_j the polar-angle mean is P1
# and its second Legendre moment is P2. Uniform azimuth gives
# E[(g'-g)_d^2] = (1+P2-2P1)g_d^2 + (1-P2)|g|^2/3.
function event(i, j, s, generator)
    a, b, c = if generator
        (2s, -2s, 2s)
    else
        p1, p2 = moments(s)
        (1 - p1, 1 + p2 - 2p1, (1 - p2) / 3)
    end
    d = zeros(5)
    d[i], d[j] = 1, -1
    r = zeros(5)
    r[i], r[j] = MASS[j] / (MASS[i] + MASS[j]), -MASS[i] / (MASS[i] + MASS[j])
    B = r * d'
    # vec(B*G+G*B') and (r*r')*dot(d,G*d)
    U = -a .* (kron(units(5), B) + kron(B, units(5)))
    W = vec(r * r') * vec(d * d')'
    Y = generator ? zeros(NVAR, NVAR) : units(NVAR)
    Y[2:6, 2:6] .-= a .* B
    Y[7:31, 7:31] .+= U + (b + c) .* W
    Y[7:31, 32:56] .+= c .* W
    Y[32:56, 7:31] .+= 2c .* W
    Y[32:56, 32:56] .+= U + (b + 2c) .* W
    return Y
end
function electric(sign, k, generator)
    h = ACC * (sign * EMAX * SPAN / k)
    Y = generator ? zeros(NVAR, NVAR) : units(NVAR)
    Y[2:6, 1] .= h
    Y[7:31, 2:6] .= kron(units(5), h) + kron(h, units(5))
    if !generator
        Y[7:31, 1] .= vec(h * h')
    end
    return Y
end
# Average over the self triplet permutation, the single pair, and then
# the two unrelated cross permutations. One small row is reused twice.
function predict(k; rates = RATE, reuse = true, half = true, withfield = true)
    gen = iszero(k)
    k = gen ? 1 : k
    combine(A, B) = gen ? A + B : A * B
    edge(i, j, s) = event(i, j, s / k, gen)
    a, b, x = rates
    A = zeros(NVAR, NVAR)
    X = zeros(NVAR, NVAR)
    for (i, j, l) in PERMS
        # Triplet occupancy is 3. The half-rate on each edge cancels N - 1.
        aa = half ? a : 2a
        A += combine(edge(l, i, aa), combine(edge(j, l, aa), edge(i, j, aa))) / 6
        for (p, q) in ((4, 5), (5, 4))
            xx = reuse ? 1.5x : 3x
            X += combine(edge(l, p, xx), combine(edge(j, q, 3x), edge(i, p, xx))) / 12
        end
    end
    C = combine(X, combine(edge(4, 5, b), A))
    values = map(PLANES) do sign
        M = combine(C, electric(withfield ? sign : 0, k, gen))
        y = (gen ? exp(M) : M^k) * initial()
        @assert isapprox(
            MASS' * y[2:6],
            MASS' * (BEAM + ACC * (sign * withfield * EMAX * SPAN));
            atol = 1e-11,
        )
        outputs(y)
    end
    return hcat(values...)
end
function power(levels, errors)
    x = log.(collect(levels))
    return -sum((x .- mean(x)) .* log.(errors)) / sum(abs2, x .- mean(x))
end
drift(x) = dot([0.25, 0.5, 0.25], x[1, :])
signal(x) = (x[1, 3] - x[1, 1]) / 2
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    ref = predict(0)
    println(ref)
    for k in LEVELS
        m = predict(k)
        println((;
            k,
            drift = drift(m),
            response = signal(m),
            drift_error = drift(m - ref),
            response_error = signal(m - ref),
            m,
        ))
    end
    for f in (drift, signal)
        println((; f, slope = power(LEVELS, abs.([f(predict(k) - ref) for k in LEVELS]))))
    end
    for fault in (
        (; reuse = false),
        (; half = false),
        (; withfield = false),
        (; rates = (0.125, 0.0375, 0.125)),
        (; rates = (0.025, 0.1875, 0.125)),
    )
        println((; fault, diff = maximum(abs, predict(2; fault...) - predict(2))))
    end
end
