module Waterbag
using LinearAlgebra
using Test
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1

const A = 1 / 16
const L = 8.0
const light = 2.0
const halfwidth = 1.5
const q = -2.0
const mass = 4.0
const density = 0.5
const background = -q * density
const alpha = 1 + 1 / light^2
const qm = q / mass
const wp2 = density * q^2 / mass
kappa(D) = 2pi * sqrt(D) / L
gammaof(u) = sqrt(alpha + (u / light)^2)

function transverse(D)
    D == 1 && return (0.0, 1.0, 0.0)
    D == 2 && return (0.0, 0.0, 1.0)
    return (sqrt(0.5), -sqrt(0.5), 0.0)
end
component(u, d, D) = transverse(D)[d] + (d <= D ? u / sqrt(D) : 0.0)
mode(E) = (2 / length(E)) * sum(i -> E[i] * cispi(-2 * (i - 1) / length(E)), eachindex(E))
function linear(D; t = 1.0)
    g = gammaof(halfwidth)
    omega = sqrt(wp2 / g + (kappa(D) * halfwidth / g)^2)
    return (; omega, EoverA = background / g * sin(omega * t) / omega)
end

# A uniform bag in longitudinal proper velocity has constant phase
# density between u- and u+. Its edges are graphs until overturning.
# In physical longitudinal distance s,
# u_t + d_s[c^2 gamma(u)] = (q/m) E.
# Gauss gives E_s = background * [1 - (u+ - u-) / (2a)].
# Spectral differentiation and integration of edge samples with an
# odd collocation count require no marker shape or particle quadrature.
function primitive(u)
    return light^2 * (0.5 * (u * gammaof(u) + light * alpha * asinh(u / (light * sqrt(alpha)))) - u)
end
function continuum(D, N, steps; amplitude = A)
    @assert isodd(N)
    k = kappa(D)
    f = [cispi(2l * j / N) for j = 0:N-1, l = -(N ÷ 2):(N÷2)]
    ks = [im * l * k for l = -(N ÷ 2):(N÷2)]
    derivative = real.(f * Diagonal(ks) * f') ./ N
    antiderivative = real.(f * Diagonal([iszero(z) ? z : 1 / z for z in ks]) * f') ./ N
    u = [sign * halfwidth + amplitude * cospi(2j / N) for j = 0:N-1, sign in (-1, 1)]
    function field(ends)
        width = ends[:, 2] - ends[:, 1]
        @assert minimum(width) > 0
        return antiderivative * (background .* (1 .- width ./ (2halfwidth)))
    end
    function energy(ends)
        kinetic = sum(i -> primitive(ends[i, 2]) - primitive(ends[i, 1]), 1:N)
        return (density * mass * kinetic / (2halfwidth) + sum(abs2, field(ends)) / 2) / N
    end
    function rate(ends)
        return qm .* field(ends) .- light^2 .* (derivative * (gammaof.(ends) .- 1))
    end
    opening = energy(u)
    h = 1 / steps
    slope = 0.0
    for _ = 1:steps
        a = rate(u)
        b = rate(u + (h / 2) * a)
        c = rate(u + (h / 2) * b)
        d = rate(u + h * c)
        u .+= (h / 6) .* (a .+ 2 .* (b .+ c) .+ d)
        slope = max(slope, maximum(abs, derivative * u))
    end
    E = field(u)
    return (; mode = mode(E), slope, denergy = energy(u) - opening)
end

# Nodes and positive weights for a uniform distribution in *u*, not in v.
function quadrature(n)
    @assert n >= 2
    jac = SymTridiagonal(zeros(n), [j / sqrt(4j^2 - 1) for j = 1:n-1])
    sol = eigen(jac)
    w = sol.vectors[1, :] .^ 2
    return sol.values .* halfwidth, w ./ sum(w)
end
function seed(D, m, K, S; amplitude = A)
    u0, w0 = quadrature(K)
    r = [((b - 1) % S + 0.5) / S for b = 1:K*S]
    w = [w0[cld(b, S)] / S for b = 1:K*S]
    u = [u0[cld(b, S)] + amplitude * cospi(2 * (j + D * r[b]) / m) for j = 0:m-1, b = 1:K*S]
    return (; u, w, r)
end
# Plane translations preserve each marker stream, including its
# transverse motion. Convolve cardinal cubic images, then apply the
# real sine kernel for the nonzero spatial frequencies.
function plane_kernel(D, m)
    return [
        2 / m * sum(l -> sinpi(2l * (i - j) / m) / (l * kappa(D)), 1:(m-1)÷2) for i = 1:m, j = 1:m
    ]
end
function pcs(r)
    r = abs(r)
    return (max(2 - r, 0.0)^3 - 4max(1 - r, 0.0)^3) / 6
end
function stencil!(W, start, x, r, D, m)
    h = L / m
    for p in eachindex(start)
        j = mod(p - 1, m)
        offset = r[cld(p, m)]
        n = 1
        W[1, p] = 1
        for d = 1:D
            z = offset + x[d, p] / h
            a = floor(Int, z) - 1
            part = ntuple(k -> pcs(z - (a + k - 1)), 4)
            j += a
            for i = (n+3):-1:1
                v = 0.0
                for k = max(1, i - n + 1):min(i, 4)
                    v += part[k] * W[i-k+1, p]
                end
                W[i, p] = v
            end
            n += 3
        end
        start[p] = j
    end
end
function force!(acc, E, rho, x, W, start, w, r, G, D, m)
    stencil!(W, start, x, r, D, m)
    fill!(rho, background)
    for p in eachindex(start), b in axes(W, 1)
        i = mod1(start[p] + b, m)
        rho[i] += q * density * w[cld(p, m)] * W[b, p]
    end
    mul!(E, G, rho)
    for p in eachindex(start)
        v = 0.0
        for b in axes(W, 1)
            v += W[b, p] * E[mod1(start[p] + b, m)]
        end
        acc[p] = qm * v
    end
end
function invariants(u, w, E)
    m = length(E)
    kinetic = momentum = 0.0
    for p in eachindex(u)
        weight = w[cld(p, m)] * mass * density / m
        kinetic += weight * light^2 * (gammaof(u[p]) - 1)
        momentum += weight * u[p]
    end
    return (; energy = kinetic + sum(abs2, E) / (2m), momentum)
end
function plane(D, m, steps; K = 12, S = 1, amplitude = A)
    u, w, r = seed(D, m, K, S; amplitude)
    np = length(u)
    G = plane_kernel(D, m)
    x = zeros(D, np)
    W = zeros(3D + 1, np)
    start = zeros(Int, np)
    E = zeros(m)
    rho = zeros(m)
    acc = similar(u)
    h = 1 / steps
    force!(acc, E, rho, x, W, start, w, r, G, D, m)
    opening = invariants(u, w, E)
    for _ = 1:steps
        u .+= (h / 2) .* acc
        for p in eachindex(u)
            dt = h / gammaof(u[p])
            for d = 1:D
                x[d, p] += dt * component(u[p], d, D)
            end
        end
        force!(acc, E, rho, x, W, start, w, r, G, D, m)
        u .+= (h / 2) .* acc
    end
    final = invariants(u, w, E)
    return (;
        mode = mode(E),
        denergy = final.energy - opening.energy,
        dmom = final.momentum - opening.momentum,
        E,
        rho,
        x,
        u,
        w,
    )
end
orders(xs) = Tuple(log2.(xs[1:end-1] ./ xs[2:end]))
function references(D)
    a, b = continuum(D, 17, 256), continuum(D, 33, 512)
    eta = 1 / 256
    g1 = continuum(D, 17, 256; amplitude = eta).mode / eta
    g2 = continuum(D, 17, 256; amplitude = eta / 2).mode / (eta / 2)
    linearerror = abs((4g2 - g1) / 3 - linear(D).EoverA)
    referenceerror = abs(a.mode - b.mode)
    x, y = plane(D, 8, 512), plane(D, 8, 1024)
    # The full coarse time controls are retained as well.
    dtref = (4y.mode - x.mode) / 3
    println(
        "reference ",
        (;
            D,
            analytic = linear(D),
            linearerror,
            referenceerror,
            finite = b.mode,
            edge_slope = b.slope,
            denergy = b.denergy,
            dtref,
        ),
    )
    @test referenceerror < 1e-11
    @test abs(b.denergy) < 1e-11
    @test linearerror < 1e-9
    @test abs(x.mode - y.mode) < 1e-7
    return (; mesh = b.mode, time = dtref)
end
function study()
    println("cpu ", (; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
    @testset "independent continuum and reduced PIC" for D = 1:3
        ref = references(D)
        cases = [
            (8, 4),
            (8, 8),
            (8, 16),
            (8, 32),
            (16, 32),
            (32, 32),
            (8, 256),
            (16, 256),
            (32, 256),
            (64, 256),
        ]
        store = Dict()
        for (m, steps) in cases
            z = plane(D, m, steps)
            store[m, steps] = z.mode
            println(
                "plane ",
                (;
                    D,
                    m,
                    steps,
                    mode = z.mode,
                    denergy = z.denergy,
                    dmom = z.dmom,
                    err = abs(z.mode - ref.mesh) / A,
                ),
            )
            @test abs(z.dmom) < 1e-11
            @test abs(sum(z.rho)) / m < 1e-12
            @test abs(im * kappa(D) * z.mode - mode(z.rho)) < 1e-12
        end
        te = [abs(store[8, t] - ref.time) / A for t in (4, 8, 16)]
        me = [abs(store[m, 32] - ref.mesh) / A for m in (8, 16, 32)]
        fe = [abs(store[m, 256] - ref.mesh) / A for m in (8, 16, 32, 64)]
        println("predicted ", (; D, time = orders(te), mesh = orders(me), fine = orders(fe)))
        for m in (8, 16, 32), S in (1, 2), K in (6, 12, 24, 48)
            z = plane(D, m, 32; K, S)
            println("markers ", (; D, m, S, K, err = abs(z.mode - ref.mesh) / A, mode = z.mode))
        end
        flush(stdout)
    end
end
end
if abspath(PROGRAM_FILE) == @__FILE__
    Waterbag.study()
end
