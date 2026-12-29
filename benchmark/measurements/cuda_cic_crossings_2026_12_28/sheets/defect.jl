include("sheet.jl")
using FFTW
FFTW.set_num_threads(1)
struct FT{A,B}
    ker::Vector{ComplexF64}
    temp::Vector{ComplexF64}
    f::A
    b::B
end
function spectral(D, m)
    charge = zeros(m)
    f = plan_rfft(charge)
    temp = f * charge
    b = plan_irfft(temp, m)
    ker = [j == 0 || 2j == m ? 0.0im : -im / (D * j * WAVE) for j = 0:m÷2]
    FT(ker, temp, f, b)
end
function field!(E, G::FT, rho)
    mul!(G.temp, G.f, rho)
    G.temp .*= G.ker
    mul!(E, G.b, G.temp)
end

# Invert the exact monotone map from material phase to Eulerian phase.
# The exact longitudinal component at a node is B*cos(initial phase).
function euler!(Eg, D, m, B)
    for j = 0:m-1
        phase = 2pi * j / m
        phi = phase
        for _ = 1:5
            s, c = sincos(phi)
            phi -= (phi + D * WAVE * B * c - phase) / (1 - D * WAVE * B * s)
        end
        Eg[j+1] = B * cos(phi)
    end
end

# CIC near Eulerian phase π/2 at a fixed t on the exact sheet:
# f_{i-r}=1/2 - a(D/2-r) + O(h²). The binomial sum on this node
# approaches Σ (D)_k a^k, where (D)_k is the falling factorial.
function local_limit(D, a)
    exact = inv(1 - D * a)
    sampled = sum(factorial(D) / factorial(D - k) * a^k for k = 0:D)
    check = sum(0:D) do r
        f = 0.5 - a * (D / 2 - r)
        binomial(D, r) * f^r * (1 - f)^(D - r)
    end
    @test abs(sampled - check) < 1e-14
    exact - sampled
end
function local_control(D, m)
    B = AMP * sin(1)
    a = WAVE * B
    z = sheet(D, :classical, m)
    x = repeat(transpose(z.q .* sin(1)), D)
    c = zeros(D + 1, m)
    b = zeros(Int, m)
    project!(c, b, x, z, Val(1))
    total = 0.0
    for j = 1:m, l = 1:D+1
        mod(b[j] + l - 2, m) == m ÷ 4 && (total += c[l, j])
    end
    exact = inv(1 - D * a)
    limit = local_limit(D, a)
    return (; D, m, limit, observed = exact - total, delta = abs(exact - total - limit))
end
maxabs(a) = maximum(abs, a) / AMP

# Integrate the gather residual of the exact nodal field separately
# from the field discrepancy. The sum is the error forcing from the
# exact oscillator trajectory. Report the omitted nonlinear response.
function testforce(D, m, ::Val{p}, N) where {p}
    G = spectral(D, m)
    spec = sheet(D, :classical, m)
    z = particles(D, :classical, m, SHAPES[p]; G, N)
    if m <= 128
        dense = particles(D, :classical, m, SHAPES[p]; N)
        @test maximum(err(z, dense)) < 1e-12
    end
    x = zeros(D, m)
    W = zeros(D * p + 1, m)
    base = zeros(Int, m)
    E = zeros(m)
    Ec = zeros(m)
    rho = zeros(m)
    force = zeros(m)
    signs = fill(-1, m)
    xg, xs, vg, vs = ntuple(_ -> zeros(m), 4)
    phi = 2asin(1 / (2N))
    for k = 1:N
        B = AMP * sin(k * phi) / sqrt(1 - 1 / (4N^2))
        for j = 1:m, d = 1:D
            x[d, j] = B * spec.q[j] / AMP
        end
        force_density!(force, x, spec, Val(p), W, base, rho, E, G, signs)
        euler!(Ec, D, m, B)
        for i = 1:m
            interp = 0.0
            for l = 1:(D*p+1)
                interp += W[l, i] * Ec[mod1(base[i] + l - 1, m)]
            end
            xg[i] += vg[i] / N
            xs[i] += vs[i] / N
            h = k == N ? 0.5 / N : 1 / N
            vg[i] += h * (x[1, i] - interp - xg[i])
            vs[i] += h * (force[i] + interp - xs[i])
        end
    end
    ex = z.x[1, :] - x[1, :]
    ev = z.v[1, :] - cos(N * phi) * spec.q
    full = (maxabs(ex), maxabs(ev))
    scatter = (maxabs(xs), maxabs(vs))
    gather = (maxabs(xg), maxabs(vg))
    gap = (maxabs(ex - xg - xs), maxabs(ev - vg - vs))
    return (; D, m, N, shape = SHAPES[p], full, scatter, gather, gap, relative_gap = gap ./ full)
end
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    FFTW = FFTW.get_num_threads(),
))
@testset "Near compression and exact-sheet forcing" begin
    for D = 1:3
        rows = map(m -> local_control(D, m), (128, 512, 2048, 8192, 32768))
        p = 0.5 .* log2.(getproperty.(rows[1:4], :delta) ./ getproperty.(rows[2:5], :delta))
        println((; D, rows, p))
        @test all(1.99 .< p .< 2.01)
    end
    for D = 1:3, i = 1:3
        old = nothing
        for m in (64, 128, 256, 512, 1024, 2048, 4096, 8192)
            r = testforce(D, m, Val(i), 128)
            slope = old === nothing ? nothing : order(old.full, r.full)
            println((; r..., slope))
            if i == 1 && m >= 2048
                @test all(0.97 .< slope .< 1.03)
                @test maximum(r.gather ./ r.full) < 0.05
                @test maximum(r.relative_gap) < 0.2
            end
            old = r
        end
        flush(stdout)
    end
    println((; maxrss = Int(Sys.maxrss())))
end
