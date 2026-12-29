# One CPU. Invoke as a script from the repository root. See contract.md.
using HybridPlasmaPIC, LinearAlgebra, Random, Test

const R0 = 2.75
const TOROIDAL = 0.85
const STEP = 2.0^-10

# Independent tensor Gauss rule, with the intervals split at each face
# and centre. φ is periodic. No solver metrics enter the particle load.
function rule(order)
    b = [k / sqrt(4k^2 - 1) for k = 1:order-1]
    d, v = eigen(SymTridiagonal(zeros(order), b))
    return collect(zip((1 .+ d) ./ 2, v[1, :] .^ 2))
end

function put!(p, i, r, theta, phi, measure)
    R = R0 + r * cos(theta)
    p.x[1][i] = R * cos(phi)
    p.x[2][i] = R * sin(phi)
    p.x[3][i] = r * sin(theta)
    p.v[3][i] = 0.3 * (1 - r^2)
    p.weight[i] = R * measure
    return nothing
end

function deterministic(g, q, phi_factor = 1)
    n, m, l = gridsize(g)
    l *= phi_factor
    p = ParticleSet{3,Float64}(4n * m * l * q^2)
    points = rule(q)
    i = 0
    for a = 0:2n-1, b = 0:2m-1, c = 0:l-1, (x, w) in points, (y, t) in points
        i += 1
        r = (a + x) / (2n)
        put!(p, i, r, (b + y) * π / m, c * 2π / l, π^2 * r * w * t / (n * m * l))
    end
    return p
end

function random_load(N, seed)
    rng = Xoshiro(seed)
    p = ParticleSet{3,Float64}(N)
    for i = 1:N
        # Sample r with probability 2r. The remaining Jacobian factor
        # is R, so each weight is 2π² R/N. No fitted normalization.
        put!(p, i, sqrt(rand(rng)), 2π * rand(rng), 2π * rand(rng), 2π^2 / N)
    end
    return p
end

function observe(g, p)
    st = ToroidalHybridPIC(g, p; toroidal_field = TOROIDAL, background_charge_density = 0.5)
    initial = toroidal_hybrid_snapshot(st)
    step!(st, STEP)
    final = toroidal_hybrid_snapshot(st)
    @assert initial.flux != final.flux && initial.ions.v != final.ions.v
    return initial.density, final.electric
end

function density_error(volume, a)
    return sum(volume .* (a .- 1) .^ 2) / (sum(volume) * size(a, 3))
end

function field_error(volume, a, b)
    sq(v) = sum(abs2, v)
    return sum(volume .* map((x, y) -> sq(x .- y), a, b)) / sum(volume .* map(sq, b))
end

function sampling()
    g = ToroidalGrid(R0, 1, 3, 5, 4)
    volume = toroidal_metrics(g).volume
    coarse, a = observe(g, deterministic(g, 4))
    fine, b = observe(g, deterministic(g, 8))
    println(
        "quadrature peak density errors ",
        maximum(abs, coarse .- 1),
        " ",
        maximum(abs, fine .- 1),
    )
    e = sqrt(field_error(volume, a, b))
    println("live electric field relative L2 difference between quadratures ", e)
    values = map((512, 2048, 8192, 32768)) do N
        samples = map(1:16) do seed
            rho, E = observe(g, random_load(N, 1000N + seed))
            density_error(volume, rho), field_error(volume, E, b)
        end
        ntuple(2) do d
            v = [s[d] for s in samples]
            mean = sum(v) / length(v)
            spread = sqrt(sum((v .- mean) .^ 2) / (length(v) - 1))
            # Delta method for the standard error of the root mean square.
            error = spread / (2 * sqrt(mean * length(v)))
            println(
                N,
                " ",
                d == 1 ? "density" : "electric",
                " relative RMS ",
                sqrt(mean),
                " SE ",
                error,
            )
            sqrt(mean)
        end
    end
    @test e < values[end][2] / 10
    _, c = observe(g, deterministic(g, 8, 4))
    ephi = sqrt(field_error(volume, c, b))
    println("live field difference with four times as many azimuths ", ephi)
    @test ephi < values[end][2] / 10
    for d = 1:2
        exponent = log(values[1][d] / values[end][d]) / log(64)
        println(d == 1 ? "density" : "electric", " endpoint exponent ", exponent)
        @test 0.4 < exponent < 0.6
    end
    return nothing
end

# A weightless meridional tracer in the toroidal vacuum field. In the
# continuum v_R = V cos χ, v_z = V sin χ and χ' = κ/R. Thus
# R(χ) = R(0) exp(V sin χ / κ). Integrate time and z in gyroangle,
# independent of the Cartesian RK scheme and grid representation.
function reference(V, start, angle)
    kappa = R0 * TOROIDAL
    R(t) = start * exp(V * sin(t) / kappa)
    q = rule(20)
    time = angle * sum(w * R(angle * x) for (x, w) in q) / kappa
    z = angle * V * sum(w * sin(angle * x) * R(angle * x) for (x, w) in q) / kappa
    return time, (R(angle), 0.0, z), (V * cos(angle), 0.0, V * sin(angle))
end

function orbit(V, start, angle, shift)
    time, pos, vel = reference(V, start, angle)
    println("gyroangle reference ", (time, pos, vel))
    rows = map((4, 8, 16)) do n
        g = ToroidalGrid(R0, 1, n, 4n + shift, 4n - shift)
        p = ParticleSet{3,Float64}(2)
        p.x[1] .= (R0, start)
        p.weight[2] = 0
        p.v[1][2] = V
        st = ToroidalHybridPIC(g, p; toroidal_field = TOROIDAL, background_charge_density = 1e4)
        for _ = 1:32
            step!(st, time / 32)
        end
        s = toroidal_hybrid_snapshot(st)
        x = ntuple(d -> s.ions.x[d][2], 3)
        v = ntuple(d -> s.ions.v[d][2], 3)
        a = hypot((x .- pos)...)
        b = hypot((v .- vel)...)
        speed = abs(hypot(v...) - abs(V))
        axial = abs(v[3] - TOROIDAL * R0 * log(hypot(x[1], x[2]) / start))
        println(n, " orbit ", (; a, b, speed, axial))
        @test speed < 1e-8
        return a, b, axial
    end
    for d = 1:3
        orders = [log2(rows[i][d] / rows[i+1][d]) for i = 1:2]
        println(("position", "velocity", "axial momentum")[d], " orders ", orders)
        @test minimum(orders) > 1
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Julia ", VERSION, " CPU ", Sys.CPU_NAME, " threads ", Threads.nthreads())
    @testset "Sampling and tracer" begin
        sampling()
        orbit(0.56, R0 - 0.2, 0.98, 0)
        orbit(-0.475, R0 + 0.27, 0.85, 1)
    end
end
