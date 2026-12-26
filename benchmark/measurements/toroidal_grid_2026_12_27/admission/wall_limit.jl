# Independent prediction of the leading wall contribution for the manufactured
# flux in benchmark/toroidal_grid_hybrid.jl. Include one finer grid, n = 32.
using HybridPlasmaPIC, Test

const R0 = 3.5
const a = 1.25

function limit(samples)
    # The azimuthal integral of cos² φ is π. The surface element is a R dθ dφ.
    surface = sum(1:samples) do j
        c = cospi((2j - 1) / samples)
        R = R0 + a * c
        π * a * R * (12 / R - 2a * c / R^2)^2
    end * (2π / samples)
    return sqrt(a * surface) / 2
end

function wall(n)
    g = ToroidalGrid(R0, a, n, 4n, 4n)
    e = (zeros(n, 4n, 4n), zeros(n + 1, 4n, 4n), zeros(n + 1, 4n, 4n))
    for i = 2:n, k in eachindex(g.φ)
        r = (i - 1) * g.dr
        e[3][i, :, k] .= r^2 * (1 - (r / a)^2) * 2sin(g.dφ / 2) * cos(g.φ[k])
    end
    st = ToroidalHybridPIC(
        g,
        ParticleSet{3,Float64}(0);
        background_charge_density = 1,
        potential = e,
    )
    current = toroidal_hybrid_snapshot(st).current
    volume = toroidal_metrics(g).volume
    r = g.r[n]
    total = 0.0
    for (j, θ) in pairs(g.θ), (k, φ) in pairs(g.φ)
        R = R0 + r * cos(θ)
        D = 2r - 4r^3 / a^2
        jr = -D * sin(φ) / R^2
        jp = ((16r^2 / a^2 - 4) / R + D * cos(θ) / R^2) * cos(φ)
        x, y, z = current[n, j, k]
        major = x * cos(φ) + y * sin(φ)
        radial = major * cos(θ) + z * sin(θ)
        poloidal = z * cos(θ) - major * sin(θ)
        toroidal = y * cos(φ) - x * sin(φ)
        total += volume[n, j] * ((radial - jr)^2 + poloidal^2 + (toroidal - jp)^2)
    end
    return sqrt(n * total)
end

@testset "Leading wall current error" begin
    expected = limit(4096)
    @test limit(128) ≈ expected rtol = 32eps()
    println("Limiting coefficient ", expected)
    last = Inf
    for n in (4, 8, 16, 32)
        measured = wall(n)
        error = abs(measured / expected - 1)
        println("n=", n, " scaled wall error ", measured, " relative discrepancy ", error)
        @test error < last
        last = error
    end
    @test last < 0.01
end
