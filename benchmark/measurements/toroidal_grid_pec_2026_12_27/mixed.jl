using HybridPlasmaPIC, Test

# A second geometry with both potentials present, an unequal angular mesh
# and non-unit permeability. Resolve the reference in the cylindrical frame.
function errors(n)
    major, mu = 2.75, 1.3
    alpha, beta = -0.35, 0.6
    m, l = 3n + 1, 5n - 1
    g = ToroidalGrid(major, 1, n, m, l)
    da, db = 2π / m, 2π / l
    a = (zeros(n, m, l), zeros(n + 1, m, l), zeros(n + 1, m, l))
    for k = 1:l, i = 2:n
        r = (i - 1) / n
        psi = r^2 * (1 - r^2)^2
        a[2][i, :, k] .= alpha * da * psi
        a[3][i, :, k] .= beta * psi * 2sin(3db / 2) * cos(3(k - 1) * db) / 3
    end
    plasma = ToroidalHybridPIC(
        g,
        ParticleSet{3,Float64}(0);
        background_charge_density = 1,
        potential = a,
        permeability = mu,
    )
    fields = toroidal_hybrid_snapshot(plasma)
    magnetic = current = wall = 0.0
    for k = 1:l, j = 1:m, i = 1:n
        r, theta, phi = (i - 0.5) / n, (j - 1) * da, (k - 1) * db
        s, c = sincos(theta)
        R = major + r * c
        d = 2(1 - r^2) * (1 - 3r^2)
        slope = 8r * (3r^2 - 2)
        bt, bp = beta * r * d * cos(3phi) / R, -alpha * d
        jr = (bp * s - 3beta * r * d * sin(3phi) / R) / (mu * R)
        jt = (bp * c / R - alpha * slope) / mu
        jp = beta * (r * d * c / R - 2d - r * slope) * cos(3phi) / (mu * R)
        x, y, z = fields.magnetic[i, j, k]
        b2 =
            (x * cos(phi) + y * sin(phi) + s * bt)^2 +
            (y * cos(phi) - x * sin(phi) - bp)^2 +
            (z - c * bt)^2
        x, y, z = fields.current[i, j, k]
        j2 =
            (x * cos(phi) + y * sin(phi) - c * jr + s * jt)^2 +
            (y * cos(phi) - x * sin(phi) - jp)^2 +
            (z - s * jr - c * jt)^2
        volume = db / n * (r * major * da + (r^2 + 1 / (12n^2)) * 2sin(da / 2) * c)
        magnetic += b2 * volume
        current += j2 * volume
        i == n && (wall += j2 * volume)
    end
    volume = 2π^2 * major
    shell = volume * (1 - (1 - 1 / n)^2)
    return sqrt(magnetic / volume), sqrt(current / volume), sqrt(wall / shell)
end

@testset "Mixed mode and unequal angular resolutions" begin
    last = nothing
    for n in (8, 16, 32)
        rms = errors(n)
        orders = isnothing(last) ? () : log2.(last ./ rms)
        println("n=", n, " RMS B, J, wall J ", rms, " orders ", orders)
        @test all(isfinite, rms)
        isempty(orders) || @test all(>(1.6), orders)
        last = rms
        GC.gc()
    end
    println("Peak process bytes ", Sys.maxrss())
end
