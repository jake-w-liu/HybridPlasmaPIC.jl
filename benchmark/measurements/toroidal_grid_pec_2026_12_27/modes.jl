# Run the same checks on both revisions. The schema 1 transfer misses the current gates.
using HybridPlasmaPIC, Test

const MAJOR = 3.5
const MINOR = 1.25

function current_errors(T, n, poloidal)
    m, l = 4n - 1, 4n + 1
    g = ToroidalGrid(MAJOR, MINOR, n, m, l; T)
    e = (zeros(T, n, m, l), zeros(T, n + 1, m, l), zeros(T, n + 1, m, l))
    # Integrals of either Aθ = r (1-r²/a²)² or Aφ = r² (1-r²/a²)² cos(2φ)/R.
    for i = 2:n, k = 1:l
        r, phi = (i - 1) * MINOR / n, (k - 1) * (2π / l)
        psi = r^2 * (1 - (r / MINOR)^2)^2
        if poloidal
            e[2][i, :, k] .= psi * (2π / m)
        else
            e[3][i, :, k] .= psi * sin(2π / l) * cos(2phi)
        end
    end
    model = ToroidalHybridPIC(g, ParticleSet{3,T}(0); background_charge_density = 1, potential = e)
    jcell = toroidal_hybrid_snapshot(model).current
    total = wall = volume = shell = 0.0
    for k = 1:l, j = 1:m, i = 1:n
        r, theta, phi = (i - 0.5) * MINOR / n, (j - 1) * (2π / m), (k - 1) * (2π / l)
        s, c = sincos(theta)
        R, t = MAJOR + r * c, (r / MINOR)^2
        d = 2 - 8t + 6t^2
        dr = r * (24t - 16) / MINOR^2
        if poloidal
            # Bφ = -d. Differentiating R Bφ gives the meridional current.
            jr, jt, jp = -s * d / R, -dr - c * d / R, 0.0
        else
            # Bθ = r d cos(2φ) / R.
            jr, jt = -2r * d * sin(2phi) / R^2, 0.0
            jp = (r * d * c / R - 2d - r * dr) * cos(2phi) / R
        end
        x, y, z = Float64.(jcell[i, j, k])
        major = x * cos(phi) + y * sin(phi)
        radial = c * major + s * z
        tangential = c * z - s * major
        toroidal = y * cos(phi) - x * sin(phi)
        err = (jr - radial)^2 + (jt - tangential)^2 + (jp - toroidal)^2
        h = MINOR / n
        dv = h * (2π / l) * (r * MAJOR * (2π / m) + (r^2 + h^2 / 12) * 2sinpi(1 / m) * c)
        total += dv * err
        volume += dv
        if i == n
            wall += dv * err
            shell += dv
        end
    end
    return sqrt(total / volume), sqrt(wall / shell)
end

function induction(n, power, mode, dt)
    g = ToroidalGrid(MAJOR, MINOR, n, 4n, 4n)
    v = toroidal_metrics(g)
    ions = ParticleSet{3,Float64}(prod(gridsize(g)); q = 1.7, m = 0.94)
    for (p, I) in enumerate(CartesianIndices(gridsize(g)))
        i, j, k = Tuple(I)
        r, theta, phi = g.r[i], g.θ[j], g.φ[k]
        pos = to_cartesian(g, r, theta, phi)
        for d = 1:3
            ions.x[d][p] = pos[d]
        end
        ions.v[3][p] = 0.25 * (1 - (r / MINOR)^2)^power * cos(mode * phi)
        ions.weight[p] = v.volume[i, j] / ions.q
    end
    model = ToroidalHybridPIC(g, ions; toroidal_field = 0.8, permeability = 1.4)
    b0 = toroidal_hybrid_snapshot(model).flux[3]
    step!(model, dt)
    b1 = toroidal_hybrid_snapshot(model).flux[3]
    total = scale = volume = 0.0
    for I in CartesianIndices(b0)
        i, j, k = Tuple(I)
        # The ions above are at centres. Φφ is on the lower angular face.
        r, theta, phi = g.r[i], g.θ[j], g.φ[k] - g.dφ / 2
        b = 0.8 * MAJOR / (MAJOR + r * cos(theta))
        # The axial flow induces -∂z(U Bφ) at the opening, also for nonzero mode.
        rate = 0.5 * power * r * sin(theta) * (1 - (r / MINOR)^2)^(power - 1) / MINOR^2
        expected = b * rate * cos(mode * phi)
        observed = (b1[I] - b0[I]) / (dt * v.area[3][i, j])
        total += v.volume[i, j] * (expected - observed)^2
        scale += v.volume[i, j] * expected^2
        volume += v.volume[i, j]
    end
    return sqrt(total / volume), sqrt(total / scale)
end

@testset "Both tangential currents and coupled axial profiles" begin
    println("Julia ", VERSION, " threads ", Threads.nthreads())
    for T in (Float32, Float64), poloidal in (false, true)
        last = nothing
        for n in (T === Float32 ? (8, 16) : (8, 16, 32))
            errors = current_errors(T, n, poloidal)
            rates = isnothing(last) ? () : log2.(last ./ errors)
            println(T, " A", poloidal ? "θ" : "φ", " n=", n, " RMS ", errors, " orders ", rates)
            @test all(isfinite, errors)
            isempty(rates) || @test all(>(1.6), rates)
            last = errors
            GC.gc()
        end
    end
    for (power, mode) in ((1, 0), (2, 2), (3, 0), (4, 2)), c in (1.0e-3, 5.0e-4)
        last = nothing
        for n in (4, 8, 16)
            errors = induction(n, power, mode, c / n^2)
            order = isnothing(last) ? () : log2.(last ./ errors)
            println((; power, mode, c, n), " RMS, relative ", errors, " orders ", order)
            @test all(isfinite, errors)
            last = errors
        end
        GC.gc()
    end
    println("Peak process bytes ", Sys.maxrss())
end
