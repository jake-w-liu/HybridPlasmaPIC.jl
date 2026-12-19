module TestToroidalGuidingCentre
using HybridPlasmaPIC, LinearAlgebra, Test

# Circular tokamak B = (-K*z, I, K*x)/R in (R, phi, Z), with unit particle mass.
const R0, I0, K, MU = 3.0, 9.0, 3.0, 1 / 64
B(x, z) = [-K * z, I0, K * x] ./ (R0 + x)
unit(x, z) = normalize(B(x, z))
strength(x, z) = norm(B(x, z))

function launch(q, x, z, v; turn = 0.0, energy_rtol = nothing)
    p = GyrocentreSet{Float64}(1; q)
    for (store, value) in zip((p.X..., p.vpar, p.mu), (x, z, turn, v, MU))
        fill!(store, value)
    end
    field = (toroidal_field = I0 / R0, poloidal_strength = K)
    return ToroidalGuidingCentre(p; R0, a = 1, field..., energy_rtol)
end
function coordinates(model)
    p = only(toroidal_guiding_centre_snapshot(model).populations)
    return only.([p.X..., p.vpar])
end

# Central differences in the meridian plane. Their error is near 1e-10 here.
function gradients(f, x, z; h = 1e-5)
    return (f(x + h, z) - f(x - h, z)) / 2h, (f(x, z + h) - f(x, z - h)) / 2h
end
function geometry(x, z)
    b, (gR, gZ) = unit(x, z), gradients(strength, x, z)
    bR, bZ = gradients(unit, x, z)
    return [gR, 0, gZ], [-bZ[2], bZ[1] - bR[3], bR[2] + b[2] / (R0 + x)]
end

@testset "The tokamak field and drifts match the guiding-centre equations" begin
    x, z = 0.5, 0.25
    gradient, curl = geometry(x, z)
    for (q, v) in ((8, 1 / 8), (-8, 1 / 4))
        model = launch(q, x, z, v; turn = 1 / 2)
        field = toroidal_guiding_centre_field(model, (x, z, 1 / 2))
        @test Float64.(collect(field.B)) ≈ B(x, z)
        @test Float64(field.psi) ≈ K * (x^2 + z^2) / 2
        @test maximum(abs, Float64.(collect(field.gradient_B)) .- gradient) <= 1e-9
        @test maximum(abs, Float64.(collect(field.curl_b)) .- curl) <= 1e-9

        # Streaming, curvature drift, grad-B drift and the mirror force.
        star = B(x, z) .+ v / q .* curl
        parallel = dot(unit(x, z), star)
        drift = (v .* star .+ MU / q .* cross(unit(x, z), gradient)) ./ parallel
        mirror = -MU * dot(star, gradient) / parallel
        expected = [drift[1], drift[3], drift[2] / (2π * (R0 + x)), mirror]
        # Two short steps extrapolate to the rate with an error of order h^2.
        h, start = 2.0^-10, coordinates(model)
        slope(dt) = (coordinates(step!(launch(q, x, z, v; turn = 1 / 2), dt)) .- start) ./ dt
        @test maximum(abs, 2 .* slope(h / 2) .- slope(h) .- expected) <= 1e-9
    end
end

@testset "Trapped and passing tokamak orbits close after one period" begin
    # Periods come from the independent quadrature in benchmark/toroidal_bounce.jl.
    # A port of the RK4 map at 256 steps closes z to 1.5e-5 and keeps the energy
    # to 2.7e-6.
    steps = 256
    for (q, v, period, turns) in ((8, 1 / 8, 257.60333, 2), (-8, 1 / 4, 88.45128, 0))
        model = launch(q, 0.5, 0.0, v)
        energy = v^2 / 2 + MU * strength(0.5, 0.0)
        drift = residual = 0.0
        for _ = 1:steps
            report = toroidal_guiding_centre_diagnostics(step!(model, period / steps)).energy
            drift = max(drift, Float64(report.max_marker_energy_error))
            residual = max(residual, Float64(report.max_canonical_residual))
        end
        x, z, turn, speed = coordinates(model)
        @test abs(x - 0.5) <= 2e-5 && abs(z) <= 2e-5 && abs(speed - v) <= 1e-6
        @test drift <= 4e-6 * energy && residual <= 8eps()
        history = only(only(toroidal_guiding_centre_diagnostics(model).bounce_history))
        @test history.count == turns
        # The passing orbit makes 1.00509 toroidal turns per poloidal circuit.
        @test turns > 0 || isapprox(turn, 0.00509; atol = 1e-5)
    end
end

@testset "Tokamak guiding centres reject bad steps and continue from restarts" begin
    model = launch(8, 0.5, 0.0, 1 / 8; energy_rtol = 1e-12)
    before = coordinates(model)
    @test_throws "marker energy budget" step!(model, 4)
    @test coordinates(model) == before
    @test iszero(toroidal_guiding_centre_diagnostics(model).step)
    @test_throws "outside the circular wall" launch(8, 1.0, 0.0, 1 / 8)

    state(m) = (coordinates(m), toroidal_guiding_centre_diagnostics(m).elapsed)
    model = launch(8, 0.5, 0.0, 1 / 8)
    foreach(_ -> step!(model, 2), 1:3)
    raw, archived = launch(8, 0.5, 0.0, 1 / 8), launch(8, 0.5, 0.0, 1 / 8)
    mktempdir() do dir
        save_checkpoint(joinpath(dir, "raw"), model)
        archive_run(joinpath(dir, "archive"), model; rng_seed = 5)
        load_checkpoint!(raw, joinpath(dir, "raw"))
        load_archive!(archived, joinpath(dir, "archive"))
    end
    foreach(m -> step!(m, 2), (model, raw, archived))
    @test state(raw) == state(archived) == state(model)
end
end # module
