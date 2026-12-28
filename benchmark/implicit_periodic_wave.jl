# julia --startup-file=no --threads=1 --project=. benchmark/implicit_periodic_wave.jl
#
# Charged, circularly polarized waves in the periodic spectral and Yee solvers.
# Form a layer from a complete translated lattice, with all markers on nodes
# or all on half cells. At either translation the gathered transverse magnetic
# field is parallel to the velocity. Each layer stays put in x even as both
# polarizations change, and deposits the negative of its transverse velocity
# times the same factor S it saw at gather.
#
# For a unit plasma frequency and layer fractions w, set R = sum(w S^2).
# The coupled mode has frequency sqrt(c^2 k^2 + R). Use the exact spatial
# transfer and a continuous clock to measure time error. Use the continuum
# wave number and S = 1 with the same midpoint clock to measure mesh error.
# Then hold both discretizations fixed and randomize the layer translations.
module ImplicitPeriodicWave
using HybridPlasmaPIC, Test, Random
const A, C, LENGTH, FINISH = 1 / 8, 2.0, 8.0, 0.5
const TOL = 1e-12
const GATE = 2e-9
wave(yee, n) = yee ? 2sinpi(1 / n) / (LENGTH / n) : 2pi / LENGTH
node(yee, n) = yee ? (2 + cospi(2 / n)) / 3 : 1.0
half(yee, n) = yee ? (23cospi(1 / n) + cospi(3 / n)) / 24 : cospi(1 / n)
response(yee, n, f) = (1 - f) * node(yee, n)^2 + f * half(yee, n)^2
function build(yee, n, f)
    dx = LENGTH / n
    p = ParticleSet{1,Float64}(2n; q = -1, m = 1)
    p.x[1] .= collect(0:2n-1) .* (dx / 2)
    p.weight .= repeat([dx * (1 - f), dx * f], n)
    species = [p]
    if yee
        g = YeeGrid((n,), (LENGTH,); boundaries = (:periodic,))
        st = ImplicitYeeEMPICStepper(
            g,
            species;
            c = C,
            shape = YeeTriangularCloud(dx),
            background_charge = 1.0,
            nonlinear_atol = TOL,
            nonlinear_rtol = 0.0,
            preconditioner = :vacuum_maxwell,
            memory = 20,
        )
    else
        fixed = ParticleSet{1,Float64}(2n; q = 1, m = 1)
        fixed.weight .= p.weight
        fixed.x[1] .= p.x[1]
        push!(species, fixed)
        st = ImplicitEMPICStepper(
            FourierGrid((n,), (LENGTH,)),
            CIC(),
            species;
            c = C,
            mobile = [true, false],
            nonlinear_atol = TOL,
            nonlinear_rtol = 0.0,
            component_forcing = true,
            reduce_turns = true,
        )
    end
    st.fields.E[2] .= A .* cospi.((0:n-1) .* (2 / n))
    st.fields.E[3] .= A .* sinpi.((0:n-1) .* (2 / n))
    init!(st, species)
    return st, species
end
function solution(yee, n, f, steps, h; temporal = false, space = false)
    k = space ? 2pi / LENGTH : wave(yee, n)
    S2 = space ? 1.0 : response(yee, n, f)
    omega = hypot(C * k, sqrt(S2))
    angle = steps * (temporal ? h * omega : 2atan(h * omega / 2))
    j = collect(0:n-1)
    phase(t) = cispi.(2 .* (j .+ t) ./ n)
    U = A * sin(angle) / omega
    E = A * cos(angle) .* phase(0)
    B = k * U .* phase(yee ? 0.5 : 0.0)
    v = Vector{ComplexF64}(undef, 2n)
    v[1:2:end] .= -(space ? 1 : node(yee, n)) * U .* phase(0.0)
    v[2:2:end] .= -(space ? 1 : half(yee, n)) * U .* phase(0.5)
    return (; E, B, v, J = S2 * U .* phase(0), kinetic = LENGTH * S2 * U^2 / 2)
end
function trial(yee, n, steps; h = FINISH / steps, f = yee ? 0.0 : 1.0)
    st, ps = build(yee, n, f)
    p = first(ps)
    X = copy(p.x[1])
    transverse(F) = complex.(F[2], F[3])
    function discrepancies(ref)
        (
            maximum(abs, transverse(st.fields.E) - ref.E),
            maximum(abs, transverse(st.fields.B) - ref.B),
            maximum(abs, transverse(p.v) - ref.v),
        )
    end
    for i = 1:steps
        step!(st, ps, h)
        d = yee ? implicit_yee_em_diagnostics(st) : implicit_em_diagnostics(st)
        r = d.last_report
        discrete = solution(yee, n, f, i, h)
        @test maximum(discrepancies(discrete)) <= GATE
        @test maximum(abs, rem.(p.x[1] - X, LENGTH, RoundNearest)) <= GATE
        @test maximum(abs, p.v[1]) <= GATE
        @test maximum(abs, st.fields.E[1]) <= GATE
        @test maximum(abs, st.fields.B[1]) <= GATE
        @test maximum(abs, yee ? st.charge_np1 : st.fields.rho_np1) <= GATE
        @test max(r.gauss, r.continuity, d.gauss) <= 256eps()
        @test abs(d.total - LENGTH * A^2 / 2) <= GATE
        opening = solution(yee, n, f, i - 1, h)
        midpoint = (opening.J + discrete.J) / 2
        current = yee ? st.J : st.fields.J
        @test maximum(abs, transverse(current) - midpoint) <= GATE
        @test r.energy_change == sum(r.defects)
        if yee
            @test maximum(r.exact_residuals) <= TOL
            @test iszero(r.defects[2]) && iszero(r.curl_adjoint_work)
        else
            @test maximum(abs, transverse(st.fields.Jraw) - midpoint) <= GATE
            @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= TOL
            @test d.magnetic_divergence <= 256eps()
        end
        delta = discrete.kinetic - opening.kinetic
        for work in (r.particle_work, r.current_work, r.delta_kinetic, -r.delta_field)
            @test abs(Float64(work) - delta) <= GATE
        end
    end
    temporal = discrepancies(solution(yee, n, f, steps, h; temporal = true))
    spatial = discrepancies(solution(yee, n, f, steps, h; space = true))
    e = st.fields.E[2][1]
    measured = 4 / h^2 * (A - e) / (A + e) - (C * wave(yee, n))^2
    return (; temporal, spatial, measured)
end
function check_orders(yee, kind, levels, errors)
    orders = [log.(errors[i] ./ errors[i+1]) ./ log(levels[i+1] / levels[i]) for i = 1:2]
    println((; yee, kind, levels, errors, orders))
    flush(stdout)
    @test all(o -> all(p -> 1.8 <= p <= 2.2, o), orders)
end
# Infer R from E1/E0 after one midpoint step. For m equiprobable binary
# translations the variance is sigma^2/m and Var(error^2) is (2-2/m) times
# that variance squared. Identical translated layers can share one weight.
function noise(yee)
    n = yee ? 8 : 9
    mu = response(yee, n, 0.5)
    sigma = abs(node(yee, n)^2 - half(yee, n)^2) / 2
    cache = Dict{Float64,Float64}()
    rms = map((4, 16, 64)) do m
        errors = map(1:48) do id
            rng = Xoshiro(1803400 + 1000 * m + id)
            f = count(rand(rng, Bool, m)) / m
            observed = get!(cache, f) do
                trial(yee, n, 1; h = 0.25, f).measured
            end
            @test abs(observed - response(yee, n, f)) <= GATE
            observed - mu
        end
        mse = sum(abs2, errors) / 48
        v = sigma^2 / m
        z1 = sum(errors) / 48 / sqrt(v / 48)
        z2 = (mse - v) / (v * sqrt((2 - 2 / m) / 48))
        println((; yee, m, mse, v, z1, z2))
        @test max(abs(z1), abs(z2)) < 3.5
        sqrt(mse)
    end
    slope = log(first(rms) / last(rms)) / log(16)
    println((; yee, rms, slope))
    @test 0.25 <= slope <= 0.75
    flush(stdout)
end
@testset "Charged periodic CPU waves" begin
    for yee in (false, true)
        mesh = yee ? [16, 32, 64] : [9, 17, 33]
        steps = [2, 4, 8]
        @testset "time Yee=$yee" check_orders(
            yee,
            :time,
            steps,
            [trial(yee, mesh[1], s).temporal for s in steps],
        )
        @testset "mesh Yee=$yee" check_orders(
            yee,
            :mesh,
            mesh,
            [trial(yee, n, 4).spatial for n in mesh],
        )
        @testset "loading Yee=$yee" noise(yee)
    end
end
end
