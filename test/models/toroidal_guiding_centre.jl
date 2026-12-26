# Guiding centers in the static field of a tokamak with circular flux surfaces.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
include("support/saved_states.jl")

# The field is B = (-K*z, I, K*x)/R in the directions (R, phi, Z). The particles have unit mass.
const R0, I0, K, MU = 3.0, 9.0, 3.0, 1 / 64
B(x, z) = [-K * z, I0, K * x] ./ (R0 + x)
unit(x, z) = normalize(B(x, z))
strength(x, z) = norm(B(x, z))

function particle(q, x, z, v; turn = 0.0)
    p = GyrocentreSet{Float64}(1; q)
    foreach(fill!, (p.X..., p.vpar, p.mu), (x, z, turn, v, MU))
    return p
end
function tokamak(species; options...)
    field = (toroidal_field = I0 / R0, poloidal_strength = K)
    return ToroidalGuidingCentre(species; R0, a = 1, field..., options...)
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

@testset "The field and the drifts follow the guiding-center equations" begin
    x, z = 0.5, 0.25
    gradient, curl = geometry(x, z)
    for (q, v) in ((8, 1 / 8), (-8, 1 / 4))
        fresh() = tokamak(particle(q, x, z, v; turn = 1 / 2))
        model = fresh()
        field = toroidal_guiding_centre_field(model, (x, z, 1 / 2))
        @test Float64.(collect(field.B)) ≈ B(x, z)
        @test Float64(field.magnitude) ≈ strength(x, z)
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
        slope(dt) = (coordinates(step!(fresh(), dt)) .- start) ./ dt
        @test maximum(abs, 2 .* slope(h / 2) .- slope(h) .- expected) <= 1e-9
    end
end

@testset "Certified rates agree with exact numbers, $T" for T in (Float32, Float64)
    exact, fast = H._ExactNumber(), H._BoundedNumber()
    value(x) = big(x.value[1]) + big(x.value[2])
    cfg = H._tgc_prepare(tokamak(particle(8, 0.5, 0.0, 1 / 8)).configuration)
    prepare = H._PreparedRational ∘ big ∘ Rational
    rates(number, x, z, q, p) =
        H._tgc_rate_formula(number, cfg, T, T(x), T(z), (prepare(p), prepare(q), prepare(1), T(MU)))
    for (x, z, q, p) in ((0.5, 0.25, 8, 4 // 3), (-0.7, 0.1, -8, 1 // 7), (0.0, -0.9, 8, 5 // 1))
        for (a, b) in zip(rates(fast, x, z, q, p), rates(exact, x, z, q, p))
            @test abs(value(a) - b) <= a.error <= 1e-26
        end
    end
    # Outside of the wall and next to it the exact numbers decide.
    for (x, z) in ((0.8, 0.8), (1.0, 0.0))
        @test !any(H._bounded_decided, rates(fast, x, z, 8, 1))
        @test_throws "on or outside the circular wall" rates(exact, x, z, 8, 1)
    end
end

@testset "The whole-domain momentum margin is strict at both flux extremes" begin
    # At the axis P_phi/q = 3*m*v/q. For positive kappa the limiting
    # values are 27/5 at the axis and 3/2 - 27/5 = -39/10 at the wall.
    # Reversing charge and kappa together reverses both bounds.
    for side in (-1, 1), (q, m, v) in ((5, 9, 1.0), (10, 13, -1.0))
        p = GyrocentreSet{Float64}(1; q = side * q, m)
        p.vpar[1] = v * prevfloat(1.0)
        model = tokamak(p; poloidal_strength = side * K)
        @test only(only(model.populations).vpar) == p.vpar[1]
        p.vpar[1] = v
        @test_throws "positive whole-domain margin" tokamak(p; poloidal_strength = side * K)
        damaged = H._tgc_checkpoint_snapshot(model)
        damaged.momentum[1][1] = Rational{BigInt}(3 * m * v)
        check_rejected(() -> H._tgc_restore!(model, damaged), "positive whole-domain margin", model)
    end
end

@testset "Trapped and passing orbits close after one period" begin
    # The periods come from the independent quadrature in benchmark/toroidal_bounce.jl. With 256
    # steps, a port of the method closes z to 1.5e-5 and keeps the energy to 2.7e-6.
    steps = 256
    for (q, v, period, turns) in ((8, 1 / 8, 257.60333, 2), (-8, 1 / 4, 88.45128, 0))
        model = tokamak(particle(q, 0.5, 0.0, v))
        energy = v^2 / 2 + MU * strength(0.5, 0.0)
        drift = residual = 0.0
        for _ = 1:steps
            report = toroidal_guiding_centre_diagnostics(step!(model, period / steps)).energy
            drift = max(drift, Float64(report.max_marker_energy_error))
            residual = max(residual, Float64(report.max_canonical_residual))
        end
        x, z, turn, speed = coordinates(model)
        @test abs(x - 0.5) <= 2e-5
        @test abs(z) <= 2e-5
        @test abs(speed - v) <= 1e-6
        @test drift <= 4e-6 * energy
        @test residual <= 8eps()
        history() = only(only(toroidal_guiding_centre_diagnostics(model).bounce_history))
        @test history().count == turns
        # The passing orbit makes 1.00509 toroidal turns per poloidal circuit.
        iszero(turns) && @test turn ≈ 0.00509 atol = 1e-5
        iszero(turns) && continue
        # The third turning point, at 5/4 periods, has the direction of the first one.
        foreach(_ -> step!(model, period / steps), 1:(3*steps÷8))
        @test history().count == 3
        @test all(t -> isapprox(t, period; atol = 2e-3), history().period)

        # The last interval has no turn. Altering both copies of a period
        # survives replay of that interval alone.
        damaged = H._tgc_checkpoint_snapshot(model)
        @test isempty(damaged.events)
        for rows in (damaged.histories, damaged.opening.histories)
            rows[1][1] =
                merge(rows[1][1], (; period = (zero(damaged.elapsed), zero(damaged.elapsed))))
        end
        check_rejected(() -> H._tgc_restore!(model, damaged), "period cannot follow", model)
    end
end

@testset "Turning points are the simple roots of the path polynomial" begin
    # The coefficients of a polynomial of degree six on [0, 1] in the basis of Bernstein.
    function bernstein(powers...)
        ratio(k, i) = big(binomial(k, i)) // binomial(6, i)
        return ntuple(k -> sum(ratio(k - 1, i - 1) * powers[i] for i in eachindex(powers)), 7)
    end
    start, stop = big(2 // 1), big(3 // 1)
    turns(powers...; bits = 20) = H._tgc_turns(bernstein(powers...), start, stop, bits, 1)
    # (t - 1/4)(t - 3/5) changes its sign twice, from plus to minus and back.
    falling, rising = turns(3 // 20, -17 // 20, 1)
    @test falling == (bracket = (9 // 4, 9 // 4), outgoing_sign = -1)
    @test rising.outgoing_sign == 1
    low, high = rising.bracket
    @test low <= 13 // 5 <= high <= low + big(2 // 1)^-20
    # A root at the end belongs to this step, and one at the start to the step before.
    @test only(turns(-1, 1)) == (bracket = (3, 3), outgoing_sign = 1)
    @test only(turns(1, -1)) == (bracket = (3, 3), outgoing_sign = -1)
    @test isempty(turns(0, 1))
    @test isempty(turns(0))
    check_inputs(
        "unresolved multiple turning root" => () -> turns(1 // 4, -1, 1),
        "multiple closing turning root" => () -> turns(1, -2, 1),
        "turning roots are unresolved" => () -> turns(1 // 9 - 1 // 10^6, -2 // 3, 1; bits = 3),
    )
end

# One of these markers turns around in the first step.
function pair()
    species = [particle(8, 0.5, 0.25, 1 / 512), particle(-8, 0.5, 0.25, -1 / 512)]
    species[2].weight .= 3
    return tokamak(species)
end

@testset "Live observations and advances use the accepted orbit" begin
    for damage! in (
        m -> m.time = nextfloat(m.time),
        m -> m.step += 1,
        m -> m.elapsed += 1,
        m -> m.last_dt *= 2,
        m -> m.populations[1].vpar[1] += 1,
        m -> m.populations[1].weight[1] += 1,
        m -> m.populations[1].X[3][1] = 0.5,
        m -> m.momentum[1][1] += 1,
        m -> m.initial_energy[1][1] += 1,
        m -> m.histories[1][1] = H._tgc_empty_bounces(),
        m -> empty!(m.events),
        m -> m.report = merge(m.report, (; energy = m.report.energy + 1)),
        m -> m.opening.coordinates[1][1][1] += 1,
    )
        model = step!(pair(), 4)
        original = H._tgc_checkpoint_snapshot(model)
        damage!(model)
        damaged = contents(model)
        for observe in (
            toroidal_guiding_centre_snapshot,
            toroidal_guiding_centre_diagnostics,
            m -> step!(m, 0),
            m -> step!(m, 1),
        )
            @test_throws "changed since acceptance" observe(model)
            @test isempty(differences(contents(model), damaged))
        end
        H._tgc_restore!(model, original)
        @test isempty(differences(contents(H._tgc_checkpoint_snapshot(model)), contents(original)))
    end
end

@testset "Earlier turns agree with the sign of the parallel speed" begin
    model = step!(step!(pair(), 4), 1 / 8)
    damaged = H._tgc_checkpoint_snapshot(model)
    @test isempty(damaged.events)
    for rows in (damaged.histories, damaged.opening.histories)
        h = rows[1][1]
        @test h.count == 1 && h.negative !== nothing
        rows[1][1] = merge(h, (; positive = h.negative, negative = nothing))
    end
    check_rejected(() -> H._tgc_restore!(model, damaged), "outgoing turn differs", model)

    # Subdivision can never put a turn at exactly one third of a time unit.
    damaged = H._tgc_checkpoint_snapshot(model)
    third = big(1) // 3
    for rows in (damaged.histories, damaged.opening.histories)
        rows[1][1] = merge(rows[1][1], (; negative = (third, third)))
    end
    check_rejected(() -> H._tgc_restore!(model, damaged), "bounce bracket exceeds", model)
end

@testset "The exact orbit clock is a sum of stored timesteps" begin
    function shift_clock(saved, delta)
        o = saved.opening
        opening = H._TGCOpening(o.coordinates, o.histories, o.elapsed + delta)
        return (; saved..., opening, elapsed = saved.elapsed + delta)
    end
    message = "opening interval differs"
    for T in (Float32, Float64)
        model = tokamak(GyrocentreSet{T}(1))
        tiny = nextfloat(zero(T))
        tick = Rational{BigInt}(tiny)
        step!(step!(model, one(T)), one(T))
        # After one step the opening must itself be representable.
        bad = shift_clock(H._tgc_checkpoint_snapshot(model), tick)
        check_rejected(() -> H._tgc_restore!(model, bad), message, model)

        step!(step!(init!(model), tiny), one(T))
        saved = H._tgc_checkpoint_snapshot(model)
        @test H._tgc_restore!(model, saved) === model
        # Only one displayed advance fits before the second interval.
        bad = (; saved..., step = 3)
        check_rejected(() -> H._tgc_restore!(model, bad), message, model)

        # A sum can lie between floats but cannot gain a fraction of a tick.
        saved = H._tgc_checkpoint_snapshot(step!(model, one(T)))
        @test saved.opening.elapsed == 1 + tick
        @test H._tgc_restore!(model, saved) === model
        for delta in (tick / 2, tick / 3)
            bad = shift_clock(saved, delta)
            check_rejected(() -> H._tgc_restore!(model, bad), message, model)
        end
    end
end

@testset "A new start keeps the particles and forgets their history" begin
    model = step!(pair(), 4)
    turns(report) = sum(rows -> only(rows).count, report.bounce_history)
    before = toroidal_guiding_centre_snapshot(model)
    report = toroidal_guiding_centre_diagnostics(model)
    @test (report.time, report.step, report.elapsed) == (4, 1, 4)
    @test (length(report.last_turns), turns(report)) == (1, 1)
    init!(model)
    now = toroidal_guiding_centre_snapshot(model)
    report = toroidal_guiding_centre_diagnostics(model)
    @test isempty(differences(contents(now.populations), contents(before.populations)))
    @test (report.time, report.step, report.elapsed) == (0, 0, 0)
    @test (length(report.last_turns), turns(report)) == (0, 0)
    @test iszero(report.energy.energy_change)
    energy = sum(now.populations) do p
        x, z, v = only(p.X[1]), only(p.X[2]), only(p.vpar)
        return only(p.weight) * (v^2 / 2 + MU * strength(x, z))
    end
    @test Float64(report.energy.energy) ≈ energy rtol = 8eps()
end

# Sum the exact fractions in order. In the momentum formula R*b_phi = I/|B|.
function direct_report(model)
    Q = Rational{BigInt}
    state = toroidal_guiding_centre_snapshot(model)
    total = change = drift = defect = zero(Q)
    for (k, p) in enumerate(state.populations), i in eachindex(p.weight)
        point = map(x -> x[i], p.X)
        field = toroidal_guiding_centre_field(model, point)
        v, weight = Q(p.vpar[i]), Q(p.weight[i])
        energy = Q(p.m) * v^2 / 2 + Q(p.mu[i]) * field.magnitude
        momentum = Q(p.q) * field.psi + Q(p.m) * Q(I0) * v / field.magnitude
        delta = energy - state.initial_energy[k][i]
        total += weight * energy
        change += weight * delta
        drift = max(drift, abs(delta))
        defect = max(defect, abs(momentum - state.canonical_momentum[k][i]))
    end
    return total, change, drift, defect
end

@testset "Exact energy sums and unweighted maxima span all populations" begin
    # Thirteen markers leave blocks of eight, four and one. The first block
    # crosses the population boundary. Each marker has a distinct radius.
    species = [GyrocentreSet{Float64}(5; q = 8, m = 2), GyrocentreSet{Float64}(8; q = -8)]
    for (k, p) in enumerate(species), i in eachindex(p.weight)
        p.X[1][i] = (i - 4) / 8 + k / 32
        p.X[2][i] = (k + i) / 64
        p.vpar[i] = (i + k) / 64
        p.mu[i] = i / 256
        p.weight[i] = (i - 1) / 8
    end
    for model in (tokamak(GyrocentreSet{Float64}(0)), tokamak(species))
        @test Tuple(toroidal_guiding_centre_diagnostics(model).energy) == direct_report(model)
        step!(model, 1 / 2)
        @test Tuple(toroidal_guiding_centre_diagnostics(model).energy) == direct_report(model)
    end

    # Four stationary markers pass the budget. The last one still has to
    # satisfy it, even though it contributes nothing to the weighted sums.
    p = GyrocentreSet{Float64}(5; q = 8)
    p.X[1][end], p.vpar[end], p.mu[end], p.weight[end] = 0.5, 1 / 8, MU, 0
    limited = tokamak(p; energy_rtol = 1e-12)
    check_rejected(() -> step!(limited, 4), "marker energy budget", limited)
end

@testset "A restart repeats the orbits" begin
    none(rows) = rows[1:0]
    opening(o; coordinates = o.coordinates, elapsed = o.elapsed) =
        H._TGCOpening(coordinates, o.histories, elapsed)
    shifted(o) = opening(o; coordinates = put(nextfloat, 1, 1, 1)(o.coordinates))
    check_restart(
        pair,
        model -> step!(model, 4);
        refused = [
            "family or phase differs" => put(2, :schema),
            "equilibrium or orbit policy differs" => put(raise, :configuration, :Z0),
            "exact elapsed time differs" => put(raise, :time),
            "differ from the target inventory" => put(none, :populations),
            "fixed population inventory differs" => put(raise, :populations, 1, :weight, 1),
            "history has an invalid layout" => put(none, :momentum),
            "reference energy has an invalid layout" => put(-, :initial_energy, 1, 1),
            "differs from carried momentum" => put(nextfloat, :populations, 1, :vpar, 1),
            "bounce history has an invalid layout" => put(none, :histories),
            "bounce counts differ" => put(raise, :histories, 1, 1, :count),
            "endpoint invariants differ" => put(raise, :report, :energy),
            "opening interval differs" => put(o -> opening(o; elapsed = o.elapsed + 1), :opening),
            "canonical momentum or energy differs" => put(shifted, :opening),
            "work differ from replay" => put(none, :events),
        ],
    )
    # A file can also hold the state before the first step.
    model = pair()
    saved = H._tgc_checkpoint_snapshot(model)
    late = put(raise, :last_dt)(saved)
    @test_throws "contains a completed orbit history" H._tgc_restore!(model, late)
    H._tgc_restore!(step!(model, 4), saved)
    @test isempty(differences(saved_state(model), saved_state(pair())))
end

@testset "Refused steps and inputs" begin
    model = tokamak(particle(8, 0.5, 0.0, 1 / 8); energy_rtol = 1e-12)
    check_rejected(() -> step!(model, 4), "marker energy budget", model)
    model = step!(pair(), 4)
    for (message, dt) in (
        "timestep must be nonnegative" => -1,
        "clock must advance" => 1e-300,
        "on or outside the circular wall" => 1e6,
    )
        check_rejected(() -> step!(model, dt), message, model)
    end
    before = saved_state(model)
    @test isempty(differences(saved_state(step!(model, 0)), before))
    model._busy[] = true
    check_inputs("already has an active operation" => () -> step!(model, 1))
    good = particle(8, 0.5, 0.0, 1 / 8)
    refused(message, species = good; options...) = message => () -> tokamak(species; options...)
    check_inputs(
        refused("requires ordered gyrocentre populations", GyrocentreSet{Float64}[]),
        refused("must not alias", [good, good]),
        refused("must share their native precision", [good, GyrocentreSet{Float32}(1; q = 1)]),
        refused("turns must be in [0,1)", particle(8, 0.5, 0.0, 1 / 8; turn = 1.0)),
        refused("on or outside the circular wall", particle(8, 0.8, 0.6, 1 / 8)),
        refused("lacks a positive whole-domain margin", particle(8, 0.5, 0.0, 1e6)),
        refused("positive major clearance"; a = 3),
        refused("nonzero equilibrium fields"; poloidal_strength = 0),
        "field turn must be in [0,1)" =>
            () -> toroidal_guiding_centre_field(tokamak(good), (0.0, 0.0, 1.0)),
    )
end
