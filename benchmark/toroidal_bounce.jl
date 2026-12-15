# julia --startup-file=no --threads=1 --project=. benchmark/toroidal_bounce.jl
module ToroidalBounce
using HybridPlasmaPIC

# Unit mass. Launch from the outer midplane, inside the unit minor radius.
const R0 = 3.0
const CURRENT = 9.0
const KAPPA = 3.0
const MU = 1 / 64
const X0 = 1 / 2
const TURN0 = 7 / 8
# At 64–128 steps the trapped orbit had order 2.92 and at 256 steps
# its combined error was still 6.11e-5. Refine the same two periods.
const LEVELS = (256, 512, 1024)

function launch(c; energy_rtol = nothing)
    p = GyrocentreSet{Float64}(1; q = c.q)
    p.X[1][1] = X0
    p.X[3][1] = TURN0
    p.mu[1] = MU
    p.vpar[1] = c.v0
    return ToroidalGuidingCentre(
        p;
        R0,
        a = 1,
        toroidal_field = CURRENT / R0,
        poloidal_strength = KAPPA,
        energy_rtol,
    )
end

# Invert the two continuous invariants at a given parallel speed. This
# avoids both the package's geometry routines and time stepping.
function level_set(c, v)
    B = (c.H - v^2 / 2) / MU
    @assert B > 0
    u = 2 * (c.P - CURRENT * v / B) / (c.q * KAPPA)
    s = sqrt(CURRENT^2 + KAPPA^2 * u)
    R = s / B
    x = R - R0
    return (; B, u, s, R, x, z2 = u - x^2)
end

function midplane_speed(c)
    # The two launches bracket the lower endpoint on opposite sides of v=0.
    lo, hi = c.trapped ? (-2 * c.v0, zero(c.v0)) : (zero(c.v0), 7 * c.v0 / 8)
    @assert level_set(c, lo).z2 < 0 < level_set(c, hi).z2
    for _ = 1:160
        v = (lo + hi) / 2
        if level_set(c, v).z2 > 0
            hi = v
        else
            lo = v
        end
    end
    v = (lo + hi) / 2
    @assert (level_set(c, v).x > 0) == c.trapped
    return v
end

# On the upper half of the orbit v decreases from v0 to vmin. The cosine
# substitution removes both inverse-square-root singularities at z=0.
function density(c, theta)
    a = (c.v0 - c.vmin) / 2
    v = c.v0 - a * (1 - cos(theta))
    dv = a * sin(theta)
    (; B, u, s, R, x, z2) = level_set(c, v)
    @assert 0 < u < 1 && z2 > 0
    z = sqrt(z2)
    A = 1 - v * KAPPA * CURRENT * (R + R0) / (c.q * s^3)
    @assert A > 1 / 2
    dt = R^2 * A * dv / (MU * KAPPA * z)
    # b ⋅ dX = v dt gives the toroidal increment without evaluating the
    # production drift. Here dv denotes -dv/dtheta and primes are d/dv.
    Bprime = -v / MU
    uprime = -2 * CURRENT * (B - v * Bprime) / (c.q * KAPPA * B^2)
    xprime = KAPPA^2 * uprime / (2s * B) - s * Bprime / B^2
    area = (u * xprime - x * uprime / 2) * dv / z
    dphi = (s * v * dt - KAPPA * area) / (CURRENT * R)
    return dt, dphi
end

function integrate(c, stop, panels)
    # Four-point Gauss-Legendre on each panel, excluding both endpoints.
    half = stop / (2 * panels)
    elapsed = angle = zero(half)
    for sign in (-1, 1)
        node = sqrt((3 + sign * 2 * sqrt(BigFloat(6) / 5)) / 7)
        weight = (18 - sign * sqrt(BigFloat(30))) / 36
        for j = 1:panels, shift in (-node, node)
            dt, dphi = density(c, (2j - 1 + shift) * half)
            elapsed += weight * dt
            angle += weight * dphi
        end
    end
    return elapsed * half, angle * half
end

function reference(case, panels)
    return setprecision(BigFloat, 192) do
        q, v0 = BigFloat(case.q), BigFloat(case.v0)
        B0 = sqrt(BigFloat(CURRENT)^2 + (KAPPA * X0)^2) / (R0 + X0)
        H = v0^2 / 2 + MU * B0
        P = q * KAPPA * X0^2 / 2 + CURRENT * v0 / B0
        base = (; q, v0, H, P, case.trapped)
        vmin = midplane_speed(base)
        c = (; base..., vmin)
        # Reflection in z gives the same elapsed time and angle on the return.
        elapsed, angle = integrate(c, BigFloat(π), panels)
        mirror = if c.trapped
            theta = acos(-(v0 + vmin) / (v0 - vmin))
            first(integrate(c, theta, panels))
        else
            zero(v0)
        end
        return (
            period = Float64(2 * elapsed),
            turns = Float64(angle / π),
            mirror = Float64(mirror),
            H = Float64(H),
            P = Float64(P),
        )
    end
end

function state(st)
    snap = toroidal_guiding_centre_snapshot(st)
    p = only(snap.populations)
    return (
        p.X,
        p.vpar,
        p.mu,
        p.weight,
        p.id,
        p.tag,
        snap.canonical_momentum,
        snap.initial_energy,
        toroidal_guiding_centre_diagnostics(st),
    )
end

function replay(st, c, h, remaining)
    return mktempdir() do dir
        raw, archive = joinpath(dir, "turn.bin"), joinpath(dir, "turn.run")
        save_checkpoint(raw, st)
        archive_run(archive, st)
        return map(((load_checkpoint!, raw), (load_archive!, archive))) do (restore!, file)
            resumed = launch(c)
            restore!(resumed, file)
            @assert isequal(state(resumed), state(st))
            for _ = 1:remaining
                step!(resumed, h)
            end
            state(resumed)
        end
    end
end

function check_rejection(c, ref)
    # Place the budget between the observed fine and coarse energy defects.
    h = ref.period / last(LEVELS)
    large = ref.period / 16
    probe = launch(c)
    step!(probe, h)
    step!(probe, large)
    defect = toroidal_guiding_centre_diagnostics(probe).energy.max_marker_energy_error
    budget = Float64(defect) / (2 * ref.H)
    @assert budget > 0
    st = launch(c; energy_rtol = budget)
    step!(st, h)
    before = state(st)
    try
        step!(st, large)
        error("accepted a marker energy defect twice its budget")
    catch err
        err isa ArgumentError && occursin("marker energy budget", err.msg) || rethrow()
    end
    @assert isequal(state(st), before)
    step!(st, h)
    direct = launch(c)
    step!(direct, h)
    step!(direct, h)
    @assert isequal(state(st), state(direct))
    println((; c, budget, rollback = true, retry = true))
end

function measure(c, ref, n)
    st = launch(c)
    h = ref.period / n
    interval = Rational{BigInt}(h)
    width = interval / (big(1) << precision(Float64))
    previous = TURN0
    advance = drift = timing = 0.0
    resumed = nothing
    count = 0
    for i = 1:2n
        step!(st, h)
        d = toroidal_guiding_centre_diagnostics(st)
        p = only(toroidal_guiding_centre_snapshot(st).populations)
        x, z, turn = map(only, p.X)
        v = only(p.vpar)
        u = x^2 + z^2
        B = sqrt(CURRENT^2 + KAPPA^2 * u) / (R0 + x)
        P = c.q * KAPPA * u / 2 + CURRENT * v / B
        H = v^2 / 2 + MU * B
        @assert abs(P - ref.P) <= 16eps(ref.P)
        @assert abs(H - Float64(d.energy.energy)) <= 16eps(H)
        @assert d.energy.max_canonical_residual <= 16eps(ref.P)
        drift = max(drift, abs(H / ref.H - 1))
        delta = rem(turn - previous, 1.0, RoundNearest)
        @assert abs(delta) < 1 / 4
        advance += delta
        previous = turn
        for event in d.last_turns
            count += 1
            @assert c.trapped && event.id == only(p.id)
            @assert event.turn.outgoing_sign == (isodd(count) ? -1 : 1)
            lo, hi = event.turn.bracket
            @assert d.elapsed - interval <= lo <= hi <= d.elapsed
            @assert hi - lo <= width
            expected = isodd(count) ? ref.mirror : ref.period - ref.mirror
            expected += ((count - 1) ÷ 2) * ref.period
            timing = max(timing, abs(Float64((lo + hi) / 2) - expected) / ref.period)
            if n == first(LEVELS) && count == 1
                resumed = replay(st, c, h, 2n - i)
            end
        end
    end
    d = toroidal_guiding_centre_diagnostics(st)
    @assert d.step == 2n && d.time == 2 * ref.period
    history = only(only(d.bounce_history))
    @assert history.count == count == (c.trapped ? 4 : 0)
    if c.trapped
        lo, hi = history.period
        @assert 0 < lo <= hi && hi - lo <= 2width
        timing = max(timing, abs(Float64((lo + hi) / 2) / ref.period - 1))
    else
        @assert history.period === nothing
    end
    if resumed !== nothing
        final = state(st)
        @assert all(saved -> isequal(saved, final), resumed)
    end
    p = only(toroidal_guiding_centre_snapshot(st).populations)
    x, z = only(p.X[1]), only(p.X[2])
    orbit = hypot((x - X0) / X0, z / X0, only(p.vpar) / c.v0 - 1, advance - 2 * ref.turns)
    println((; c, n, orbit, drift, timing, count, replayed = resumed !== nothing))
    return (; orbit, drift, timing)
end

function main()
    for c in ((q = 8, v0 = 1 / 8, trapped = true), (q = -8, v0 = 1 / 4, trapped = false))
        coarse, ref = reference(c, 32), reference(c, 64)
        for key in (:period, :turns, :mirror)
            @assert abs(coarse[key] - ref[key]) < 1e-12 * max(1, abs(ref[key]))
        end
        println((; c, ref))
        check_rejection(c, ref)
        rows = map(n -> measure(c, ref, n), LEVELS)
        for (a, b) in zip(rows, Base.tail(rows))
            order = log2(a.orbit / b.orbit)
            println((; c, order))
            @assert 3.5 < order < 4.5
        end
        @assert first(rows).drift > 64 * last(rows).drift
        if c.trapped
            @assert first(rows).timing > 64 * last(rows).timing
        end
        @assert maximum(last(rows)) < 1e-6
    end
end

main()
end
