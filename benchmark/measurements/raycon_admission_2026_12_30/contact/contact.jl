# From the project root, one Julia and BLAS thread. Use two separate processes:
# julia --startup-file=no --threads=1,0 --project=. -O1 --check-bounds=yes PATH/contact.jl write PATH/out
# julia --startup-file=no --threads=1,0 --project=. -O1 --check-bounds=yes PATH/contact.jl read  PATH/out
using LinearAlgebra, FFTW, SHA
include(
    abspath(
        "benchmark",
        "measurements",
        "raycon_feedback_2026_12_28",
        "transport",
        "partial",
        "dose",
        "inventory",
        "setup.jl",
    ),
)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
FFTW.set_num_threads(1)
@assert realpath(pathof(H)) == realpath(joinpath("src", "HybridPlasmaPIC.jl"))
@assert length(ARGS) == 2 && ARGS[1] in ("write", "read")
const DIR = abspath(ARGS[2])
const CASE = setup(DEUTERIUM)
const HORIZON = 1 / 8192
const SPEED = 1 / 8
const W = 1 / 4096
const E = 1 / 2
const FRACTION = 2 // 3
const GAIN_ONE = 256
const PRECISION_GATE = 0.001
const RESTART_N = 4
const CONTINUUM = (1 - (1 + E) * FRACTION^3) / 6

# Use the two-species study's density, temperature and flux. A low-weight particle
# moves left towards the inner wall at theta = phi = 0, so its normal is radial.
function make_case(heated; budget = 1)
    (; units, mesh, base) = CASE
    pe = base.T[1] * 1000 * units.mu0 * units.n0 * units.e / units.B0^2
    bulk = ParticleSet{3,Float64}(30; q = 1, m = 1)
    load_toroidal_annulus_cold!(bulk, mesh; number_density = 1.0)
    probe = ParticleSet{3,Float64}(1; q = 1, m = 1)
    probe.weight[1] = W
    probe.id[1] = 101
    for d = 1:3
        probe.x[d][1] = d == 1 ? Float64(FRACTION) * SPEED * HORIZON : 0.0
        probe.v[d][1] = d == 1 ? -SPEED : 0.0
    end
    gain = (times = (0, HORIZON), gains = (0, heated ? 1 : 0))
    launch = electrons(
        CASE;
        electron_power = GAIN_ONE,
        power_envelope = gain,
        launch_energy = GAIN_ONE * HORIZON / 2,
        rtol = 1e-9,
        atol = 1e-10,
    )
    st, _ = plasma(
        CASE,
        [bulk, probe],
        pe;
        rf_heating = launch,
        particle_boundary = :restitution,
        wall_restitution = (E, E),
        max_wall_contacts = budget,
    )
    return st
end

function same(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    elseif isbitstype(typeof(a)) || a isa Union{Number,Symbol,Type,AbstractString}
        return isequal(a, b)
    end
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

function checked_step(st, n, j, heated)
    dt = HORIZON / n
    @test raycon_annulus_timestep(st, dt) === dt
    step!(st, st.owners, dt)
    d = toroidal_annulus_diagnostics(st)
    @test d.time == j * dt && d.step == j
    @test iszero(d.accounting_defect)
    @test sum(d.charge) == d.material.charge_before_density_rounding
    @test abs(d.deposited_charge_defect) <= 1e-12 * sum(d.charge)
    r = d.rf_heating
    expected = heated ? GAIN_ONE * Q(j * dt)^2 / (2 * Q(HORIZON)) : Q(0)
    @test r.cumulative_launch_energy == expected
    @test r.cumulative_work +
          r.cumulative_outside_absorbed_energy +
          r.cumulative_unabsorbed_residual == expected
    @test r.launch_reservoir.remaining_energy == GAIN_ONE * Q(HORIZON) / 2 - expected
    @test heated == (r.gain_one_power_density !== nothing)
    w = d.material.cumulative_wall
    @test d.energy.total - d.initial_energy ==
          d.cumulative_controller_work +
          sum(w.heat) +
          sum(w.rounding) +
          r.cumulative_work +
          r.cumulative_stage_defect +
          d.cumulative_rk_defect
    impact = fld(2n, 3) + 1
    @test w.count == (Int(j >= impact), 0)
    @test d.material.last_wall.count == (Int(j == impact), 0)
    if j == impact
        hit = only(d.last_report.events)
        @test hit.population == 2 && hit.marker == 1 && hit.contact.face == 1
        event = hit.contact
        @test abs((j - 1) / n + Float64(event.time) / HORIZON - Float64(FRACTION)) < 1e-4
        vin, vout = map(Q, event.incoming_velocity), map(Q, event.outgoing_velocity)
        @test w.impulse[1] == map((a, b) -> Q(W) * (a - b), vin, vout)
        @test w.heat[1] + w.rounding[1] == Q(W) * (sum(abs2, vout) - sum(abs2, vin)) / 2
        @test abs(vout[1] + Q(E) * vin[1]) < 1e-6
        @test w.heat[1] < 0
    end
    return d
end

function save_pair(st, label)
    save_checkpoint(joinpath(DIR, label * ".raw"), st)
    archive_run(joinpath(DIR, label * ".arc"), st)
end

function run(n, heated)
    st = make_case(heated)
    density = st.fields.n[1, 1, 1]
    amplitude = 0.0
    first = nothing
    final = nothing
    for j = 1:n
        final = checked_step(st, n, j, heated)
        if j == 1 && heated
            # At theta = phi = 0 the radial electric force is -d_r p_e / n_e.
            # Freeze only this leading coefficient, not the evolving source map.
            p = final.rf_heating.gain_one_power_density
            amplitude = -(st.closure.γ - 1) * Float64(p[2, 1] - p[1, 1]) / (st.mesh.dx[1] * density)
            @test abs(amplitude * HORIZON^2) > 1e6 * eps(SPEED)
        end
        if j == fld(2n, 3) + 1
            first = only(final.last_report.events).contact.incoming_velocity[1]
        end
        if n == RESTART_N && heated && j >= fld(2n, 3)
            if j == n
                save_checkpoint(joinpath(DIR, "end.raw"), st)
            else
                save_pair(st, string(j))
            end
        end
    end
    w = final.material.cumulative_wall
    return (;
        amplitude,
        first,
        speed = st.owners[2].v[1][1],
        impulse = w.impulse[1][1],
        heat = w.heat[1],
        work = Float64(final.rf_heating.cumulative_work),
    )
end

# g = t/H, so pressure increment = (gamma - 1) * power * H * (t/H)^2 / 2.
# Stage-mean pressure follows the linear interpolant of this quadratic.
# Its integral over the first k intervals plus one half is x^3/6+x/(12*n^2).
function pair(n)
    dark, lit = run(n, false), run(n, true)
    signal = lit.amplitude * HORIZON^2
    cut = (fld(2n, 3) + 0.5) / n
    pre = cut^3 / 6 + cut / (12 * n^2)
    total = 1 / 6 + 1 / (12 * n^2)
    expected = total - (1 + E) * pre
    first = (lit.first - dark.first) / signal
    actual = (lit.speed - dark.speed) / signal
    impulse = Float64(lit.impulse - dark.impulse) / (W * signal)
    thermal = Float64(lit.heat - dark.heat) / (W * SPEED * signal)
    @test abs(first - pre) < PRECISION_GATE
    @test abs(actual - expected) < PRECISION_GATE
    @test abs(impulse - (1 + E) * pre) < PRECISION_GATE
    @test abs(thermal - (1 - E^2) * pre) < PRECISION_GATE
    @test abs(actual + impulse - total) < PRECISION_GATE
    # Omission of reflection, reversal of the sign, and elastic reflection.
    for invalid in (total, total + (1 + E) * pre, total - 2 * pre)
        @test abs(actual - invalid) > 10 * PRECISION_GATE
    end
    error = abs(actual - CONTINUUM)
    println((;
        n,
        pre,
        first,
        expected,
        actual,
        impulse,
        thermal,
        signal,
        work = lit.work,
        error,
        rss = Sys.maxrss(),
    ))
    return error
end

function failure()
    st = make_case(true; budget = 0)
    checked_step(st, 4, 1, true)
    checked_step(st, 4, 2, true)
    opening = H._checkpoint_state(st)
    @test_throws "contact budget exhausted" step!(st, st.owners, HORIZON / 4)
    @test same(H._checkpoint_state(st), opening)
    # The shorter retry can advance without a wall crossing.
    step!(st, st.owners, HORIZON / 8)
    @test st.time == 5HORIZON / 8
    @test iszero(toroidal_annulus_diagnostics(st).accounting_defect)
end

function resume()
    n = RESTART_N
    reference = deserialize(joinpath(DIR, "end.raw"))
    for j in (fld(2n, 3), fld(2n, 3) + 1)
        saved = deserialize(joinpath(DIR, "$j.raw"))
        for (restore, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
            st = make_case(true)
            restore(st, joinpath(DIR, string(j) * suffix))
            @test same(H._checkpoint_state(st), saved)
            for k = (j+1):n
                checked_step(st, n, k, true)
            end
            @test same(H._checkpoint_state(st), reference)
        end
    end
end

println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    root = pathof(H),
    script = bytes2hex(sha256(read(@__FILE__))),
))
@testset "RF ramp and one finite-weight wall strike" begin
    if ARGS[1] == "write"
        ispath(DIR) && error("Choose an unused results directory")
        mkpath(DIR)
        errors = map(pair, (4, 8, 16))
        rate = log2(errors[1] / errors[3]) / 2
        @test errors[1] > errors[2] > errors[3] > 0
        @test 0.7 <= rate <= 1.3
        println((; errors, rate))
        failure()
    else
        resume()
    end
end
