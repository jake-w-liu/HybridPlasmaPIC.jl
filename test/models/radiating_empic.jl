# Relativistic particles that lose momentum by radiation while they drive the electromagnetic
# field, the ledger of this loss and a receiver that stores a part of it.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/radiating_empic.jl")

# With v = v_x + i*v_y the product v x B is -i*B*v.
force(v, E) = E - im * B * v
gamma(u) = sqrt(1 + abs2(u) / C^2)
invariant(v, E) = abs2(force(v, E)) - real(conj(v) * E)^2 / C^2

velocity(ps) = ps.v[1] .+ im .* ps.v[2]
electric(st) = st.inner.E[1] .+ im .* st.inner.E[2]
largest(f) = maximum(abs, f)
loss(transfer) = Float64(transfer.energy), Float64(transfer.momentum[1])

# A kick is half of the electric impulse, a rotation about B and the other half. It connects
# the middle of the last interval to the middle of the next one. The model moves the loaded
# velocity back to the middle of the first interval. After its kick the momentum u decays at
# the constant rate K*gamma*chi^2, and this drag starts at the loading.
function replay(kicks, finish, drag)
    v, E, energy, momentum = START, SEED, 0.0, 0.0im
    previous = last(first(kicks))
    u = START / sqrt(1 - abs2(START) / C^2) + previous / 2 * force(START, SEED)
    for (k, (time, interval)) in enumerate(kicks)
        time < finish || break
        duration = (previous + interval) / 2
        w = u - duration / 2 * E
        u = w * cis(2atan(duration / 2 * B / gamma(w))) - duration / 2 * E
        before, v = gamma(u), u / gamma(u)
        cooled = k == 1 ? duration / 2 : duration
        kept = exp(-drag * cooled * before * invariant(v, E))
        momentum += (1 - kept) * u
        u *= kept
        energy += C^2 * (before - gamma(u))
        v = u / gamma(u)
        stop = k < length(kicks) ? min(first(kicks[k+1]), finish) : finish
        E += DENSITY * v * (stop - time)
        previous = interval
    end
    return v, E, energy, momentum
end

@testset "Only accepted intervals can charge or cool a receiver" begin
    receiver = (capacity = 1 // 1024, cooling_power = 1 // 256)
    st, species = beam(SCHEDULES.calendar; receiver)
    step!(st, species, 1 / 4)
    opening = radiation_ledger(st)
    @test opening.receiver.stored_energy == receiver.capacity
    # The next kick is due at the right endpoint, outside this interval.
    step!(st, species, 1 / 8)
    ledger = radiation_ledger(st)
    @test iszero(ledger.last.energy)
    @test ledger.receiver.last.released == 1 // 2048
    @test ledger.receiver.stored_energy == 1 // 2048
    step!(st, species, 0)
    @test radiation_ledger(st) == ledger

    # Force an error while the controller still owns its private trial.
    # Replay of the first accepted step uses one trial from the new budget.
    run = beam(FULL_TIME; receiver)
    step!(run..., 1 / 8)
    current = radiation_ledger(first(run))
    @test current.receiver.stored_energy > 0
    set_empic_schedule!(first(run); error_control = (; CONTROL..., max_trials = 2))
    check_rejected(() -> step!(run..., 1 / 8), "trials work budget exhausted", run...)
    @test radiation_ledger(first(run)) == current
    set_empic_schedule!(first(run); error_control = CONTROL)
    step!(run..., 1 / 8)
    completed = radiation_ledger(first(run))
    @test completed.receiver.last.released == min(current.receiver.stored_energy, 1 // 2048)
    calls = Ref(0)
    function reject(snapshot)
        calls[] += 1
        @test snapshot.source_clock == (1 / 4, 2)
        @test snapshot.radiation == radiation_ledger(first(run)) == completed
        error("observer failed")
    end
    check_rejected(() -> radiation_ledger(reject, first(run)), "observer failed", run...)
    @test calls[] == 1
    @test radiation_ledger(first(run)) == completed
end

# The time and the interval of every kick in SCHEDULES.
const SHORT = [(1 / 4 + k / 16, 1 / 16) for k = 0:3]
const KICKS = (
    common = vcat([(0.0, 1 / 8), (1 / 8, 1 / 8)], SHORT),
    strides = vcat([(0.0, 1 / 4)], SHORT),
    calendar = [(0.0, 3 / 16), (3 / 16, 3 / 16), (3 / 8, 3 / 16)],
)
# The schedule, the coefficient K and whether the length of the step may change. The largest
# coefficient stops the electrons in every kick.
const CASES = [
    (:common, 0, true),
    (:common, 1e6, true),
    (:common, DRAG, true),
    (:strides, DRAG, true),
    (:calendar, DRAG, true),
    (:calendar, DRAG, false),
]

@testset "The kicked and cooled electrons drive the field" begin
    @testset "$kind, K = $drag, $variable_dt" for (kind, drag, variable_dt) in CASES
        st, species = beam((; n_sub = 2, SCHEDULES[kind]...); drag, variable_dt)
        before, time = radiation_ledger(st), 0.0
        for (step, h) in enumerate(variable_dt ? (1 / 4, 1 / 8, 1 / 8) : (1 / 4, 1 / 4))
            step == 2 && kind === :strides && set_empic_schedule!(st; species_stride = [1, 0])
            # A step of length zero changes nothing.
            foreach(interval -> step!(st, species, interval), (0, h))
            time += h
            v, E, energy, momentum = replay(KICKS[kind], time, drag)
            @test largest(velocity(species[1]) .- v) <= 1e-14
            @test largest(electric(st) .- E) <= 1e-14
            ledger = radiation_ledger(st)
            @test all(isapprox.(loss(ledger.total), (energy, real(momentum)); atol = 1e-14))
            @test Float64(ledger.total.momentum[2]) ≈ imag(momentum) atol = 1e-14
            @test ledger.total.energy - before.total.energy == ledger.last.energy
            @test ledger.total.momentum .- before.total.momentum == ledger.last.momentum
            quiet = iszero(drag) || !any(kick -> time - h <= first(kick) < time, KICKS[kind])
            @test iszero(ledger.last.energy) == quiet

            snapshot = radiation_ledger(identity, st)
            phase = (public_before = time - h, exact_before = Q(time - h), exact_after = Q(time))
            variable_dt || (phase = nothing)
            @test snapshot.source_clock == (time, step) && snapshot.source_phase == phase
            report = electromagnetic_diagnostics(st, species)
            @test snapshot.radiation == report.radiation == ledger
            @test report.source_clock == (time, step)
            @test get(report, :source_phase, nothing) == phase
            before = ledger
        end
    end
end

@testset "Both stages of Heun's method include the drag" begin
    # With s = 1 - v^2/c^2 the momentum loses K*chi^2*v/s and the energy K*chi^2*v^2/s.
    s(v) = 1 - abs2(v) / C^2
    drag(v, E) = DRAG * invariant(v, E)
    rate(v, E) = sqrt(s(v)) * (-force(v, E) + (real(conj(v) * E) / C^2 - drag(v, E)) * v)
    lost(v, E) = drag(v, E) / s(v) .* (abs2(v), real(v))
    for variable_dt in (true, false)
        st, species = beam(FULL_TIME; variable_dt)
        v, E, total = START, SEED, (0.0, 0.0)
        for h in (1 / 4, variable_dt ? 1 / 8 : 1 / 4)
            step!(st, species, h)
            w, F = v + h * rate(v, E), E + h * DENSITY * v
            total = total .+ h / 2 .* (lost(v, E) .+ lost(w, F))
            v, E = v + h / 2 * (rate(v, E) + rate(w, F)), E + h / 2 * DENSITY * (v + w)
            @test largest(velocity(species[1]) .- v) <= 1e-14
            @test largest(electric(st) .- E) <= 1e-14
            @test all(isapprox.(loss(radiation_ledger(st).total), total; atol = 1e-14))
        end
    end
end

@testset "The receiver stores, cools and saturates exactly" begin
    # Each step has the length 1/16 and at least one kick. Deadlines also divide the steps.
    for options in ((;), (; species_dt = [3 / 64, 3 / 64], event_budget = 16))
        st, species = received(options)
        history = [zero(Q)]
        for _ = 1:4
            step!(st, species)
            ledger = radiation_ledger(st)
            receipt = ledger.receiver.last
            released = min(history[end], 1 // 1024)
            absorbed = min(1 // 256 - history[end] + released, 3 // 4 * ledger.last.energy)
            push!(history, history[end] - released + absorbed)
            @test receipt.released == released && receipt.absorbed.energy == absorbed
            @test ledger.receiver.stored_energy == history[end]
            share = absorbed / ledger.last.energy
            @test receipt.absorbed.momentum == share .* ledger.last.momentum
            @test receipt.escaped.momentum == ledger.last.momentum .- receipt.absorbed.momentum
            @test receipt.escaped.energy == ledger.last.energy - absorbed
        end
        @test 0 < history[2] < 1 // 256 && history[end] == 1 // 256
        total = radiation_ledger(st).receiver.total
        @test total.absorbed.energy - total.released == history[end]
    end
end
