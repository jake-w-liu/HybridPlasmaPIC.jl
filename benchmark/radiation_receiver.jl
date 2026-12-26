# julia --startup-file=no --threads=1 --project=. benchmark/radiation_receiver.jl
#
# The beam fixture specifies the normalized initial data. A separate proper
# momentum ODE below supplies the continuum reference for the two time levels.
# The benchmark also tests fresh-process restart with each receiver schema.
# Use shared_environment.jl to run the same inputs on earlier revisions.
module RadiationReceiverCampaign
using HybridPlasmaPIC, FFTW, Serialization

Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)
include("../test/models/support/radiating_empic.jl")

# Small enough to saturate on the first kick but large enough to keep cooling
# while the persistent calendar waits five steps for its second kick.
const RECEIVER = (capacity = 1 // 4096, fraction = 3 // 4, cooling_power = 1 // 1024)
const STEP = 1 / 32
const DURATION = 1 / 4
const LEVELS = (8, 16, 32)
const CASES = (
    fixed = ((;), false),
    dividing = ((; n_sub = 2, SCHEDULES.strides...), false),
    persistent = (SCHEDULES.calendar, false),
    carried = ((;), true),
    waiting = (SCHEDULES.calendar, true),
    full = (FULL_TIME, true),
)

function build(name)
    options, variable_dt = CASES[name]
    return beam(options; variable_dt, receiver = RECEIVER)
end

# Each uniform population has total weight one. Electrons have charge -1
# and mass one. A fixed ion population cancels the charge. In the homogeneous
# mode curl B vanishes and Ampere's law gives E' = n v. A complex number
# carries the two components perpendicular to B. The state is (u = gamma v, E, I),
# with I the accumulated radiation impulse. Obtain radiated energy from the
# independent change of field and kinetic energy, without integrating power.
function reference(time, steps; drag = DRAG, density = DENSITY, relativistic_drag = true)
    gamma(u) = sqrt(1 + abs2(u) / C^2)
    function rate(state)
        u, E, _ = state
        g = gamma(u)
        v = u / g
        w = E - im * B * v
        invariant = abs2(w) - (real(conj(v) * E) / C)^2
        impulse = drag * invariant * v * (relativistic_drag ? g^2 : 1)
        return [-w - impulse, density * v, impulse]
    end
    wide(z) = complex(BigFloat(real(z)), BigFloat(imag(z)))
    v0, E0 = wide(START), wide(SEED)
    u0 = v0 / sqrt(1 - abs2(v0) / C^2)
    state = [u0, E0, zero(u0)]
    h = BigFloat(time) / steps
    for _ = 1:steps
        a = rate(state)
        b = rate(state + h / 2 * a)
        c = rate(state + h / 2 * b)
        d = rate(state + h * c)
        state += (h / 6) * (a + 2b + 2c + d)
    end
    final_u, field, recoil = state
    energy = C^2 * (gamma(u0) - gamma(final_u)) + (abs2(E0) - abs2(field)) / (2 * DENSITY)
    return (v = final_u / gamma(final_u), E = field, energy = energy, impulse = recoil)
end

function target(time)
    coarse, fine = reference(time, 512), reference(time, 1024)
    uncertainty = maximum(abs, values(fine) .- values(coarse))
    # The reference must resolve twelve decimal places independently of
    # the convergence gates and the absolute scale of the measured error.
    uncertainty <= 1e-12 || error("Unresolved continuum reference at $time")
    return fine, Float64(uncertainty)
end

function check_balance(d)
    sink = d.radiation
    receiver = sink.receiver
    total = receiver.total
    accounted = receiver.stored_energy + total.released + total.escaped.energy
    accounted == sink.total.energy || error("Receiver energy does not close")
    total.absorbed.momentum .+ total.escaped.momentum == sink.total.momentum ||
        error("Receiver momentum does not close")
    iszero(d.net_charge) || error("Radiation changed charge")
    if hasproperty(d, :physical_work_defect)
        delta = d.reported_total_energy - d.initial_reported_energy
        delta + accounted == d.field_defect + d.particle_defect + d.coupling_defect ||
            error("Combined particle, field and receiver balance does not close")
        iszero(d.accounting_defect) || error("Full-time ledger does not close")
    end
    return nothing
end

function errors(name, steps, field)
    st, species = build(name)
    h = DURATION / steps
    for _ = 1:steps
        step!(st, species, h)
    end
    d = electromagnetic_diagnostics(st, species)
    check_balance(d)
    # The current and field reach the public time. A carried momentum and
    # its drag receipt stop half a kick earlier.
    time = name === :full ? DURATION : DURATION - h / 2
    ref, uncertainty = target(time)
    velocity = complex.(species[1].v[1], species[1].v[2])
    electric = complex.(st.inner.E[1], st.inner.E[2])
    sink = d.radiation.total
    impulse = complex(sink.momentum[1], sink.momentum[2])
    e = (
        v = Float64(maximum(abs, velocity .- ref.v)),
        E = Float64(maximum(abs, electric .- field)),
        energy = Float64(abs(sink.energy - ref.energy)),
        impulse = Float64(abs(impulse - ref.impulse)),
    )
    println((; name, steps, time, uncertainty, errors = e))
    return maximum(values(e))
end

function refinement()
    exact, uncertainty = target(DURATION)
    println((; duration = DURATION, levels = LEVELS, uncertainty))
    faults = (
        sign = reference(DURATION, 1024; drag = -DRAG),
        gamma = reference(DURATION, 1024; relativistic_drag = false),
        current = reference(DURATION, 1024; density = 0),
    )
    separation = map(faults) do wrong
        Float64(max(abs(wrong.v - exact.v), abs(wrong.E - exact.E)))
    end
    for name in (:carried, :full)
        err = map(n -> errors(name, n, exact.E), LEVELS)
        orders = (log2(err[1] / err[2]), log2(err[2] / err[3]))
        expected = name === :full ? 2 : 1
        println((; name, err, expected, orders, separation))
        # Allow 0.2 order for higher terms under step doubling. Ensure the
        # reference can distinguish the three faulty forces by a decade.
        all(p -> abs(p - expected) <= 0.2, orders) || error("Wrong time order for $name")
        minimum(values(separation)) > 10 * last(err) || error("Unresolved wrong forces for $name")
    end
    return nothing
end

advance!(st, species) = step!(st, species, st.variable_dt ? STEP : st.dt)
diagnose(st, species) = electromagnetic_diagnostics(st, species)
include("source_restart.jl")

function cost(t)
    return (
        ms = 1000 * t.time,
        bytes = t.bytes,
        allocations = Base.gc_alloc_count(t.gcstats),
        compile_ms = 1000 * (t.compile_time + t.recompile_time),
    )
end

function measure(name, directory)
    warm = build(name)
    advance!(warm...)
    advance!(warm...)
    diagnose(warm...)
    setup = @timed build(name)
    st, species = setup.value
    advance!(st, species)
    steps = map(1:5) do _
        cost(@timed advance!(st, species))
    end
    diagnostic = @timed diagnose(st, species)
    d = diagnostic.value
    check_balance(d)
    receiver = d.radiation.receiver
    receiver.total.released > 0 && receiver.total.escaped.energy > 0 ||
        error("Expected both cooling and saturation for $name")
    if name === :waiting
        iszero(d.radiation.last.energy) && receiver.last.released > 0 ||
            error("Expected cooling without a due kick")
    end
    path = joinpath(directory, string(name))
    archive = path * ".archive"
    save_checkpoint(path, warm...)
    archive_run(archive, warm...; rng_seed = 0)
    saved = @timed save_checkpoint(path, st, species)
    archived = @timed archive_run(archive, st, species; rng_seed = 0)
    load_checkpoint!(build(name)..., path)
    load_archive!(build(name)..., archive)
    other = build(name)
    loaded = @timed load_checkpoint!(other..., path)
    restored = @timed load_archive!(other..., archive)
    println((; name, setup = cost(setup), steps, diagnostics = cost(diagnostic)))
    println((; name, save = cost(saved), load = cost(loaded), raw_bytes = filesize(path)))
    println((; name, archive = cost(archived), restore = cost(restored), bytes = filesize(archive)))
    println((; name, schema = deserialize(path).schema_version, peak_bytes = Sys.maxrss()))
    flush(stdout)
    serialize(path * ".diagnostics", d)
    advance!(st, species)
    save_checkpoint(path * ".next", st, species)
    return nothing
end

known(name) = haskey(CASES, Symbol(name))
if length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    refinement()
    compare(isempty(ARGS) ? collect(string.(keys(CASES))) : ARGS; particles = 8)
else
    error("Usage: radiation_receiver.jl [NAME...] with names $(keys(CASES))")
end
end
