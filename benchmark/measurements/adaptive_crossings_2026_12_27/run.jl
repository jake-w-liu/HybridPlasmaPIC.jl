# See README.md for the analytic controls, error budgets and two-process replay.
module AdaptiveCrossings

using HybridPlasmaPIC, Serialization, SHA
include("../../source_restart.jl")

const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const SPEED = 1 / 8
const DURATION = 1 / 4
const CHARGE = 2.0^-38
const OMEGA = 4
const BOX = (2.0, 3.0, 1.0)
const CROSSING = (25 / 256, 1 / 8)
const TOLERANCE = 1e-12

function tracer(x, y, speed)
    position = (x, y, 0.375)
    velocity = (speed, 0.0, 0.0)
    return (; position, velocity, charge = CHARGE, mass = CHARGE / OMEGA)
end

# The internal interface is at x=1. The other two markers see the same
# change of level across the periodic seam in the opposite x direction.
function build(adaptive, steps, time)
    offset = SPEED * sin(OMEGA * time) / OMEGA
    ions = [
        tracer(1 - offset, 0.24, SPEED),
        tracer(1 + offset, 1.2, -SPEED),
        tracer(offset, 0.55, -SPEED),
        tracer(2 - offset, 1.35, SPEED),
    ]
    mesh = if adaptive
        CartesianAMRHierarchy((2, 2, 2), BOX, ((0, (1, 1, 1)),); periodic = true)
    else
        CartesianAMRHierarchy((4, 4, 4), BOX; periodic = true)
    end
    topology = AdaptiveYeeTopology(mesh)
    magnetic = map(topology.faces) do face
        face.axis == 3 || return zero(Q)
        return prod(d -> Q(face.upper[d] - face.lower[d]), 1:2)
    end
    dt = DURATION / steps
    model = AdaptiveYeeHybridPIC(
        mesh,
        magnetic,
        ions,
        AdaptiveYeePathIonDensity(4);
        dt,
        ion_substeps = adaptive ? 2 : nothing,
        edge_atol = 1e-8,
        face_atol = 1e-8,
        position_atol = TOLERANCE,
        velocity_atol = TOLERANCE,
        max_iterations = 40,
        max_orbit_iterations = 40,
    )
    return (; mesh, topology, magnetic, model, dt, ions, adaptive)
end

# Each path stays strictly inside one y and z strip. Intersect it with
# each physical leaf and its two translated copies, without using the
# deposition, tetrahedral fan or seam traversal routines.
function residence!(live, data, path, count)
    x, y, z = path.start
    x1, y1, z1 = path.finish
    @assert path.charge == CHARGE && x != x1
    lo, hi = minmax(x, x1)
    portion = zero(Q)
    for (i, (level, cell)) in enumerate(data.mesh.addresses)
        h = Q.(BOX) ./ (data.adaptive ? 2 << level : 4)
        lower, upper = (cell .- 1) .* h, cell .* h
        lower[2] < y < upper[2] && lower[3] < z < upper[3] || continue
        @assert lower[2] < y1 < upper[2] && lower[3] < z1 < upper[3]
        for offset in (-2, 0, 2)
            width = min(hi, upper[1] + offset) - max(lo, lower[1] + offset)
            width > 0 || continue
            @assert !data.adaptive || level == 0 || count == 2
            fraction = width / (hi - lo)
            live[i] += fraction * Q(CHARGE) / count
            portion += fraction
        end
    end
    @assert portion == 1
end

# The independent one-step rotation has angle 2atan(Ωh/2). The first
# coarse proposal that would enter the fine region is retried as two
# halves. An ion leaving the fine region finishes that macro on halves.
angle(dt) = 2 * atan(OMEGA * dt / 2)
function split_expected(dt, time, particle, k)
    if isodd(particle)
        return (k - 1) * 2 * angle(dt / 2) < OMEGA * time
    end
    return k * angle(dt) > OMEGA * time
end

function check_step(data, state, time, k, split)
    (; mesh, topology, magnetic, dt, adaptive) = data
    @assert state.magnetic == magnetic && all(iszero, state.electric)
    @assert state.step == k && state.time == k * dt
    @assert iszero(state.receipt.ion_electric_work)
    @assert sum(state.live_leaf_charge) == length(data.ions) * CHARGE
    live = zeros(Q, length(mesh.addresses))
    displaced = zeros(Q, 3)
    index = 0
    for p in eachindex(data.ions)
        halves = adaptive && split_expected(dt, time, p, k)
        split[p] += halves
        count = halves ? 2 : 1
        if adaptive
            @assert state.ion_substeps.counts[p] == count
        end
        for _ = 1:count
            index += 1
            if adaptive
                @assert state.ion_substeps.durations[index] == dt / count
            end
            path = state.paths[index]
            displaced .+= Q(CHARGE) .* (path.finish .- path.start)
            residence!(live, data, path, count)
        end
    end
    @assert index == length(state.paths) && state.live_leaf_charge == live
    # Integrate against each constant Cartesian test field. The seam
    # displacements require the lifted endpoint on each actual segment.
    projected = zeros(Q, 3)
    residual = state.current.charge_after - state.current.charge_before
    for (edge, j) in zip(topology.edges, state.current.impulse)
        projected[edge.axis] += j * (edge.upper[edge.axis] - edge.lower[edge.axis])
        residual[edge.vertices[1]] += j
        residual[edge.vertices[2]] -= j
    end
    @assert projected == displaced && all(iszero, residual)
    return nothing
end

function errors(before, after, phase)
    speed = before.velocity[1]
    rotation = cis(-phase)
    drift = speed * (rotation - 1) / (-im * OMEGA)
    x, y, z = before.position
    target = complex(mod(x + real(drift), 2), y + imag(drift))
    x1, y1, z1 = after.position
    u1, v1, w1 = after.velocity
    @assert w1 == 0 && z1 == z
    return (abs(complex(x1, y1) - target), abs(complex(u1, v1) - speed * rotation))
end

cost(sample) = (; sample.time, sample.bytes, sample.gctime, sample.compile_time)

function measure(adaptive, steps, time)
    setup = @timed build(adaptive, steps, time)
    data = setup.value
    (; model, ions, dt) = data
    advance = readout = compilation = 0.0
    bytes = readbytes = 0
    split = zeros(Int, length(ions))
    for k = 1:steps
        call = @timed step!(model)
        advance += call.time
        compilation += call.compile_time
        bytes += call.bytes
        sample = @timed adaptive_yee_hybrid_state(model)
        readout += sample.time
        readbytes += sample.bytes
        check_step(data, sample.value, time, k, split)
    end
    after = adaptive_yee_hybrid_state(model).ions
    physical = map(eachindex(ions)) do p
        errors(ions[p], after[p], OMEGA * DURATION)
    end
    discrete = map(eachindex(ions)) do p
        phase = (steps - split[p]) * angle(dt) + 2 * split[p] * angle(dt / 2)
        errors(ions[p], after[p], phase)
    end
    @assert maximum(maximum, discrete) < 16 * steps * TOLERANCE
    # Divide out the leading phase-error coefficient for the observed
    # mixture of whole and split macros. One split contributes 1/4.
    weight = 1 .- (3 .* split) ./ (4 * steps)
    corrected = [physical[i] ./ weight[i] for i in eachindex(ions)]
    println((;
        adaptive,
        time,
        steps,
        split,
        weight,
        physical,
        discrete,
        setup = cost(setup),
        advance,
        compilation,
        bytes,
        readout,
        readbytes,
        peak_bytes = Int(Sys.maxrss()),
    ))
    flush(stdout)
    return (; physical, corrected)
end

function convergence()
    for adaptive in (true, false), time in CROSSING
        factor = adaptive ? 1 : 2
        steps = factor .* (2, 4, 8, 16)
        rows = map(n -> measure(adaptive, n, time), steps)
        for k = 1:3
            orders(a, b) = [log2.(x ./ y) for (x, y) in zip(a, b)]
            raw = orders(rows[k].physical, rows[k+1].physical)
            normalized = orders(rows[k].corrected, rows[k+1].corrected)
            println((; adaptive, time, from = steps[k], raw, normalized))
            # The largest half angle is 1/4. In atan(x), the fifth-order
            # term reduces the leading phase error by at most 3x²/5.
            @assert all(pair -> all(p -> 1.9 < p < 2.01, pair), normalized)
        end
    end
end

# At sixteen equal macro intervals the phase lag is bounded by 1/(12*16²).
# For a fixed accuracy budget both meshes take sixteen macros.
const MATCHED = 16
function write_sample(adaptive, time, directory)
    setup = @timed build(adaptive, MATCHED, time)
    (; model, ions) = setup.value
    advance = @timed foreach(_ -> step!(model), 1:MATCHED)
    readout = @timed adaptive_yee_hybrid_state(model)
    endpoint = readout.value
    actual = [errors(a, b, 1) for (a, b) in zip(ions, endpoint.ions)]
    bound = SPEED / (12 * MATCHED^2)
    @assert maximum(first, actual) <= bound / OMEGA
    @assert maximum(last, actual) <= bound
    file = joinpath(directory, string(adaptive, "-", time))
    raw = @timed save_checkpoint(file, model)
    archive = @timed archive_run(file * ".archive", model; rng_seed = 0)
    serialize(file * ".diagnostics", endpoint)
    step!(model)
    serialize(file * ".next", H._checkpoint_state(model))
    println((;
        adaptive,
        time,
        actual,
        setup = cost(setup),
        advance = cost(advance),
        readout = cost(readout),
        raw = cost(raw),
        archive = cost(archive),
        sizes = (filesize(file), filesize(file * ".archive")),
        peak_bytes = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

function read_sample(adaptive, time, directory)
    file = joinpath(directory, string(adaptive, "-", time))
    saved = deserialize(file)
    report = deserialize(file * ".diagnostics")
    continued = deserialize(file * ".next")
    for (restore!, name) in ((load_checkpoint!, file), (load_archive!, file * ".archive"))
        setup = @timed build(adaptive, MATCHED, time)
        model = setup.value.model
        load = @timed restore!(model, name)
        @assert same(saved, H._checkpoint_state(model))
        @assert same(report, adaptive_yee_hybrid_state(model))
        advance = @timed step!(model)
        @assert same(continued, H._checkpoint_state(model))
        println((;
            adaptive,
            time,
            loader = nameof(restore!),
            setup = cost(setup),
            load = cost(load),
            advance = cost(advance),
            peak_bytes = Int(Sys.maxrss()),
        ))
        flush(stdout)
    end
end

function main()
    mode, directory = ARGS
    root = pkgdir(H)
    sources = sort(
        filter(
            endswith(".jl"),
            [
                joinpath(path, file) for (path, _, files) in walkdir(joinpath(root, "src")) for
                file in files if startswith(file, "adaptive_yee")
            ],
        ),
    )
    digest = bytes2hex(sha256(join(replace(read(f, String), "\r\n" => "\n") for f in sources)))
    println((;
        mode,
        revision = readchomp(`git -C $root rev-parse HEAD`),
        digest,
        VERSION,
        threads = Threads.nthreads(),
        cpu = Sys.CPU_NAME,
    ))
    if mode == "write"
        convergence()
    elseif mode != "read"
        error("Expected write or read, followed by the scratch directory")
    end
    for time in CROSSING, adaptive in (true, false)
        if mode == "write"
            write_sample(adaptive, time, directory)
        else
            read_sample(adaptive, time, directory)
        end
    end
end

main()
end
