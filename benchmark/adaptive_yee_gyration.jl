# julia --startup-file=no --threads=1 --project=. benchmark/adaptive_yee_gyration.jl
#
# Match the largest end-point error on an adaptive and a uniformly fine
# mesh. The two charged ions gyrate through one radian in a uniform Bz.
module AdaptiveYeeGyration

using HybridPlasmaPIC

const Q = Rational{BigInt}
const BOX = (2.0, 3.0, 1.0)
const REFINED = ((0, (1, 1, 1)),)
const DURATION = 1 / 4
const OMEGA = 4

# The small charge makes the motional electric field smaller than the
# accepted edge residual. Verify the actual accepted field at every step.
function tracer(position, speed)
    charge = 2.0^-38
    return (; position, velocity = (speed, 0.0, 0.0), charge, mass = charge / OMEGA)
end

# The fast ion stays in the fine cell. The slower one remains coarse.
# Taking its speed eight times smaller keeps its error below that of
# the fast ion even at twice the time step.
initial() = [tracer((0.25, 0.375, 0.125), 1 / 16), tracer((1.5, 2.25, 0.75), 1 / 128)]

function prepare(adaptive, h)
    mesh = if adaptive
        CartesianAMRHierarchy((2, 2, 2), BOX, REFINED; periodic = true)
    else
        CartesianAMRHierarchy((4, 4, 4), BOX; periodic = true)
    end
    topology = AdaptiveYeeTopology(mesh)
    magnetic = map(topology.faces) do face
        face.axis == 3 || return zero(Q)
        return prod(d -> Q(face.upper[d] - face.lower[d]), 1:2)
    end
    model = AdaptiveYeeHybridPIC(
        mesh,
        magnetic,
        initial(),
        AdaptiveYeePathIonDensity(4);
        dt = h,
        ion_substeps = adaptive ? 2 : nothing,
        edge_atol = 1e-8,
        face_atol = 1e-8,
        position_atol = 1e-12,
        velocity_atol = 1e-12,
        max_iterations = 40,
        max_orbit_iterations = 40,
    )
    return (; model, topology, magnetic)
end

function check_step(state, topology, magnetic, adaptive, h)
    @assert state.magnetic == magnetic && all(iszero, state.electric)
    if adaptive
        @assert state.ion_substeps.counts == [2, 1]
        @assert state.ion_substeps.durations == [h / 2, h / 2, h]
    end
    current = state.current
    @assert length(topology.edges) == length(current.impulse)
    residual = current.charge_after - current.charge_before
    for (edge, impulse) in zip(topology.edges, current.impulse)
        residual[edge.vertices[1]] += impulse
        residual[edge.vertices[2]] -= impulse
    end
    @assert all(iszero, residual)
    @assert iszero(state.receipt.ion_electric_work)
    kinetic = sum(p -> Q(p.mass) * sum(abs2, Q.(p.velocity)) / 2, state.ions)
    @assert kinetic == state.receipt.kinetic_after
    return nothing
end

function errors(before, after)
    # v_x + i v_y solves dv/dt = -i Ω v. Integrate it for the displacement.
    v = before.velocity[1]
    rotation = cis(-OMEGA * DURATION)
    drift = v * (rotation - 1) / (-im * OMEGA)
    dx = after.position .- before.position .- (real(drift), imag(drift), 0)
    dv = after.velocity .- (v * real(rotation), v * imag(rotation), 0)
    return (; position = sqrt(sum(abs2, dx)), velocity = sqrt(sum(abs2, dv)))
end

function measure(adaptive, pieces)
    steps = adaptive ? pieces : 2pieces
    h = DURATION / steps
    println((; adaptive, steps, h, starting = :setup))
    flush(stdout)
    setup = @timed prepare(adaptive, h)
    (; model, topology, magnetic) = setup.value
    seconds = compile = 0.0
    bytes = 0
    for i = 1:steps
        sample = @timed step!(model)
        seconds += sample.time
        compile += sample.compile_time
        bytes += sample.bytes
        state = adaptive_yee_hybrid_state(model)
        @assert state.step == i && state.time == i * h
        check_step(state, topology, magnetic, adaptive, h)
    end
    ions = adaptive_yee_hybrid_state(model).ions
    fast, slow = map(errors, initial(), ions)
    @assert fast.velocity > slow.velocity && fast.position > slow.position
    println((;
        adaptive,
        steps,
        fast,
        slow,
        setup_seconds = setup.time,
        seconds,
        compile,
        bytes,
        peak_rss = Sys.maxrss(),
    ))
    flush(stdout)
    return (; fast, slow)
end

function main()
    results = map((2, 4, 8)) do pieces
        adaptive = measure(true, pieces)
        uniform = measure(false, pieces)
        # Both fast trajectories have the same step size. Allow twice the
        # per-step solver tolerance accumulated over the fine path.
        for field in (:position, :velocity)
            gap = abs(adaptive.fast[field] - uniform.fast[field])
            @assert gap <= 2 * (2pieces) * 1e-12
        end
        return (; adaptive, uniform)
    end
    for grid in (:adaptive, :uniform), ion in (:fast, :slow), field in (:position, :velocity)
        series = map(result -> result[grid][ion][field], results)
        orders = log2.(series[1:2] ./ series[2:3])
        println((; grid, ion, field, orders))
        # The coarsest half-angle is 1/4. The next term in atan(x)/x
        # perturbs the quadratic phase error by less than 4 percent.
        @assert all(order -> 1.9 < order < 2.01, orders)
    end
end

main()

end
