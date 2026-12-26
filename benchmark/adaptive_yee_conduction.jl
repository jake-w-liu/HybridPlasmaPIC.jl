# julia --threads=1 --project=. benchmark/adaptive_yee_conduction.jl [Float32|Float64]
#
# Characterize the nodal temperature operator through complete persistent
# hybrid steps. There are no live ions in this experiment. The electron
# number density is one and a pressure potential leaves B = 0.
module AdaptiveYeeConduction

using HybridPlasmaPIC

const Q = Rational{BigInt}
# A cell of side 1/n has six neighbours. The step takes at most 6/16 of
# the unit capacity, before coincident vertex pairs are removed.
interval(n) = 1 / (16n^2)

function initialize(n, T)
    # Keep cubic cells and two cells across each transverse direction.
    mesh = CartesianAMRHierarchy((n, 2, 2), T.((1, 2 / n, 2 / n)); periodic = true)
    topology = AdaptiveYeeTopology(mesh)
    println((; T, n, vertices = length(topology.vertices), faces = length(topology.faces)))
    flush(stdout)
    volume = Q(1, n^3)
    x = [Float64(vertex[1]) for vertex in topology.vertices]
    # S/V = 2 + cos(2πx)/4 gives T = 2 + 1/64 + cos(2πx)/2 + cos(4πx)/64.
    tracer = [volume * (2 + Q(cospi(2a)) / 4) for a in x]
    magnetic = zeros(T, length(topology.faces))
    return (; mesh, magnetic, tracer, x, volume)
end

function build(data, n, pieces, T)
    (; mesh, magnetic, tracer) = data
    return AdaptiveYeeHybridPIC(
        mesh,
        magnetic,
        [],
        AdaptiveYeePathIonDensity(1);
        dt = T(interval(n) / pieces),
        edge_atol = 8eps(T),
        face_atol = 0,
        position_atol = 0,
        velocity_atol = 0,
        # The first trial evaluates the pressure potential and the second applies it.
        max_iterations = 2,
        max_orbit_iterations = 1,
        electron_entropy = tracer,
        electron_diffusivity = 1,
    )
end

# For an x-mode with phase θ per cell, averaging the eight corners of each
# cube multiplies the amplitude by cos(θ/2). The two ends of a link thus
# give cos²(θ/2) and their centre separation contributes cos(θ) along x,
# one along y and z. Opposite faces contribute equally.
function rate(n, harmonic)
    s = sinpi(harmonic / n)^2
    return n^2 * (10s - 4s^2)
end

# Emit each phase outside its timed interval so a stopped run retains the
# last completed phase and its compilation and garbage collection costs.
function report(phase, sample)
    println((; phase, sample.time, sample.gctime, sample.compile_time, sample.recompile_time))
    flush(stdout)
end

function measure(n, pieces, T)
    println((; T, n, pieces, starting = :setup))
    flush(stdout)
    geometry = @timed initialize(n, T)
    report(:geometry, geometry)
    (; x, volume) = geometry.value
    setup = @timed build(geometry.value, n, pieces, T)
    report(:setup, setup)
    model = setup.value
    evolution = @timed foreach(_ -> step!(model), 1:pieces)
    report(:evolution, evolution)
    readout = @timed adaptive_yee_hybrid_state(model)
    report(:readout, readout)
    state = readout.value
    adiabatic, heat = state.electron_adiabatic, state.electron_adiabatic_conduction
    @assert state.time == interval(n) && state.step == pieces
    @assert state.receipt.iterations == state.receipt.coupled_evaluations == 2
    @assert all(iszero, state.magnetic) && all(iszero, state.current.impulse)
    @assert all(==(volume), adiabatic.nodal_volume) && all(==(volume), adiabatic.number_after)
    @assert iszero(sum(heat.nodal_heat)) && heat.entropy_production > 0
    @assert heat.energy_after == heat.energy_before + heat.storage_rounding
    temperature = [Float64(s^2 / (2volume^2)) for s in heat.entropy_after]
    # The second harmonic is held out of both order estimates.
    a, b = cospi.(2 .* x), cospi.(4 .* x)
    gain(k) = (1 - model.dt * rate(n, k))^pieces
    expected = @. 2 + 1 / 64 + gain(1) * a / 2 + gain(2) * b / 64
    residual = maximum(abs, temperature - expected)
    # Temperatures stay below 3. The recovered tracer has 2*precision(T)
    # bits. Allow for squaring it once per step and evaluating the cosines.
    budget = 32 * (eps(Float64) + pieces * exp2(-2 * precision(T)))
    amplitude = 2 * sum((temperature .- (2 + 1 / 64)) .* a) / sum(abs2, a)
    measured = (1 - amplitude) / interval(n)
    time_error = abs(amplitude - exp(-interval(n) * rate(n, 1)))
    # 10sin²(π/n) - 4sin⁴(π/n) tends to 10π²/n². Only the single-step
    # runs use the forward difference to measure the spatial eigenvalue.
    conductivity = pieces == 1 ? measured / (2π)^2 : nothing
    println((;
        T,
        n,
        pieces,
        residual,
        budget,
        conductivity,
        time_error,
        seconds = (geometry.time, setup.time, evolution.time, readout.time),
        bytes = (geometry.bytes, setup.bytes, evolution.bytes, readout.bytes),
        peak_rss = Sys.maxrss(),
    ))
    flush(stdout)
    @assert residual <= budget
    return (; conductivity, time_error)
end

function main(T)
    base = measure(8, 1, T)
    spatial = (base, measure(16, 1, T), measure(32, 1, T))
    temporal = (base, measure(8, 2, T), measure(8, 4, T))
    errors = map(row -> abs(row.conductivity - 5 / 2), spatial)
    for i = 2:3
        # Fit successive pairs. The leading spatial error is quadratic in
        # the cell side and forward Euler is first order at fixed mesh.
        space_order = log2(errors[i-1] / errors[i])
        time_order = log2(temporal[i-1].time_error / temporal[i].time_error)
        println((; T, i, space_order, time_order))
        @assert 1.9 < space_order < 2.01
        @assert 1 < time_order < 1.1
    end
end

for name in (isempty(ARGS) ? ("Float32", "Float64") : ARGS)
    name in ("Float32", "Float64") || error("Expected Float32 or Float64")
    println((; julia = VERSION, precision = name, starting = :campaign))
    flush(stdout)
    main(name == "Float32" ? Float32 : Float64)
end
end
