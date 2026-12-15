# P21: julia --startup-file=no --threads=1 --project=. benchmark/slab_gyrokinetic_wave.jl
# See docs/SLAB_GYROKINETIC.md for the nonlinear mode and field derivation.
module SlabGyrokineticWave
using HybridPlasmaPIC

const CELLS = (4, 4, 4)
const BOX = (8.0, 4.0, 4.0)
const VOLUME = prod(BOX)
const NODES = CartesianIndices(CELLS)
const DENSITY = length(NODES) / VOLUME # one unit-weight marker per cell in each row
const RADIUS = 1 / 4
const TRANSFER = 1 / 2 - RADIUS^2 # four-point ring and transverse TSC at ky = π
const ZONAL_WEIGHT = 1 / 8
const ZONAL_SOURCE = DENSITY * ZONAL_WEIGHT / 4 # second ring has x transfer 1/4
const ZONAL_SYMBOL = (π / 2)^2
const WAVE_SYMBOL = π^2 + 1
const OMEGA2 = DENSITY * TRANSFER^2 / WAVE_SYMBOL
const A0 = 1 / 64 # well inside one TSC chart, with a resolved second harmonic
const LEVELS = (8, 16, 32)

alternating(i) = isodd(i) ? 1 : -1 # one-based indices
motion(I) = alternating(I[2]) * (0, 1, 0, -1)[I[3]]
node(I) = (2 * (I[1] - 1), I[2] - 1, I[3] - 1)

function lattice()
    rows = [GyrocentreSet{Float64}(length(NODES)) for _ = 1:2]
    for (p, I) in enumerate(NODES), row in rows, d = 1:3
        row.X[d][p] = node(I)[d]
    end
    return rows
end

function setup(rows; kwargs...)
    g = FourierGrid(CELLS, BOX)
    st = SlabGyrokineticPIC(g, rows; B0 = 1, Te = 1, nring = 4, kwargs...)
    init!(st, rows)
    return st
end

function wave()
    rows = lattice()
    for (p, I) in enumerate(NODES)
        rows[1].X[3][p] += A0 * motion(I)
        rows[1].mu[p] = RADIUS^2 / 2
        rows[2].mu[p] = 1 / 2 # radius 1 cancels the y checkerboard on this ring
        rows[2].weight[p] = 1 + ZONAL_WEIGHT * alternating(I[1])
    end
    return setup(rows), rows
end

# First descent from rest to A0/2. Substitute A = A0*cos(u) in the energy
# integral and expand (1 - r*sin(u)^2)^(-1/2). Each series coefficient is
# at most one, so the unscaled tail is bounded by θ*r^(n+1)/(1-r).
function target()
    θ = π / 3
    c = 2 * DENSITY * A0^2
    b = OMEGA2 + 2c
    r = c / b
    integral = moment = θ
    coefficient = 1.0
    n = 0
    while θ * r^(n + 1) / (1 - r) > eps(θ)
        n += 1
        moment = ((2n - 1) * moment - sin(θ)^(2n - 1) * cos(θ)) / (2n)
        coefficient *= r * (2n - 1) / (2n)
        integral += coefficient * moment
    end
    speed = A0 * sqrt((3 / 4) * (OMEGA2 + (5 / 4) * c))
    return (time = integral / sqrt(b), amplitude = A0 / 2, velocity = -speed)
end

function modes(a)
    oblique = -DENSITY * TRANSFER * a
    parallel = DENSITY * a^2
    return (oblique, parallel)
end

function field_error(st, a)
    oblique, parallel = modes(a)
    source_error = potential_error = 0.0
    for I in NODES
        z = ZONAL_SOURCE * alternating(I[1])
        w = oblique * alternating(I[2]) * (1, 0, -1, 0)[I[3]]
        h = parallel * alternating(I[3])
        source_error = max(source_error, abs(st.rho_gc[I] - (1 + z + w + h)))
        phi = z / ZONAL_SYMBOL + w / WAVE_SYMBOL + h
        potential_error = max(potential_error, abs(st.phi[I] - phi))
    end
    return source_error, potential_error
end

function phase(rows)
    # Half the nodes are antinodes. Project the measured motion, then check
    # every marker, including the second population and both transverse axes.
    a = v = 0.0
    for (p, I) in enumerate(NODES)
        a += motion(I) * (rows[1].X[3][p] - node(I)[3])
        v += motion(I) * rows[1].vpar[p]
    end
    a *= 2 / length(NODES)
    v *= 2 / length(NODES)
    leakage = 0.0
    for (p, I) in enumerate(NODES), (s, row) in enumerate(rows)
        sign = s == 1 ? motion(I) : 0
        leakage = max(leakage, abs(row.vpar[p] - sign * v))
        for d = 1:3
            x = row.X[d][p]
            @assert 0 <= x < BOX[d]
            delta = x - node(I)[d] - (d == 3 ? sign * a : 0.0)
            leakage = max(leakage, abs(rem(delta, BOX[d], RoundNearest)))
        end
    end
    return a, v, leakage
end

function observe(st, rows)
    a, v, leakage = phase(rows)
    source, potential = field_error(st, a)
    d = slab_gyrokinetic_diagnostics(st, rows)
    @assert d.range_resolved && d.last_field.residual <= d.last_field.tolerance
    @assert all(==(length(NODES)), d.number) && d.charge == d.number
    oblique, parallel = modes(a)
    phi = oblique / WAVE_SYMBOL
    zonal = ZONAL_SOURCE^2 / (2 * ZONAL_SYMBOL)
    polarization = zonal + π^2 * phi^2 / 4
    electrons = phi^2 / 4 + parallel^2 / 2
    kinetic = DENSITY * v^2 / 4
    magnetic = DENSITY * (1 + RADIUS^2) / 2
    e = d.energy
    # Unit density, unit field scale and unit z spacing. Allow for the
    # accumulated 2 × 4 × 27 ring contributions per node and repeated stages.
    tol = 4096eps(Float64)
    @assert max(leakage, source, potential, abs(d.parallel_momentum) / VOLUME) < tol
    @assert abs(d.last_field.electron_response_amplitude - (abs(phi) + parallel)) < tol
    @assert abs(e.parallel / VOLUME - kinetic) < tol
    @assert abs(e.magnetic_moment / VOLUME - magnetic) < tol
    @assert abs(e.polarization / VOLUME - polarization) < tol
    @assert abs(e.electron_response_free_energy / VOLUME - electrons) < tol
    @assert abs(e.total / VOLUME - (kinetic + magnetic + polarization + electrons)) < tol
    @assert abs(e.field_pairing_defect) / VOLUME < tol
    # Exclude the static reservoirs when measuring the relative wave drift.
    energy = (e.parallel + e.polarization + e.electron_response_free_energy) / VOLUME - zonal
    initial = DENSITY * A0^2 * (OMEGA2 + 2 * DENSITY * A0^2) / 4
    return (; a, v, leakage, source, potential, drift = abs(energy / initial - 1))
end

function snapshot(st, rows)
    phase = map(p -> deepcopy((p.X, p.vpar, p.mu, p.weight, p.id, p.tag)), rows)
    return phase, copy(st.rho_gc), copy(st.phi), slab_gyrokinetic_diagnostics(st, rows)
end

function run_level(steps, endpoint, directory)
    st, rows = wave()
    h = endpoint.time / steps
    result = observe(st, rows)
    @assert result.a == A0 && iszero(result.v)
    drift = result.drift
    raw = joinpath(directory, "wave.bin")
    archive = joinpath(directory, "wave.run")
    replay = steps == first(LEVELS)
    for i = 1:steps
        step!(st, rows, h)
        result = observe(st, rows)
        @assert 0 < result.a < A0 && result.v < 0
        drift = max(drift, result.drift)
        if replay && i == steps ÷ 2
            save_checkpoint(raw, st, rows)
            archive_run(archive, st, rows; rng_seed = 0)
        end
    end
    @assert st.step == steps && abs(st.time - endpoint.time) <= steps * eps(endpoint.time)
    if replay
        final = snapshot(st, rows)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            restore!(st, rows, file)
            @assert st.step == steps ÷ 2
            for _ = 1:(steps÷2)
                step!(st, rows, h)
            end
            @assert isequal(snapshot(st, rows), final)
        end
    end
    da = (result.a - endpoint.amplitude) / A0
    dv = (result.v - endpoint.velocity) / (sqrt(OMEGA2) * A0)
    oblique, parallel = modes(A0)
    field = last(field_error(st, endpoint.amplitude)) / (abs(oblique) / WAVE_SYMBOL + parallel)
    errors = (phase = hypot(da, dv), field = field)
    println((; steps, h, result, errors, drift, replay))
    @assert all(x -> isfinite(x) && x > 0, errors)
    @assert drift < 1e-5
    return errors, drift
end

# Pure parallel compression with dyadic data. RK stages 2 and 3 both see
# n_e = (1/8, 1, 15/8, 1). Stage 4 occupies [25/16,39/16], outside TSC
# support at z = 0, so n_e vanishes there and the field solve must reject.
function late_rejection()
    rows = lattice()
    for (p, I) in enumerate(NODES), (s, row) in enumerate(rows)
        row.vpar[p] = (s == 1 ? 2 : -2, 1, 0, -1)[I[3]]
    end
    st = setup(rows)
    before = snapshot(st, rows)
    try
        step!(st, rows, 1.0)
        error("empty electron plane admitted")
    catch err
        err isa ArgumentError && occursin("adiabatic electron density", err.msg) || rethrow()
    end
    @assert isequal(snapshot(st, rows), before)
    step!(st, rows, 1 / 8)
    @assert st.step == 1 && st.time == 1 / 8
    println((; rejection = :electron_density, rollback = true, retry = true))
end

# The uniform opening has exactly zero potential. At RK stage two the
# alternating velocities have driven a dyadic oblique source. Dividing it by
# 1 + ky^2 cannot yield a dyadic solution for stored ky = Float64(π).
function residual_rejection()
    rows = lattice()
    for (p, I) in enumerate(NODES)
        rows[1].vpar[p] = motion(I) / 32
    end
    st = setup(rows; field_atol = nextfloat(0.0), field_rtol = 0.0)
    @assert all(iszero, st.phi)
    before = snapshot(st, rows)
    try
        step!(st, rows, 1 / 8)
        error("Inexact oblique solve passed a subnormal residual limit")
    catch err
        err isa ArgumentError && occursin("fresh modal field residual", err.msg) || rethrow()
    end
    @assert isequal(snapshot(st, rows), before)
    println((; rejection = :modal_residual, rollback = true))
end

function main()
    endpoint = target()
    println((; julia = VERSION, cells = CELLS, box = BOX, omega2 = OMEGA2, endpoint))
    mktempdir() do directory
        previous = nothing
        for steps in LEVELS
            errors, drift = run_level(steps, endpoint, directory)
            if previous !== nothing
                order = map((a, b) -> log2(a / b), previous, errors)
                println((; steps, order))
                @assert all(p -> abs(p - 4) < 0.5, order)
            end
            if steps == last(LEVELS)
                @assert max(errors.phase, errors.field, drift) < 1e-7
            end
            previous = errors
        end
    end
    late_rejection()
    residual_rejection()
end

main()
end
