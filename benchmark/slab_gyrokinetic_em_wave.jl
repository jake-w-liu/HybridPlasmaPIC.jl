# julia --startup-file=no --threads=1 --project=. benchmark/slab_gyrokinetic_em_wave.jl
# The charge and current harmonics and the energy integral are derived in
# docs/SLAB_GYROKINETIC.md under "Finite-ring electromagnetic wave".
module SlabGyrokineticEMWave
using HybridPlasmaPIC, Serialization

# One unit-weight pair per unit volume. The guide, mass and absolute charge
# are one. Four axial nodes support a sine and its quarter-period shift.
const CELLS = (3, 4, 4)
const BOX = Float64.(CELLS)
const NODES = CartesianIndices(CELLS)
const VOLUME = prod(BOX)
const EPSILON, PERMEABILITY = 1 / 2, 16.0
const RADIUS, INITIAL = 1 / 4, 1 / 8
const TEMPERATURE = 1 / 16
const LEVELS = (8, 16, 32)
# The y checkerboard has eigenvalue 4, and the fundamental z mode has 2.
const POLARIZATION = 4 * 2.0
const ELECTRIC = 6 * EPSILON
const D = POLARIZATION + ELECTRIC
const L = 4 / PERMEABILITY

wave(I) = (isodd(I[2]) ? 1 : -1) * (0, 1, 0, -1)[I[3]]
charge_mode(I) = (isodd(I[2]) ? 1 : -1) * (1, 0, -1, 0)[I[3]]
node(I) = (I[1] - 1 + 1 / 8, I[2] - 1, I[3] - 1)
transfer(finite) = finite ? 1 / 2 - RADIUS^2 : 1 / 2
stiffness(g) = 2 * g^2 / D
inertia(g, a) = 1 + 2 * g^2 * (3 / 4 - a^2)^2 / L

function launch(finite)
    rows = [GyrocentreSet{Float64}(length(NODES); q) for q in (1, -1)]
    for p in rows, (j, I) in enumerate(NODES)
        for d = 1:3
            p.X[d][j] = node(I)[d]
        end
        p.X[3][j] += p.q * INITIAL * wave(I)
        p.mu[j] = RADIUS^2 / 2
    end
    reference =
        (temperatures = (TEMPERATURE, TEMPERATURE), parallel_edges = (0.0,), moment_edges = (1.0,))
    st = SlabGyrokineticPIC(
        FourierGrid(CELLS, BOX),
        rows;
        B0 = 1,
        nring = 4,
        permittivity = EPSILON,
        permeability = PERMEABILITY,
        electromagnetic_gyroaverage = finite ? :finite_larmor : :zero_larmor,
        electromagnetic_free_energy = reference,
        field_rtol = 1e-11,
        field_atol = 1e-13,
        ampere_atol = 1e-13,
    )
    return init!(st, rows)
end

# The independent scalar trajectory conserves M(a)v²/2 + K a²/2.
# a = a0 cos(theta) removes the turning-point singularity at launch.
function descent(g, n)
    return setprecision(BigFloat, 192) do
        step = BigFloat(π) / (3n)
        total = zero(step)
        for i = 0:n
            a = INITIAL * cos(i * step)
            weight = i == 0 || i == n ? 1 : isodd(i) ? 4 : 2
            total += weight * sqrt(inertia(BigFloat(g), a))
        end
        step * total / (3 * sqrt(stiffness(BigFloat(g))))
    end
end

function target(g)
    t1, t2 = descent(g, 1024), descent(g, 2048)
    @assert abs(t2 - t1) < 1e-13
    time = Float64(t2)
    a = INITIAL / 2
    v = -sqrt(stiffness(g) * (INITIAL^2 - a^2) / inertia(g, a))
    canonical = inertia(g, a) * v
    apar = 2 * g * (3 / 4 - a^2) * v / L
    # Reject the transit times of two incorrect dynamics before any solve.
    electrostatic = π / (3 * sqrt(stiffness(g)))
    frozen = electrostatic * sqrt(inertia(g, INITIAL))
    @assert abs(time / electrostatic - 1) > 0.1
    @assert abs(time / frozen - 1) > 1e-3
    return (; time, a, v, canonical, apar, electrostatic, frozen)
end

# One unit of reference mass in each spatial cell, half on either side
# of zero speed. All markers lie in the first exponential moment bin.
function entropy(row)
    bins = zeros(Int, CELLS..., 2)
    for i in eachindex(row.weight)
        @assert row.weight[i] == 1 && row.mu[i] == RADIUS^2 / 2 < TEMPERATURE
        cell = ntuple(d -> floor(Int, row.X[d][i]) + 1, 3)
        bins[cell..., row.vpar[i] < 0 ? 1 : 2] += 1
    end
    reference = (1 - exp(-1)) / 2
    return sum(n -> iszero(n) ? 0.0 : n * log(n / reference), bins)
end

function observe(st, g)
    em = st.electromagnetic
    a = v = 0.0
    for row in st.owners, (p, I) in enumerate(NODES)
        # Half the markers in either species are antinodes, away from the seam.
        a += row.q * wave(I) * (row.X[3][p] - node(I)[3])
        v += row.q * wave(I) * row.vpar[p]
    end
    a /= VOLUME
    v /= VOLUME
    u = inertia(g, a) * v
    source = -2 * g * a
    phi = source / D
    apar = 2 * g * (3 / 4 - a^2) * v / L
    error = 0.0
    for (k, row) in enumerate(st.owners), (p, I) in enumerate(NODES)
        sign = row.q * wave(I)
        for d = 1:3
            delta = row.X[d][p] - node(I)[d] - (d == 3 ? sign * a : 0.0)
            error = max(error, abs(rem(delta, BOX[d], RoundNearest)))
        end
        error = max(
            error,
            abs(row.vpar[p] - sign * v),
            abs(em.canonical[k][p] - sign * u),
            abs(st.rho_gc[I] - charge_mode(I) * source),
            abs(st.phi[I] - charge_mode(I) * phi),
            abs(em.apar[I] - wave(I) * apar),
        )
    end
    # One hundred charge/field solve tolerances allow for all four stages
    # and two dozen subsequent steps at the finer resolutions.
    @assert error < 1e-9
    d = slab_gyrokinetic_diagnostics(st)
    @assert d.range_resolved && all(==(VOLUME), d.number) && iszero(sum(d.charge))
    @assert d.last_field.residual <= d.last_field.tolerance
    @assert d.last_ampere.residual <= d.last_ampere.tolerance
    @assert d.last_ampere.gauge <= d.last_ampere.gauge_tolerance
    @assert d.last_ampere.excluded_current < 1e-10
    @assert abs(d.parallel_momentum) / VOLUME < 1e-10
    e = d.energy
    pol, electric, magnetic = POLARIZATION * phi^2 / 4, ELECTRIC * phi^2 / 4, L * apar^2 / 4
    @assert abs(e.parallel / VOLUME - v^2 / 2) < 1e-11
    @assert abs(e.magnetic_moment / VOLUME - RADIUS^2) < 1e-11
    @assert abs(e.polarization / VOLUME - pol) < 1e-11
    @assert abs(e.vacuum_electric / VOLUME - electric) < 1e-11
    @assert abs(e.magnetic / VOLUME - magnetic) < 1e-11
    @assert abs(e.field_pairing_defect) / VOLUME < 1e-11
    f = d.free_energy
    bins = map(entropy, st.owners)
    @assert maximum(abs, collect(Float64.(f.relative_entropy)) - bins) / VOLUME < 1e-11
    expected = TEMPERATURE * sum(bins) / VOLUME + pol + electric + magnetic
    @assert abs(Float64(f.total) / VOLUME - expected) < 1e-11
    @assert iszero(f.opening_collision.free_energy) && iszero(f.closing_collision.free_energy)
    energy = (e.parallel + e.polarization + e.vacuum_electric + e.magnetic) / VOLUME
    drift = abs(energy / (stiffness(g) * INITIAL^2 / 2) - 1)
    # Read the two held-out amplitudes from the model itself.
    canonical = sum(wave(I) * em.canonical[1][p] for (p, I) in enumerate(NODES)) * 2 / VOLUME
    field = sum(wave(I) * em.apar[I] for I in NODES) * 2 / VOLUME
    return (; a, v, canonical, apar = field, drift, error)
end

function snapshot(st)
    rows = [(p.X, p.vpar, p.mu, p.weight, p.id, p.tag) for p in st.owners]
    em = st.electromagnetic
    return (rows, st.rho_gc, st.phi, em.apar, em.canonical, slab_gyrokinetic_diagnostics(st))
end

function replay(dir)
    (; h, remaining, opening, final) = deserialize(joinpath(dir, "comparison"))
    for (restore!, path) in ((load_checkpoint!, "raw"), (load_archive!, "archive"))
        st = launch(true)
        restore!(st, joinpath(dir, path))
        @assert isequal(snapshot(st), opening)
        for _ = 1:remaining
            step!(st, st.owners, h)
        end
        @assert isequal(snapshot(st), final)
        println((; path, identical = true, remaining))
    end
end

function measure(finite, ref, n, dir)
    g = transfer(finite)
    setup = @timed launch(finite)
    st = setup.value
    result = observe(st, g)
    @assert result.a == INITIAL && iszero(result.v)
    h = ref.time / n
    drift, error = result.drift, result.error
    step_seconds = diagnostic_seconds = 0.0
    step_bytes = 0
    restart = finite && n == first(LEVELS)
    opening = nothing
    for i = 1:n
        advance = @timed step!(st, st.owners, h)
        check = @timed observe(st, g)
        step_seconds += advance.time
        step_bytes += advance.bytes
        diagnostic_seconds += check.time
        result = check.value
        drift = max(drift, result.drift)
        error = max(error, result.error)
        if restart && i == n ÷ 2
            save_checkpoint(joinpath(dir, "raw"), st)
            archive_run(joinpath(dir, "archive"), st; rng_seed = 0)
            opening = deepcopy(snapshot(st))
        end
    end
    if restart
        serialize(
            joinpath(dir, "comparison"),
            (; h, remaining = n ÷ 2, opening, final = snapshot(st)),
        )
        julia = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())`
        run(`$julia $(@__FILE__) replay $dir`)
    end
    phase = hypot(
        (result.a - ref.a) / INITIAL,
        result.v / ref.v - 1,
        result.canonical / ref.canonical - 1,
        result.apar / ref.apar - 1,
    )
    println((; finite, n, result, phase, drift, error))
    println((
        setup_ms = setup.time * 1e3,
        step_ms = step_seconds * 1e3 / n,
        step_bytes = step_bytes / n,
        observation_ms = diagnostic_seconds * 1e3 / n,
        peak_bytes = Sys.maxrss(),
    ))
    return (; phase, drift)
end

function main()
    println((; julia = VERSION, threads = Threads.nthreads(), cells = CELLS, levels = LEVELS))
    point, ring = target(transfer(false)), target(transfer(true))
    @assert abs(ring.time / point.time - 1) > 0.01
    mktempdir() do dir
        for (finite, ref) in ((true, ring), (false, point))
            println((; finite, ref))
            results = map(n -> measure(finite, ref, n, dir), LEVELS)
            for (a, b) in zip(results, Base.tail(results))
                order = log2(a.phase / b.phase)
                println((; finite, order))
                @assert 3.5 < order < 4.5
            end
            @assert last(results).phase < 1e-7 && last(results).drift < 1e-7
        end
    end
end

if isempty(ARGS)
    main()
elseif length(ARGS) == 2 && first(ARGS) == "replay"
    replay(last(ARGS))
else
    error("run slab_gyrokinetic_em_wave.jl without arguments")
end
end
