# P06/M020: a plasma between two warm reservoirs for many transits, with the Yee walls open.
#
# Both plates emit electrons and ions with the flux n*sqrt(T/(2*pi*m)) of a Maxwellian of density
# n = 1 and temperature T = 1, and absorb what reaches them. The stationary state is that plasma
# without a mean field, whatever the plates do in between. Units: electron mass and charge,
# epsilon_0 = 1, so that the electron plasma frequency and the Debye length are 1.
#
#   julia --project=. --heap-target-increment=1G --gc-sweep-always-full \
#       benchmark/open_yee_plasma.jl bare|layer [TIME]
#
# Every 800 steps the run reports what it keeps in memory, in MB: the model with all its records,
# the live Julia objects after a full collection, and the memory of the process before that
# collection, after it, and after the C library has returned its free blocks. `blocks` is what the
# C library counts as handed out at that moment.
#
# The gates below were fixed before the first run. With 512 ions and without any force, the mean
# temperature of the last three quarters scatters by 3.8% in a run of time 200 and by 1.6% in
# one of time 3200, or 80 ion transits. Only the longer run can tell heating from this scatter.
using HybridPlasmaPIC, Random, Printf
const H = HybridPlasmaPIC

const LENGTH, CELLS, LIGHT = 8.0, 16, 4.0
const DT = 1 / 16
const MARKERS = 512 # of each species at the density 1
const WEIGHT = LENGTH / MARKERS
const MASSES = (1.0, 25.0)
const CHARGES = (-1.0, 1.0)
const DENSITY_GATE = 0.05
const TEMPERATURE_GATE = 0.05
# Energy that the split step and the stored numbers create, relative to the plasma energy.
const ENERGY_GATE = 0.05

function plasma(rng)
    return [
        begin
            ps = ParticleSet{1,Float64}(MARKERS; q = CHARGES[s], m = MASSES[s])
            for p = 1:MARKERS
                ps.x[1][p] = LENGTH * (p - 1 + rand(rng)) / MARKERS
                foreach(v -> v[p] = randn(rng) / sqrt(MASSES[s]), ps.v)
            end
            clamp!(ps.x[1], nextfloat(0.0), prevfloat(LENGTH))
            ps.weight .= WEIGHT
            ps.id .= (s - 1) * MARKERS .+ (1:MARKERS)
            ps
        end for s = 1:2
    ]
end

function model(layered)
    sources = [
        (;
            population = s,
            side,
            flux = sqrt(1 / (2pi * m)),
            weight = WEIGHT,
            temperature = (1.0, 1.0, 1.0),
        ) for (s, m) in enumerate(MASSES) for side in (:left, :right)
    ]
    layer = layered ? (; conductive_layer = (cells = ((3, 3),), peak_rate = ((4.0, 4.0),))) : (;)
    return YeeElectromagneticPIC(
        YeeGrid((CELLS,), (LENGTH,));
        shape = YeeTriangularCloud(LENGTH / CELLS),
        c = LIGHT,
        particle_boundary = :open,
        max_drift_captures = 256,
        capture_newborns = true,
        thermal_inflow = (; seed = 17, max_births = 256, sources = Tuple(sources)),
        layer...,
    )
end

# The longest exact number of a ledger, in bits.
bits(x::Rational) = ndigits(numerator(x); base = 2) + ndigits(denominator(x); base = 2)
bits(x::Union{Tuple,NamedTuple,AbstractArray}) = maximum(bits, x; init = 0)
bits(x) = 0

energies(species) = map(ps -> map(v -> ps.m * sum(abs2, v) / length(v), ps.v), species)

function observe(st, species, seconds, steps)
    d = yee_electromagnetic_diagnostics(st, species)
    walls, open_walls = d.drift_capture, d.open_boundary
    E, B = st.fields.E, st.fields.B
    wave = sum(c -> sum(abs2, E[c]) + LIGHT^2 * sum(abs2, B[c]), 2:3) * LENGTH / CELLS / 2
    row = (;
        time = st.time[],
        counts = map(nparticles, species),
        temperatures = energies(species),
        plates = (Float64(d.left_plate_charge), Float64(d.right_plate_charge)),
        kinetic = Float64(d.kinetic_energy),
        field = Float64(d.field_energy),
        wave,
        gauss = Float64(maximum(abs, d.gauss_residual)),
        # Charge of the plates and the plasma, and markers without a record. Both are exact.
        charge = d.left_plate_charge +
                 d.right_plate_charge +
                 sum(ps -> H._exact_rational(ps.q) * sum(H._exact_rational, ps.weight), species),
        lost = sum(nparticles, species) - 2MARKERS - sum(open_walls.cumulative_birth_count) +
               sum(walls.cumulative_wall_count),
        reservoirs = Float64(sum(open_walls.cumulative_reservoir_energy)),
        damped = haskey(d, :conductive_layer) ?
                 Float64(sum(d.conductive_layer.cumulative_face_loss)) : 0.0,
        longest = max(bits(walls), bits(open_walls)),
        milliseconds = 1000 * seconds / steps,
    )
    mean_temperatures = map(t -> sum(t) / 3, row.temperatures)
    @printf("t %7.2f  markers %4d %4d", row.time, row.counts...)
    @printf("  T %.3f %.3f  plates %+.3f %+.3f", mean_temperatures..., row.plates...)
    @printf("  field %.4f wave %.5f  gauss %.1e", row.field, row.wave, row.gauss)
    @printf("  bits %6d  %7.2f ms\n", row.longest, row.milliseconds)
    flush(stdout)
    return row
end

# Resident memory from Linux, or missing on other systems.
function resident_bytes()
    isfile("/proc/self/statm") || return missing
    pages = parse(Int, split(read("/proc/self/statm", String))[2])
    return pages * Int(ccall(:getpagesize, Cint, ()))
end

# Bytes that the C library of Linux has handed out: small blocks of the main arena and mapped ones.
function c_blocks()
    Sys.islinux() || return missing
    info = ccall(:mallinfo2, NTuple{10,Csize_t}, ())
    return Int(info[8] + info[5])
end

function report_memory(st, species)
    before = resident_bytes()
    foreach(_ -> GC.gc(), 1:2)
    collected = resident_bytes()
    Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
    bytes = (;
        model = Base.summarysize((st, species)),
        objects = ccall(:jl_gc_pool_live_bytes, Int64, ()),
        before,
        collected,
        trimmed = resident_bytes(),
        blocks = c_blocks(),
    )
    println((; step = st.step[], map(x -> round(x / 1e6; digits = 1), bytes)...))
    flush(stdout)
    return nothing
end

mean(f, rows) = sum(f, rows) / length(rows)

function main(kind, duration)
    kind in ("bare", "layer") || error("the first argument is bare or layer")
    st, species = model(kind == "layer"), plasma(Xoshiro(23))
    init!(st, species)
    steps, stride = round(Int, duration / DT), 16
    step!(st, species, DT) # Compiles.
    rows = [observe(st, species, 0.0, 1)]
    restarted = nothing
    while st.step[] < steps
        count = min(stride, steps - st.step[])
        seconds = @elapsed foreach(_ -> step!(st, species, DT), 1:count)
        push!(rows, observe(st, species, seconds, count))
        length(rows) % 50 == 1 && report_memory(st, species)
        # Save a state after seven eighths and let a copy of it finish the run.
        if restarted === nothing && 8 * st.step[] >= 7 * steps
            path = joinpath(mktempdir(), "open.jld2")
            save_checkpoint(path, st, species)
            println("checkpoint of ", filesize(path), " bytes")
            restarted = (model(kind == "layer"), plasma(Xoshiro(23)))
            init!(restarted...)
            load_checkpoint!(restarted..., path)
        end
    end
    twin, others = restarted
    foreach(_ -> step!(twin, others, DT), 1:(st.step[]-twin.step[]))
    state(st, species) = (st.fields.E, st.fields.B, [(p.x, p.v, p.weight, p.id) for p in species])
    failed = String[]
    gate(name, passed, value) = (println((; name, passed, value)); passed || push!(failed, name))
    gate("restart", isequal(state(twin, others), state(st, species)), twin.step[])

    late = filter(row -> 4 * row.time >= duration, rows)
    for (s, name) in enumerate(("electrons", "ions"))
        density = mean(row -> row.counts[s], late) / MARKERS
        gate("density of $name", abs(density - 1) <= DENSITY_GATE, density)
        for c = 1:3
            heat = mean(row -> row.temperatures[s][c], late)
            gate("temperature $c of $name", abs(heat - 1) <= TEMPERATURE_GATE, heat)
        end
    end
    gate("charge", all(row -> iszero(row.charge), rows), Float64(last(rows).charge))
    gate("markers", all(row -> iszero(row.lost), rows), last(rows).lost)
    # Every stage rounds the field once, and a step has fewer stages than markers that arrive.
    field = maximum(abs, st.fields.E[1])
    largest = maximum(row -> row.gauss, rows)
    gate("Gauss", largest <= steps * eps() * 16 * max(1, field), largest)
    a, b = first(rows), last(rows)
    energy(row) = row.kinetic + row.field + row.reservoirs + row.damped
    made = (energy(b) - energy(a)) / a.kinetic
    gate("energy", abs(made) <= ENERGY_GATE, made)
    early, final = (filter(row -> f(2 * row.time, 1.25 * duration), late) for f in (<, >=))
    ratio = mean(row -> row.field, final) / mean(row -> row.field, early)
    gate("field energy does not grow", ratio <= 2, ratio)
    isempty(failed) || error("failed: " * join(failed, ", "))
    return nothing
end

main(ARGS[1], length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 3200.0)
