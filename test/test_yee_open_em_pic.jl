module TestYeeOpenEMPIC
using HybridPlasmaPIC, Test
include("yee_open_step_oracle.jl")
const R = YeeOpenStepOracle
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Float64 only: the capture, inflow and ledger code is generic in T.
const T = Float64
const N = 8
const WIDTH = Q(3 // 16)
const SPEED = Q(1 // 2)
const STEP = Q(1 // 8)
const DT = T(STEP)
const CELLS = (2, 2)
const PEAKS = (8, 4)
const LAYER = (cells = (CELLS,), peak_rate = (map(T, PEAKS),))
const ELECTRON = (q = -1 // 4, m = 1 // 1)
const ION = (q = 1 // 4, m = 4 // 1)

setup(layered) = (
    n = N,
    c = SPEED,
    dt = STEP,
    width = WIDTH,
    cells = CELLS,
    peaks = PEAKS,
    layered,
    relativistic = false,
    terminal = false,
)
const Receipt =
    Union{H._YeeEMClusterFlight,H._YeeEMDriftCluster,H._YeeEMClusterArrival,H._YeeEMOpeningParticle}
R.same(a::Receipt, b::Receipt) = R.same_receipt(a, b)

function snapshot(st, species)
    particles = [(ps.x, ps.v, ps.weight, ps.id, ps.tag) for ps in species]
    clock = (st.time[], st.step[], st.last_dt[], st.right_plate_charge[])
    fields = (st.fields.E, st.fields.B, st.last_impulse)
    return deepcopy((particles, clock, fields, yee_electromagnetic_diagnostics(st, species)))
end

# Population 1 holds electrons and population 2 ions, all of weight 1/2.
const SEEDS = (
    (
        (1 // 4, (-4, 1 // 2, -1 // 4)),
        (3 // 4, (6, 1 // 4, 1 // 2)),
        (1 // 2, (1 // 4, -1 // 2, 1 // 8)),
    ),
    ((3 // 8, (-1 // 4, 1 // 8, 1 // 2)), (5 // 8, (1 // 8, -1 // 4, 1 // 4))),
)
birth(population, side, velocity) =
    (; population, side, weight = T(1 // 2), velocity = map(T, velocity), tag = population)
# Two births cross and reach opposite plates at the same exact time. The last
# row reaches the right plate exactly at the end of the step. The third and
# fourth survive, and their next step starts within one drift of a plate.
const BIRTHS = (
    birth(1, :left, (16, 1 // 2, 1 // 4)),
    birth(2, :right, (-16, -1 // 4, 1 // 2)),
    birth(2, :left, (1 // 2, 1 // 4, 0)),
    birth(1, :right, (-1 // 2, 0, 1 // 4)),
    birth(1, :left, (8, 0, 1 // 8)),
)

function populations(seeds, charges = (ELECTRON, ION); weight = 1 // 2)
    id = 0
    return map(collect(zip(seeds, charges))) do (rows, charge)
        ps = ParticleSet{1,T}(length(rows); q = T(charge.q), m = T(charge.m))
        for (p, (x, v)) in enumerate(rows)
            ps.x[1][p], ps.weight[p], ps.id[p] = T(x), T(weight), UInt64(id += 1)
            foreach((a, value) -> a[p] = T(value), ps.v, v)
        end
        ps
    end
end

function fixture(; layered = true, max_drift_captures = 5, seeds = SEEDS, options...)
    st = YeeElectromagneticPIC(
        YeeGrid((N,), (one(T),));
        shape = YeeTriangularCloud(T(WIDTH)),
        c = T(SPEED),
        conductive_layer = layered ? LAYER : nothing,
        particle_boundary = :open,
        max_drift_captures,
        options...,
    )
    for i = 2:N
        st.fields.E[2][i] = T((i - 1) // 64)
        st.fields.E[3][i] = T(-(i + 1) // 128)
    end
    for i = 1:N
        st.fields.B[2][i] = T(i // 256)
        st.fields.B[3][i] = T(-(2i - 1) // 512)
    end
    species = populations(seeds)
    init!(st, species)
    return st, species
end

function birth_rows(births)
    return map(collect(births)) do b
        charge = (ELECTRON, ION)[b.population]
        x = b.side === :left ? zero(Q) : one(Q)
        v = map(Q, b.velocity)
        (; q = Q(charge.q), m = Q(charge.m), w = Q(b.weight), x, v, population = b.population)
    end
end

function matches_reference(st, species, births, layered)
    left = yee_electromagnetic_diagnostics(st, species).left_plate_charge
    E, B = R.exact_fields(st.fields.E), R.exact_fields(st.fields.B)
    supplied_rows, s = birth_rows(births), setup(layered)
    expected = R.step(s, E, B, left, R.marker_rows(species), supplied_rows)
    isempty(births) ? step!(st, species, DT) : step!(st, species, DT; inflow = births)

    @test all(map(R.allnear, st.fields.E, expected.E))
    @test all(map(R.allnear, st.fields.B, expected.B))
    @test all(map(R.allnear, st.last_impulse, expected.J))
    # Survivors keep their order and births follow within each population.
    rows = sort(expected.rows; by = p -> p.population)
    actual = R.marker_rows(species)
    @test length(actual) == length(rows)
    for (a, b) in zip(actual, rows)
        @test a.population == b.population && R.near(a.x, b.x) && R.allnear(a.v, b.v)
    end

    result = yee_electromagnetic_diagnostics(st, species)
    capture, opening = result.drift_capture, result.open_boundary
    @test result.left_plate_charge == expected.left
    @test all(r -> abs(r) <= R.ULPS * eps(T), result.gauss_residual)
    flight = capture.flight
    times = flight === nothing ? Q[] : [c.elapsed for c in flight.clusters for _ in c.arrivals]
    @test R.allnear(times, expected.hits)
    if flight !== nothing
        @test all(map(R.near, capture.last.kinetic_energy, expected.wall))
        @test R.near(sum(capture.last.death_work), expected.death)
    end
    supplied = opening.last === nothing ? zero(Q) : sum(opening.last.birth_work)
    @test R.near(supplied, expected.birth)
    @test R.near(capture.last_transport_work, expected.transport)
    energies = R.total_kinetic(s, [actual; supplied_rows]) + sum(expected.wall)
    @test R.near(capture.last_total_defect, expected.total, energies)
    layered && @test R.near(sum(result.conductive_layer.last_face_loss), expected.loss)
    return expected
end

@testset "Open step matches an independent exact map: $layered" for layered in (false, true)
    st, species = fixture(; layered, capture_newborns = true)
    first_step = matches_reference(st, species, BIRTHS, layered)
    # Two incumbents, a tied pair from opposite plates and one terminal arrival.
    @test length(first_step.hits) == 5 && length(unique(first_step.hits)) == 4
    @test count(==(STEP), first_step.hits) == 1
    @test [ps.id for ps in species] == [UInt64[3, 9], UInt64[4, 5, 8]]
    # Both surviving births now lie within one drift of their plate, moving in.
    newborn = [(species[2].x[1][3], species[2].v[1][3]), (species[1].x[1][2], species[1].v[1][2])]
    @test DT * newborn[1][2] >= newborn[1][1] && DT * -newborn[2][2] >= 1 - newborn[2][1]
    @test isempty(matches_reference(st, species, (), layered).hits)
end

@testset "Capture budget rollback and restart with live and captured births" begin
    tight, tight_species = fixture(; max_drift_captures = 4, capture_newborns = true)
    before = snapshot(tight, tight_species)
    @test_throws ArgumentError step!(tight, tight_species, DT; inflow = BIRTHS)
    @test R.same(snapshot(tight, tight_species), before)
    # The rejected step consumed no ID, so a smaller cohort starts at six.
    step!(tight, tight_species, DT; inflow = BIRTHS[3:4])
    @test tight_species[2].id[end] == 6 && tight_species[1].id[end] == 7

    st, species = fixture(; capture_newborns = true)
    step!(st, species, DT; inflow = BIRTHS)
    mktempdir() do dir
        path, archive = joinpath(dir, "open.bin"), joinpath(dir, "open_archive.bin")
        save_checkpoint(path, st, species)
        archive_run(archive, st, species; rng_seed = 5)
        restored, restored_species = fixture(; capture_newborns = true)
        load_checkpoint!(restored, restored_species, path)
        archived, archived_species = fixture(; capture_newborns = true)
        load_archive!(archived, archived_species, archive)
        @test R.same(snapshot(restored, restored_species), snapshot(st, species))
        for inflow in (nothing, BIRTHS[3:4], nothing)
            step!(st, species, DT; inflow)
            step!(restored, restored_species, DT; inflow)
            step!(archived, archived_species, DT; inflow)
        end
        @test R.same(snapshot(restored, restored_species), snapshot(st, species))
        @test R.same(snapshot(archived, archived_species), snapshot(st, species))
    end
end

# Two constant sources and two finite pulses. Small charge keeps slow arrivals
# far above the passivity threshold of their plate transfer.
const PULSE = (times = (0, 1 // 2, 5 // 4), values = (0, 3 // 4, 0))
thermal_source(population, side, flux) = (;
    population,
    side,
    flux,
    weight = 1 // 32,
    temperature = (1 // 2, 1 // 4, 1 // 4),
    drift = (1 // 8, -1 // 8),
)
const RESERVOIR = (
    seed = 17,
    sources = (
        thermal_source(1, :left, 1 // 4),
        thermal_source(2, :right, 1 // 4),
        thermal_source(1, :right, PULSE),
        thermal_source(2, :left, PULSE),
    ),
)
function thermal_fixture(reservoir = RESERVOIR)
    st = YeeElectromagneticPIC(
        YeeGrid((N,), (one(T),));
        shape = YeeTriangularCloud(T(WIDTH)),
        c = T(SPEED),
        conductive_layer = LAYER,
        particle_boundary = :open,
        max_drift_captures = 32,
        thermal_inflow = reservoir,
    )
    rows = map(x -> (x, (0, 1 // 8, 0)), (3 // 8, 1 // 2, 5 // 8))
    charges = ((q = -1 // 16, m = 1), (q = 1 // 16, m = 4))
    species = populations((rows, rows), charges; weight = 1 // 32)
    init!(st, species)
    return st, species
end

# Independent integral of the triangular pulse from zero to t.
function pulse_weight(t)
    peak, stop, height = Q(1 // 2), Q(5 // 4), Q(3 // 4)
    t <= peak && return height * t^2 / (2peak)
    rest = max(stop - t, zero(Q))
    return height * stop / 2 - height * rest^2 / (2 * (stop - peak))
end

@testset "Sustained thermal inflow: inventory, charge, energy and restart" begin
    s = setup(true)
    st, species = thermal_fixture()
    stored_energy() =
        R.total_kinetic(s, R.marker_rows(species)) +
        R.field_energy(s, R.exact_fields(st.fields.E), R.exact_fields(st.fields.B))
    initial, defects = stored_energy(), zero(Q)
    marker = Q(1 // 32)
    mktempdir() do dir
        path = joinpath(dir, "thermal.bin")
        for k = 1:24
            step!(st, species, DT)
            k == 12 && save_checkpoint(path, st, species)
            result = yee_electromagnetic_diagnostics(st, species)
            capture, opening = result.drift_capture, result.open_boundary
            steady, pulsed = k * STEP / 4, pulse_weight(k * STEP)
            births = floor(Int, steady / marker) + floor(Int, pulsed / marker)
            @test opening.cumulative_birth_count == (births, births)
            captured = sum(capture.cumulative_wall_count)
            ids = [id for ps in species for id in ps.id]
            @test allunique(ids) && length(ids) == 6 + 2births - captured
            # Plates and live particles hold zero total charge at every step.
            live = sum(p.q * p.w for p in R.marker_rows(species))
            @test result.left_plate_charge + result.right_plate_charge + live == 0
            transferred = capture.cumulative_wall_charge .- opening.cumulative_birth_charge
            @test result.left_plate_charge == transferred[1]
            @test result.right_plate_charge == transferred[2]
            # E1 accumulates at most two roundings per drift segment.
            segments = k * (1 + 32)
            @test all(r -> abs(r) <= 4 * segments * eps(T), result.gauss_residual)
            defects += capture.last_total_defect
            spent = sum(result.conductive_layer.cumulative_face_loss)
            reservoirs = sum(opening.cumulative_reservoir_energy)
            @test stored_energy() - initial + spent + reservoirs == defects
        end
        result = yee_electromagnetic_diagnostics(st, species)
        @test all(>(0), result.drift_capture.cumulative_wall_count)
        restored, restored_species = thermal_fixture()
        load_checkpoint!(restored, restored_species, path)
        for _ = 13:24
            step!(restored, restored_species, DT)
        end
        @test R.same(snapshot(restored, restored_species), snapshot(st, species))
    end
end

# The first source has three knots inside or at the end of step 1 and stops at a positive
# value inside step 3. The second starts and stops on step ends. The third starts late.
# The fourth is zero and the last never supplies a whole marker, so neither may draw.
const HOT = (1000, 1, 1)
const WARMING = (
    times = (1 // 8, 3 // 8),
    values = ((1 // 4, 1 // 8, 1 // 2), (1 // 2, 1 // 4, 1 // 8)),
)
const TURNING = (
    times = (0, 1 // 4, 1 // 2),
    values = ((0, 1 // 4), (1 // 2, 0), (-1 // 4, 1 // 8)),
)
const STEADY_DRIFT = (1 // 8, -1 // 8)
const PROFILED = (
    (
        population = 1,
        side = :left,
        flux = (
            times = (1 // 16, 3 // 32, 1 // 8, 3 // 16, 5 // 16),
            values = (0, 4, 1, 3, 1 // 2),
        ),
        temperature = WARMING,
        drift = TURNING,
    ),
    (
        population = 2,
        side = :right,
        flux = (times = (1 // 4, 3 // 8), values = (1, 1)),
        temperature = (1, 1 // 2, 1 // 4),
        drift = TURNING,
    ),
    (
        population = 2,
        side = :left,
        flux = (times = (5 // 8, 3 // 4, 1), values = (0, 1, 0)),
        temperature = (1, 1 // 2, 1 // 4),
        drift = STEADY_DRIFT,
    ),
    (
        population = 1,
        side = :right,
        flux = (times = (0, 1), values = (0, 0)),
        temperature = HOT,
        drift = STEADY_DRIFT,
    ),
    (
        population = 1,
        side = :right,
        flux = 1 // 4,
        temperature = (1 // 2, 1 // 4, 1 // 4),
        drift = STEADY_DRIFT,
    ),
    (
        population = 1,
        side = :right,
        flux = (times = (0, 1), values = (1 // 64, 1 // 64)),
        temperature = HOT,
        drift = STEADY_DRIFT,
    ),
)
profiled_reservoir(sources = PROFILED; max_births = 10) = (;
    seed = 23,
    max_births,
    sources = map((s, tag) -> (; s..., weight = 1 // 32, tag), sources, Tuple(1:length(sources))),
)

# Independent linear interpolation, held outside the knots, and flux integral.
function interpolate(profile, t)
    times, values = profile
    t <= first(times) && return map(Q, first(values))
    for i = 2:length(times)
        t <= times[i] || continue
        part = Q(t - times[i-1]) / (times[i] - times[i-1])
        return map((a, b) -> (1 - part) * a + part * b, values[i-1], values[i])
    end
    return map(Q, last(values))
end
interpolate(value::Tuple{Vararg{Real}}, t) = map(Q, value)
supplied_weight(flux::Real, t) = flux * t
function supplied_weight((times, values)::NamedTuple, t)
    total = zero(Q)
    for i = 2:length(times)
        stop = min(t, times[i])
        stop > times[i-1] || break
        rise = Q(values[i] - values[i-1]) / (times[i] - times[i-1])
        total += (stop - times[i-1]) * (values[i-1] + rise * (stop - times[i-1]) / 2)
    end
    return total
end

@testset "Profiled sources: knots, idle sources, birth limit and restart" begin
    marker, masses = Q(1 // 32), (1, 4)
    st, species = thermal_fixture(profiled_reservoir())
    cohorts, last_id = Int[], 6
    middle = nothing
    mktempdir() do dir
        path, late = joinpath(dir, "profiled.bin"), joinpath(dir, "late.run")
        for k = 1:12
            step!(st, species, DT)
            opening = yee_electromagnetic_diagnostics(st, species).open_boundary
            births = opening.last === nothing ? () : opening.last.births
            row = 0
            for (channel, (source, seen)) in enumerate(zip(PROFILED, opening.thermal_sources))
                now = supplied_weight(source.flux, k * STEP)
                count = floor(Int, now / marker)
                previous = floor(Int, supplied_weight(source.flux, (k - 1) * STEP) / marker)
                @test seen.cumulative_birth_count == count
                @test seen.last_birth_count == count - previous
                @test seen.pending_weight == now - count * marker
                # The state of a cohort is the profile at the opening of its step.
                temperature = interpolate(source.temperature, (k - 1) * STEP)
                drift = interpolate(source.drift, (k - 1) * STEP)
                side = source.side === :left ? 1 : 2
                for draw = previous+1:count
                    born = births[row+=1]
                    @test (born.population, born.side) == (source.population, side)
                    @test born.tag == channel
                    @test born.id == last_id + row && born.weight == T(marker)
                    # A draw at unit temperature and mass, scaled and shifted.
                    unit = (; side, temperature = (1, 1, 1), drift = (0, 0))
                    v = H._ye_thermal_velocity(T, UInt64(23), unit, channel, draw, Q(1))
                    scale = sqrt.(Float64.(temperature ./ masses[source.population]))
                    expected = v .* scale .+ (0.0, Float64.(drift)...)
                    @test maximum(abs, born.velocity .- expected) <= 8 * eps() * maximum(abs, v)
                end
            end
            @test row == length(births)
            push!(cohorts, row)
            last_id += row
            if k == 3
                save_checkpoint(path, st, species)
                middle = H._checkpoint_state(st, species)
            end
            k == 10 && archive_run(late, st, species; rng_seed = 0)
        end
        @test cohorts == [5, 10, 7, 1, 1, 3, 4, 2, 1, 1, 1, 1]
        # Restart within the pulses and after the last one.
        for (load!, file, done) in ((load_checkpoint!, path, 3), (load_archive!, late, 10))
            restored, restored_species = thermal_fixture(profiled_reservoir())
            load!(restored, restored_species, file)
            foreach(_ -> step!(restored, restored_species, DT), done+1:12)
            @test R.same(snapshot(restored, restored_species), snapshot(st, species))
        end
    end
    @test middle.schema_version === 14

    # One birth below the largest cohort, step 2 is rejected and leaves no trace.
    tight, tight_species = thermal_fixture(profiled_reservoir(; max_births = 9))
    step!(tight, tight_species, DT)
    before = snapshot(tight, tight_species)
    @test_throws ArgumentError step!(tight, tight_species, DT)
    @test R.same(snapshot(tight, tight_species), before)

    # The hot source is refused as soon as it can supply one marker.
    last_source = merge(last(PROFILED), (flux = (times = (0, 1), values = (1 // 32, 1 // 32)),))
    hot, hot_species = thermal_fixture(profiled_reservoir((Base.front(PROFILED)..., last_source)))
    before = snapshot(hot, hot_species)
    @test_throws ArgumentError step!(hot, hot_species, DT)
    @test R.same(snapshot(hot, hot_species), before)

    # A restart needs the same profiles.
    steadier = merge(first(PROFILED), (drift = STEADY_DRIFT,))
    other, other_species =
        thermal_fixture(profiled_reservoir((steadier, Base.tail(PROFILED)...)))
    before = snapshot(other, other_species)
    @test_throws ArgumentError H._restore_checkpoint_state!(other, other_species, middle)
    @test R.same(snapshot(other, other_species), before)
    reversed = (times = (1 // 2, 1 // 4), values = ((0, 0), (0, 0)))
    for drift in (reversed, (times = (0, 1), values = ((0, 0),)), (times = (0, 1), values = (0, 0)))
        bad = merge(first(PROFILED), (; drift))
        @test_throws ArgumentError thermal_fixture(profiled_reservoir((bad,)))
    end
end

@testset "Thermal births follow the flux-weighted law" begin
    mass, count = Q(4), 20_000
    source = (side = 2, temperature = (1 // 2, 1 // 4, 1 // 8), drift = (1 // 8, -1 // 8))
    draws = [H._ye_thermal_velocity(T, UInt64(17), source, 1, k, mass) for k = 1:count]
    @test all(v -> v[1] < 0, draws)
    # exp(-m v²/(2T)) is uniform for flux-weighted normal speed. A correct law
    # exceeds this Kolmogorov distance with probability 7e-4, and the tangential
    # moments allow five standard errors.
    uniform = sort!([exp(-4 * v[1]^2 / (2 * 0.5)) for v in draws])
    distance = maximum(k -> max(k / count - uniform[k], uniform[k] - (k - 1) / count), 1:count)
    @test distance * sqrt(count) < 2
    for (c, temperature, drift) in ((2, 1 / 4, 1 / 8), (3, 1 / 8, -1 / 8))
        variance = temperature / 4
        centered = [v[c] - drift for v in draws]
        @test abs(sum(centered) / count) < 5 * sqrt(variance / count)
        @test abs(sum(abs2, centered) / count - variance) < 5 * variance * sqrt(2 / count)
    end
end
end
