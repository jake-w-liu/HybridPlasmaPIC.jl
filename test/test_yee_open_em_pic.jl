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
const Receipt = Union{
    H._YeeEMClusterFlight,
    H._YeeEMDriftCluster,
    H._YeeEMClusterArrival,
    H._YeeEMOpeningParticle,
}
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
function thermal_fixture()
    st = YeeElectromagneticPIC(
        YeeGrid((N,), (one(T),));
        shape = YeeTriangularCloud(T(WIDTH)),
        c = T(SPEED),
        conductive_layer = LAYER,
        particle_boundary = :open,
        max_drift_captures = 32,
        thermal_inflow = RESERVOIR,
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
