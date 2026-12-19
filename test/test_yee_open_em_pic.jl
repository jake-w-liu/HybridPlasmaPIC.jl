module TestYeeOpenEMPIC
using HybridPlasmaPIC, Test
include("yee_charge_oracle.jl")
const O = YeeChargeOracle
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Float64 only: the capture, inflow and ledger code is generic in T.
const T = Float64
const N = 8
const WIDTH = Q(3 // 16)
const SPEED = Q(1 // 2)
const STEP = Q(1 // 8)
const DT = T(STEP)
const DX = Q(1 // N)
const CELLS = (2, 2)
const PEAKS = (8, 4)
const LAYER = (cells = (CELLS,), peak_rate = (map(T, PEAKS),))
const ELECTRON = (q = -1 // 4, m = 1 // 1)
const ION = (q = 1 // 4, m = 4 // 1)
# The independent map keeps exact rationals inside one step and starts from the
# stored state. The package rounds each stage, so compare to a few dozen ulps of
# the largest entry, or of one for small quantities. Fixed before any run.
const ULPS = 64

near(a, b, scale) = abs(Q(a) - Q(b)) <= ULPS * Q(eps(T)) * max(one(Q), Q(scale))
near(a, b) = near(a, b, abs(Q(b)))
allnear(a, b) = length(a) == length(b) && all(near(x, y) for (x, y) in zip(a, b))

# Compare stored values through structs, whose default equality is identity.
same(a, b) = isequal(a, b)
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(map(same, a, b))
same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && same(values(a), values(b))
const Receipt = Union{
    H._YeeEMClusterFlight,
    H._YeeEMDriftCluster,
    H._YeeEMClusterArrival,
    H._YeeEMOpeningParticle,
}
same(a::Receipt, b::Receipt) =
    typeof(a) === typeof(b) &&
    all(name -> same(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))

function snapshot(st, species)
    particles = [(ps.x, ps.v, ps.weight, ps.id, ps.tag) for ps in species]
    clock = (st.time[], st.step[], st.last_dt[], st.right_plate_charge[])
    fields = (st.fields.E, st.fields.B, st.last_impulse)
    return deepcopy((particles, clock, fields, yee_electromagnetic_diagnostics(st, species)))
end

# ------------------------------------------------------- independent step map

# Average of the cloud's nodal weights over a uniform flight from x to y. The
# weights are piecewise cubic in position with breaks at node and edge offsets.
function path_nodes(x, y)
    x == y && return O.cloud_nodes(x, N, 1, WIDTH)
    lo, hi = minmax(x, y)
    knots = [lo, hi]
    for j = -1:(N+1), offset in (-WIDTH, zero(Q), WIDTH)
        lo < j * DX + offset < hi && push!(knots, j * DX + offset)
    end
    sort!(unique!(knots))
    total = fill(zero(Q), N + 1)
    for (left, right) in zip(knots[1:end-1], knots[2:end])
        h = (right - left) / 4
        for (k, weight) in enumerate((7, 32, 12, 32, 7))
            total .+= h * 2 // 45 * weight .* O.cloud_nodes(left + (k - 1) * h, N, 1, WIDTH)
        end
    end
    return total ./ (hi - lo)
end

function gather(E, B, x)
    edges = [O.cloud_edge(x, e, N, 1, WIDTH) for e = 0:(N-1)]
    nodes = O.cloud_nodes(x, N, 1, WIDTH)
    electric = (DX * sum(E[1] .* edges), sum(E[2] .* nodes), sum(E[3] .* nodes))
    return electric, (zero(Q), DX * sum(B[2] .* edges), DX * sum(B[3] .* edges))
end

crossed(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# One Boris step of half the external duration.
function kick(v, E, B, ratio)
    k = ratio * STEP / 4
    start = v .+ k .* E
    t = k .* B
    rotated = start .+ crossed(start, t)
    return start .+ 2 .* crossed(rotated, t) ./ (1 + sum(abs2, t)) .+ k .* E
end

# Edge field from the free left plate and all charge to its left.
function gauss(left, rows)
    charge = fill(zero(Q), N + 1)
    for p in rows
        charge .+= p.q * p.w .* O.cloud_nodes(p.x, N, 1, WIDTH)
    end
    return [left + sum(charge[1:e]) for e = 1:N]
end

function damping(xi)
    rate = zero(Q)
    xi < CELLS[1] && (rate += PEAKS[1] * ((CELLS[1] - xi) / CELLS[1])^2)
    xi > N - CELLS[2] && (rate += PEAKS[2] * ((xi - N + CELLS[2]) / CELLS[2])^2)
    r = STEP * rate / 4
    return (1 - r) / (1 + r)
end

function damp(E, B)
    nodes, edges = [damping(Q(i)) for i = 0:N], [damping(Q(i) + 1 // 2) for i = 0:(N-1)]
    return [E[1], E[2] .* nodes, E[3] .* nodes], [B[1], B[2] .* edges, B[3] .* edges]
end

field_energy(E, B) = DX * (sum(a -> sum(abs2, a), E) + SPEED^2 * sum(a -> sum(abs2, a), B)) / 2
kinetic(rows) = sum((p.m * p.w * sum(abs2, p.v) / 2 for p in rows); init = zero(Q))

# Magnetic half, electric whole and magnetic half updates for (Ey,Bz), (Ez,By).
function maxwell(E, B, J, tau)
    half(E, B) = [B[1], B[2] .+ tau / 2 .* diff(E[3]) ./ DX, B[3] .- tau / 2 .* diff(E[2]) ./ DX]
    walls(a) = [zero(Q); a; zero(Q)]
    B = half(E, B)
    scale = tau * SPEED^2 / DX
    Ey = walls(E[2][2:N] .- scale .* diff(B[3]) .- J[2][2:N])
    Ez = walls(E[3][2:N] .+ scale .* diff(B[2]) .- J[3][2:N])
    E = [E[1], Ey, Ez]
    return E, half(E, B)
end

# One complete external step: damping, opening kick, births on both plates,
# grouped arrivals, sourced Maxwell segments, closing kick and damping. The
# longitudinal field comes from Gauss' law, so its current is not an input.
function reference_step(E, B, left, rows, births; layered)
    opening_energy = field_energy(E, B) + kinetic(rows)
    loss = field_energy(E, B)
    F, G = layered ? damp(E, B) : (E, B)
    loss -= field_energy(F, G)
    live = map(rows) do p
        v = map(a -> Q(T(a)), kick(p.v, gather(F, G, p.x)..., p.q / p.m))
        merge(p, (; v))
    end
    append!(live, births)
    for p in births
        iszero(p.x) && (left -= p.q * p.w)
    end
    work(old, new) = DX * sum((old .- new) .* (old .+ new)) / 2
    J = [fill(zero(Q), N), fill(zero(Q), N + 1), fill(zero(Q), N + 1)]
    birth = death = transport = zero(Q)
    if !isempty(births)
        E1 = gauss(left, live)
        birth = work(F[1], E1)
        J[1] .+= F[1] .- E1
        F = [E1, F[2], F[3]]
    end
    function exit_time(p)
        y = p.x + STEP * p.v[1]
        return 0 < y < 1 ? nothing : ((y >= 1 ? one(Q) : zero(Q)) - p.x) / p.v[1]
    end
    hits = Q[t for t in map(exit_time, live) if t !== nothing]
    live = [merge(p, (; hit = exit_time(p))) for p in live]
    wall, elapsed = [zero(Q), zero(Q)], zero(Q)
    for time in sort!(unique!([hits; STEP]))
        tau = time - elapsed
        segment = [fill(zero(Q), N), fill(zero(Q), N + 1), fill(zero(Q), N + 1)]
        moved = map(live) do p
            y = p.x + tau * p.v[1]
            weights = p.q * p.w * tau / DX .* path_nodes(p.x, y)
            for c = 2:3
                segment[c][2:N] .+= p.v[c] .* weights[2:N]
            end
            merge(p, (; x = y))
        end
        E1 = gauss(left, moved)
        segment[1] .= F[1] .- E1
        after, G = maxwell(F, G, segment, tau)
        after[1] = E1
        transport += DX * sum(c -> sum(segment[c] .* (F[c] .+ after[c])), 1:3) / 2
        foreach((total, part) -> total .+= part, J, segment)
        F = after
        arriving = filter(p -> p.hit == time, moved)
        live = filter(p -> p.hit != time, moved)
        if !isempty(arriving)
            for p in arriving
                iszero(p.x) && (left += p.q * p.w)
                wall[iszero(p.x) ? 1 : 2] += kinetic([p])
            end
            E1 = gauss(left, live)
            death += work(F[1], E1)
            J[1] .+= F[1] .- E1
            F = [E1, F[2], F[3]]
        end
        elapsed = time
    end
    closed = map(live) do p
        x = Q(T(p.x))
        merge(p, (; x, v = kick(p.v, gather(F, G, x)..., p.q / p.m)))
    end
    loss += field_energy(F, G)
    F, G = layered ? damp(F, G) : (F, G)
    loss -= field_energy(F, G)
    total =
        kinetic(closed) + field_energy(F, G) - opening_energy + loss + sum(wall) + death + birth -
        kinetic(births)
    fields = (; E = F, B = G, J)
    receipts = (; wall, birth, death, transport, loss, total)
    return (; fields..., rows = closed, left, hits, receipts...)
end

# ------------------------------------------------------------------- fixture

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

exact_fields(a) = [map(Q, c) for c in a]
function marker_rows(species)
    rows = [
        (
            q = Q(ps.q),
            m = Q(ps.m),
            w = Q(ps.weight[p]),
            x = Q(ps.x[1][p]),
            v = ntuple(c -> Q(ps.v[c][p]), 3),
            population = s,
        ) for (s, ps) in enumerate(species) for p in eachindex(ps.weight)
    ]
    return rows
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
    E, B = exact_fields(st.fields.E), exact_fields(st.fields.B)
    expected = reference_step(E, B, left, marker_rows(species), birth_rows(births); layered)
    isempty(births) ? step!(st, species, DT) : step!(st, species, DT; inflow = births)

    @test all(map(allnear, st.fields.E, expected.E))
    @test all(map(allnear, st.fields.B, expected.B))
    @test all(map(allnear, st.last_impulse, expected.J))
    # Survivors keep their order and births follow within each population.
    rows = sort(expected.rows; by = p -> p.population)
    actual = marker_rows(species)
    @test length(actual) == length(rows)
    for (a, b) in zip(actual, rows)
        @test a.population == b.population && near(a.x, b.x) && allnear(a.v, b.v)
    end

    result = yee_electromagnetic_diagnostics(st, species)
    capture, opening = result.drift_capture, result.open_boundary
    @test result.left_plate_charge == expected.left
    @test all(r -> abs(r) <= ULPS * eps(T), result.gauss_residual)
    flight = capture.flight
    times = flight === nothing ? Q[] : [c.elapsed for c in flight.clusters for _ in c.arrivals]
    @test allnear(times, sort(expected.hits))
    if flight !== nothing
        @test all(map(near, capture.last.kinetic_energy, expected.wall))
        @test near(sum(capture.last.death_work), expected.death)
    end
    supplied = opening.last === nothing ? zero(Q) : sum(opening.last.birth_work)
    @test near(supplied, expected.birth)
    @test near(capture.last_transport_work, expected.transport)
    energies = kinetic(actual) + sum(expected.wall) + kinetic(birth_rows(births))
    @test near(capture.last_total_defect, expected.total, energies)
    layered && @test near(sum(result.conductive_layer.last_face_loss), expected.loss)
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
    @test same(snapshot(tight, tight_species), before)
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
        @test same(snapshot(restored, restored_species), snapshot(st, species))
        for inflow in (nothing, BIRTHS[3:4], nothing)
            step!(st, species, DT; inflow)
            step!(restored, restored_species, DT; inflow)
            step!(archived, archived_species, DT; inflow)
        end
        @test same(snapshot(restored, restored_species), snapshot(st, species))
        @test same(snapshot(archived, archived_species), snapshot(st, species))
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
    st, species = thermal_fixture()
    stored_energy() =
        kinetic(marker_rows(species)) +
        field_energy(exact_fields(st.fields.E), exact_fields(st.fields.B))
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
            live = sum(p.q * p.w for p in marker_rows(species))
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
        @test same(snapshot(restored, restored_species), snapshot(st, species))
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
