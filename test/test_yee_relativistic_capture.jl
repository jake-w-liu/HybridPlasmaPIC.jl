module TestYeeRelativisticCapture
using HybridPlasmaPIC, Test
include("yee_open_step_oracle.jl")
const R = YeeOpenStepOracle
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Float64 only: the capture, receipt and ledger code is generic in T.
const T = Float64
const N = 8
const WIDTH = Q(1 // 32)
const STEP = Q(1 // 16)
const DT = T(STEP)
const CELLS = (2, 2)
const PEAKS = (8, 4)

setup(layered, policy) = (
    n = N,
    c = one(Q),
    dt = STEP,
    width = WIDTH,
    cells = CELLS,
    peaks = PEAKS,
    layered,
    relativistic = true,
    terminal = policy === :terminal_capture,
)
const Receipt = Union{H._YeeEMDriftContact,H._YeeEMCaptureEvent}
R.same(a::Receipt, b::Receipt) = R.same_receipt(a, b)

# A fast marker near the right plate and one slow ion in the interior. The
# marker cloud lies in the last cell, where the transverse seed fields vanish.
const ION = (q = 1 // 4, m = 4, x = 1 // 2, v = (1 // 8, -1 // 4, 1 // 8))
fast(v; x = 61 // 64, q = -1 // 4, m = 1) = (; q, m, x, v)
# Left plate charge that cancels the edge field of the last cell, so the first
# kick of a marker at 61/64 is exactly zero: the nodes up to the last edge hold
# the whole ion and 3/8 of the marker.
const FORCE_FREE = -(1 // 4) * (1 // 2) + (3 // 8) * (1 // 4) * (1 // 2)

function fixture(policy, rows; layered = true, left = FORCE_FREE)
    st = YeeElectromagneticPIC(
        YeeGrid((N,), (one(T),));
        shape = YeeTriangularCloud(T(WIDTH)),
        left_plate_charge = T(left),
        relativistic = true,
        conductive_layer = layered ? (cells = (CELLS,), peak_rate = (map(T, PEAKS),)) : nothing,
        particle_boundary = policy,
    )
    for i = 2:(N-1)
        st.fields.E[2][i] = T((i - 1) // 64)
        st.fields.E[3][i] = T(-(i + 1) // 128)
    end
    for i = 1:(N-1)
        st.fields.B[2][i] = T(i // 256)
        st.fields.B[3][i] = T(-(2i - 1) // 512)
    end
    species = map(collect(enumerate(rows))) do (id, row)
        ps = ParticleSet{1,T}(1; q = T(row.q), m = T(row.m))
        ps.x[1][1], ps.weight[1], ps.id[1] = T(row.x), T(1 // 2), UInt64(id)
        foreach((a, value) -> a[1] = T(value), ps.v, row.v)
        ps
    end
    init!(st, species)
    return st, species
end

capture_status(st, species, policy) =
    getproperty(yee_electromagnetic_diagnostics(st, species), policy)

function snapshot(st, species)
    particles = [(ps.x, ps.v, ps.weight, ps.id, ps.tag) for ps in species]
    clock = (st.time[], st.step[], st.last_dt[], st.right_plate_charge[])
    fields = (st.fields.E, st.fields.B, st.last_impulse)
    return deepcopy((particles, clock, fields, yee_electromagnetic_diagnostics(st, species)))
end

function expected_step(st, species, layered, policy)
    left = yee_electromagnetic_diagnostics(st, species).left_plate_charge
    E, B = R.exact_fields(st.fields.E), R.exact_fields(st.fields.B)
    rows = R.marker_rows(species)
    return R.step(setup(layered, policy), E, B, left, rows, empty(rows))
end

function matches_reference(st, species, layered, policy)
    s, expected = setup(layered, policy), expected_step(st, species, layered, policy)
    step!(st, species, DT)
    @test all(map(R.allnear, st.fields.E, expected.E))
    @test all(map(R.allnear, st.fields.B, expected.B))
    @test all(map(R.allnear, st.last_impulse, expected.J))
    actual = R.marker_rows(species)
    @test length(actual) == length(expected.rows)
    for (a, b) in zip(actual, expected.rows)
        @test a.population == b.population && R.near(a.x, b.x) && R.allnear(a.v, b.v)
    end
    result = yee_electromagnetic_diagnostics(st, species)
    @test result.left_plate_charge == expected.left
    @test all(r -> abs(r) <= R.ULPS * eps(T), result.gauss_residual)
    capture = capture_status(st, species, policy)
    @test R.near(capture.last_transport_work, expected.transport)
    energies = R.total_kinetic(s, actual) + sum(expected.wall)
    @test R.near(capture.last_total_defect, expected.total, energies)
    layered && @test R.near(sum(result.conductive_layer.last_face_loss), expected.loss)
    if isempty(expected.arrivals)
        @test capture.last === nothing
        return expected
    end
    marker = only(expected.arrivals)
    last, gamma = capture.last, R.lorentz(marker.v, s.c)
    @test R.allnear(last.event.velocity, marker.v)
    @test R.near(last.kinetic_energy, sum(expected.wall))
    @test R.near(last.death_work, expected.death)
    momentum = marker.m * marker.w * gamma .* marker.v
    @test all(map((a, b) -> R.near(a, b, abs(momentum[1])), last.impulse, momentum))
    policy === :drift_capture && @test R.near(capture.flight.elapsed, only(expected.hits))
    return expected
end

const SLOW = fast((3 // 4, 1 // 4, -1 // 8))
const EARLY = fast((7 // 8, 1 // 4, -1 // 8))
# Lorentz factor 724. Its first kick is zero, so the velocity is exact and the
# large factor does not amplify a rounding of the kick.
const NEAR_LIGHT = fast((1 - 1 // 2^20, 0, 0))

@testset "Relativistic capture matches an independent map" begin
    for layered in (false, true)
        # The force-free marker reaches the plate exactly at the end of the step
        # under both policies. Only the terminal policy completes its last kick.
        for policy in (:terminal_capture, :drift_capture)
            st, species = fixture(policy, (SLOW, ION); layered)
            result = matches_reference(st, species, layered, policy)
            @test only(result.hits) == STEP && isempty(species[1].weight)
            kicked = only(result.arrivals).v != map(Q, SLOW.v)
            @test kicked == (policy === :terminal_capture)
            @test isempty(matches_reference(st, species, layered, policy).hits)
        end
        for (marker, left) in ((EARLY, 1 // 4), (NEAR_LIGHT, FORCE_FREE))
            st, species = fixture(:drift_capture, (marker, ION); layered, left)
            @test only(matches_reference(st, species, layered, :drift_capture).hits) < STEP
            @test isempty(matches_reference(st, species, layered, :drift_capture).hits)
        end
    end
end

function rejects_unchanged(st, species)
    before = snapshot(st, species)
    @test_throws ArgumentError step!(st, species, DT)
    @test R.same(snapshot(st, species), before)
end

@testset "Passivity threshold, early terminal contact and second exit" begin
    # A slow marker gives up more field energy in its plate transfer than the
    # lighter of these two masses carries as kinetic energy.
    for (m, passive) in ((3 // 8, false), (7 // 16, true))
        marker = fast((1 // 32, 0, 0); x = 1023 // 1024, q = -1 // 64, m)
        st, species = fixture(:drift_capture, (marker, ION); left = 2)
        expected = expected_step(st, species, true, :drift_capture)
        @test expected.death < 0 && (sum(expected.wall) + expected.death >= 0) == passive
        if passive
            matches_reference(st, species, true, :drift_capture)
            @test sum(capture_status(st, species, :drift_capture).last.wall_energy) > 0
        else
            rejects_unchanged(st, species)
        end
    end
    rejects_unchanged(fixture(:terminal_capture, (EARLY, ION))...)
    second = fast((-7 // 8, 1 // 8, 0); x = 3 // 64, q = 1 // 4)
    rejects_unchanged(fixture(:drift_capture, (EARLY, second))...)
end

@testset "Raw and archive continuation through the layer: $policy" for policy in (
    :terminal_capture,
    :drift_capture,
)
    st, species = fixture(policy, (SLOW, ION))
    mktempdir() do dir
        path, archive = joinpath(dir, "capture.bin"), joinpath(dir, "capture_archive.bin")
        for advance in (1, 2)
            foreach(_ -> step!(st, species, DT), 1:advance)
            losses = yee_electromagnetic_diagnostics(st, species).conductive_layer.last_face_loss
            @test any(>(0), losses)
            save_checkpoint(path, st, species)
            archive_run(archive, st, species; rng_seed = 5)
            raw, raw_species = fixture(policy, (SLOW, ION))
            load_checkpoint!(raw, raw_species, path)
            archived, archived_species = fixture(policy, (SLOW, ION))
            load_archive!(archived, archived_species, archive)
            @test R.same(snapshot(raw, raw_species), snapshot(st, species))
            for _ = 1:2
                step!(st, species, DT)
                step!(raw, raw_species, DT)
                step!(archived, archived_species, DT)
            end
            @test R.same(snapshot(raw, raw_species), snapshot(st, species))
            @test R.same(snapshot(archived, archived_species), snapshot(st, species))
        end
    end
end
end
