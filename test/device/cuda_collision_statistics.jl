using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA device and cuFFT are required")
CUDA.allowscalar(false)
include("support/cuda_collision_statistics.jl")

const CELLS = 2048
const SEEDS = COLLISION_SEED:(COLLISION_SEED+3)
snapshot(st) = cuda_electrostatic_host_snapshot(st)
average(x) = sum(x) / length(x)

# The weak law has c = cos(theta) = (1 - v Z²)/(1 + v Z²), Z normal.
# Integrate even functions on [0,12]. The omitted Gaussian tail is < 4e-33.
# Above variance one the cosine is uniform, including for reused pairs.
function polar_moments(v, intervals = 8192)
    v > 1 && return (0.0, 1 / 3, 1 / 5)
    h = 12 / intervals
    return map((1, 2, 4)) do k
        h * sqrt(2 / π) * sum(1:intervals) do i
            z = (i - 0.5) * h
            t = v * z^2
            exp(-z^2 / 2) * ((1 - t) / (1 + t))^k
        end
    end
end

function check_mean(measured, expected, variance, n)
    residual = (measured - expected) * sqrt(n / variance)
    @test abs(residual) <= 5
    return abs(residual)
end

# Solve the continuum normalization for the supplied logarithm. There
# are two self rows or one of each species, dx=1/2, wmax=3, speed=1.
# The factor 1/2 converting weight to real count is independent of dx.
function physical_beam_model(rows, channel, v, seed, shape)
    self = channel === :self
    charge_product = self ? 1 / 64 : -1 / 32
    mu = self ? 1 / 2 : 2 / 3
    epsilon0, weight_to_number = 1.0, 1 / 2
    log =
        8π * epsilon0^2 * mu^2 * v * (1 / 2) /
        (COLLISION_DT * weight_to_number * 3 * charge_product^2)
    coulomb_log = self ? log : [0.0 log; log 0.0]
    coulomb = (;
        coulomb_log,
        epsilon0,
        weight_to_number,
        u_floor = 1 / 8,
        seed,
        weight_policy = :stochastic,
    )
    return init!(
        cuda_electrostatic_stepper((CELLS,), (CELLS / 2,), rows; dt = COLLISION_DT, shape, coulomb),
    )
end

function beam_step(channel, v, seed; physical = false)
    centers = ((1:CELLS) .- 0.5) ./ 2
    coefficient = v / COLLISION_DT
    if channel == :self
        rows = [
            collision_rows(
                repeat(centers; inner = 2),
                repeat([0.75, -0.25], CELLS),
                repeat([1, 3], CELLS),
                1,
            ),
        ]
        st =
            physical ? physical_beam_model(rows, channel, v, seed, CIC()) :
            collision_model(rows, CELLS, channel, seed; self = coefficient)
    else
        rows = [collision_rows(centers, 0.5, 1, 1), collision_rows(centers, -0.5, 3, 2)]
        st =
            physical ? physical_beam_model(rows, channel, v, seed, TSC()) :
            collision_model(rows, CELLS, channel, seed; cross = coefficient, shape = TSC())
    end
    state = snapshot(step!(st))
    phase = state.coulomb_source.phase
    @test all(iszero, state.fields.Ex)
    @test phase.triplets == 0
    if channel == :self
        @test phase.pair_events == CELLS
        velocities = only(state.species).v
        return map(x -> x[1:2:end], velocities), map(x -> x[2:2:end], velocities), phase
    end
    @test (phase.pair_events, phase.cross.pair_events) == (0, CELLS)
    return state.species[1].v, state.species[2].v, phase
end

function signed_change(velocities, initial_z, mw)
    u, v, w = velocities
    kinetic = (u .^ 2 .+ v .^ 2 .+ w .^ 2 .- initial_z^2) ./ 2
    return map(x -> mw .* x, (kinetic, u, v, w .- initial_z))
end

function check_transfer(transfer, changes)
    # The device reduces signed, scaled endpoint differences in a binary
    # tree. The host sums direct differences. Each speed is of order one.
    found = (transfer.last_work, transfer.last_momentum...)
    discrepancy = map((a, b) -> abs(a - sum(b)), found, changes)
    @test maximum(discrepancy) <= 64eps() * length(first(changes))
end

function beam_trial(channel, v, seed; physical = false)
    light, heavy, phase = beam_step(channel, v, seed; physical)
    u, m = channel == :self ? (0.75, 1.0) : (0.5, 2.0)
    f = m / (1 + m)
    center = u - f
    accepted = .!(iszero.(heavy[1]) .& iszero.(heavy[2]) .& (heavy[3] .== u - 1))
    a, b = signed_change(light, u, 1), signed_change(heavy, u - 1, 3m)
    combined = map((x, y) -> x .+ y, a, b)
    if channel == :self
        check_transfer(phase.transfer, combined)
    else
        foreach(check_transfer, phase.cross.transfer, (a, b))
    end
    # For an accepted event the physical recoils are opposite. For a
    # rejected heavy update the weighted imbalance is the light kick.
    for d = 1:4
        @test maximum(abs, b[d] .+ 3 .* accepted .* a[d]) <= 32eps()
    end
    x, y, c = light[1] ./ f, light[2] ./ f, 1 .+ a[4] ./ f
    @test maximum(abs, x .^ 2 .+ y .^ 2 .+ c .^ 2 .- 1) <= 32eps()
    @test all(i -> !iszero(x[i]) || !iszero(y[i]), eachindex(x))

    c1, c2, c4 = polar_moments(v)
    transverse = (1 - c2) / 2
    fourth = 3 * (1 - 2c2 + c4) / 8
    axial = 1 - 2c1 + c2
    # The heavy decision I is independent of the rotation. Multiplying
    # the light recoil by (1-3I) gives the weighted total, Var(1-3I) = 2.
    residuals = [
        check_mean(average(accepted), 1 / 3, 2 / 9, CELLS),
        check_mean(average(a[4]), f * (c1 - 1), f^2 * (c2 - c1^2), CELLS),
        check_mean(average(c .^ 2), c2, c4 - c2^2, CELLS),
        check_mean(average(combined[1]), 0, 2 * center^2 * f^2 * axial, CELLS),
        check_mean(average(combined[4]), 0, 2 * f^2 * axial, CELLS),
    ]
    for j = 2:3
        push!(residuals, check_mean(average(combined[j]), 0, 2 * f^2 * transverse, CELLS))
        push!(
            residuals,
            check_mean(average(a[j] .^ 2), f^2 * transverse, f^4 * (fourth - transverse^2), CELLS),
        )
    end
    for subset in (c[accepted], c[.!accepted])
        push!(residuals, check_mean(average(subset), c1, c2 - c1^2, length(subset)))
    end
    if v <= 1
        # Pr(|Z| <= 1) for Z standard normal.
        t = (1 .- c) ./ (1 .+ c)
        p = 0.6826894921370859
        push!(residuals, check_mean(average(t), v, 2v^2, CELLS))
        push!(residuals, check_mean(average(t .<= v), p, p * (1 - p), CELLS))
    else
        push!(residuals, check_mean(average(c .>= 0), 1 / 2, 1 / 4, CELLS))
    end
    return (;
        seed,
        channel,
        v,
        accepted = average(accepted),
        drift = average(a[4]),
        transverse = (average(light[1] .^ 2), average(light[2] .^ 2)),
        signed = map(average, combined),
        worst_sigma = maximum(residuals),
    )
end

@testset "Weighted $channel beams at variance $v" for channel in (:self, :matched),
    v in (1 / 16, 1.0, 2.0)

    @test maximum(abs, map(-, polar_moments(v), polar_moments(v, 4096))) < 1e-13
    results = [beam_trial(channel, v, seed) for seed in SEEDS]
    @test allunique(r -> r.drift, results)
    get(ENV, "HPIC_CUDA_COLLISION_REPORT", "") == "1" && foreach(println, results)
end

@testset "Local physical $channel beams at variance $v" for channel in (:self, :reuse),
    v in (1 / 16, 1 / 2, 2.0)

    @test maximum(abs, map(-, polar_moments(v), polar_moments(v, 4096))) < 1e-13
    results = [beam_trial(channel, v, seed; physical = true) for seed in SEEDS]
    @test allunique(r -> r.drift, results)
    get(ENV, "HPIC_CUDA_COLLISION_REPORT", "") == "1" &&
        foreach(r -> println((; physical = true, r...)), results)
end

# Replay only the counter addresses with the independently tested host Philox
# primitive. Check partner coverage from the actual recoil geometry, without
# reading device keys or using a production pairing, rotation or rate helper.
function shuffled_rows(seed, cell, rows, channel)
    key = HybridPlasmaPIC._counter_cell_key(seed, 0x4355444152555348, 0)
    stream = HybridPlasmaPIC._CounterCellStream(key, channel, UInt32(cell), UInt32(1))
    rng = HybridPlasmaPIC._CounterCellRNG(stream)
    indices = collect(((cell-1)*rows+1):(cell*rows))
    for i = rows:-1:2
        j = rand(rng, 1:i)
        indices[i], indices[j] = indices[j], indices[i]
    end
    return indices
end

function reuse_chain(state, seed, n, cell, small, large, slot)
    light, heavy = state.species
    held = shuffled_rows(seed, cell, small, 0x00020001)[slot]
    partners = shuffled_rows(seed, cell, large, 0x00010002)
    accept_key = HybridPlasmaPIC._counter_cell_key(seed, 0x4352555700010002, 0)
    speed = 1 + (cell - 1) / (2n)
    open = (0.0, 0.0, 1.0)
    g = open
    p = (0.0, 0.0, 0.0)
    work, geometric_error, sum_cosine = 0.0, 0.0, 0.0
    for event = slot:small:large
        # A fresh light partner starts at rest. Its outgoing velocity l
        # satisfies |g - 3l/2| = |g| for the incoming relative velocity g.
        l = map(v -> v[partners[event]] / speed, light.v)
        square = sum(abs2, l)
        square > 0 || error("untouched light partner at cell $cell event $event")
        geometric_error = max(geometric_error, abs(sum(map(*, l, g)) - 3square / 4))
        sum_cosine += 1 - square / (2 * (2 / 3)^2 * sum(abs2, g))
        work += square / 2
        p = map(+, p, l)
        _, update, valid = HybridPlasmaPIC._counter_weight_accepts(
            1.0,
            3.0,
            accept_key,
            UInt32(cell),
            UInt32(1),
            UInt32(event),
        )
        valid || error("weight draw exhausted")
        update && (g = map((x, y) -> x - y / 2, g, l))
    end
    found = map(v -> v[held] / speed, heavy.v)
    err = max(geometric_error, maximum(abs, map(-, found, g)))
    norm2 = sum(abs2, found)
    p = map((x, y, z) -> x + 6 * (y - z), p, found, open)
    signed = (work + 3 * (norm2 - 1), p...)
    return (; err, norm2, axial = found[3], unchanged = found == open, sum_cosine, signed)
end

function reuse_trial(state, slot, seed)
    rows = [reuse_chain(state, seed, CELLS, i, 2, 5, slot) for i = 1:CELLS]
    @test maximum(x -> x.err, rows) <= 64eps()
    # Slot 1 has three partners and slot 2 has two. Only the shorter
    # chain crosses the unit-variance threshold.
    r = slot == 1 ? 3 : 2
    v = 72 * COLLISION_DT * 5 * 3 / (r * 2^3)
    c1, c2, _ = polar_moments(v)
    A, B, C = 1 - c1, 1 - 2c1 + c2, (1 - c2) / 2
    # In a frame scaled by the cell's incident speed, H starts at z=1.
    # For one encounter H' = H + I f (R H - H), P(I=1) = p.
    p, f = 1 / 3, 1 / 3
    k = 2f * (1 - f)
    h = 1 - p * f * A
    s = 1 - p * k * A
    t = 1 - 2p * k * A + p * k^2 * B
    ell = 1 - 2p * f * A + p * f^2 * (B - C)
    z2(j) = (s^j + 2ell^j) / 3
    x2(j) = (s^j - ell^j) / 3
    # The total change of a pair equals the light change times (1-3I).
    # Consecutive conditional means vanish, so variances add along a chain.
    var_p(moment) = 2 * (1 - f)^2 * sum(j -> (B - C) * moment(j) + C * s^j, 0:(r-1))
    var_e = 2 * (1 - f)^4 * B * sum(j -> t^j, 0:(r-1))
    variance = (var_e, var_p(x2), var_p(x2), var_p(z2))
    signed = ntuple(j -> average([x.signed[j] for x in rows]), 4)
    cosine = average([x.sum_cosine for x in rows]) / r
    z = average([x.axial for x in rows])
    square = average([x.norm2 for x in rows])
    untouched = count(x -> x.unchanged, rows) / CELLS
    prob = (1 - p)^r
    residuals = [
        check_mean(cosine, c1, c2 - c1^2, r * CELLS),
        check_mean(z, h^r, z2(r) - h^(2r), CELLS),
        check_mean(square, s^r, t^r - s^(2r), CELLS),
        check_mean(untouched, prob, prob * (1 - prob), CELLS),
    ]
    for j = 1:4
        push!(residuals, check_mean(signed[j], 0, variance[j], CELLS))
    end
    return (; seed, r, v, cosine, z, square, untouched, signed, worst_sigma = maximum(residuals))
end

@testset "Every light row has one partner with the actual reuse count" begin
    for seed in SEEDS
        state = snapshot(step!(collision_chains(CELLS, seed)))
        @test all(iszero, state.fields.Ex)
        @test state.coulomb_source.phase.cross.pair_events == 5CELLS
        for slot = 1:2
            report = reuse_trial(state, slot, seed)
            get(ENV, "HPIC_CUDA_COLLISION_REPORT", "") == "1" && println(report)
        end
    end
    n, r = 16, 65
    chains = collision_chains(n, COLLISION_SEED; small = 1, large = r, cross = 4.0)
    state = snapshot(step!(chains))
    @test state.coulomb_source.phase.cross.pair_events == n * r
    # A serial chain accumulates r velocity updates.
    @test maximum(i -> reuse_chain(state, COLLISION_SEED, n, i, 1, r, 1).err, 1:n) <= 64r * eps()
end

@testset "Late $channel rejection preserves the physical state and next draws" for channel in (
    :self,
    :matched,
    :reuse,
)
    st = step!(collision_restart(channel, CIC()))
    reference = step!(collision_restart(channel, CIC()))
    original = snapshot(st)
    @test isequal(original, snapshot(reference))
    step!(st; dt = 0.0)
    @test isequal(snapshot(st), original)
    # Opposite finite transverse velocities overflow only at the chosen
    # collision stage. Within each cross list all y velocities are equal.
    for (i, ps) in enumerate(st.species)
        v = fill(i == 1 ? floatmax() : -floatmax(), length(ps.weight))
        channel == :self && (v[2] = -v[1])
        copyto!(ps.v[2], v)
    end
    before = snapshot(st)
    caller = (CUDA.context(), CUDA.stream())
    err = try
        step!(st)
        nothing
    catch e
        e
    end
    label =
        channel == :self ? "Coulomb pair scatter" :
        channel == :reuse ? "cross Coulomb occupancy reuse" : "cross Coulomb matched scattering"
    @test err isa ArgumentError
    @test occursin("$label rejected category 6", sprint(showerror, err))
    @test (CUDA.context(), CUDA.stream()) == caller
    @test isequal(snapshot(st), before)
    for (ps, saved) in zip(st.species, original.species)
        copyto!(ps.v[2], saved.v[2])
    end
    @test isequal(snapshot(step!(st)), snapshot(step!(reference)))
    # An independently edited opening velocity disagrees with the replay
    # on the device. Reject it before replacing the destination.
    mktempdir() do dir
        path = joinpath(dir, "invalid.raw")
        bad = snapshot(st)
        bad.coulomb_source.before[1][3][1] += 1 / 8
        serialize(path, bad)
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test isequal(snapshot(st), snapshot(reference))
    end
    report = cuda_electrostatic_host_diagnostics(st)
    phase = report.coulomb_source
    @test phase.pair_events == 6
    if channel != :self
        @test phase.cross.pair_events == (channel == :reuse ? 7 : 5)
    end
    changes = channel == :self ? (phase.transfer,) : (phase.transfer, phase.cross.transfer...)
    impulse = ntuple(d -> sum(k -> k.last_momentum[d], changes), 3)
    # Compare the separate device stage sums with the exact host endpoint.
    budget = 64eps() * sum(st.counts)
    @test abs(sum(k -> k.last_work, changes) - phase.last_exact_work) <= budget
    @test maximum(abs, map(-, impulse, phase.last_exact_momentum)) <= budget
end

@testset "Coulomb writers replay $channel before replacing files" for channel in (
    :self,
    :matched,
    :reuse,
    :physical,
)
    fresh() = collision_restart(channel, CIC())
    st = step!(fresh())
    accepted = snapshot(st)
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = COLLISION_SEED)
        original = read(raw), read(archive)
        # Neither the electric solve nor the charge deposit sees this edit.
        copyto!(st.species[1].v[3], accepted.species[1].v[3] .+ 1 / 16)
        changed = snapshot(st)
        @test_throws "Coulomb velocity replay" save_checkpoint(raw, st)
        @test_throws "Coulomb velocity replay" archive_run(archive, st; rng_seed = COLLISION_SEED)
        @test isequal(snapshot(st), changed)
        @test (read(raw), read(archive)) == original
        @test isequal(snapshot(load_checkpoint!(fresh(), raw)), accepted)
        @test isequal(snapshot(load_archive!(fresh(), archive)), accepted)
        copyto!(st.species[1].v[3], accepted.species[1].v[3])
        @test isequal(snapshot(step!(st)), snapshot(step!(step!(fresh()))))
    end
end

function assert_rejected_history(st, bad_phase)
    original = snapshot(st)
    source = merge(original.coulomb_source, (phase = bad_phase,))
    mktempdir() do dir
        path = joinpath(dir, "invalid-history.raw")
        serialize(path, merge(original, (coulomb_source = source,)))
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test isequal(snapshot(st), original)
    end
end

@testset "No Coulomb transfer without the required previous events" begin
    rows = [collision_rows([0.25], 0.0, 1, 1)]
    st = collision_model(rows, 8, :self, COLLISION_SEED; self = 1.0)
    step!(step!(st))
    @test iszero(st.coulomb.total_pair_events)
    forged = merge(st.coulomb.transfer, (previous_work = 1.0, total_work = 1.0))
    assert_rejected_history(st, merge(st.coulomb, (transfer = forged,)))

    st = step!(step!(collision_restart(:matched, TSC())))
    phase = st.coulomb
    # The latest six pairs cannot count toward a previous triplet.
    @test (phase.pair_events, phase.triplets) == (6, 0)
    assert_rejected_history(st, merge(phase, (total_pair_events = 7, total_triplets = 1)))

    st = step!(step!(collision_restart(:matched, TSC())))
    phase = st.coulomb
    @test any(t -> !iszero(t.previous_work), phase.cross.transfer)
    cross = merge(phase.cross, (total_pair_events = phase.cross.pair_events,))
    assert_rejected_history(st, merge(phase, (; cross)))

    # A later empty cell must preserve genuine previous transfers.
    rows = [collision_rows([0.1, 0.415], [0.25, -0.5], [1, 3], 1)]
    copyto!(rows[1].v[1], [0.0, 4.0])
    st = collision_model(rows, 8, :self, COLLISION_SEED; self = 1 / 256)
    step!(step!(st))
    @test (st.coulomb.pair_events, st.coulomb.total_pair_events) == (0, 1)
    @test !iszero(st.coulomb.transfer.previous_work)
    mktempdir() do dir
        raw = joinpath(dir, "valid.raw")
        save_checkpoint(raw, st)
        expected = snapshot(st)
        load_checkpoint!(st, raw)
        @test isequal(snapshot(st), expected)
    end
end

@testset "Earlier events fit the available markers" begin
    rows = [collision_rows([0.25], 0.0, 1, 1)]
    st = collision_model(rows, 8, :self, COLLISION_SEED; self = 1.0)
    step!(step!(st))
    # There is no possible earlier pair for a single marker.
    assert_rejected_history(st, merge(st.coulomb, (total_pair_events = 1,)))
    st = step!(step!(collision_restart(:matched, TSC())))
    phase = st.coulomb
    # At most nine cross pairs could have preceded the latest five.
    cross = merge(phase.cross, (total_pair_events = 15,))
    assert_rejected_history(st, merge(phase, (; cross)))
end

@testset "Self pairs stay within a population and an interval" begin
    # The two species never share leftovers. With four rows each, two
    # triplets leave only one singleton per species. Nine rows in eight
    # cells must interact even if the earlier positions are unknown.
    for (a, b, pairs, triples) in
        ((1, 1, 1, 0), (2, 2, 3, 1), (3, 3, 3, 0), (4, 4, 7, 2), (9, 0, 0, 0))
        rows = [collision_rows(fill(0.25, n), 0.0, 1, i) for (i, n) in enumerate((a, b))]
        st = collision_model(rows, 8, :self, COLLISION_SEED; self = 1.0)
        step!(step!(st))
        phase = st.coulomb
        bad = merge(
            phase,
            (
                total_pair_events = phase.pair_events + pairs,
                total_triplets = phase.triplets + triples,
            ),
        )
        assert_rejected_history(st, bad)
    end
end

@testset "Triplets and opposite reuse chains at capacity" begin
    left = [0.25, 0.25, 0.25, 2.25]
    build() = collision_model(
        [collision_rows(left, 0.0, 1, 1), collision_rows(2.5 .- left, 0.0, 1, 2)],
        8,
        :reuse,
        COLLISION_SEED;
        self = 1.0,
        cross = 1.0,
    )
    st = build()
    step!(step!(st))
    phase = st.coulomb
    @test (phase.total_pair_events, phase.total_triplets, phase.cross.total_pair_events) ==
          (12, 4, 12)
    cross = merge(phase.cross, (total_pair_events = 13,))
    assert_rejected_history(st, merge(phase, (; cross)))
    mktempdir() do dir
        path = joinpath(dir, "at-capacity.run")
        archive_run(path, st; rng_seed = COLLISION_SEED)
        other = load_archive!(build(), path)
        @test isequal(snapshot(other), snapshot(st))
        @test isequal(snapshot(step!(other)), snapshot(step!(st)))
    end
end

@testset "A bath has no transfer without active weight" begin
    for count in (0, 1)
        rows = [collision_rows(fill(0.25, count), 0.0, 0, 1), collision_rows([1.25], 0.0, 1, 2)]
        bath = (frequency = (1.0, 0.0), temperature = 1.0, seed = COLLISION_SEED)
        st = init!(
            cuda_electrostatic_stepper((8,), (4.0,), rows; dt = COLLISION_DT, velocity_bath = bath),
        )
        original = snapshot(step!(step!(st)))
        mktempdir() do dir
            path = joinpath(dir, "bath.raw")
            save_checkpoint(path, st)
            @test isequal(snapshot(load_checkpoint!(st, path)), original)
            forged = merge(original.bath_source, (previous_work = 1.0, total_work = 1.0))
            serialize(path, merge(original, (bath_source = forged,)))
            @test_throws ArgumentError load_checkpoint!(st, path)
            @test isequal(snapshot(st), original)
        end
    end
end

@testset "Rounded cold drag cannot accumulate a transfer" for other_rate in (0.0, 1.0)
    rows = [collision_rows([0.25], 0.0, 1, 1), collision_rows([1.25], 0.0, 0, 2)]
    bath = (frequency = (2.0^-55, other_rate), temperature = 0.0, seed = COLLISION_SEED)
    st = init!(
        cuda_electrostatic_stepper((8,), (4.0,), rows; dt = COLLISION_DT, velocity_bath = bath),
    )
    original = snapshot(step!(step!(st)))
    coefficients = original.configuration.velocity_bath.coefficients
    @test first(coefficients) == (attenuation = 1.0, noise = 0.0)
    @test iszero(original.bath_source.total_work)
    mktempdir() do dir
        path = joinpath(dir, "bath.raw")
        forged = merge(original.bath_source, (previous_work = -1.0, total_work = -1.0))
        serialize(path, merge(original, (bath_source = forged,)))
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test isequal(snapshot(st), original)
    end
end

@testset "An unchanged large component contributes no kinetic work" begin
    # Scaling all three components by 2^-601 would erase the order-one
    # squared speed changes in x and z. Both transverse baselines give the
    # same represented kicks and the same exact signed work.
    for channel in (:self, :matched, :reuse), y in (2.0^300, 2.0^600)
        rows = if channel == :self
            [collision_rows([0.25, 0.25], [0.75, -0.25], [1, 3], 1)]
        else
            [collision_rows([0.25], 0.5, 1, 1), collision_rows([0.25], -0.5, 3, 2)]
        end
        for ps in rows
            fill!(ps.v[2], y)
        end
        st = collision_model(rows, 8, channel, COLLISION_SEED; self = 4.0, cross = 4.0)
        step!(st)
        phase = cuda_electrostatic_host_diagnostics(st).coulomb_source
        work = phase.transfer.last_work
        channel == :self || (work += sum(k -> k.last_work, phase.cross.transfer))
        @test all(ps -> all(==(y), Array(ps.v[2])), st.species)
        @test !iszero(phase.last_exact_work)
        @test abs(work - phase.last_exact_work) <= 32eps()
    end
    # The velocity bath shares the transfer calculation. Attenuation
    # rounds to one while thermal noise remains of order one.
    ps = collision_rows([0.25], 0.0, 1, 1)
    ps.q = 0.0
    fill!(ps.v[2], 2.0^600)
    bath = (frequency = 2.0^-55, temperature = 2.0^60, seed = COLLISION_SEED)
    st =
        init!(cuda_electrostatic_stepper((8,), (4.0,), ps; dt = COLLISION_DT, velocity_bath = bath))
    result = snapshot(step!(st))
    x, y, z = map(only, only(result.species).v)
    @test y == 2.0^600
    @test result.bath_source.last_work ≈ (x^2 + z^2) / 2 rtol = 8eps()
end

# Independent row-by-row arithmetic checks cancellation of the large,
# inactive species before comparing the exact collision receipts.
function direct_transfer(state)
    Q(x) = Rational{BigInt}(x)
    work = zero(Rational{BigInt})
    momentum = fill(work, 3)
    for (ps, before) in zip(state.species, state.coulomb_source.before)
        before === nothing && continue
        for i in eachindex(ps.weight), d = 1:3
            a, b = Q(before[d][i]), Q(ps.v[d][i])
            mw = Q(ps.m) * Q(ps.weight[i])
            work += mw * (b^2 - a^2) / 2
            momentum[d] += mw * (b - a)
        end
    end
    return work, Tuple(momentum)
end

@testset "Exact endpoint work and impulse across active and inactive species" begin
    neutral = collision_rows([0.25], 2.0^700, 1, 1)
    neutral.q = 0.0
    rows = [
        collision_rows([0.125, 0.25, 0.375], [0.75, -0.25, 0.3], [1, 3, 2], 1),
        collision_rows([0.25], -0.5, 3, 2),
        neutral,
    ]
    st = collision_model(rows, 8, :reuse, COLLISION_SEED; self = (4.0, 0.0, 0.0), cross = 4.0)
    for i = 1:2
        state = snapshot(step!(st))
        @test state.coulomb_source.before[3] === nothing
        work, momentum = direct_transfer(state)
        @test !iszero(work)
        @test all(!iszero, momentum)
        source = cuda_electrostatic_host_diagnostics(st).coulomb_source
        @test source.last_exact_work == work
        @test source.last_exact_momentum == momentum
    end
end
