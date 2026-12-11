module CollisionalEMPICFixedSourceTests
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC

# Integer-endpoint Coulomb composition with fixed charge sources: an immobile
# ion population on grid nodes, or a uniform background in its place.

# The composition is generic in the float type and RNG algorithm, so the
# sweeps run in Float64 with Xoshiro; one MersenneTwister round trip covers
# the other checkpointed RNG algorithm.
const SCHEDULES = (:synchronous, :dividing, :persistent)
const SOURCES = (:immobile, :background)
const SPLITS = (:field_then_coulomb, :coulomb_field_coulomb)
const CONFIGS = vec(collect(Iterators.product(SCHEDULES, SOURCES, SPLITS)))

macro_dt(::Type{T}) where {T} = T(1 // 64)
draws(rng) = rand(copy(rng), UInt64, 8)

# Each of the eight cells holds two electrons, one mobile ion and, for the
# immobile source, one fixed ion on its left node. The total charge is zero.
function populations(::Type{T}, source) where {T}
    electrons = ParticleSet{1,T}(16; q = -one(T), m = one(T))
    ions = ParticleSet{1,T}(8; q = one(T), m = T(4))
    for p = 1:16
        sign = isodd(p) ? 1 : -1
        electrons.x[1][p] = T(((p - 1) ÷ 2) // 8 + (isodd(p) ? 1 // 32 : 3 // 32))
        electrons.v[1][p] = T(sign * (2 // 100 + p // 1000))
        electrons.v[2][p] = T((8 - p) // 1000)
        electrons.v[3][p] = T(sign * (p // 2000))
    end
    for p = 1:8
        ions.x[1][p] = T((p - 1) // 8 + 1 // 16)
        ions.v[1][p] = T((isodd(p) ? 4 : -4) // 1000)
        ions.v[2][p] = T(2 // 1000)
    end
    if source === :background
        return [electrons, ions], Bool[true, true], T(8)
    end
    fixed = ParticleSet{1,T}(8; q = one(T), m = T(4))
    for p = 1:8
        fixed.x[1][p] = T((p - 1) // 8)
    end
    return [electrons, ions, fixed], Bool[true, true, false], zero(T)
end

function build_inner(
    ::Type{T},
    schedule,
    source;
    n_sub = 2,
    mobile_override = nothing,
    adjust = identity,
) where {T}
    g = FourierGrid((8,), (one(T),))
    species, mobile, background = populations(T, source)
    adjust(species)
    mobile_override === nothing || (mobile = mobile_override)
    rows = length(species)
    stride = nothing
    caps = nothing
    if schedule === :dividing
        stride = [mobile[i] ? (i == 2 ? 2 : 1) : 0 for i = 1:rows]
    elseif schedule === :persistent
        caps = T[mobile[i] ? macro_dt(T) / (i == 1 ? 2 : 1) : 0 for i = 1:rows]
    end
    budget = schedule === :persistent ? 64 : nothing
    inner = EMPIC(
        g,
        species;
        mobile,
        background_charge = background,
        n_sub,
        shape = CIC(),
        species_stride = stride,
        species_dt = caps,
        event_budget = budget,
    )
    fill!(inner.B[3], T(1 // 8))
    return inner, species
end

# Only the two physically mobile populations (rows 1 and 2) collide.
source_logs(::Type{T}, rows, value) where {T} =
    T[a <= 2 && b <= 2 ? value : 0 for a = 1:rows, b = 1:rows]

function endpoint(
    inner,
    species,
    logs,
    rng;
    policy = :integer_endpoint,
    split = :field_then_coulomb,
)
    T = eltype(inner.rho_n)
    return CollisionalEMPICStepper(
        inner,
        species;
        dt = macro_dt(T),
        rng,
        coulomb_log = logs,
        epsilon0 = one(T),
        weight_to_number = one(T),
        collision_velocity_policy = policy,
        split,
    )
end

function stepper(
    ::Type{T},
    schedule,
    source,
    rng;
    value = 10,
    split = :field_then_coulomb,
    initialize = true,
    mobile_override = nothing,
    n_sub = 2,
    adjust = identity,
) where {T}
    inner, species = build_inner(T, schedule, source; n_sub, mobile_override, adjust)
    st = endpoint(inner, species, source_logs(T, length(species), value), rng; split)
    initialize && init!(st, species)
    return st, species
end

snapshot(st::CollisionalEMPICStepper, species) = snapshot(st.inner, species)
function snapshot(inner::EMPIC, species)
    return deepcopy((
        x = [ps.x for ps in species],
        v = [ps.v for ps in species],
        weight = [ps.weight for ps in species],
        id = [ps.id for ps in species],
        tag = [ps.tag for ps in species],
        E = inner.E,
        B = inner.B,
        J = inner.J,
        rho = (inner.rho_n, inner.rho_np1),
        clock = (inner.time[], inner.step[], inner.last_dt[], inner.last_sub_dt[]),
    ))
end

receipts(st) = deepcopy((st.last_work, st.last_initial_work, st.cumulative_work))
ledger(st) = (st.source_time, st.source_count)

# Electrons 1 and 2 share a position and in-plane velocity in cell 1 and carry
# opposite v_z = ±(3/5)floatmax. B_x = B_y = E_z = 0 at t = 0 and the two v_z
# currents cancel exactly, so the priming kick, drift, field candidate and
# endpoint phase maps stay finite and co-located. Their relative velocity
# 2(3/5)floatmax then overflows in the electron self-collision of cell 1,
# after the field candidate and phase maps are staged.
function opposed_transverse!(species)
    electrons = species[1]
    T = eltype(electrons.weight)
    electrons.x[1][2] = electrons.x[1][1]
    for c = 1:2
        electrons.v[c][2] = electrons.v[c][1]
    end
    fill!(electrons.v[3], zero(T))
    electrons.v[3][1] = floatmax(T) * T(3 // 5)
    electrons.v[3][2] = -electrons.v[3][1]
    return species
end

@testset "Fixed-source integer endpoint: all-zero logarithms reduce to bare EMPIC" begin
    T = Float64
    for (schedule, source, split) in CONFIGS
        rng = Xoshiro(11)
        st, species = stepper(T, schedule, source, rng; value = 0, split)
        bare, bare_species = build_inner(T, schedule, source)
        init_empic!(bare, bare_species)
        @test isequal(snapshot(st, species), snapshot(bare, bare_species))
        for _ = 1:2
            step!(st, species, macro_dt(T))
            step_empic!(bare, bare_species, macro_dt(T))
            @test isequal(snapshot(st, species), snapshot(bare, bare_species))
        end
        @test draws(st.rng) == draws(rng)
        d = electromagnetic_diagnostics(st, species)
        @test iszero(d.cumulative_synchronous_collision_work)
        @test iszero(d.cumulative_carried_collision_work)
    end
end

@testset "Fixed-source integer endpoint: noncommuting order control" begin
    T = Float64
    for schedule in SCHEDULES, source in SOURCES
        rng = Xoshiro(11)
        # Field first: the collision follows the drift, so the first step's
        # positions and fields match the zero-log run while velocities differ.
        active, sa = stepper(T, schedule, source, rng)
        quiet, sq = stepper(T, schedule, source, rng; value = 0)
        step!(active, sa, macro_dt(T))
        step!(quiet, sq, macro_dt(T))
        A, Z = snapshot(active, sa), snapshot(quiet, sq)
        @test isequal(A.x, Z.x)
        @test isequal((A.E, A.B, A.J, A.rho), (Z.E, Z.B, Z.J, Z.rho))
        @test !isequal(A.v[1], Z.v[1])
        @test draws(active.rng) != draws(rng)
        step!(active, sa, macro_dt(T))
        step!(quiet, sq, macro_dt(T))
        @test !isequal(snapshot(active, sa).x[1], snapshot(quiet, sq).x[1])

        # Two-sided: the first half collision precedes the first drift.
        two_sided = :coulomb_field_coulomb
        active, sa = stepper(T, schedule, source, rng; split = two_sided)
        quiet, sq = stepper(T, schedule, source, rng; value = 0, split = two_sided)
        step!(active, sa, macro_dt(T))
        step!(quiet, sq, macro_dt(T))
        @test !isequal(snapshot(active, sa).x[1], snapshot(quiet, sq).x[1])
    end
end

@testset "Fixed-source integer endpoint: fixed rows, background and receipts" begin
    T = Float64
    for (schedule, source, split) in CONFIGS
        st, species = stepper(T, schedule, source, Xoshiro(11); split)
        original = snapshot(st, species)
        rows = length(species)
        for _ = 1:2
            step!(st, species, macro_dt(T))
            now = snapshot(st, species)
            # Fixed rows take no drift, impulse or metadata change.
            for i = 3:rows
                @test isequal(now.x[i], original.x[i])
                @test isequal(now.v[i], original.v[i])
                @test all(a -> all(iszero, a), now.v[i])
            end
            for key in (:weight, :id, :tag)
                @test isequal(now[key], original[key])
            end
            d = electromagnetic_diagnostics(st, species)
            @test d.collision_velocity_policy === :integer_endpoint
            @test d.background_charge == (source === :background ? 8 : 0)
            @test iszero(d.net_charge)
            rows == 3 && @test iszero(d.velocity_time_offsets[3])
            # Equal macro-weights: each binary collision conserves kinetic
            # energy to roundoff. A particle joins at most three pairs per
            # collision and the two-sided split collides twice, so 1024 ulps
            # of the total kinetic energy bound the accumulated rounding. A
            # nonconserving kernel would change the energy at order one.
            bound = 1024 * Rational{BigInt}(eps(T)) * Rational{BigInt}(d.kinetic)
            @test abs(d.last_synchronous_collision_work) <= bound
            if split === :coulomb_field_coulomb
                @test abs(d.last_initial_synchronous_collision_work) <= bound
            end
        end
    end
end

@testset "Fixed-source integer endpoint: raw and archive continuation" begin
    T = Float64
    configs = Any[(Xoshiro, c...) for c in CONFIGS]
    push!(configs, (MersenneTwister, :persistent, :immobile, :coulomb_field_coulomb))
    for (Rng, schedule, source, split) in configs
        st, species = stepper(T, schedule, source, Rng(11); split)
        for _ = 1:2
            step!(st, species, macro_dt(T))
        end
        persistent = schedule === :persistent
        saved = H._checkpoint_state(st, species)
        @test saved.schema === (persistent ? 7 : 6)
        position = persistent ? :persistent_event_endpoint : :new_integer
        @test saved.collision_position_policy === position
        mktempdir() do dir
            raw, archive = joinpath(dir, "fixed.chk"), joinpath(dir, "fixed.run")
            save_checkpoint(raw, st, species)
            archive_run(archive, st, species; rng_seed = 11)
            a, sa = stepper(T, schedule, source, Rng(97); split, initialize = false)
            load_checkpoint!(a, sa, raw)
            b, sb = stepper(T, schedule, source, Rng(97); split, initialize = false)
            load_archive!(b, sb, archive)
            for k = 0:1
                if k > 0
                    for (target, target_species) in ((st, species), (a, sa), (b, sb))
                        step!(target, target_species, macro_dt(T))
                    end
                end
                for (target, target_species) in ((a, sa), (b, sb))
                    @test isequal(snapshot(target, target_species), snapshot(st, species))
                    @test isequal(receipts(target), receipts(st))
                    @test isequal(ledger(target), ledger(st))
                    @test draws(target.rng) == draws(st.rng)
                end
            end
        end
    end
end

@testset "Fixed-source integer endpoint: admission, schema and transaction rejections" begin
    T = Float64
    rng = Xoshiro(11)
    for schedule in SCHEDULES
        # A nonzero logarithm on any channel touching a fixed row rejects.
        inner, species = build_inner(T, schedule, :immobile)
        @test_throws ArgumentError endpoint(inner, species, fill(T(10), 3, 3), rng)
        @test_throws ArgumentError endpoint(inner, species, T(10), rng)
        # A background has no Coulomb channel, so a scalar logarithm is admitted.
        inner, species = build_inner(T, schedule, :background)
        @test endpoint(inner, species, T(10), rng) isa CollisionalEMPICStepper
    end

    # The carried-half policy uses one source interval on the final fast phase.
    carried = :carried_fast_half
    for source in SOURCES, n_sub in (1, 3)
        inner, species = build_inner(T, :synchronous, source; n_sub)
        logs = source_logs(T, length(species), 10)
        st = endpoint(inner, species, logs, rng; policy = carried)
        bare, reference = build_inner(T, :synchronous, source; n_sub)
        init!(st, species)
        init_empic!(bare, reference)
        dt = macro_dt(T)
        step!(st, species, dt)
        step_empic!(bare, reference, dt)
        reference_rng = copy(rng)
        collide_coulomb!(
            reference,
            bare.g,
            dt;
            coulomb_log = logs,
            epsilon0 = one(T),
            weight_to_number = one(T),
            rng = reference_rng,
        )
        @test isequal(snapshot(st, species), snapshot(bare, reference))
        @test draws(st.rng) == draws(reference_rng)
        saved = H._checkpoint_state(st, species)
        @test saved.schema === 8
        @test saved.source_time === H._fixed_step_replayed_time(dt / n_sub, n_sub)
        wrong_time = nextfloat(saved.source_time)
        wrong_inner = merge(saved.inner, (time = wrong_time,))
        wrong_clock = merge(saved, (inner = wrong_inner, source_time = wrong_time))
        @test_throws ArgumentError H._validate_checkpoint_state(wrong_clock, st)
    end
    inner, species = build_inner(T, :synchronous, :immobile)
    @test_throws ArgumentError endpoint(inner, species, T(10), rng; policy = carried)
    all_mobile = (mobile_override = trues(3),)
    inner, species = build_inner(T, :synchronous, :immobile; n_sub = 1, all_mobile...)
    logs = source_logs(T, 3, 10)
    legacy = endpoint(inner, species, logs, rng; policy = carried)
    init!(legacy, species)
    @test H._checkpoint_state(legacy, species).schema === 1

    for schedule in SCHEDULES
        # All-mobile payloads keep schemas 2/3 and cannot substitute for
        # fixed-source payloads (schemas 6/7), in either direction.
        persistent = schedule === :persistent
        mobile, mobile_species = stepper(T, schedule, :immobile, rng; all_mobile...)
        fixed, fixed_species = stepper(T, schedule, :immobile, rng)
        step!(mobile, mobile_species, macro_dt(T))
        step!(fixed, fixed_species, macro_dt(T))
        @test H._checkpoint_state(mobile, mobile_species).schema === (persistent ? 3 : 2)
        @test H._checkpoint_state(fixed, fixed_species).schema === (persistent ? 7 : 6)
        mktempdir() do dir
            mobile_path, fixed_path = joinpath(dir, "mobile.chk"), joinpath(dir, "fixed.chk")
            save_checkpoint(mobile_path, mobile, mobile_species)
            save_checkpoint(fixed_path, fixed, fixed_species)

            target, target_species = stepper(T, schedule, :immobile, rng; initialize = false)
            before = snapshot(target, target_species)
            @test_throws ArgumentError load_checkpoint!(target, target_species, mobile_path)
            @test isequal(snapshot(target, target_species), before)

            fresh = merge((initialize = false,), all_mobile)
            target, target_species = stepper(T, schedule, :immobile, rng; fresh...)
            before = snapshot(target, target_species)
            @test_throws ArgumentError load_checkpoint!(target, target_species, fixed_path)
            @test isequal(snapshot(target, target_species), before)
            # The older all-mobile schema still restores into its own family.
            load_checkpoint!(target, target_species, mobile_path)
            @test isequal(snapshot(target, target_species), snapshot(mobile, mobile_species))
        end

        # A preflight rejection (nonfinite public field) publishes no
        # field, particle, clock, ledger or RNG.
        for source in SOURCES
            st, species = stepper(T, schedule, source, rng)
            step!(st, species, macro_dt(T))
            st.inner.E[1][3] = T(NaN)
            before, work, stream = snapshot(st, species), receipts(st), draws(st.rng)
            @test_throws ArgumentError step!(st, species, macro_dt(T))
            @test isequal(snapshot(st, species), before)
            @test isequal(receipts(st), work)
            @test draws(st.rng) == stream
            @test st.phase === :ready
        end
    end

    for source in SOURCES
        # A Coulomb rejection after the field candidate, the endpoint
        # phase maps and the scatter draws have been staged publishes no
        # field, particle, clock, ledger, receipt or RNG.
        opposed = (n_sub = 1, adjust = opposed_transverse!)
        st, species = stepper(T, :synchronous, source, rng; opposed...)
        before, work, clock = snapshot(st, species), receipts(st), ledger(st)
        stream = draws(st.rng)
        late = ArgumentError("collide_coulomb!: relative velocity exceeds numeric range")
        @test_throws late step!(st, species, macro_dt(T))
        @test isequal(snapshot(st, species), before)
        @test isequal(receipts(st), work)
        @test isequal(ledger(st), clock)
        @test draws(st.rng) == stream
        @test st.phase === :ready
    end

    # The fixed-row guard compares staged fixed velocities with their
    # owners. Mobile rows may change; any fixed-row change rejects.
    for schedule in SCHEDULES
        st, species = stepper(T, schedule, :immobile, rng)
        step!(st, species, macro_dt(T))
        mobile = H._empic_collection(st.inner).mobile
        staged = deepcopy(st.species)
        @test H._collisional_empic_require_fixed_rows(st, (; staged, mobile)) === nothing
        staged[1].v[1][1] += one(T)
        @test H._collisional_empic_require_fixed_rows(st, (; staged, mobile)) === nothing
        staged[3].v[3][5] = T(1 // 1000)
        changed = ArgumentError("Coulomb endpoint changed a fixed EMPIC population")
        @test_throws changed H._collisional_empic_require_fixed_rows(st, (; staged, mobile))
    end
end

end # module
