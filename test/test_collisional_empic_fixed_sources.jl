module CollisionalEMPICFixedSourceTests
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC

# Integer-endpoint Coulomb composition with fixed charge sources: an immobile
# ion population on grid nodes, or a uniform background in its place.

const SCHEDULES = (:synchronous, :dividing, :persistent)
const SOURCES = (:immobile, :background)
const SPLITS = (:field_then_coulomb, :coulomb_field_coulomb)

macro_dt(::Type{T}) where {T} = T(1 // 64)
rngs() = (Xoshiro(11), MersenneTwister(11))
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

function build_inner(::Type{T}, schedule, source; n_sub = 2, mobile_override = nothing) where {T}
    g = FourierGrid((8,), (one(T),))
    species, mobile, background = populations(T, source)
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
) where {T}
    inner, species = build_inner(T, schedule, source; mobile_override)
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

@testset "Fixed-source integer endpoint: all-zero logarithms reduce to bare EMPIC" begin
    for T in (Float32, Float64), rng in rngs(), schedule in SCHEDULES, source in SOURCES
        for split in SPLITS
            st, species = stepper(T, schedule, source, rng; value = 0, split)
            bare, bare_species = build_inner(T, schedule, source)
            init_empic!(bare, bare_species)
            @test isequal(snapshot(st, species), snapshot(bare, bare_species))
            for _ = 1:3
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
end

@testset "Fixed-source integer endpoint: noncommuting order control" begin
    for T in (Float32, Float64), rng in rngs(), schedule in SCHEDULES, source in SOURCES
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
    for T in (Float32, Float64), rng in rngs(), schedule in SCHEDULES, source in SOURCES
        for split in SPLITS
            st, species = stepper(T, schedule, source, rng; split)
            original = snapshot(st, species)
            rows = length(species)
            for _ = 1:3
                step!(st, species, macro_dt(T))
                now = snapshot(st, species)
                # Fixed rows take no drift, impulse or metadata change.
                for i = 3:rows
                    @test isequal(now.x[i], original.x[i])
                    @test isequal(now.v[i], original.v[i])
                    @test all(a -> all(iszero, a), now.v[i])
                end
                @test isequal(now.weight, original.weight)
                @test isequal(now.id, original.id)
                @test isequal(now.tag, original.tag)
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
end

@testset "Fixed-source integer endpoint: raw and archive continuation" begin
    for T in (Float32, Float64), rng in rngs(), schedule in SCHEDULES, source in SOURCES
        for split in SPLITS
            st, species = stepper(T, schedule, source, rng; split)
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
                other = rng isa Xoshiro ? Xoshiro(97) : MersenneTwister(97)
                a, sa = stepper(T, schedule, source, other; split, initialize = false)
                load_checkpoint!(a, sa, raw)
                b, sb = stepper(T, schedule, source, other; split, initialize = false)
                load_archive!(b, sb, archive)
                for k = 0:2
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
end

@testset "Fixed-source integer endpoint: admission, schema and transaction rejections" begin
    for T in (Float32, Float64), rng in rngs()
        for schedule in SCHEDULES
            # A nonzero logarithm on any channel touching a fixed row rejects.
            inner, species = build_inner(T, schedule, :immobile)
            @test_throws ArgumentError endpoint(inner, species, fill(T(10), 3, 3), rng)
            @test_throws ArgumentError endpoint(inner, species, T(10), rng)
            # A background has no Coulomb channel, so a scalar logarithm is admitted.
            inner, species = build_inner(T, schedule, :background)
            @test endpoint(inner, species, T(10), rng) isa CollisionalEMPICStepper
        end

        # The carried-half policy still rejects every fixed source.
        carried = :carried_fast_half
        for source in SOURCES
            inner, species = build_inner(T, :synchronous, source; n_sub = 1)
            logs = source_logs(T, length(species), 10)
            @test_throws ArgumentError endpoint(inner, species, logs, rng; policy = carried)
        end
        all_mobile = (mobile_override = trues(3),)
        inner, species = build_inner(T, :synchronous, :immobile; n_sub = 1, all_mobile...)
        logs = source_logs(T, 3, 10)
        @test endpoint(inner, species, logs, rng; policy = carried) isa CollisionalEMPICStepper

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

            # A rejected step publishes no field, particle, clock, ledger or RNG.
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
    end
end

end # module
