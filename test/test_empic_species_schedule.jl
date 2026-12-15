module EMPICSpeciesScheduleTests
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
Q(x) = Rational{BigInt}(x)

# The schedule code is generic in T and D; Float64 carries the D sweeps.
function schedule_fixture(
    ::Type{T},
    D;
    strides,
    n_sub = 6,
    shape = NGP(),
    relativistic = false,
) where {T}
    g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> one(T), D))
    species = [
        ParticleSet{D,T}(2; q = -2, m = 3),
        ParticleSet{D,T}(3; q = 1, m = 5),
        ParticleSet{D,T}(2; q = 3, m = 2),
    ]
    for (k, ps) in enumerate(species)
        for d = 1:D
            ps.x[d] .= [T(mod(p / (nparticles(ps) + 2) + 0.05k * d, 1)) for p = 1:nparticles(ps)]
        end
        fill!(ps.weight, zero(T))
        if k < 3
            for c = 1:3
                ps.v[c] .= [T(0.01c * k + 0.002p) for p = 1:nparticles(ps)]
            end
        end
    end
    mobile = Bool[true, true, false]
    es = EMPIC(g, species; mobile, species_stride = strides, n_sub, shape, relativistic)
    return es, species
end

function snapshot(es, species)
    s = es.collection.schedule
    schedule = s === nothing ? nothing : (es.n_sub, copy(s.stride), copy(s.last_species_dt))
    io = IOBuffer()
    serialize(
        io,
        (
            fields = H._empic_transaction_fields(es),
            phase = (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]),
            species = [H._checkpoint_particle_state(ps) for ps in species],
            initialized = es.collection.initialized[],
            owners = objectid.(es.collection.owners),
            schedule = schedule,
        ),
    )
    return take!(io)
end

physical(es, species) = deepcopy((
    fields = H._empic_checkpoint_fields(es),
    species = [H._checkpoint_particle_state(ps) for ps in species],
))

function rejects_unchanged(f, es, species)
    before = snapshot(es, species)
    @test_throws ArgumentError f()
    @test snapshot(es, species) == before
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# Independent rational three-component Boris push on constant fields; no
# production gather, mover or derivative enters the reference.
function boris_reference(v, alpha, duration, E, B)
    h = alpha * duration / 2
    u = v .+ h .* E
    t = h .* B
    s = (2 / (1 + sum(abs2, t))) .* t
    vp = u .+ cross3(u, t)
    return u .+ cross3(vp, s) .+ h .* E
end

# Zero-weight populations freeze the uniform seeded fields (J ≡ 0, ρ ≡ 0, the
# curls vanish), so every mobile species follows an exact rational schedule:
# a -H_s/2 backward-Euler prime at step zero, due kicks at fast indices
# (index-1) % r == 0 with the previous/new half-joined species interval, and a
# fast drift at every substep.
@testset "Generic dividing events versus independent rational oracle" begin
    T = Float64
    for D = 1:3
        es, species = schedule_fixture(T, D; strides = [2, 3, 0], n_sub = 6)
        init_empic!(es, species)
        Ev, Bv = (T(1 / 8), T(-1 / 16), T(1 / 32)), (T(1 / 16), T(1 / 8), T(-1 / 64))
        foreach(fill!, es.E, Ev)
        foreach(fill!, es.B, Bv)
        E, B = Q.(Ev), Q.(Bv)
        vstate = [[Tuple(Q(ps.v[c][p]) for c = 1:3) for p = 1:nparticles(ps)] for ps in species]
        xstate = [[Tuple(Q(ps.x[d][p]) for d = 1:D) for p = 1:nparticles(ps)] for ps in species]
        mobile = es.collection.mobile
        old_H = zeros(Rational{BigInt}, length(species))
        # The second step also changes both n_sub and the strides.
        for (dt, M, strides) in ((T(1 / 32), 6, [2, 3, 0]), (T(1 / 64), 4, [4, 2, 0]))
            set_empic_schedule!(es; n_sub = M, species_stride = strides)
            h = Q(dt) / M
            Hs = [r == 0 ? zero(Rational{BigInt}) : Q(dt) / (M ÷ r) for r in strides]
            if es.step[] == 0
                for (i, ps) in enumerate(species)
                    mobile[i] || continue
                    alpha = Q(ps.q) / Q(ps.m)
                    for p = 1:nparticles(ps)
                        v0 = vstate[i][p]
                        vstate[i][p] = v0 .- Q(Hs[i]) / 2 .* alpha .* (E .+ cross3(v0, B))
                    end
                end
                old_H .= Hs
            end
            for j = 0:(M-1), (i, ps) in enumerate(species)
                mobile[i] || continue
                alpha = Q(ps.q) / Q(ps.m)
                if j % strides[i] == 0
                    duration = (old_H[i] + Hs[i]) / 2
                    for p = 1:nparticles(ps)
                        vstate[i][p] = boris_reference(vstate[i][p], alpha, duration, E, B)
                    end
                    old_H[i] = Hs[i]
                end
                for p = 1:nparticles(ps), d = 1:D
                    xstate[i][p] =
                        Base.setindex(xstate[i][p], xstate[i][p][d] + h * vstate[i][p][d], d)
                end
            end
            step_empic!(es, species, dt)
            for (i, ps) in enumerate(species)
                mobile[i] || continue
                for p = 1:nparticles(ps), d = 1:D
                    expected = T(mod(xstate[i][p][d], Q(1)))
                    @test isapprox(mod(ps.x[d][p], one(T)), expected; rtol = 128eps(T))
                end
                for p = 1:nparticles(ps), c = 1:3
                    @test isapprox(ps.v[c][p], T(vstate[i][p][c]); rtol = 128eps(T))
                end
            end
            # A fixed population keeps zero velocity and records no species interval.
            @test all(ps -> all(a -> all(iszero, a), ps.v), species[.!mobile])
            @test es.collection.schedule.last_species_dt ==
                  [mobile[i] ? T(Hs[i]) : zero(T) for i in eachindex(species)]
            d = electromagnetic_diagnostics(es, species)
            @test d.species_stride == strides
            @test d.last_species_dt == es.collection.schedule.last_species_dt
            @test d.velocity_time_offsets ==
                  [mobile[i] ? -T(Hs[i]) / 2 : zero(T) for i in eachindex(species)]
            @test d.magnetic_time_offset == -T(dt) / M / 2
            before = snapshot(es, species)
            step_empic!(es, species, zero(T))
            @test snapshot(es, species) == before
        end
    end
end

@testset "All-fast opt-in is bitwise identical to the unscheduled collection" begin
    T, D = Float64, 2
    g = FourierGrid(ntuple(_ -> 6, D), ntuple(_ -> one(T), D))
    mobile = Bool[true, true, false, true]
    function populations()
        species = [ParticleSet{D,T}(k + 2; q, m = k + 1) for (k, q) in enumerate((-2, 1, 3, 0))]
        for (k, ps) in enumerate(species)
            for d = 1:D
                n = nparticles(ps)
                ps.x[d] .= [T(mod(p / (n + 1) + 0.07k * d, 1)) for p = 1:n]
            end
            fill!(ps.weight, zero(T))
            ps.weight[1] = k == 1 ? T(2) : one(T)
            k == 3 || foreach(c -> fill!(ps.v[c], T(0.01c * k)), 1:3)
        end
        return species
    end
    scheduled_species, plain_species = populations(), populations()
    scheduled = EMPIC(g, scheduled_species; mobile, n_sub = 4, species_stride = [1, 1, 0, 1])
    plain = EMPIC(FourierGrid(g.n, g.L), plain_species; mobile, n_sub = 4)
    for state in (scheduled, plain), c = 1:3
        fill!(state.E[c], T(0.02c))
        fill!(state.B[c], T(-0.01c))
    end
    init_empic!(scheduled, scheduled_species)
    init_empic!(plain, plain_species)
    @test H._checkpoint_state(scheduled, scheduled_species).schema_version === 2
    @test H._checkpoint_state(plain, plain_species).schema_version === 1
    clock(s) = (s.time[], s.step[], s.last_dt[], s.last_sub_dt[])
    for dt in (T(0.02), T(0.012))
        step_empic!(scheduled, scheduled_species, dt)
        step_empic!(plain, plain_species, dt)
        @test physical(scheduled, scheduled_species) == physical(plain, plain_species)
        @test clock(scheduled) == clock(plain)
        ds = electromagnetic_diagnostics(scheduled, scheduled_species)
        dp = electromagnetic_diagnostics(plain, plain_species)
        @test all(
            getproperty(ds, k) == getproperty(dp, k) for
            k in keys(dp) if !(k in (:species_stride, :last_species_dt))
        )
        h = scheduled.last_sub_dt[]
        @test ds.last_species_dt == T[h, h, 0, h]
    end
end

@testset "Schedule setter validation and phase guards" begin
    T = Float64
    es, species = schedule_fixture(T, 1; strides = [1, 1, 0], n_sub = 4)
    proposal = [2, 1, 0]
    set_empic_schedule!(es; species_stride = proposal)
    proposal[1] = 4 # The setter copies its proposal.
    @test es.collection.schedule.stride == [2, 1, 0]
    for bad in ([1, 3, 0], [1, 2, 1], Bool[1, 1, 0], Int[], [1, -1, 0])
        rejects_unchanged(() -> set_empic_schedule!(es; species_stride = bad), es, species)
    end
    @test_throws ArgumentError set_empic_schedule!(es; n_sub = 0)
    init_empic!(es, species)
    step_empic!(es, species, T(1 / 32))
    history = copy(es.collection.schedule.last_species_dt)
    set_empic_schedule!(es; n_sub = 2, species_stride = [2, 1, 0])
    @test es.collection.schedule.last_species_dt == history
    es.n_sub = 3 # A direct n_sub edit that the strides no longer divide.
    rejects_unchanged(() -> step_empic!(es, species, T(1 / 64)), es, species)
    set_empic_schedule!(es; n_sub = 2, species_stride = [2, 1, 0])
    es.collection.schedule.last_species_dt[1] = prevfloat(es.last_sub_dt[])
    rejects_unchanged(() -> step_empic!(es, species, T(1 / 64)), es, species)
    es.collection.schedule.last_species_dt .= history
    # Aliased schedule metadata rejects before materialization.
    es.collection.schedule.previous_species_dt = es.collection.schedule.last_species_dt
    rejects_unchanged(() -> step_empic!(es, species, T(1 / 64)), es, species)
    neutral_ps = ParticleSet{1,T}(1; q = 1)
    fill!(neutral_ps.weight, zero(T))
    unscheduled = EMPIC(FourierGrid((4,), (one(T),)), [neutral_ps]; mobile = [true])
    @test_throws ArgumentError set_empic_schedule!(unscheduled; species_stride = [1])
    mobile = Bool[true, true, false]
    for bad in ([3, 1, 0], [1, 2, 3], Int[])
        @test_throws ArgumentError EMPIC(
            FourierGrid((4,), (one(T),)),
            species;
            mobile,
            species_stride = bad,
            n_sub = 4,
        )
    end
    empty = ParticleSet{1,T}[]
    vacuum = EMPIC(FourierGrid((1,), (one(T),)), empty; species_stride = Int[], n_sub = 3)
    init_empic!(vacuum, empty)
    step_empic!(vacuum, empty, T(1 / 32))
    @test isempty(electromagnetic_diagnostics(vacuum, empty).last_species_dt)
end

@testset "Schema-2 checkpoint/archive round-trip and malformed rejection" begin
    T = Float64
    es, species = schedule_fixture(T, 2; strides = [2, 1, 0], n_sub = 4)
    init_empic!(es, species)
    step_empic!(es, species, T(0.02))
    saved = deepcopy(H._checkpoint_state(es, species))
    @test saved.schema_version === 2 && saved.schedule_policy === 1
    @test saved.species_stride == [2, 1, 0]
    @test saved.last_species_dt == es.collection.schedule.last_species_dt
    # A scheduled destination with a different stride/n_sub before restore.
    function target()
        local destination, restored
        destination = [ParticleSet{2,T}(0) for _ = 1:3]
        restored = EMPIC(
            FourierGrid(es.g.n, es.g.L),
            destination;
            mobile = Bool[true, true, false],
            species_stride = [1, 1, 0],
            n_sub = 1,
            shape = NGP(),
        )
        return restored, destination
    end
    mktempdir() do dir
        local restored, destination
        path = joinpath(dir, "em.chk")
        save_checkpoint(path, es, species)
        restored, destination = target()
        load_checkpoint!(restored, destination, path)
        @test physical(restored, destination) == physical(es, species)
        @test restored.collection.schedule.stride == [2, 1, 0]
        @test restored.n_sub == 4
        for dt in (T(0.015), zero(T))
            step_empic!(es, species, dt)
            step_empic!(restored, destination, dt)
            @test physical(restored, destination) == physical(es, species)
            @test restored.collection.schedule.last_species_dt ==
                  es.collection.schedule.last_species_dt
        end
        archive = joinpath(dir, "em.run")
        archive_run(archive, es, species; rng_seed = 19)
        archived = load_archive(archive).state
        @test archived.schema_version === 2 && archived.schedule_policy === 1
        H._restore_checkpoint_state!(restored, destination, archived)
        @test physical(restored, destination) == physical(es, species)
    end
    restored, destination = target()
    H._restore_checkpoint_state!(restored, destination, saved)
    function scheduled_before()
        s = restored.collection.schedule
        return deepcopy((physical(restored, destination), s.stride, s.last_species_dt))
    end
    for changes in (
        (schedule_policy = true,),
        (schedule_policy = 2,),
        (species_stride = [1, 3, 0],),
        (species_stride = [2, 1, 2],),
        (last_species_dt = fill(zero(T), 3),),
        (schema_version = 1,),
    )
        before = scheduled_before()
        incoming = merge(deepcopy(saved), changes)
        @test_throws ArgumentError H._restore_checkpoint_state!(restored, destination, incoming)
        @test scheduled_before() == before
    end
    rows = [ParticleSet{2,T}(0) for _ = 1:3]
    mobile = Bool[true, true, false]
    unscheduled = EMPIC(FourierGrid(es.g.n, es.g.L), rows; mobile, shape = NGP())
    @test_throws ArgumentError H._restore_checkpoint_state!(unscheduled, rows, saved)
end

@testset "Schema-1 payload migrates to an opted-in dividing destination" begin
    T = Float64
    grid = FourierGrid((6,), (one(T),))
    mobile = Bool[true, true, false]
    for stepped in (false, true)
        # Neutral total charge: -1*3 + 1*3 + 0*2 = 0.
        source_species = [
            ParticleSet{1,T}(n; q, m = k + 1) for
            (k, (n, q)) in enumerate(((3, -1), (3, 1), (2, 0)))
        ]
        for (k, ps) in enumerate(source_species)
            ps.x[1] .= [T(mod(p / 5 + 0.11k, 1)) for p = 1:nparticles(ps)]
            fill!(ps.weight, one(T))
            k == 3 || fill!(ps.v[1], T(0.03k))
        end
        source = EMPIC(grid, source_species; mobile, n_sub = 4)
        init_empic!(source, source_species)
        stepped && step_empic!(source, source_species, T(0.02))
        saved = deepcopy(H._checkpoint_state(source, source_species))
        @test saved.schema_version === 1
        rows = [ParticleSet{1,T}(0) for _ = 1:3]
        scheduled =
            EMPIC(FourierGrid(grid.n, grid.L), rows; mobile, species_stride = [4, 2, 0], n_sub = 8)
        H._restore_checkpoint_state!(scheduled, rows, saved)
        schedule = scheduled.collection.schedule
        @test schedule.stride == [1, 1, 0]
        @test schedule.last_species_dt == T[saved.last_sub_dt, saved.last_sub_dt, 0]
        plain_rows = [ParticleSet{1,T}(0) for _ = 1:3]
        plain = EMPIC(FourierGrid(grid.n, grid.L), plain_rows; mobile, n_sub = 4)
        H._restore_checkpoint_state!(plain, plain_rows, saved)
        @test physical(plain, plain_rows) == physical(source, source_species)
        @test physical(scheduled, rows) == physical(plain, plain_rows)
        mktempdir() do dir
            raw, archive = joinpath(dir, "plain.chk"), joinpath(dir, "plain.run")
            save_checkpoint(raw, source, source_species)
            archive_run(archive, source, source_species; rng_seed = 0)
            for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                set_empic_schedule!(scheduled; n_sub = 4, species_stride = [2, 4, 0])
                load!(scheduled, rows, path)
                @test physical(scheduled, rows) == physical(source, source_species)
                @test scheduled.collection.schedule.stride == [1, 1, 0]
                @test scheduled.collection.schedule.last_species_dt ==
                      T[saved.last_sub_dt, saved.last_sub_dt, 0]
            end
        end
    end
end

# Uniform cold E/J mode: omega^2=sum(n*q^2/m). A one-cell grid removes spatial
# conditioning; dyadic coarse/fast intervals isolate temporal error.
@testset "Scheduled cold-mode physical refinement" begin
    mass = 7.0
    errors = Float64[]
    for blocks in (4, 8, 16)
        species = [ParticleSet{1,Float64}(1; q = -1), ParticleSet{1,Float64}(1; q = 1, m = mass)]
        for ps in species
            ps.x[1][1], ps.weight[1] = 0.25, 1.0
        end
        es = EMPIC(FourierGrid((1,), (1.0,)), species; n_sub = 4, species_stride = [2, 4])
        init_empic!(es, species)
        es.E[1][1] = 1 / 16
        dt = 1 / (8blocks)
        for _ = 1:blocks
            step_empic!(es, species, dt)
        end
        omega = sqrt(1 + 1 / mass)
        error = abs(es.E[1][1] - (1 / 16) * cos(omega * es.time[]))
        for (i, ps) in enumerate(species)
            phase = es.time[] - es.collection.schedule.last_species_dt[i] / 2
            expected = (ps.q / ps.m) * (1 / 16) * sin(omega * phase) / omega
            error = max(error, abs(ps.v[1][1] - expected))
        end
        @test error > 128eps(Float64)
        push!(errors, error)
    end
    @info "Generic EMPIC dividing schedule cold refinement" mass errors observed_orders =
        log2.(errors[1:2] ./ errors[2:3])
    @test errors[3] < errors[2] < errors[1]
end

@testset "Dividing planner cost and carried half-level ceilings" begin
    for T in (Float32, Float64)
        # Two mobile rows of 2 and 3 markers plus 2 stationary markers.
        # Count all opening primes and both charge deposits explicitly.
        state, species = schedule_fixture(T, 1; strides = [1, 1, 0])
        dt = T(1 / 4)
        caps = (T(3 / 32), T(5 / 32), zero(T))
        choices = Tuple{Int,Int,Int,Int}[]
        for n = 2:9, a = 1:n, b = 1:n
            n % a == n % b == 0 || continue
            dt / n <= T(1 / 16) && dt / a <= caps[1] && dt / b <= caps[2] || continue
            cost = n + 1 + 2n * 7 + n * 5 + 32 * (2a + 3b + 5)
            push!(choices, (cost, n, a, b))
        end
        plan = plan_empic_schedule(
            state,
            species,
            dt;
            field_dt_max = T(1 / 16),
            species_dt_max = caps,
            cost_weights = (field = 1, charge = 1, transport = 1, kick = 32),
            n_sub_candidates = (9, 8, 7, 6, 5, 4, 4, 3, 2),
        )
        a, b, fixed = plan.receipt.kicks_by_species
        @test (plan.receipt.cost, plan.n_sub, a, b) == minimum(choices)
        @test (plan.species_stride, fixed, plan.receipt.events) == ((2, 3, 0), 0, 14)

        for (solver, apply!) in ((EMPIC, set_empic_schedule!), (EMPIC1D, set_empic1d_schedule!))
            g = FourierGrid((4,), (one(T),))
            ps = [ParticleSet{1,T}(1)]
            ps[1].x[1][1] = ps[1].weight[1] = zero(T)
            h = T(1 / 32)
            prior = nextfloat(h)
            opening = plan_empic_schedule(
                g,
                ps,
                prior;
                species_dt_max = (prior,),
                n_sub_candidates = (2,),
            )
            es = solver(g, ps, opening)
            init_empic!(es, ps)
            step_empic!(es, ps, prior)
            @test es.time[] == opening.receipt.clock.next_time
            # Rounding the exact half sum down to h cannot make it admissible.
            @test prior / 2 + h / 2 == h
            @test_throws ArgumentError plan_empic_schedule(
                es,
                h;
                species_dt_max = (h,),
                n_sub_candidates = (1,),
            )
            next = plan_empic_schedule(es, h; species_dt_max = (h,), n_sub_candidates = 1:2)
            @test (next.n_sub, next.species_stride) == (2, (1,))
            @test only(next.receipt.exact_first_species_kick_dt) == (Q(prior) + Q(h) / 2) / 2
            @test apply!(es, next) === es
            step_empic!(es, ps, h)
            @test es.time[] == next.receipt.clock.next_time
            rejects_unchanged(() -> apply!(es, next), es, ps)
        end
    end
end

@testset "Relativistic scheduled failure rollback" begin
    T = Float64
    species = [ParticleSet{1,T}(1; m) for m in (one(T), reinterpret(T, UInt64(1)))]
    for ps in species
        ps.x[1][1], ps.weight[1] = zero(T), zero(T)
    end
    es = EMPIC(
        FourierGrid((4,), (T(4),)),
        species;
        relativistic = true,
        c = one(T),
        n_sub = 2,
        species_stride = [1, 2],
    )
    init_empic!(es, species)
    fill!(es.E[1], one(T))
    rejects_unchanged(() -> step_empic!(es, species, one(T)), es, species)
    species[2].m = one(T)
    set_empic_schedule!(es; n_sub = 4, species_stride = [2, 4])
    step_empic!(es, species, T(1 / 8))
    @test es.collection.schedule.last_species_dt == T[1/16, 1/8]
end
end # module
