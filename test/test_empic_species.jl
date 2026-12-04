module EMPICSpeciesTests
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC

# The collection code is generic in T (Float32/Float64 share every branch), so
# these checks run in Float64, except one Float32 D=1 stepping case below.
function fixture(::Type{T}, D; n_sub = 1, shape = CIC()) where {T}
    g = FourierGrid(ntuple(_ -> 6, D), ntuple(_ -> one(T), D))
    species = [ParticleSet{D,T}(k + 2; q = q, m = k + 1) for (k, q) in enumerate((-2, 1, 3, 0))]
    # Exact physical charge: -2*2 + 1*1 + 3*1 = 0. The fourth species is neutral.
    for (k, ps) in enumerate(species)
        for d = 1:D
            ps.x[d] .= [T(mod(p / (nparticles(ps) + 1) + 0.07k * d, 1)) for p = 1:nparticles(ps)]
        end
        fill!(ps.weight, zero(T))
        ps.weight[1] = k == 1 ? T(2) : one(T)
        if k != 3
            for c = 1:3
                fill!(ps.v[c], T(0.01c * k))
            end
        end
    end
    state = EMPIC(g, species; mobile = Bool[true, true, false, true], n_sub, shape)
    return state, species
end

function snapshot(state, species)
    io = IOBuffer()
    serialize(
        io,
        (
            fields = H._empic_transaction_fields(state),
            phase = (state.time[], state.step[], state.last_dt[], state.last_sub_dt[]),
            species = [H._checkpoint_particle_state(ps) for ps in species],
            initialized = state.collection.initialized[],
            owners = objectid.(state.collection.owners),
        ),
    )
    return take!(io)
end

physical(state, species) = deepcopy((
    fields = H._empic_checkpoint_fields(state),
    species = [H._checkpoint_particle_state(ps) for ps in species],
))
clock(state) = (state.time[], state.step[], state.last_dt[], state.last_sub_dt[])

# A rejected operation must leave the complete public state unchanged.
function rejects_unchanged(f, state, species)
    before = snapshot(state, species)
    @test_throws ArgumentError f()
    @test snapshot(state, species) == before
end

@testset "Periodic collection ordinary-store admission" begin
    T = Float64
    leaves(p) = (p.x..., p.v..., p.weight, p.id, p.tag)
    function atomic_storage(a)
        storage = AtomicMemory{eltype(a)}(undef, length(a))
        for i in eachindex(a)
            Base.setindex_atomic!(storage, :monotonic, a[i], i)
        end
        return storage
    end
    function storage_snapshot(state, species)
        fields = state isa EMPIC ? H._empic_checkpoint_fields(state) : (E = state.E, ne = state.ne)
        phase = state isa EMPIC ? clock(state) : (state.primed[], state.last_dt[])
        particles = [(map(collect, leaves(p)), p.q, p.m) for p in species]
        owners = objectid.(state.collection.owners)
        return deepcopy((fields, phase, particles, state.collection.initialized[], owners))
    end
    readonly_view(a) = view(Base.Experimental.Const(a), 1:length(a))
    # One wrapper per rejected storage class (Const, a view of Const, atomic
    # memory). Admission scans every leaf, so the blocked component is not a branch.
    cases = (
        (Base.Experimental.Const, :position),
        (readonly_view, :weight),
        (atomic_storage, :weight),
    )
    g = FourierGrid((4,), (one(T),))
    for Model in (ElectrostaticPIC, EMPIC)
        keywords = Model === EMPIC ? (; mobile = Bool[true, false]) : NamedTuple()
        initialize = Model === EMPIC ? init_empic! : init_espic!
        source = ParticleSet{1,T}[ParticleSet{1,T}(1; q = zero(T)) for _ = 1:2]
        source[1].x[1][1], source[2].x[1][1] = T(0.25), T(0.75)
        original = Model(g, source; keywords...)
        initialize(original, source)
        saved = deepcopy(H._checkpoint_state(original, source))
        for (wrap, component) in cases
            firstps, s = ParticleSet{1,T}(1; q = zero(T)), ParticleSet{1,T}(1; q = zero(T))
            firstps.x[1][1], s.x[1][1] = T(0.125), T(0.875)
            target = Model(g, ParticleSet{1,T}[firstps, s]; keywords...)
            x = component === :position ? (wrap(s.x[1]),) : s.x
            weight = component === :weight ? wrap(s.weight) : s.weight
            blocked = ParticleSet{1,T}(x, s.v, weight, s.id, s.tag, s.q, s.m)
            destination = ParticleSet{1,T}[firstps, blocked]
            identities = [map(objectid, leaves(p)) for p in destination]
            before = storage_snapshot(target, destination)
            @test_throws ArgumentError Model(g, destination; keywords...)
            @test_throws ArgumentError initialize(target, destination)
            @test isequal(storage_snapshot(target, destination), before)
            @test_throws ArgumentError H._restore_checkpoint_state!(target, destination, saved)
            @test isequal(storage_snapshot(target, destination), before)
            @test [map(objectid, leaves(p)) for p in destination] == identities
        end
    end
end

@testset "Fixed EM populations require original stored zero velocity" begin
    T = Float64
    state, species = fixture(T, 1)
    fixed = species[3]
    fill!(fixed.v[1], -zero(T))
    init_empic!(state, species)
    saved = deepcopy(H._checkpoint_state(state, species))
    # The minimum subnormal is arithmetically zero when subnormals flush, but
    # admission inspects the stored value in both modes.
    stored = reinterpret(T, one(UInt64))
    saved.species[3].v[1][1] = stored
    oldmode = get_zero_subnormals()
    try
        for mode in (false, true)
            set_zero_subnormals(mode)
            fixed.v[1][1] = stored
            @test reinterpret(UInt64, fixed.v[1][1]) == one(UInt64)
            rejects_unchanged(state, species) do
                EMPIC(state.g, species; mobile = copy(state.collection.mobile))
            end
            rejects_unchanged(() -> init_empic!(state, species), state, species)
            rejects_unchanged(() -> step_empic!(state, species, zero(T)), state, species)
            fixed.v[1][1] = zero(T)
            rejects_unchanged(state, species) do
                H._restore_checkpoint_state!(state, species, saved)
            end
        end
    finally
        fixed.v[1][1] = zero(T)
        set_zero_subnormals(oldmode)
    end
end

@testset "EM collection charge, summed midpoint current and fixed populations" begin
    # Every D x shape runs in Float64; one D=1 CIC case keeps Float32 stepping
    # instantiated at runtime. Tolerances scale with eps(T) as before.
    cases = Any[(Float64, D, shape) for D = 1:3 for shape in (NGP(), CIC(), TSC())]
    push!(cases, (Float32, 1, CIC()))
    for (T, D, shape) in cases
        state, species = fixture(T, D; shape)
        @test_throws ArgumentError step_empic!(state, species, T(0.01))
        init_empic!(state, species)
        fixed = deepcopy(H._checkpoint_particle_state(species[3]))
        # The first step primes rho_n; the second carries it over with a changed dt.
        function check_step(dt)
            step_empic!(state, species, dt)
            @test H._checkpoint_particle_state(species[3]) == fixed
            @test charge_conservation_residual(state, dt) < 1024eps(T)
            # Independent public scalar deposition at each saved midpoint sums
            # q*w*v before one continuity correction; fixed species carry no J.
            for c = 1:3
                expected, scratch = zeros(T, state.g.n), zeros(T, state.g.n)
                for (i, ps) in enumerate(species)
                    state.collection.mobile[i] || continue
                    midpoint = deepcopy(ps)
                    foreach(copyto!, midpoint.x, state.collection.midpoints[i])
                    vals = ps.q .* ps.weight .* ps.v[c]
                    deposit_scalar!(scratch, midpoint, vals, state.g, shape)
                    expected .+= scratch ./ prod(state.g.dx)
                end
                @test isapprox(state.Jraw[c], expected; atol = 128eps(T), rtol = 128eps(T))
            end
        end
        check_step(T(0.01))
        before = snapshot(state, species)
        step_empic!(state, species, zero(T))
        @test snapshot(state, species) == before
        check_step(T(0.015))
        diagnostic = electromagnetic_diagnostics(state, species)
        @test diagnostic.net_charge == 0
        @test diagnostic.kinetic == kinetic_energy(species)
        @test diagnostic.momentum == total_momentum(species)
        @test diagnostic.field == em_field_energy(state)
        @test diagnostic.total == diagnostic.kinetic + diagnostic.field
        half = -state.last_sub_dt[] / 2
        @test diagnostic.velocity_time_offsets == T[half, half, 0, half]
        @test diagnostic.magnetic_time_offset == half
    end
end

@testset "EM collection current combines all original species before range rounding" begin
    T = Float64
    g = FourierGrid((4,), (one(T),))
    species = [ParticleSet{1,T}(1; q = q) for q in (1, -1, 1)]
    for (i, ps) in enumerate(species)
        ps.x[1][1] = T(0.25)
        ps.weight[1] = i == 3 ? one(T) : floatmax(T)
        ps.v[1][1] = i == 3 ? T(0.25) : T(2)
    end
    state = EMPIC(g, species; neutrality = :neutralize, shape = NGP())
    init_empic!(state, species)
    work = H._empic_collection_prepare!(state, species)
    for (ps, mid) in zip(work.staged, work.midpoints)
        foreach(copyto!, mid, ps.x)
    end
    H._empic_collection_current!(work.stage, work)
    # (2*floatmax - 2*floatmax + 1/4) / (1/4) = 1.
    @test work.stage.Jraw[1] == T[0, 1, 0, 0]
    @test all(iszero, work.stage.Jraw[2])
    @test all(iszero, work.stage.Jraw[3])
end

@testset "EM collections reuse legacy two-species and fast-step evolution" begin
    T = Float64
    for D = 1:3
        state, species = fixture(T, D)
        init_empic!(state, species)
        fine_species = deepcopy(species)
        mobile = Bool[true, true, false, true]
        fine = EMPIC(FourierGrid(state.g.n, state.g.L), fine_species; mobile)
        init_empic!(fine, fine_species)
        # The second interval also changes n_sub between steps.
        for (dt, ns) in ((T(0.03), 3), (T(0.012), 4))
            state.n_sub = ns
            step_empic!(state, species, dt)
            for _ = 1:ns
                step_empic!(fine, fine_species, dt / ns)
                @test charge_conservation_residual(fine, dt / ns) < 1024eps(T)
            end
            @test physical(state, species) == physical(fine, fine_species)
            @test state.time[] == fine.time[]
            @test state.last_sub_dt[] == fine.last_sub_dt[]
        end
        g = FourierGrid(ntuple(_ -> 6, D), ntuple(_ -> one(T), D))
        e, ions = ParticleSet{D,T}(3; q = -1), ParticleSet{D,T}(3; q = 1, m = 7)
        for ps in (e, ions)
            foreach(a -> (a .= T[0.1, 0.4, 0.8]), ps.x)
            fill!(ps.weight, T(0.25))
            foreach(a -> fill!(a, T(0.01)), ps.v)
        end
        legacy = EMPIC(g, 3; mobile = true, mi = T(7))
        copied = deepcopy([e, ions])
        collection = EMPIC(FourierGrid(g.n, g.L), copied)
        init_empic!(legacy, e, ions)
        init_empic!(collection, copied)
        for dt in T[0.01, 0, 0.007]
            step_empic!(legacy, e, ions, dt)
            step_empic!(collection, copied, dt)
            @test physical(legacy, [e, ions]) == physical(collection, copied)
        end
    end
end

@testset "EM collection shared old field and late arithmetic rejection" begin
    T = Float64
    state, species = fixture(T, 2)
    foreach(ps -> fill!(ps.weight, zero(T)), species)
    init_empic!(state, species)
    initial = deepcopy(species)
    force, dt = T(0.04), T(0.02)
    fill!(state.E[1], force)
    step_empic!(state, species, dt)
    for (i, ps) in enumerate(species)
        kick = state.collection.mobile[i] ? (ps.q / ps.m) * (dt / 2) * force : zero(T)
        @test isapprox(ps.v[1], initial[i].v[1] .+ kick; atol = 32eps(T), rtol = 32eps(T))
    end
    # Earlier populations can already be changed in private priming when the
    # last original-factor kick is unrepresentable. Nothing public commits.
    state, species = fixture(T, 1)
    foreach(ps -> fill!(ps.weight, zero(T)), species)
    species[end].q, species[end].m = floatmax(T), floatmin(T)
    init_empic!(state, species)
    fill!(state.E[1], one(T))
    rejects_unchanged(() -> step_empic!(state, species, one(T)), state, species)
end

@testset "EM collection policy and preflight preserve complete physical state" begin
    T = Float64
    g = FourierGrid((4,), (one(T),))
    empty = ParticleSet{1,T}[]
    state = EMPIC(g, empty; n_sub = 2)
    init_empic!(state, empty)
    step_empic!(state, empty, T(0.02))
    @test electromagnetic_diagnostics(state, empty).total == 0
    ps = ParticleSet{1,T}(1; q = 2, m = 3)
    ps.weight[1] = one(T)
    ps.x[1][1] = T(0.25)
    @test_throws ArgumentError EMPIC(g, [ps])
    neutralized = EMPIC(g, [ps]; neutrality = :neutralize)
    init_empic!(neutralized, [ps])
    @test electromagnetic_diagnostics(neutralized, [ps]).neutralizing_charge == -2
    @test electromagnetic_diagnostics(neutralized, [ps]).net_charge == 0
    @test EMPIC(g, [ps]; relativistic = true, neutrality = :neutralize).relativistic
    @test_throws ArgumentError EMPIC(g, [ps]; mobile = Bool[])
    ps.v[1][1] = one(T)
    @test_throws ArgumentError EMPIC(g, [ps]; mobile = Bool[false], neutrality = :neutralize)
    @test_throws ArgumentError EMPIC(g, [ps, ps]; neutrality = :neutralize)
    state, species = fixture(T, 1)
    init_empic!(state, species)
    before = snapshot(state, species)
    rejects_unchanged(() -> step_empic!(state, reverse(species), T(0.01)), state, species)
    rejects_unchanged(() -> step_empic!(state, species[1], T(0.01)), state, species)
    saved = species[end].m
    species[end].m = -one(T)
    rejects_unchanged(() -> step_empic!(state, species, T(0.01)), state, species)
    rejects_unchanged(() -> init_empic!(state, species), state, species)
    species[end].m = saved
    old = state.E
    state.E = (state.g.kfull[1], state.E[2], state.E[3])
    metadata = copy(state.g.kfull[1])
    rejects_unchanged(() -> step_empic!(state, species, T(0.01)), state, species)
    @test state.g.kfull[1] == metadata
    state.E = old
    @test snapshot(state, species) == before
    original_grid = state.g
    state.g = FourierGrid(state.g.n, (T(2),))
    rejects_unchanged(() -> step_empic!(state, species, T(0.01)), state, species)
    state.g = original_grid
    # Zero weights isolate original q,m priming/kicks from self-fields.
    extreme = ParticleSet{1,T}(1; q = floatmax(T), m = floatmin(T))
    extreme.weight[1] = zero(T)
    extreme.x[1][1] = T(0.25)
    range_state = EMPIC(g, [extreme])
    init_empic!(range_state, [extreme])
    fill!(range_state.E[1], floatmin(T))
    dt = 2floatmin(T)
    step_empic!(range_state, [extreme], dt)
    @test extreme.v[1][1] == floatmax(T) * (dt / 2)
    @test all(isfinite, extreme.v[1])
    # A neutral population can have unrepresentable number-density scratch
    # while its original q-weighted physical source is exactly zero.
    neutral = ParticleSet{1,T}(1; q = 0)
    neutral.x[1][1], neutral.v[1][1] = T(0.25), T(0.1)
    neutral.weight[1] = floatmax(T)
    neutral_state = EMPIC(g, [neutral]; shape = NGP())
    init_empic!(neutral_state, [neutral])
    step_empic!(neutral_state, [neutral], T(0.01))
    @test any(isinf, neutral_state.ne)
    @test all(iszero, neutral_state.rho_np1)
    @test all(a -> all(iszero, a), neutral_state.J)
end

@testset "EM collection checkpoint/archive fast phase and source detachment" begin
    T = Float64
    state, species = fixture(T, 2; n_sub = 3)
    init_empic!(state, species)
    step_empic!(state, species, T(0.03))
    mktempdir() do dir
        path = joinpath(dir, "em.chk")
        save_checkpoint(path, state, species)
        # Collection and legacy files must reject the opposite destination
        # through public IO, before changing either physical state.
        legacy = EMPIC(FourierGrid(state.g.n, state.g.L), 0)
        electrons = ParticleSet{2,T}(0; q = -one(T))
        legacy_path = joinpath(dir, "legacy.chk")
        save_checkpoint(legacy_path, legacy, electrons)
        legacy_before = deepcopy(H._checkpoint_state(legacy, electrons))
        rejects_unchanged(state, species) do
            load_checkpoint!(state, species, legacy_path)
        end
        @test_throws ArgumentError load_checkpoint!(legacy, electrons, path)
        @test H._checkpoint_state(legacy, electrons) == legacy_before
        destination = [ParticleSet{2,T}(0) for _ = 1:4]
        mobile = Bool[true, true, false, true]
        restored = EMPIC(FourierGrid(state.g.n, state.g.L), destination; mobile, c = T(2))
        # Extra field entries in a file are ignored by the restore.
        saved = deserialize(path)
        edited = merge((metadata = :extra, B = saved.fields.B), saved.fields)
        edited_path = joinpath(dir, "edited.chk")
        serialize(edited_path, merge(saved, (fields = edited,)))
        load_checkpoint!(restored, destination, edited_path)
        @test physical(restored, destination) == physical(state, species)
        for (dt, ns) in ((T(0.02), 2), (zero(T), 4))
            state.n_sub = restored.n_sub = ns
            step_empic!(state, species, dt)
            step_empic!(restored, destination, dt)
            @test physical(restored, destination) == physical(state, species)
            @test clock(restored) == clock(state)
        end
        archive = joinpath(dir, "em.run")
        archive_run(archive, state, species; rng_seed = 19)
        archived = load_archive(archive).state
        H._restore_checkpoint_state!(restored, destination, archived)
        @test physical(restored, destination) == physical(state, species)
        malformed = merge(deepcopy(archived), (last_sub_dt = zero(T),))
        aliased =
            merge(deepcopy(archived), (fields = merge(archived.fields, (B = archived.fields.E,)),))
        for bad in (malformed, aliased)
            rejects_unchanged(restored, destination) do
                H._restore_checkpoint_state!(restored, destination, bad)
            end
        end
        # All source fields are independent, but are permuted live arrays.
        # Detaching before the first copy preserves both incoming tuples.
        swapped = merge(
            deepcopy(archived),
            (fields = merge(archived.fields, (E = restored.B, B = restored.E)),),
        )
        expected_E, expected_B = deepcopy(restored.B), deepcopy(restored.E)
        H._restore_checkpoint_state!(restored, destination, swapped)
        @test restored.E == expected_E
        @test restored.B == expected_B
    end
end

@testset "EM collection strided destinations retain storage on restart" begin
    state, species = fixture(Float64, 1)
    init_empic!(state, species)
    step_empic!(state, species, 0.01)
    function strided(a)
        result = view(zeros(eltype(a), 2length(a) + 1), 2:2:2length(a))
        return copyto!(result, a)
    end
    views = [
        ParticleSet{1,Float64}(
            map(strided, ps.x),
            map(strided, ps.v),
            strided(ps.weight),
            strided(ps.id),
            strided(ps.tag),
            ps.q,
            ps.m,
        ) for ps in species
    ]
    mobile = Bool[true, true, false, true]
    restored = EMPIC(FourierGrid(state.g.n, state.g.L), views; mobile)
    identities = [ps.x[1] for ps in views]
    mktempdir() do dir
        path = joinpath(dir, "views.chk")
        save_checkpoint(path, state, species)
        load_checkpoint!(restored, views, path)
        @test all(ps.x[1] === a for (ps, a) in zip(views, identities))
        step_empic!(state, species, 0.02)
        step_empic!(restored, views, 0.02)
        @test physical(restored, views) == physical(state, species)
        # A short final population must be rejected before any leaf changes.
        payload = deepcopy(H._checkpoint_state(state, species))
        records = Any[payload.species...]
        r = records[end]
        shorten(a) = a[1:(end-1)]
        records[end] = merge(
            r,
            (
                x = map(shorten, r.x),
                v = map(shorten, r.v),
                weight = shorten(r.weight),
                id = shorten(r.id),
                tag = shorten(r.tag),
            ),
        )
        rejects_unchanged(restored, views) do
            H._restore_checkpoint_state!(restored, views, merge(payload, (species = records,)))
        end
    end
end
end # module
