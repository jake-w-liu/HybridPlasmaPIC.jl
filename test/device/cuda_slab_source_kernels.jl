# One physical NVIDIA device. Exercise the local source and restart
# kernels on several logical partitions, without an MPI communicator.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const SEED = 0x4789ab12345678cd
const KEY = (SEED % UInt32, UInt32(SEED >> 32))
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function launch!(kernel::F, n, args...) where {F}
    st = (; status = dev(zeros(Int64, 3)), stream = CUDA.stream())
    K._ch_enqueue!(st, "slab source", kernel, n, args...)
    CUDA.synchronize(st.stream)
    return Array(st.status)
end

# Use the tested host Philox primitive with explicit counter addresses.
# Assemble uniforms and all source laws independently of device code.
words(id, attempt, channel) =
    HybridPlasmaPIC._philox4x32_10((id % UInt32, UInt32(id >> 32), UInt32(attempt), channel), KEY)
integer(a, b) = (UInt64(a) << 32) | b
unit(a, b) = ldexp(Float64(integer(a, b) >> 11), -53)
function pos(id)
    a, b, _, _ = words(id, 1, 0x50414952)
    return unit(a, b)
end
function depth(id)
    a, b, _, _ = words(id, 0, 0x50484f54)
    return -log(ldexp(Float64(integer(a, b) >> 12) + 0.5, -52))
end
function recoil(id)
    for j = 0:1024
        a, b, _, _ = words(id, j, 0x5245434f)
        axis = 1 + Int(a % 4)
        axis == 4 && continue
        return ntuple(d -> d == axis ? (iseven(b) ? 1 : -1) : 0, 3)
    end
    error("Reference recoil sampler ran out of trials")
end

function cyclic_sources(T, capacity, count, shape, photo)
    # The last assigned ID is the largest representable UInt64.
    origin = typemax(UInt64) - UInt64(2capacity)
    tag = typemax(UInt32)
    upper = [2, 9, 16]
    bounds = dev(upper)
    id(i, s) = origin + UInt64(2i - 2 + s)
    function x(i)
        y = T(pos(photo ? UInt64(i) : id(i, 1)))
        return y == one(T) ? zero(T) : y
    end
    destination(i) = searchsortedfirst(upper, 1 + floor(Int, 16x(i))) - 1
    gathered = [Int[] for _ in upper]
    for r = 0:count-1
        slots = collect((r+1):count:capacity)
        n = length(slots)
        records = photo ? dev(fill((0.0, UInt64(0)), n)) : nothing
        if photo
            @test all(iszero, launch!(K._dcp_photo_lifetimes!, n, records, KEY, r, count))
            # GPU and host logarithms can differ on the last bit.
            actual = Array(records)
            @test last.(actual) == slots
            @test all(abs(first(a) - depth(i)) <= 4eps(depth(i)) for (i, a) in zip(slots, actual))
            # Run the actual shard constructor, including its empty and
            # singleton paths. CUDA bitonic sort needs a nonempty input.
            state =
                (; rank = r, size = count, status = dev(zeros(Int64, 3)), stream = CUDA.stream())
            policy = (; capacity, seed = SEED)
            stock = K._dcp_photo_stock(state, policy)
            records = stock.lifetimes
            @test Array(records) == sort(actual)
            configuration = (photoionization = policy,)
            owned = (; state..., configuration, photo_stock = stock)
            @test K._dcp_photo_native_stock(owned) === nothing
            if n > 0
                d, slot = first(Array(records))
                copyto!(records, 1, [(nextfloat(d), slot)], 1, 1)
                @test_throws "native neutral optical depths" K._dcp_photo_native_stock(owned)
                copyto!(records, 1, [(d, slot)], 1, 1)
                @test K._dcp_photo_native_stock(owned) === nothing
            end
            # Check the ordering against a separate host evaluation.
            sort!(slots; by = i -> (depth(i), i))
            @test last.(Array(records)) == slots
            receipt = dev(zeros(Int64, 6))
            opening = n ÷ 3
            @test all(iszero, launch!(K._dcp_photo_directions!, n, receipt, records, opening, KEY))
            totals(rows) = ntuple(d -> sum(i -> recoil(i)[d], rows; init = 0), 3)
            @test Tuple(Array(receipt)) == (totals(slots[opening+1:end])..., totals(slots)...)
        end
        targets = dev(fill(Int32(-1), n))
        actual = photo ? dev(zeros(Int64, n)) : nothing
        @test all(
            iszero,
            launch!(
                K._dcp_pair_targets!,
                n,
                targets,
                actual,
                bounds,
                origin,
                1,
                r,
                count,
                records,
                KEY,
                one(T),
                T(1 / 16),
                16,
                shape,
                Val(photo),
            ),
        )
        @test Array(targets) == destination.(slots)
        if photo
            @test Array(actual) == slots
        end
        for (i, t) in zip(slots, Array(targets))
            push!(gathered[t+1], i)
        end
    end
    @test sort(vcat(gathered...)) == 1:capacity
    for (r, slots) in pairs(gathered)
        n = length(slots)
        lower = r == 1 ? 1 : upper[r-1] + 1
        function emptyrows()
            a = ParticleSet{1,T}(n)
            return map(dev, (a.x..., a.v..., a.weight, a.id, a.tag))
        end
        left, right = emptyrows(), emptyrows()
        speeds = photo ? (T(0.5), T(0.125)) : (T(0.25), T(0.125), T(-0.125))
        @test all(
            iszero,
            launch!(
                K._dcp_pair_births!,
                n,
                left,
                right,
                (0, 0),
                dev(slots),
                origin,
                KEY,
                T(0.125),
                speeds,
                tag,
                lower,
                upper[r],
                one(T),
                T(1 / 16),
                16,
                shape,
                Val(photo),
            ),
        )
        # The same local replay runs before saving and before restoring.
        # A changed position or velocity still has the original ID and tag.
        policy = (; capacity, seed = SEED, tag, weight = T(0.125))
        source =
            photo ? (photoionization = (; policy..., speeds),) :
            (pair_supply = (; policy..., velocity = speeds),)
        configuration = (; L = (one(T),), source...)
        owner = (; status = dev(zeros(Int64, 3)), stream = CUDA.stream(), configuration)
        particles = map(enumerate((left, right))) do (s, a)
            q, m = s == 1 ? (-1.0, 1.0) : (1.0, 4.0)
            ParticleSet{1,T}((a[1],), a[2:4], a[5], a[6], a[7], T(q), T(m))
        end
        batch = (initial_max_id = origin, born = capacity, last_born = capacity)
        latest = photo ? [ones(UInt8, n) for _ = 1:2] : nothing
        verify() = K._dcp_replay_births(owner, particles, batch, latest)
        @test verify() === nothing
        if n > 0
            for a in (left[3], right[1])
                original = last(Array(a))
                changed = iszero(original) ? T(0.125) : nextfloat(original)
                copyto!(a, n, [changed], 1, 1)
                @test_throws "latest committed" verify()
                copyto!(a, n, [original], 1, 1)
                @test verify() === nothing
            end
        end
        keys = map(enumerate((left, right))) do (s, a)
            @test Array(a[1]) == x.(slots)
            @test Array(a[6]) == id.(slots, s)
            @test all(==(0.125), Array(a[5]))
            @test all(==(tag), Array(a[7]))
            for d = 1:3
                expected(i) = photo ? (s == 1 ? 0.5 : -0.125) * recoil(i)[d] : speeds[d]
                @test Array(a[d+1]) == expected.(slots)
            end
            accepted = copy(a[6])
            seal() = launch!(
                K._dcp_pair_sealed!,
                n,
                a[6],
                accepted,
                a[5],
                a[7],
                origin,
                capacity,
                T(0.125),
                tag,
                s,
            )
            @test all(iszero, seal())
            function replay()
                if photo
                    return launch!(
                        K._dcp_photo_birth_replay!,
                        n,
                        a,
                        dev(ones(UInt8, n)),
                        origin,
                        capacity,
                        s,
                        KEY,
                        one(T),
                        T(0.125),
                        speeds,
                        tag,
                    )
                end
                return launch!(
                    K._dcp_pair_birth_replay!,
                    n,
                    a,
                    origin,
                    capacity,
                    1,
                    s,
                    KEY,
                    one(T),
                    T(0.125),
                    speeds,
                    tag,
                )
            end
            @test all(iszero, replay())
            if n > 0
                copyto!(a[7], n, UInt32[0], 1, 1)
                @test seal() == [4, n, 0]
                @test replay() == [4, n, 2]
                copyto!(a[7], n, UInt32[tag], 1, 1)
            end
            mask = dev(zeros(Int32, n))
            @test all(iszero, launch!(K._dcp_pair_marks!, n, mask, a[6], origin, capacity, s))
            @test all(==(1), Array(mask))
            compact = dev(zeros(UInt64, n))
            if n > 0
                @test all(
                    iszero,
                    launch!(
                        K._dcp_pair_keys!,
                        n,
                        compact,
                        a[6],
                        mask,
                        accumulate(+, mask),
                        origin,
                        capacity,
                        s,
                    ),
                )
                @test Array(compact) ==
                      [(UInt64(slot) << 32) | UInt64(p) for (p, slot) in pairs(slots)]
                sort!(compact)
            end
            return compact
        end
        width = upper[r] - lower + 1
        for (s, a) in enumerate((left, right))
            rho = dev(zeros(T, width + (shape isa CIC ? 1 : 3)))
            other = s == 1 ? right : left
            @test all(
                iszero,
                launch!(
                    K._dcp_pair_charge!,
                    n,
                    rho,
                    a[1],
                    a[5],
                    a[6],
                    other[1],
                    keys[3-s],
                    origin,
                    capacity,
                    s,
                    s == 1 ? -one(T) : one(T),
                    one(T),
                    T(1 / 16),
                    16,
                    lower,
                    upper[r],
                    shape,
                ),
            )
            @test all(iszero, Array(rho))
        end
    end
    return sort([(i, x(i), destination(i)) for group in gathered for i in group])
end

@testset "Physical source kernels, $shape, photon=$photo, $T" for T in (Float64, Float32),
    shape in (CIC(), TSC()),
    photo in (false, true)

    for n in (1, 513)
        @test cyclic_sources(T, n, 2, shape, photo) == cyclic_sources(T, n, 5, shape, photo)
    end
end

function bath(T, indices, ids, step, species)
    local_ids = ids[indices]
    n = length(indices)
    initial = ntuple(c -> [T(mod(c * i, 13) - 6) / 8 for i in indices], 3)
    weight = T[isodd(i) ? 0.5 : i % 4 == 0 ? 0.0 : 0.25 for i in indices]
    w = dev(weight)
    v, names = map(dev, initial), dev(local_ids)
    transfer = dev(fill(ntuple(_ -> 0.0, 4), n))
    @test all(iszero, launch!(K._dcp_bath_id_values!, n, names, copy(names)))
    if n > 0
        wrong = copy(local_ids)
        wrong[end] ⊻= UInt64(1) << 32
        @test launch!(K._dcp_bath_id_values!, n, names, dev(wrong)) == [4, n, 0]
    end
    @test all(
        iszero,
        launch!(
            K._dcp_bath_kick!,
            n,
            v,
            names,
            w,
            T(2),
            0.75,
            0.125,
            KEY,
            UInt32(species) << 16,
            step,
            transfer,
        ),
    )
    result, receipts = map(Array, v), Array(transfer)
    worst = zeros(3)
    for p = 1:n
        id = local_ids[p]
        a, b = map(x -> Float64(x[p]), initial), map(x -> Float64(x[p]), result)
        for c = 1:3
            words = HybridPlasmaPIC._philox4x32_10(
                ((UInt32(species) << 16) | UInt32(c - 1), id % UInt32, UInt32(id >> 32), step),
                KEY,
            )
            u, phase = unit(words[1], words[2]), unit(words[3], words[4])
            # The chosen fixed sample contains no zero radius draw.
            iszero(u) && error("reference needs a second uniform")
            expected = 0.75 * a[c] + 0.125 * sqrt(-2log(u)) * cospi(2phase)
            worst[1] = max(worst[1], abs((iszero(weight[p]) ? a[c] : T(expected)) - b[c]))
        end
        Q = Rational{BigInt}
        work = Q(weight[p]) * (sum(abs2, Q.(b)) - sum(abs2, Q.(a)))
        impulse = 2 * Float64(weight[p]) .* (b .- a)
        worst[2] = max(worst[2], abs(Float64(work) - receipts[p][1]))
        worst[3] = max(worst[3], maximum(abs, impulse .- Base.tail(receipts[p])))
    end
    @test worst[1] <= 4eps()
    @test worst[2] <= 4eps()
    @test iszero(worst[3])
    return [(i, map(a -> a[p], result), receipts[p]) for (p, i) in pairs(indices)]
end

@testset "A moving marker keeps its 64-bit bath address ($T)" for T in (Float32, Float64)
    ids = UInt64[(UInt64(i) << 32) | 0x00000017 for i = 1:511]
    append!(ids, UInt64[1, typemax(UInt64)])
    for (step, species) in ((0x00000001, 1), (typemax(UInt32), 65535))
        original = bath(T, collect(eachindex(ids)), ids, step, species)
        moved = vcat([bath(T, collect(r:5:length(ids)), ids, step, species) for r = 1:5]...)
        @test sort(moved; by = first) == original
    end
end

# A physically resident local slab, with no communicator or transport.
# Both original populations live on this slab. No product has yet been
# issued, so shifting the global maximum up still passes all ID kernels.
function source_slab(shape, photo, initial; T = Float64, velocity_bath = nothing)
    seed = 0x9876543210abcdef
    settings = (; capacity = 17, seed, weight = 1 / 8, tag = UInt32(9))
    rate = photo || velocity_bath !== nothing ? nothing : (; settings..., rate = 1.0)
    reaction =
        photo ? (; settings..., hazard = 1.0, photon_energy = 1.0, binding_energy = 1.0) : nothing
    seeds = [ParticleSet{1,T}(initial; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for (i, ps) in pairs(seeds)
        fill!(ps.weight, 1.0)
        fill!(ps.x[1], 1 / 8)
        for j in eachindex(ps.id)
            ps.id[j] = 2(j - 1) + i
        end
    end
    migration = shape isa CIC ? :neighbor : :arbitrary
    configuration = K._dcp_seed_config(
        (16,),
        (one(T),),
        seeds,
        0.5,
        0.0,
        2,
        migration,
        shape,
        velocity_bath,
        rate,
        reaction,
    )
    phase = (
        initial_counts = (initial, initial),
        initial_max_id = UInt64(2initial),
        born = 0,
        last_born = 0,
        last_opening = zero(T),
    )
    layout = [8, 16]
    slab = K._dcp_slab(layout, 0, 2)
    status = K._CHStatus(undef, 3)
    stream = CUDA.stream()
    stock = K._dcp_photo_stock(
        (; rank = 0, size = 2, stream, status),
        K._ces_photo_config(configuration),
    )
    species = K._cye_restore_particles(T, seeds)
    cfg = K._ces_bath(configuration)
    bath = cfg === nothing ? nothing : K._ces_zero_bath(zero(UInt64))
    supply = cfg === nothing ? phase : nothing
    fields = K._dcp_fields(T, 8)
    foreach(a -> fill!(a, 0.0), K._ces_arrays(fields))
    return (;
        rank = 0,
        size = 2,
        configuration,
        layout,
        slab,
        status,
        stream,
        species,
        population_owners = Tuple(species),
        fields,
        context = CUDA.context(),
        device = CUDA.device(),
        owners = K._ch_device_vector(layout),
        binding = map(K._cx_binding, species),
        candidate = K._dcp_fields(T, 8),
        motion = [K._dcp_motion(initial, K._dcp_is_arbitrary(configuration), T) for _ in species],
        recycled = [K._dcp_particles(initial, ps.q, ps.m) for ps in species],
        scratch = K._cx_array(T, (8,)),
        charge_halo = K._cx_array(T, (8 + K._dcp_charge_halo_width(shape),)),
        bath,
        bath_binding = bath,
        bath_rows = cfg === nothing ? nothing : K._dcp_bath_bind(species, nothing, cfg),
        pair_supply = supply,
        accepted_pair = supply,
        pair_rows = supply === nothing ? nothing : K._dcp_bath_bind(species, nothing, nothing),
        photo_stock = stock,
        initialized = true,
        step = 0,
        time = zero(T),
        last_dt = zero(T),
    )
end

@testset "A slab keeps its accepted bath epoch and transfers ($T)" for T in (Float64, Float32),
    shape in (CIC(), TSC()),
    initial in (0, 1)

    settings = (frequency = (1.0, 0.0), temperature = 1.0, seed = 7)
    st = source_slab(shape, false, initial; T, velocity_bath = settings)
    @test K._dcp_ready(st) === nothing
    b = st.bath
    changed = (; b..., epoch = one(UInt64))
    @test_throws "bath receipt changed" K._dcp_ready((; st..., bath = changed))
    accepted = (; st..., bath = changed, bath_binding = changed)
    @test K._dcp_ready(accepted) === nothing
    advanced = (; st..., step = 1, time = T(0.5), last_dt = T(0.5))
    for edited in (
        (; b..., last_work = 99.0, total_work = 99.0),
        (; b..., last_momentum = (1.0, 0.0, 0.0), total_momentum = (1.0, 0.0, 0.0)),
    )
        @test K._ces_bath_phase(advanced, edited, advanced.step) === nothing
        @test_throws "bath receipt changed" K._dcp_ready((; advanced..., bath = edited))
    end
    @test K._dcp_ready(advanced) === nothing
end

@testset "Slab optical records before the first draw ($T)" for T in (Float64, Float32),
    shape in (CIC(), TSC())

    st = source_slab(shape, true, 1; T)
    cfg = st.configuration.photoionization
    stock = st.photo_stock
    original = Array(stock.lifetimes)
    counts() = K._ces_photo_counts(st, stock, cfg, zero(T), T(0.5))
    before = counts()
    @test K._dcp_ready(st) === nothing
    # An ordered edit can introduce an early birth without changing the
    # opening prefix. Other edits preserve the native depths themselves.
    early = copy(original)
    i = findfirst(r -> first(r) > 0.5, early)
    early[i] = (0.5, last(early[i]))
    @test issorted(early)
    repeated = copy(original)
    repeated[1] = repeated[2]
    n = cfg.capacity + 2
    all_slots = dev(fill((0.0, zero(UInt64)), n))
    key = K._ces_photo_key(cfg)
    @test all(iszero, launch!(K._dcp_photo_lifetimes!, n, all_slots, key, 0, 1))
    function other(i)
        changed = copy(original)
        changed[1] = Array(all_slots)[i]
        return sort!(changed)
    end
    for changed in (early, repeated, reverse(original), other(2), other(n))
        copyto!(stock.lifetimes, changed)
        if changed === early
            @test counts() == (before[1], before[2] + 1)
        end
        @test_throws "native neutral optical depths" K._dcp_ready(st)
        copyto!(stock.lifetimes, original)
        @test K._dcp_ready(st) === nothing
        @test counts() == before
    end
end

@testset "Accepted origin before slab growth ($T)" for T in (Float64, Float32),
    shape in (CIC(), TSC()),
    photo in (false, true),
    initial in (0, 1)

    st = source_slab(shape, photo, initial; T)
    @test K._dcp_ready(st) === nothing
    original = first(st.species)
    clone = first(K._dcp_recycle(st.species))
    @test clone !== original && K._cx_binding(clone) === K._cx_binding(original)
    st.species[1] = clone
    @test_throws "population owner changed" K._dcp_ready(st)
    st.species[1] = original
    p = st.pair_supply
    for modified in (
        (; p..., initial_max_id = p.initial_max_id + one(UInt64)),
        (; p..., initial_counts = (initial + 1, initial)),
    )
        @test_throws "accepted source phase" K._dcp_ready((; st..., pair_supply = modified))
    end
    @test K._dcp_ready(st) === nothing
    @test all(i -> Array(st.species[i].id) == collect(i:2:2initial), 1:2)
end

@testset "Float32 source accepts only representable bath endpoints" begin
    v = ntuple(_ -> dev(Float32[floatmin(Float32)]), 3)
    transfer = dev([(0.0, 0.0, 0.0, 0.0)])
    status = launch!(
        K._dcp_bath_kick!,
        1,
        v,
        dev(UInt64[1]),
        dev(Float32[1]),
        1.0f0,
        0.5,
        0.0,
        KEY,
        UInt32(1) << 16,
        UInt32(1),
        transfer,
    )
    @test status == [4, 1, 0]
    @test all(a -> only(Array(a)) == floatmin(Float32), v)
end
