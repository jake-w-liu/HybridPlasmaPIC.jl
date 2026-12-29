# Exercise the host readers and actual MPI routing with two or five source shards and
# three readers. No CUDA kernel or device transfer runs here.
function slab_sources(comm, base)
    @testset "Pair and neutral checkpoint routing, schema $schema" for schema in Iterators.flatten((
        13:20,
        29:36,
    ))
        slab_source_case(comm, base, schema)
    end
end

function slab_source_case(comm, base, schema)
    T = schema <= 20 ? Float64 : Float32
    family = T === Float32 ? schema - 16 : schema
    photo = family >= 17
    shape = mod(schema - 1, 4) < 2 ? CIC() : TSC()
    migration = isodd(schema) ? :neighbor : :arbitrary
    rank, readers = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    old = isodd(schema) ? [5, 16] : [2, 6, 8, 12, 16]
    target = [2, 9, 16]
    clock = (initialized = true, time = one(T), step = 2, last_dt = T(0.5))
    # Give each shard an uneven share of the neutral stock. The final legal product
    # ID is typemax(UInt64), so even one more reserved ID would overflow.
    capacity = 17
    origin = typemax(UInt64) - UInt64(2capacity)
    seed = 0x9876543210abcdef
    key = (seed % UInt32, UInt32(seed >> 32))
    depths = [E._ces_photo_optical_depth(UInt64(i), key) for i = 1:capacity]
    # Close exactly on the middle optical depth. Its two products must be included.
    hazard = sort(depths)[cld(capacity, 2)]
    settings = (; capacity, seed, weight = 1 / 8, tag = UInt32(9))
    rate = photo ? nothing : (; settings..., rate = Float64(capacity))
    reaction = (; settings..., hazard, photon_energy = 1.0, binding_energy = 1.0)
    seeds = [ParticleSet{1,T}(0; q, m) for (q, m) in ((-1, 1), (1, 4))]
    configure(nranks) = E._dcp_seed_config(
        (16,),
        (one(T),),
        seeds,
        clock.last_dt,
        0.0,
        nranks,
        migration,
        shape,
        nothing,
        rate,
        photo ? reaction : nothing,
    )
    configuration = configure(length(old))
    expired(i, t) = photo ? depths[i] <= hazard * t : i <= capacity * t
    issued = filter(i -> expired(i, clock.time), 1:capacity)
    opening = clock.time - clock.last_dt
    source = (
        initial_counts = (1, 1),
        initial_max_id = origin,
        born = length(issued),
        last_born = count(i -> !expired(i, opening), issued),
        last_opening = opening,
    )
    with_source(s) = photo ? (; clock..., photoionization = s) : (; clock..., pair_supply = s)
    phase = with_source(source)
    records(r, n) = sort([(depths[i], UInt64(i)) for i = (r+1):n:capacity])

    # The initial pair and all products are stationary. At the binding threshold there
    # is no recoil. In a unit box the PAIR counter's uniform draw is the position.
    identifier(slot, s) = origin - UInt64(2) + UInt64(2slot + s)
    function position(slot)
        iszero(slot) && return T(1 / 32)
        id = photo ? UInt64(slot) : identifier(slot, 1)
        words = H._philox4x32_10((id % UInt32, UInt32(id >> 32), 0x00000001, 0x50414952), key)
        x = T(H._counter_unit((UInt64(words[1]) << 32) | UInt64(words[2]), Float64))
        return x == one(T) ? zero(T) : x
    end
    function populations(owned)
        indices = filter(i -> owned[1] <= 1 + floor(Int, 16position(i)) <= owned[2], [0; issued])
        return map(1:2) do s
            ps = ParticleSet{1,T}(length(indices); q = seeds[s].q, m = seeds[s].m)
            for (p, i) in enumerate(indices)
                ps.x[1][p] = position(i)
                ps.id[p] = identifier(i, s)
                ps.weight[p] = iszero(i) ? 1.0 : settings.weight
                ps.tag[p] = iszero(i) ? UInt32(0) : settings.tag
            end
            H._checkpoint_particle_state(ps)
        end
    end

    written = E._dcp_stage(comm, "source test generation") do
        rank == 0 || return nothing
        slab_shards(base, configuration, schema, phase, old) do r, owned
            n = owned[2] - owned[1] + 1
            fields = (rho = zeros(T, n), Ex = zeros(T, n))
            row = (; fields, species = populations(owned), transfer = (0, 0))
            migration === :arbitrary && (row = (; row..., winding = (0.0, 0.0)))
            photo ? (; row..., optical_stock = records(r, length(old))) : row
        end
    end
    manifest = MPI.bcast(written, 0, comm)
    expected = records(rank, readers)
    stock = photo ? (lifetimes = expected,) : nothing
    reader = HostReader(comm, configure(readers), target; photo_stock = stock)
    saved = E._dcp_manifest(manifest, reader; repartition = true)
    @test saved == old
    state = E._dcp_remapped_state(reader, base, manifest, saved)
    owned = (rank == 0 ? 1 : target[rank] + 1, target[rank+1])
    @test eltype(state.fields.Ex) === eltype(state.fields.rho) === T
    @test all(p -> eltype(p.weight) === T && eltype(only(p.x)) === T, state.species)
    @test isequal(slab_rows.(state.species), slab_rows.(populations(owned)))
    validate(rows) = E._dcp_pair_checkpoint_global(reader, rows, source; admitted_ids = false)
    @test validate(state.species) === nothing
    damaged = deepcopy(state.species)
    # Alter one product on its physical owner. Other ranks must also reject the load.
    p = findfirst(==(identifier(first(issued), 1)), damaged[1].id)
    p === nothing || (damaged[1].tag[p] ⊻= UInt32(1))
    message = p === nothing ? "failed on another rank" : "restored pair metadata differs"
    @test_throws message validate(damaged)

    invalid(s) =
        E._dcp_manifest((; manifest..., phase = with_source(s)), reader; repartition = true)
    too_high = (; source..., initial_max_id = origin + one(UInt64))
    @test_throws "exceeds its UInt64 ID namespace" invalid(too_high)
    @test_throws "latest pair batch differs" invalid((; source..., last_opening = zero(T)))
    photo || return
    @test isequal(state.optical_stock, expected)
    policy = configuration.photoionization
    @test E._dcp_photo_check_shard(state.optical_stock, policy, rank, readers) === nothing
    if family == 17
        # Each of the three cyclic owners has at most six neutral records.
        # Three earlier intervals could have admitted eighteen reactions,
        # but all seventeen are due in the first one.
        function history(hazard, birth_limit)
            restricted = (; policy..., hazard, birth_limit)
            cfg = (; reader.configuration..., photoionization = restricted)
            check = HostReader(comm, cfg, target; photo_stock = stock)
            pair = (; source..., born = capacity, last_born = 0, last_opening = T(1.5))
            at_four = (; phase..., step = 4, time = T(2), photoionization = pair)
            E._dcp_checkpoint_phase(at_four, check)
            E._dcp_photo_history(check, at_four, state.optical_stock)
        end
        @test maximum(depths) < 512.0
        expected_error = rank == 0 ? "earlier photoionization" : "failed on another rank"
        @test_throws expected_error history(1024.0, 6)
        # Spread the same stock over the first two intervals and retry.
        slow = maximum(depths)
        first_count = count(<=(slow / 2), depths)
        peak = max(first_count, capacity - first_count)
        @test peak < capacity
        @test history(slow, peak) === nothing
    end
    @test_throws "invalid native optical record" E._dcp_photo_check_shard(
        reverse(expected),
        policy,
        rank,
        readers,
    )
    masks(rows) = E._dcp_photo_issued(reader, rows, source, state.optical_stock, clock.time)
    latest = masks(state.species)
    for (s, ps) in enumerate(state.species)
        recent = [identifier(i, s) for i in issued if !expired(i, opening)]
        @test latest[s] == UInt8[(id in recent) for id in ps.id]
    end
    # An unused ordinal preserves the ID count and passes metadata checks, but its
    # neutral owner must reject the unexpired product when answering the MPI request.
    unused = first(setdiff(1:capacity, issued))
    wrong = deepcopy(state.species)
    p === nothing || (wrong[1].id[p] = identifier(unused, 1))
    @test validate(wrong) === nothing
    local_error = rank == mod(unused - 1, readers)
    reason = local_error ? "product from an unspent neutral" : "failed on another rank"
    @test_throws reason masks(wrong)
end
