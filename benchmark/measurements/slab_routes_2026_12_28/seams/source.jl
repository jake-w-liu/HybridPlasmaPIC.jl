using HybridPlasmaPIC, Test
import CUDA
const H = HybridPlasmaPIC
const K = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
@assert VERSION == v"1.13.5"
@assert CUDA.functional()
CUDA.allowscalar(false)
println("Julia ", VERSION, " CUDA ", pkgversion(CUDA), " GPU ", CUDA.name(CUDA.device()))
flush(stdout)
function source_slab(shape, photo, initial)
    seed = 0x9876543210abcdef
    settings = (; capacity = 17, seed, weight = 1 / 8, tag = UInt32(9))
    rate = photo ? nothing : (; settings..., rate = 1.0)
    reaction =
        photo ? (; settings..., hazard = 1.0, photon_energy = 1.0, binding_energy = 1.0) : nothing
    seeds = [ParticleSet{1,Float64}(initial; q, m) for (q, m) in ((-1, 1), (1, 4))]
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
        (1.0,),
        seeds,
        0.5,
        0.0,
        2,
        migration,
        shape,
        nothing,
        rate,
        reaction,
    )
    phase = (
        initial_counts = (initial, initial),
        initial_max_id = UInt64(2initial),
        born = 0,
        last_born = 0,
        last_opening = 0.0,
    )
    layout = [8, 16]
    slab = K._dcp_slab(layout, 0, 2)
    status = K._CHStatus(undef, 3)
    stream = CUDA.stream()
    stock = K._dcp_photo_stock(
        (; rank = 0, size = 2, stream, status),
        K._ces_photo_config(configuration),
    )
    species = K._ch_restore_particles(seeds)
    fields = K._ces_fields(8)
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
        fields,
        context = CUDA.context(),
        device = CUDA.device(),
        owners = K._ch_device_vector(layout),
        binding = map(K._ch_binding, species),
        candidate = K._ces_fields(8),
        motion = [K._dcp_motion(initial, K._dcp_is_arbitrary(configuration)) for _ in species],
        recycled = [K._dcp_particles(initial, ps.q, ps.m) for ps in species],
        scratch = K._ch_float(8),
        charge_halo = K._ch_float(8 + K._dcp_charge_halo_width(shape)),
        bath = nothing,
        bath_rows = nothing,
        pair_supply = phase,
        accepted_pair = phase,
        pair_rows = K._dcp_bath_bind(species, nothing, nothing),
        photo_stock = stock,
        initialized = true,
        step = 0,
        time = 0.0,
        last_dt = 0.0,
    )
end


function newborn_slab(shape, photo)
    initial = source_slab(shape, photo, 1)
    seed = UInt64(0)
    while true
        key = (seed % UInt32, UInt32(seed >> 32))
        a, b, _, _ = H._philox4x32_10((0x00000001, 0x00000000, 0x00000001, 0x50414952), key)
        ((UInt64(a) << 32) | UInt64(b)) < (UInt64(1) << 63) && break
        seed += 1
    end
    source = (capacity = 1, seed = seed, weight = 1 / 8, tag = UInt32(9))
    rate = photo ? nothing : (; source..., rate = 2.0, velocity = (0.125, -0.25, 0.0))
    optical =
        photo ? (; source..., hazard = 1024.0, photon_energy = 1.625, binding_energy = 1.0) :
        nothing
    seeds = [ParticleSet{1,Float64}(0; q, m) for (q, m) in ((-1, 1), (1, 4))]
    migration = shape isa CIC ? :neighbor : :arbitrary
    cfg = K._dcp_seed_config(
        (16,),
        (1.0,),
        seeds,
        0.5,
        0.0,
        2,
        migration,
        shape,
        nothing,
        rate,
        optical,
    )
    reservoir = K._ces_growth_config(cfg)
    phase = (
        initial_counts = (0, 0),
        initial_max_id = UInt64(0),
        born = 1,
        last_born = 1,
        last_opening = 0.0,
    )
    stock = K._dcp_photo_stock(initial, K._ces_photo_config(cfg))
    st = (;
        initial...,
        configuration = cfg,
        pair_supply = phase,
        accepted_pair = phase,
        photo_stock = stock,
        step = 1,
        time = 0.5,
        last_dt = 0.5,
    )
    K._ch_launch!(
        st,
        "birth",
        K._dcp_pair_births!,
        1,
        K._ch_binding(st.species[1]),
        K._ch_binding(st.species[2]),
        (0, 0),
        K._ch_device_vector([1]),
        phase.initial_max_id,
        K._dcp_pair_key(seed),
        reservoir.weight,
        photo ? reservoir.speeds : reservoir.velocity,
        reservoir.tag,
        1,
        8,
        1.0,
        1 / 16,
        16,
        shape,
        Val(photo),
    )
    return st
end
function local_writer(st)
    K._dcp_ready(st)
    phase = K._dcp_phase(st)
    s = (
        integrator = :cuda_mpi_slab_es_d1,
        schema = K._dcp_layout_schema(st.configuration),
        configuration = st.configuration,
        rank = st.rank,
        owned = K._dcp_owned(st),
        phase = phase,
        fields = (rho = Array(st.fields.rho), Ex = Array(st.fields.Ex)),
        species = K._ch_host_particle.(st.species),
        transfer = (0, 0),
        device_uuid = string(CUDA.parent_uuid(st.device)),
    )
    K._dcp_is_arbitrary(st.configuration) && (s = (; s..., winding = (0.0, 0.0)))
    if !isnothing(st.photo_stock)
        s = (; s..., optical_stock = Array(st.photo_stock.lifetimes))
        @assert K._ces_photo_counts(
            st,
            st.photo_stock,
            st.configuration.photoionization,
            0.0,
            st.time,
        ) == (0, 1)
    end
    K._dcp_checkpoint_phase(phase, st)
    K._dcp_shard(s, st, phase)
    isnothing(st.photo_stock) || K._dcp_photo_native_stock(st)
    latest = isnothing(st.photo_stock) ? nothing : [UInt8[1], UInt8[1]]
    K._dcp_replay_births(st, st.species, st.pair_supply, latest)
    return nothing
end
function local_reader(st)
    p = st.pair_supply
    isnothing(st.photo_stock) && return K._dcp_pair_replay(st, st.species, p)
    cfg = st.configuration.photoionization
    for (s, ps) in enumerate(st.species)
        K._ch_launch!(
            st,
            "latest committed reaction product replay",
            K._dcp_photo_birth_replay!,
            length(ps.id),
            K._ch_binding(ps),
            K._ch_device_vector(UInt8[1]),
            p.initial_max_id,
            cfg.capacity,
            s,
            K._ces_photo_key(cfg),
            1.0,
            cfg.weight,
            cfg.speeds,
            cfg.tag,
        )
    end
end
function check_edit(f, st)
    try
        f(st)
        return "accepted"
    catch err
        return sprint(showerror, err)
    end
end
for shape in (CIC(), TSC()), photo in (false, true)
    st = newborn_slab(shape, photo)
    @assert isnothing(local_writer(st)) && isnothing(local_reader(st))
    for column in (st.species[1].v[2], st.species[2].x[1])
        before = Array(column)
        copyto!(column, map(x -> iszero(x) ? 1 / 8 : nextfloat(x), before))
        writer = check_edit(local_writer, st)
        reader = check_edit(local_reader, st)
        @assert writer == reader && occursin("rejected category 4", writer)
        println((; shape, photo, before, writer, reader))
        copyto!(column, before)
        @assert isnothing(local_writer(st)) && isnothing(local_reader(st))
    end
    if photo
        depth, id = only(Array(st.photo_stock.lifetimes))
        original = K._dcp_photo_stock(st, st.configuration.photoionization)
        copyto!(st.photo_stock.lifetimes, [(nextfloat(depth), id)])
        function check_depth(s)
            K._ch_launch!(
                s,
                "optical stock replay",
                K._ces_photo_check_lifetimes!,
                1,
                original.lifetimes,
                s.photo_stock.lifetimes,
            )
        end
        writer = check_edit(local_writer, st)
        reader = check_edit(check_depth, st)
        @assert occursin("rejected category 4", writer) && occursin("rejected category 4", reader)
        println((; shape, photo, depth, writer, reader))
    end
end
println("Max RSS ", Sys.maxrss())
