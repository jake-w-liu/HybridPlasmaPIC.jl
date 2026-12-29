using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICCUDAExt)

# The reader only needs host geometry and the MPI communicator. Keep the
# production collective failure protocol, without constructing a GPU stepper.
struct HostReader{C,S}
    comm::MPI.Comm
    rank::Int
    size::Int
    configuration::C
    layout::Vector{Int}
    slab::E._DCPSlab
    photo_stock::S
end

function HostReader(comm, configuration, layout; photo_stock = nothing)
    rank, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    slab = E._dcp_slab(layout, rank, ranks)
    return HostReader(comm, rank, ranks, configuration, layout, slab, photo_stock)
end

E._dcp_stage(f, reader::HostReader, label) = E._dcp_stage(f, reader.comm, label)

# Generate complete, individually checksummed rank files in the saved order.
function slab_shards(make_shard, base, configuration, schema, phase, layout)
    directory = mktempdir(base; prefix = "cuda-slab-es-", cleanup = false)
    generation = basename(directory)
    sha256 = UInt8[]
    for rank = 0:(length(layout)-1)
        owned = (rank == 0 ? 1 : layout[rank] + 1, layout[rank+1])
        record = make_shard(rank, owned)
        shard = (;
            integrator = :cuda_mpi_slab_es_d1,
            schema,
            configuration,
            rank,
            owned,
            phase,
            fields = record.fields,
            species = record.species,
            transfer = record.transfer,
            device_uuid = "writer $rank",
        )
        for key in (:winding, :optical_stock)
            haskey(record, key) && (shard = merge(shard, NamedTuple{(key,)}((record[key],))))
        end
        path = joinpath(directory, "rank-$rank.jls")
        serialize(path, shard)
        append!(sha256, open(H.SHA.sha256, path, "r"))
    end
    integrator = :cuda_mpi_slab_es_manifest
    manifest = (; integrator, schema, configuration, phase, generation, sha256)
    return schema <= 4 ? manifest : (; manifest..., layout)
end

# Each cell is half a length unit wide. One species occupies every left
# boundary, the other has interior particles and at least one empty slab.
function slab_population(T, cells, s)
    occupied = filter(c -> s == 1 || c in (4, 5, 13), cells)
    q, m = s == 1 ? (-1.0, 2.0) : (2.0, 3.0)
    p = ParticleSet{1,T}(length(occupied); q, m)
    for (i, c) in enumerate(occupied)
        p.x[1][i] = (c - 1) / 2 + (s - 1) * 3 / 8
        p.v[1][i], p.v[2][i], p.v[3][i] = c / 8, -s * c / 4, isodd(c) ? -0.0 : s / 16
        p.weight[i] = (c - 1) * s / 2
        # A Float64 round trip would destroy the low bit of the first species' IDs.
        p.id[i] = (one(UInt64) << 53) + UInt64(2c + s)
        p.tag[i] = typemax(UInt32) - UInt32(2c + s)
    end
    return p
end

function slab_rows(p)
    order = sortperm(p.id)
    columns = (p.x..., p.v..., p.weight, p.id, p.tag)
    return (p.q, p.m, map(column -> column[order], columns))
end

function slab_restart(comm, base, schema)
    T = schema <= 20 ? Float64 : Float32
    family = T === Float32 ? schema - 16 : schema
    # Two shards leave one reader idle. Five require a partial second round.
    # With three saved shards only the cut points change.
    saved = if schema <= 4
        isodd(schema) ? [7, 15] : [3, 6, 9, 12, 15]
    else
        ([7, 10, 15], [6, 15], [2, 5, 7, 11, 15])[mod1(family - 4, 3)]
    end
    arbitrary = iseven(schema)
    migration = arbitrary ? :arbitrary : :neighbor
    shape = mod1(schema, 4) <= 2 ? CIC() : TSC()
    phase = (initialized = true, time = T(0.25), step = 2, last_dt = T(0.125))
    bath = nothing
    if family >= 9
        bath = (frequency = (0.5, 0.0), temperature = 1.0, seed = 7)
        ledger = (
            epoch = UInt64(3),
            previous_work = 2.0,
            last_work = -0.5,
            total_work = 1.5,
            previous_momentum = (1.0, -2.0, 0.25),
            last_momentum = (-0.5, 3.0, 0.125),
            total_momentum = (0.5, 1.0, 0.375),
        )
        phase = (; phase..., bath = ledger)
    end
    seeds = [slab_population(T, 1:15, s) for s = 1:2]
    cfg = E._dcp_seed_config(
        (15,),
        (T(7.5),),
        seeds,
        phase.last_dt,
        0.0,
        length(saved),
        migration,
        shape,
        bath,
    )
    reader = HostReader(comm, (; cfg..., ranks = 3), [3, 8, 15])
    winding = (1.5, -0.25)
    function fixture(fault = nothing)
        # A corrupt generation must leave the clean retry manifest intact
        # on the writer and on the ranks that only receive the broadcast.
        written = E._dcp_stage(reader, "write saved slabs") do
            reader.rank == 0 || return nothing
            slab_shards(base, cfg, schema, phase, saved) do rank, owned
                cells = owned[1]:owned[2]
                fields = (rho = T.(cells) ./ 4, Ex = -T.(cells) ./ 8)
                species =
                    [H._checkpoint_particle_state(slab_population(T, cells, s)) for s = 1:2]
                if fault === :ownership && rank == 3
                    species[1].x[1][1] = 0.0
                end
                fault === :no_active_weight && fill!(species[1].weight, 0.0)
                record = (; fields, species, transfer = (rank + 1, rank + 1))
                arbitrary || return record
                receipt = fault === :winding && rank == 3 ? reverse(winding) : winding
                return (; record..., winding = receipt)
            end
        end
        return MPI.bcast(written, 0, comm)
    end
    manifest = fixture()
    layout = E._dcp_manifest(manifest, reader; repartition = true)
    @test layout == saved
    remap(m) = E._dcp_remapped_state(reader, base, m, layout)
    if schema == 4
        # Reader 1 sees shard 3 only in round two, after accepting data in round one.
        peer = "failed on another rank"
        checksum = copy(manifest.sha256)
        checksum[3*32+1] = ~checksum[3*32+1]
        for (bad, message) in (
            ((; manifest..., sha256 = checksum), "checksum differs"),
            (fixture(:ownership), "outside its saved slab"),
            (fixture(:winding), "winding receipts differ"),
        )
            expected = reader.rank == 1 ? message : peer
            @test_throws expected remap(bad)
        end
    end
    state = remap(manifest)
    cells = (1:3, 4:8, 9:15)[reader.rank+1]
    @test state.fields.rho isa Vector{T}
    @test state.fields.Ex isa Vector{T}
    @test state.fields.rho == cells ./ 4
    @test state.fields.Ex == cells ./ -8
    @test state.transfer == (0, 0)
    @test isequal(state.winding, arbitrary ? winding : nothing)
    @test length(state.species) == 2
    for s = 1:2
        row = state.species[s]
        @test all(x -> eltype(x) === T, (row.x..., row.v..., row.weight))
        @test isequal(slab_rows(state.species[s]), slab_rows(slab_population(T, cells, s)))
    end
    if bath !== nothing
        ids = [copy(p.id) for p in state.species]
        @test E._dcp_bath_require_ids(comm, ids) === nothing
        @test E._dcp_bath_check_weight(reader, state.species, phase.bath) === nothing
        if family == 9
            # The second population still has positive weights, but its
            # bath frequency is zero. No rank can have made this transfer.
            empty = remap(fixture(:no_active_weight))
            @test_throws "without active weight" E._dcp_bath_check_weight(
                reader,
                empty.species,
                phase.bath,
            )
            zero_bath = E._ces_zero_bath(phase.bath.epoch)
            @test E._dcp_bath_check_weight(reader, empty.species, zero_bath) === nothing
            # Just one positive active marker on another rank suffices.
            reader.rank == 2 && (empty.species[1].weight[1] = 1.0)
            @test E._dcp_bath_check_weight(reader, empty.species, phase.bath) === nothing
            # Copy a zero-weight marker's ID from rank 0 to rank 2.
            id = first(seeds[1].id)
            reader.rank == 2 && (ids[1][1] = id)
            owner = Int(mod(H._mix64(id), UInt64(reader.size)))
            expected =
                reader.rank == owner ? "globally unique particle IDs" : "failed on another rank"
            @test_throws expected E._dcp_bath_require_ids(comm, ids)
            ledger = (; phase.bath..., total_work = 0.0)
            bad = (; manifest..., phase = (; phase..., bath = ledger))
            @test_throws "work history differs" E._dcp_manifest(bad, reader; repartition = true)
        end
    end
end

include("cuda_slab_sources.jl")
H.ensure_mpi_initialized!()
@testset failfast = true "Slab restart with three MPI readers" begin
    @test MPI.Comm_size(MPI.COMM_WORLD) == 3
    # Equal numerical values with mismatched types must fail collectively
    # before ranks select unlike MPI datatypes or physical packet strides.
    comm = MPI.COMM_WORLD
    T = MPI.Comm_rank(comm) == 1 ? Float32 : Float64
    reason = T === Float32 ? "ranks disagree on precision" : "failed on another rank"
    @test_throws reason E._dcp_agree(comm, "precision", (dt = one(T),))
    @test E._dcp_agree(comm, "precision", (dt = 1.0f0,)) === (dt = 1.0f0,)
    @testset "Schema $schema preserves cell and particle data" for schema in
                                                                   Iterators.flatten((1:12, 21:28))
        slab_restart(MPI.COMM_WORLD, only(ARGS), schema)
    end
    slab_sources(MPI.COMM_WORLD, only(ARGS))
end
