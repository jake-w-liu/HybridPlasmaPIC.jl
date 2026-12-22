# Run in a fresh process with CUDA loaded. No device, MPI rank or communicator
# is used. Exercise host layout, ownership and checkpoint decoding here.
module CUDAMPIElectrostaticHostTests
using Test
using HybridPlasmaPIC
import CUDA
import Random
import Serialization

@testset "GPU-aware MPI distinguishes CUDA storage from views" begin
    direct = HybridPlasmaPIC._mpi_direct_device_array
    cuda = GPUAwareMPIStatus(true, true, false, :test, "CUDA capability")
    rocm = GPUAwareMPIStatus(true, false, true, :test, "ROCm capability")
    @test direct(CUDA.CuArray{Float32,2}, cuda)
    @test !direct(CUDA.CuArray{Float32,2}, rocm)
    @test !direct(SubArray{Float32,2,<:CUDA.CuArray}, cuda)
end

# Independent oracle: recompute every prefix from scratch for each candidate cut.
function oracle_layout(counts, P, w)
    n = length(counts)
    T = sum(Int128, counts; init = Int128(0))
    iszero(T) && return ([(r + 1) * n ÷ P for r = 0:(P-1)], false)
    cuts = Int[]
    previous = 0
    clamped = false
    for k = 1:(P-1)
        c = findfirst(j -> Int128(P) * sum(Int128, counts[1:j]; init = Int128(0)) >= k * T, 1:n)
        cut = min(max(c, previous + w), n - (P - k) * w)
        clamped |= cut != c
        push!(cuts, cut)
        previous = cut
    end
    push!(cuts, n)
    return cuts, clamped
end

oracle_owner(layout, cell) = count(<(cell), layout)

function oracle_loads(counts, layout)
    lower = 1
    return map(layout) do upper
        load = sum(counts[lower:upper])
        lower = upper + 1
        load
    end
end

@testset "CUDA slab legacy manifest and rank-shard migration on host" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    phase = (initialized = true, time = 0.25, step = 2, last_dt = 0.125)
    for (schema, shape, migration) in (
        (1, CIC(), :neighbor),
        (2, CIC(), :arbitrary),
        (3, TSC(), :neighbor),
        (4, TSC(), :arbitrary),
    )
        ps = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
        ps.weight[1] = 1
        seed = ((10,), (10.0,), [ps], phase.last_dt, 0.0, 2)
        configuration = ext._dcp_seed_config(seed..., migration, shape, nothing)
        # The two old shards each own five cells. Three destination slabs
        # use different cuts, with the middle slab spanning both old shards.
        config = merge(configuration, (ranks = 3,))
        target = (configuration = config, size = 3, layout = [3, 7, 10])
        mktempdir() do base
            generation = "cuda-slab-es-legacy"
            directory = mkdir(joinpath(base, generation))
            sha256 = UInt8[]
            for rank = 0:1
                owned = (5rank + 1, 5rank + 5)
                ps.x[1][1] = 5rank + 0.5
                ps.id[1] = rank + 1
                cells = Float64.(collect(owned[1]:owned[2]))
                shard = (
                    integrator = :cuda_mpi_slab_es_d1,
                    schema = schema,
                    configuration = configuration,
                    rank = rank,
                    owned = owned,
                    phase = phase,
                    fields = (rho = cells, Ex = -cells),
                    species = [HybridPlasmaPIC._checkpoint_particle_state(ps)],
                    transfer = (0, 0),
                    device_uuid = "saved-device-$rank",
                )
                if migration === :arbitrary
                    shard = merge(shard, (winding = (0.0, 0.0),))
                end
                path = joinpath(directory, "rank-$rank.jls")
                Serialization.serialize(path, shard)
                append!(sha256, ext._dcp_digest(path))
            end
            manifest = (
                integrator = :cuda_mpi_slab_es_manifest,
                schema = schema,
                configuration = configuration,
                phase = phase,
                generation = generation,
                sha256 = sha256,
            )
            @test_throws ArgumentError ext._dcp_manifest(manifest, target)
            saved = ext._dcp_manifest(manifest, target; repartition = true)
            @test saved == [5, 10]
            mixed = merge(manifest, (layout = saved,))
            @test_throws ArgumentError ext._dcp_manifest(mixed, target; repartition = true)
            middle = zeros(4)
            for rank = 0:1
                owned = ext._dcp_layout_bounds(saved, rank)
                shard = ext._dcp_read_shard(base, manifest, rank, owned)
                @test only(shard.species).id == [rank + 1]
                n, source, dest = ext._dcp_restart_overlap(owned, (4, 7))
                copyto!(middle, dest + 1, shard.fields.rho, source + 1, n)
            end
            @test middle == [4, 5, 6, 7]
            @test_throws ArgumentError ext._dcp_read_shard(base, manifest, 0, (1, 3))
            sha256[1] ⊻= 0x01
            @test_throws ArgumentError ext._dcp_read_shard(base, manifest, 0, (1, 5))
        end
    end
end

@testset "MPI/CUDA slab electrostatic host layout planner" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    @test ext !== nothing
    resident = ext._ResidentCUDAMPIES{Nothing}
    @test isconcretetype(resident) && resident <: CUDAMPIElectrostaticStepper
    @test :cuda_mpi_electrostatic_rebalance! in names(HybridPlasmaPIC)
    rebalance = HybridPlasmaPIC.cuda_mpi_electrostatic_rebalance!
    @test which(rebalance, Tuple{resident}).module === ext
    @test hasmethod(save_mpi_checkpoint, Tuple{String,resident})
    @test hasmethod(load_mpi_checkpoint!, Tuple{resident,String})

    # Hand-derived cuts: T = 12, P = 2 places the cut at the first cell
    # whose prefix reaches 6, then the TSC width clamp moves a spike cut.
    @test ext._dcp_balanced_layout(Int64[0, 0, 10, 0, 0, 0, 0, 2], 2, 1) == [3, 8]
    @test ext._dcp_balanced_layout(Int64[10, 0, 0, 0, 0, 0, 0, 2], 2, 1) == [1, 8]
    @test ext._dcp_balanced_layout(Int64[10, 0, 0, 0, 0, 0, 0, 2], 2, 2) == [2, 8]
    @test ext._dcp_balanced_layout(Int64[0, 0, 0, 0, 0, 0, 0, 12], 2, 2) == [6, 8]
    @test ext._dcp_balanced_layout(zeros(Int64, 7), 3, 2) == [2, 4, 7]
    @test ext._dcp_balanced_layout(ones(Int64, 9), 3, 1) == [3, 6, 9]
    @test_throws ArgumentError ext._dcp_balanced_layout(ones(Int64, 5), 3, 2)
    @test_throws ArgumentError ext._dcp_balanced_layout(Int64[1, -1, 2, 0], 2, 1)
    @test_throws OverflowError ext._dcp_balanced_layout(fill(typemax(Int64), 4), 2, 1)

    # No-regression rule: from the uniform layout [1, 3], counts [2, 3, 1]
    # have loads (2, 4); the planned cut [2, 3] has loads (5, 1) and is kept out.
    counts = Int64[2, 3, 1]
    uniform = ext._dcp_uniform_layout(3, 2)
    planned = ext._dcp_balanced_layout(counts, 2, 1)
    @test uniform == [1, 3] && planned == [2, 3]
    @test ext._dcp_rebalance_loads(counts, uniform, planned) ==
          (previous_max = 4, max = 5, total = 6, adopt = false)
    # A strictly lower maximum is adopted: loads (10, 0) become (5, 5).
    counts = Int64[5, 5, 0, 0]
    planned = ext._dcp_balanced_layout(counts, 2, 1)
    @test planned == [1, 4]
    @test ext._dcp_rebalance_loads(counts, [2, 4], planned) ==
          (previous_max = 10, max = 5, total = 10, adopt = true)
    # An equal maximum or an unchanged layout moves nothing.
    @test !ext._dcp_rebalance_loads(Int64[0, 0, 10, 0, 0, 0, 0, 2], [4, 8], [3, 8]).adopt
    @test !ext._dcp_rebalance_loads(counts, [1, 4], [1, 4]).adopt

    rng = Random.Xoshiro(0x5d15)
    bounded = 0
    for trial = 1:200
        P = rand(rng, 2:6)
        w = rand(rng, 1:2)
        n = rand(rng, (P*w):24)
        counts = if trial % 5 == 0
            zeros(Int64, n)
        elseif trial % 5 == 1
            spike = zeros(Int64, n)
            spike[rand(rng, 1:n)] = rand(rng, 1:1000)
            spike
        else
            Int64.(rand(rng, 0:9, n))
        end
        layout = ext._dcp_balanced_layout(counts, P, w)
        expected, clamped = oracle_layout(counts, P, w)
        # The oracle fixes P cuts ending at n; check_layout enforces width >= w.
        @test layout isa Vector{Int} && layout == expected
        @test ext._dcp_check_layout(layout, n, P, w) === nothing
        loads = oracle_loads(counts, layout)
        @test ext._dcp_layout_loads(counts, layout) == loads
        @test sum(loads) == sum(counts)
        current = ext._dcp_uniform_layout(n, P)
        decision = ext._dcp_rebalance_loads(counts, current, layout)
        current_loads = oracle_loads(counts, current)
        @test decision.previous_max == maximum(current_loads)
        @test decision.max == maximum(loads) && decision.total == sum(counts)
        @test decision.adopt == (layout != current && maximum(loads) < maximum(current_loads))
        T = sum(counts)
        if T > 0 && !clamped
            # max load < T/P + max(counts), in exact integer form.
            @test P * maximum(loads) < T + P * maximum(counts)
            bounded += 1
        end
    end
    @test bounded > 0

    # The uniform construction layout reproduces the closed-form rank bounds.
    for P = 2:5, n = P:24
        layout = ext._dcp_uniform_layout(n, P)
        bounds(r) = (r * n ÷ P + 1, (r + 1) * n ÷ P)
        @test all(r -> ext._dcp_layout_bounds(layout, r) == bounds(r), 0:(P-1))
        @test ext._dcp_check_layout(layout, n, P, 1) === nothing
        n ÷ P >= 2 && @test ext._dcp_check_layout(layout, n, P, 2) === nothing
    end

    # Host and device-code owner lookups agree with a linear scan.
    for trial = 1:50
        P = rand(rng, 2:6)
        n = rand(rng, P:30)
        interior = sort(Random.randperm(rng, n - 1)[1:(P-1)])
        layout = [interior; n]
        @test ext._dcp_check_layout(layout, n, P, 1) === nothing
        for cell = 1:n
            owner = oracle_owner(layout, cell)
            @test ext._dcp_layout_owner(layout, cell) == owner
            @test ext._dcp_layout_rank(layout, cell) == owner
            lower, upper = ext._dcp_layout_bounds(layout, owner)
            @test lower <= cell <= upper
        end
    end

    # One per message: rank count/type, monotone range (typemin must not
    # overflow the width subtraction), thin slab, and missing last cell.
    @test_throws ArgumentError ext._dcp_check_layout(Int32[3, 8], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([3, 3, 8], 8, 3, 1)
    @test_throws ArgumentError ext._dcp_check_layout([3, 9], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([typemin(Int), 8], 8, 2, 1)
    @test_throws ArgumentError ext._dcp_check_layout([1, 8], 8, 2, 2)
    @test_throws ArgumentError ext._dcp_check_layout([3, 7], 8, 2, 1)

    # Field remap conservation: overlaps of each source slab with every target
    # slab sum to the source width, and receive offsets stay in the target.
    for trial = 1:50
        n = rand(rng, 4:30)
        source_layout, target_layout = map(1:2) do _
            P = rand(rng, 2:min(6, n))
            [sort(Random.randperm(rng, n - 1)[1:(P-1)]); n]
        end
        for s in eachindex(source_layout)
            src = ext._dcp_layout_bounds(source_layout, s - 1)
            total = 0
            for t in eachindex(target_layout)
                tgt = ext._dcp_layout_bounds(target_layout, t - 1)
                cells, send_offset, receive_offset = ext._dcp_restart_overlap(src, tgt)
                @test cells >= 0
                if cells > 0
                    @test 0 <= send_offset && send_offset + cells <= src[2] - src[1] + 1
                    @test 0 <= receive_offset && receive_offset + cells <= tgt[2] - tgt[1] + 1
                end
                total += cells
            end
            @test total == src[2] - src[1] + 1
        end
        widths = ext._dcp_layout_widths(target_layout)
        @test widths isa Vector{Cint} && sum(widths) == n
    end
end
end
