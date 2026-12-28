# Sources run serially. Export the rows on one process after restart.
# Each owner has a separate reference computed from the original inputs.
using HybridPlasmaPIC, MPI, Test, Random
ensure_mpi_initialized!()
const NR = Int(MPI.Comm_size(MPI.COMM_WORLD))
const CTX = create_cartesian_communicator(LogicalRankLayout((NR,)))
const H = HybridPlasmaPIC
include(joinpath(@__DIR__, "..", "..", "source_restart.jl"))
const OWNER = CTX.logical_rank
const LINE = FourierGrid((16,), (1.0,))

function migrated(ps, expected, source)
    @test ps.id == expected
    part = OWNER == source ? deepcopy(ps) : ParticleSet{1,Float64}(0; q = ps.q, m = ps.m)
    report = mpi_migrate_particles!(part, LINE, CTX)
    @test report.lost == 0 && report.moved > 0
    @test MPI.Allreduce(nparticles(part), +, CTX.comm) == length(expected)
    target = findall(x -> floor(Int, NR * x) + 1 == OWNER, ps.x[1])
    @test allunique(part.id)
    order = sortperm(part.id)
    reference = sort(target; by = i -> ps.id[i])
    arrays(row) = (row.id, row.tag, row.weight, row.x..., row.v...)
    for (u, v) in zip(arrays(part), arrays(ps))
        @test isequal(u[order], v[reference])
    end
    return part.id
end

function reactions()
    species = [ParticleSet{1,Float64}(8; q, m) for (q, m) in ((-2.0^-60, 1), (2.0^-60, 4))]
    for (k, p) in enumerate(species)
        p.x[1] .= ((0:7) .* 4 .+ (2k - 1)) ./ 32
        p.id .= k == 1 ? (8:-1:1) : (9:16)
        p.weight .= 1
    end
    species[1].v[2] .= 1
    gas = IonizingElectrostaticPIC(
        LINE,
        species;
        neutral_inventory = 8,
        cross_section = 2.0^20,
        E_iz = 1 / 8,
        rng = Xoshiro(3),
        recombination = (rate = 2.0^20, weight = 1, rng = Xoshiro(8)),
    )
    init!(gas, species)
    return gas, species
end

function pairs_model(namespace)
    rows = [ParticleSet{1,Float64}(0; q, m) for (q, m) in ((-1, 1), (1, 4))]
    st = PairedEMPICStepper(
        LINE,
        rows;
        pair_rate = 1024,
        pair_capacity = 64,
        pair_weight = 1 / 64,
        birth_tag = 9,
        velocity = (1 / 8, 0, 0),
        seed = 17,
        id_namespace = namespace,
    )
    init!(st)
    return st, rows
end

function check_ids(dir)
    raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
    readers = ((load_checkpoint!, raw), (load_archive!, arc))
    @testset "Growth, deletion and transfer" begin
        original = reactions()
        step!(original..., 1 / 16)
        @test original[2][1].id == [8:-1:1; 17:2:31]
        @test original[2][2].id == [9:16; 18:2:32]
        save_checkpoint(raw, original...)
        archive_run(arc, original...; rng_seed = 3)
        step!(original..., 1 / 16)
        for (reader, file) in readers
            restored = reactions()
            reader(restored..., file)
            step!(restored..., 1 / 16)
            @test same(H._checkpoint_state(restored...), H._checkpoint_state(original...))
            e = migrated(restored[2][1], 17:2:31, 1)
            i = migrated(restored[2][2], 9:16, NR)
            @test isempty(intersect(e, i))
        end
    end
    @testset "Restart then grow and distribute $namespace" for namespace in (:shared, :per_species)
        st, source = pairs_model(namespace)
        step!(st, 1 / 64)
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        step!(st, 3 / 64)
        for (reader, file) in readers
            restored, rows = pairs_model(namespace)
            reader(restored, file)
            step!(restored, 3 / 64)
            @test same(H._checkpoint_state(restored, rows), H._checkpoint_state(st, source))
            ids = map(1:2) do s
                expected = namespace === :shared ? (s:2:128) : (1:64)
                migrated(rows[s], expected, s == 1 ? NR : 1)
            end
            namespace === :shared && @test isempty(intersect(ids...))
            namespace === :per_species && @test sort(ids[1]) == sort(ids[2])
        end
    end
end
try
    @test NR in (2, 4, 8)
    mktempdir(check_ids)
finally
    free_mpi_communicator!(CTX)
end
