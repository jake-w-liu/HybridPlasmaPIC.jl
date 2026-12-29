# Exercise the qualification oracle and partition planner on ordinary host
# data. No device or MPI execution is inferred from the results.
using Test
include("../../cuda_mpi_electrostatic/run.jl")
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

function challenge(case)
    ref = reference(case, 1)
    T = case.T
    rows = sort(ref.rows; by = p -> p.id)
    @test check_physics(T, (; rows, ref.mesh), ref) == 0
    invert = (; rows, mesh = (; ref.mesh.rho, Ex = -ref.mesh.Ex))
    missing = (; rows, mesh = (; ref.mesh.Ex, rho = ref.mesh.rho .- BACKGROUND))
    @test_throws AssertionError check_physics(T, invert, ref)
    @test_throws AssertionError check_physics(T, missing, ref)
    p = first(rows)
    damaged = copy(rows)
    damaged[1] = Marker(p.s, p.id, p.tag, p.x, (p.v[1] + 1, p.v[2], p.v[3]), p.w)
    @test_throws AssertionError check_physics(T, (; rows = damaged, ref.mesh), ref)
    damaged[1] = Marker(p.s, p.id % UInt32, p.tag, p.x, p.v, p.w)
    @test_throws AssertionError check_physics(T, (; rows = damaged, ref.mesh), ref)
    return rows
end

function plan(case, rows, ranks)
    T = case.T
    options = case.options
    seeds = populations(T, initial_rows(case), 0, 1)
    cfg = K._dcp_seed_config(
        (CELLS,),
        (T(LENGTH),),
        seeds,
        DT,
        BACKGROUND,
        ranks,
        case.migration,
        case.shape,
        get(options, :velocity_bath, nothing),
        get(options, :pair_supply, nothing),
        get(options, :photoionization, nothing),
    )
    @test K._dcp_layout_schema(cfg) == case.schema
    occupancy = Int64[count(p -> cell(p) == i, rows) for i = 1:CELLS]
    width = case.shape isa CIC ? 1 : 2
    proposed = K._dcp_balanced_layout(occupancy, ranks, width)
    @test Tuple(proposed) == planned_layout(case, rows, ranks)
    previous = collect(uniform(ranks))
    @test K._dcp_rebalance_loads(occupancy, previous, proposed).adopt
    @test !K._dcp_rebalance_loads(occupancy, proposed, proposed).adopt
    # A boundary rounded into the wrong cell would also change the inventory
    # or the continuation checks in the distributed experiment.
    for step in (1, 2)
        particles = step == 1 ? rows : reference(case, step).rows
        @test all(p -> K._dcp_restart_cell(T(p.x), cfg) == cell(p), particles)
    end
end

@testset "Slab oracle and layout controls" begin
    for schema = 5:36
        case = experiment(schema)
        rows = challenge(case)
        for ranks in (2, 4, 8)
            plan(case, rows, ranks)
        end
    end
end
