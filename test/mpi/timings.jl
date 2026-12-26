using HybridPlasmaPIC, Test
include("../../benchmark/pencil_ranks.jl")
ensure_mpi_initialized!()

@testset "The reported collection time belongs to a slowest rank" begin
    comm = MPI.COMM_WORLD
    # The faster ranks spend more time collecting and allocate more than rank zero.
    slow = (time = 10.0, gctime = 1.0, bytes = 3)
    fast = (time = 8.0, gctime = 4.0, bytes = 9)
    sample = MPI.Comm_rank(comm) == 0 ? slow : fast
    single = MPI.Comm_size(comm) == 1
    @test slowest_sample(sample, comm) == (10.0, 1.0, single ? 3.0 : 9.0)
    tied = merge(sample, (time = slow.time,))
    @test slowest_sample(tied, comm) == (10.0, single ? 1.0 : 4.0, single ? 3.0 : 9.0)

    calls = Ref(0)
    result = observe(() -> (calls[] += 1), comm; samples = 3)
    @test calls[] == 4 # One warm-up and three timed operations.
    @test result.ms >= 0
    @test result.gc >= 0
    @test result.kb >= 0
end

@testset "Each timed projection can start from its original input" begin
    value = Ref(5)
    inputs = Int[]
    reset!() = (value[] = 5)
    observe(MPI.COMM_WORLD; samples = 3, reset!) do
        push!(inputs, value[])
        value[] = 0
    end
    @test inputs == fill(5, 4) # The warm-up and all three trials.
    @test value[] == 0 # Preserve the final output for the comparison.
end
