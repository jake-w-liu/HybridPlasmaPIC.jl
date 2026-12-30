# Coulomb collisions of particles that are divided between ranks. The tests of the collisional
# models include this file after `pencil_particles.jl`. The serial operator, which has tests of its
# own, repeats each collision from the random numbers that the guide
# docs/DISTRIBUTED_COLLISION_GLOBAL_STREAM.md describes.
using HybridPlasmaPIC.SHA: sha256
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const SHA, PHILOX = :sha256_cell_channel_counter_v1, :philox4x32_10_cell_channel_counter_v1
const LOGARITHMS = [1.0 0.6; 0.6 2.0]
const RATES = (epsilon0 = 1 / 2, weight_to_number = 1 / 2, u_floor = 1e-2)
const SEED, CAP = 20261202, 0.1 # No interval is longer than `CAP`.
# At construction and on a variable step the converted values agree.
# For a fixed step the other ranks must supply the configured duration.
short_interval(valid = 2floatmin()) = faulty(prevfloat(BigFloat(2floatmin())), valid)
const COULOMB = (; RATES..., coulomb_log = LOGARITHMS, collision_seed = SEED, dt = CAP)

# The second exact sum is halfway between two floats and rounds down.
# Adding a tiny third interval to that sum rounds up. Adding it to the
# previous rounded clock instead would stall.
function check_cumulative_clock(diagnose, transfer!)
    options = (; step_policy = :variable, coulomb_log = zeros(2, 2))
    source = fresh(; options...)
    h = 1 / 16
    intervals = (h, 2.5eps(h), eps(h) / 16)
    for dt in intervals
        advance!(source, dt)
    end
    elapsed = sum(Q, intervals)
    t = Float64(elapsed)
    @test prevfloat(t) + last(intervals) < t
    @test diagnose(source, source.species).source_time == t
    check_manifest(source)
    moved = target(; options...)
    transfer!(moved, source)
    @test clock(moved) == (t, 3, elapsed)
    advance!(moved, h)
    @test diagnose(moved, moved.species).source_time == Float64(elapsed + Q(h))
end

# Six additions of 0.1 end one ulp below the product 6 * 0.1. Agreement
# between all ranks and between field and source is insufficient.
function check_fixed_clock(diagnose, transfer!, message, options)
    model = fresh(; options...)
    for _ = 1:6
        advance!(model)
    end
    @test diagnose(model, model.species).source_time == 0.6
    wrong = 6CAP
    @test wrong == nextfloat(0.6)
    check_manifest(model, message => merged(; time = wrong, source_time = wrong))
    check_publication(message, transfer!, target(; options...), model) do damaged
        damaged.inner.time[] = damaged.source_time = wrong
        held = state(damaged)
        @test_throws message diagnose(damaged, damaged.species)
        @test_throws message advance!(damaged, 0)
        @test_throws message advance!(damaged)
        @test isempty(differences(state(damaged), held))
    end
end

# Check multiplicities separately from moments. A lost zero-weight marker leaves no charge
# or kinetic energy defect, and a doubled marker can cancel one with opposite velocity.
function check_inventory(owners, species, comm)
    for (part, whole) in zip(owners, species)
        places = indexin(part.id, whole.id)
        @test nothing ∉ places
        indices = Int.(places)
        counts = zeros(Int, nparticles(whole))
        for i in indices
            counts[i] += 1
        end
        @test all(isone, MPI.Allreduce(counts, +, comm))
        @test part.weight == whole.weight[indices]
        @test part.tag == whole.tag[indices]
    end
end

# After two unequal intervals, two ranks continue the four-rank simulation. Return their
# completed third step to four ranks on a new layout for comparison with the serial run.
function via_two_ranks!(build, source, destination, species)
    in_directory() do directory
        first, second = joinpath(directory, "four"), joinpath(directory, "two")
        save_mpi_checkpoint(first, source)
        on_two_ranks() do comm
            model = build(pencils(; comm, process_grid = (1, 2)))
            load_mpi_checkpoint!(model, first; repartition = true)
            @test model.collision_epoch == source.collision_epoch
            @test (model.source_time, model.source_count) == (source.source_time, 2)
            check_inventory(model.species, species, comm)
            advance!(model)
            save_mpi_checkpoint(second, model)
        end
        load_mpi_checkpoint!(destination, second; repartition = true)
        @test destination.collision_epoch == source.collision_epoch
        @test destination.source_count == 3
        check_inventory(destination.species, species, MPI.COMM_WORLD)
    end
end

"""
    plasma()

Return electrons and ions without a net charge. A cell holds two or three electrons and one ion
on average. One electron has no weight and does not collide.
"""
function plasma()
    electrons, ions = population(300; q = -1, m = 1), population(130; q = 2, m = 3)
    electrons.weight[7] = 0
    ions.weight .*= sum(electrons.weight) / 2sum(ions.weight)
    return [electrons, ions]
end

# The stream of a cell and two species. Each SHA-256 digest of nine words holds four random words.
struct Documented
    key::Vector{UInt64}
    unread::Vector{UInt64}
end
function next!(stream::Documented)
    (; key, unread) = stream
    if isempty(unread)
        digest = sha256(collect(reinterpret(UInt8, hton.(key))))
        append!(unread, ntoh.(reinterpret(UInt64, digest)))
        key[9] += 1
    end
    return popfirst!(unread)
end
function Random.rand(stream::Documented, range::UnitRange{Int})
    span, word = UInt64(length(range)), next!(stream)
    while word < (-span) % span # This is 2^64 modulo the length of the range.
        word = next!(stream)
    end
    return first(range) + Int(word % span)
end
Random.rand(stream::Documented, ::Type{Float64}) = (next!(stream) >> 11) / 2.0^53
function Random.randn(stream::Documented, ::Type{Float64})
    u = rand(stream, Float64)
    while iszero(u)
        u = rand(stream, Float64)
    end
    return sqrt(-2log(u)) * cospi(2rand(stream, Float64))
end
function H._coulomb_cell_rng(::Nothing, stream::Documented, cell, a, b)
    stream.key[6:9] .= (cell, a, b, 0)
    empty!(stream.unread)
    return stream
end

# The other generator has tests of its own, also for its key.
struct Counter
    stage::NTuple{3,Int}
end
H._coulomb_cell_rng(::Nothing, stream::Counter, cell, a, b) =
    H._CounterCellRNG(H._counter_cell_stream(SEED, stream.stage..., cell, a, b))

"Return the random numbers of a stage: the number of the solver, of the start and of the step."
random_numbers(stage, name = PHILOX) =
    name === PHILOX ? Counter(stage) :
    Documented([0x48504943434f4c31, SEED, stage..., 0, 0, 0, 0], [])

"Let all particles collide for `dt` as the ranks do in this stage."
collide!(
    species,
    dt,
    stage;
    collision_stream = PHILOX,
    coulomb_log = LOGARITHMS,
    angle_law = :takizuka_abe,
    _...,
) = collide_coulomb!(
    species,
    CELLS,
    dt;
    coulomb_log,
    angle_law,
    RATES...,
    rng = random_numbers(stage, collision_stream),
)
