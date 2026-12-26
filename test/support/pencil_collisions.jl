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
const COULOMB = (; RATES..., coulomb_log = LOGARITHMS, collision_seed = SEED, dt = CAP)

# A bad history can agree on every rank. Neither the generation on disk nor an independent
# live model may be replaced by a state that the reader would refuse.
function check_publication(damage!, message, transfer!, destination, source)
    in_directory() do directory
        file = save_mpi_checkpoint(directory, source)
        manifest, original, held = read(file), state(source), state(destination)
        damage!(source)
        damaged = state(source)
        @test_throws message transfer!(destination, source)
        @test isempty(differences(state(destination), held))
        @test_throws message save_mpi_checkpoint(directory, source)
        @test isempty(differences(state(source), damaged))
        @test read(file) == manifest
        load_mpi_checkpoint!(source, directory)
        @test isempty(differences(state(source), original))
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
