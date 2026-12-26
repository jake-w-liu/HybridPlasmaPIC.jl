# Halos, reductions and migration between 4 ranks. test/parallel compares the serial
# exchange, which is the reference here, with closed forms.
using HybridPlasmaPIC, Test, Main.TestSupport
import MPI

ensure_mpi_initialized!()
const H = HybridPlasmaPIC
const RANK = mpi_comm_rank()
const RING = create_cartesian_communicator(LogicalRankLayout((4,)))
const LINE = create_cartesian_communicator(LogicalRankLayout((4,); periodic = (false,)))

@testset "Each rank finds its place and its neighbors" begin
    layout = LogicalRankLayout((2, 2); periodic = (true, false))
    ctx = create_cartesian_communicator(layout)
    x, y = ctx.coords
    @test (ctx.mpi_rank, ctx.mpi_size, ctx.layout) == (RANK, 4, layout)
    @test ctx.logical_rank == x + 2(y - 1)
    @test sort(MPI.Allgather(ctx.logical_rank, ctx.comm)) == 1:4
    # Two ranks on a ring are neighbors on both sides. The second axis ends at its ranks.
    @test all(mpi_cartesian_neighbor(ctx, 1, s) == 3 - x + 2(y - 1) for s in (-1, 1))
    @test mpi_cartesian_neighbor(ctx, 2, 1) == (y == 1 ? x + 2 : nothing)
    @test mpi_cartesian_neighbor(ctx, 2, -1) == (y == 2 ? x : nothing)
    place = "dims=(2,2);coords=($(x - 1),$(y - 1));periodic=(true,false)"
    @test mpi_rank_layout_description(ctx) == "mpi;ranks=4;$place;mpi_rank=$RANK;mpi_size=4"
    free_mpi_communicator!(ctx)

    connect(ranks...) = create_cartesian_communicator(LogicalRankLayout(ranks))
    check_inputs(
        "size 4 must equal nranks(layout)=2" => () -> connect(2),
        "matching Cartesian dimension count" => () -> RANK == 1 ? connect(2, 2) : connect(4),
        "matching Cartesian dimensions and" => () -> RANK == 1 ? connect(2, 2) : connect(4, 1),
        "axis must be in 1:1, got 2" => () -> mpi_cartesian_neighbor(RING, 2, 1),
        "offset must fit in Int" => () -> mpi_cartesian_neighbor(RING, 1, big(2)^63),
    )
end

@testset "Halos and ghost moments cross ranks as in the serial exchange" begin
    # Slabs of two rows and 3 to 6 columns with a different value in every cell.
    slab(r, c) = [100.0c + 10r + j + i / 8 for i = 1:2, j = 1:(r+2)]
    for periodic in (true, false)
        layout = LogicalRankLayout((1, 4); periodic = (true, periodic))
        ctx = create_cartesian_communicator(layout)
        for (serial!, parallel!, options) in (
            (exchange_field_halos!, mpi_exchange_field_halos!, (; fill_value = 7)),
            (exchange_ghost_moments!, mpi_exchange_ghost_moments!, (; clear_ghosts = false)),
            (exchange_ghost_moments!, mpi_exchange_ghost_moments!, (;)),
        )
            slabs = [(slab(r, 1), slab(r, 2)) for r = 1:4]
            mine = deepcopy(slabs[ctx.logical_rank])
            counts = serial!(slabs, layout; options...)
            @test parallel!(mine, ctx; options...) == counts
            @test mine == slabs[ctx.logical_rank]
        end
        free_mpi_communicator!(ctx)
    end
    # On a ring of two ranks, both faces of a slab go to the same neighbor.
    half = MPI.Comm_split(MPI.COMM_WORLD, RANK ÷ 2, RANK)
    pair = create_cartesian_communicator(LogicalRankLayout((2,)); comm = half)
    lines = [collect(10.0r .+ (1:(r+5))) for r = 1:2]
    mine = copy(lines[pair.logical_rank])
    counts = exchange_field_halos!(lines, pair.layout; halo = 2)
    @test mpi_exchange_field_halos!(mine, pair; halo = 2) == counts
    @test mine == lines[pair.logical_rank]
    counts = exchange_ghost_moments!(lines, pair.layout; halo = 2)
    @test mpi_exchange_ghost_moments!(mine, pair; halo = 2) == counts
    @test mine == lines[pair.logical_rank]

    alone = create_cartesian_communicator(LogicalRankLayout((1,)); comm = MPI.COMM_SELF)
    @test mpi_exchange_field_halos!(zeros(3), alone) == (exchanged = 0, filled = 0)
end

@testset "Every rank reports a halo that does not fit" begin
    halos(A, ctx = RING; options...) = mpi_exchange_field_halos!(A, ctx; options...)
    line, other = collect(1.0:6), zeros(6)
    broken = MPICartesianCommunicator{1}(MPI.COMM_SELF, RING.layout, 0, 1, (1,), 1)
    check_inputs(
        on_rank(2, "halo must be a positive integer") => () -> halos(line; halo = Int(RANK != 2)),
        on_rank(1, "must have disjoint storage") => () -> halos((line, RANK == 1 ? line : other)),
        "too small for halo=1 on axis 1" => () -> halos(zeros(RANK == 3 ? 2 : 6)),
        "face shapes differ" => () -> halos(line; halo = RANK == 0 ? 2 : 1),
        "element types or face" => () -> halos(RANK == 0 ? zeros(Float32, 6) : line),
        "MPI slab operations" =>
            () -> RANK == 0 ? mpi_exchange_ghost_moments!(line, RING) : halos(line),
        "communicator size differs" => () -> halos(line, broken),
        # Only the two ends of the line need the value.
        (RANK in (0, 3) ? "convert" : "another") => () -> halos(line, LINE; fill_value = "x"),
    )
    @test line == 1:6
end

@testset "Diagnostics combine the values of all ranks" begin
    r = RANK + 1
    strided = view([1.0r -r; 0 0], 1:1, :)
    ordered = (n = r, flags = [true, r > 1], part = (r // 2, strided))
    reduced(op) = mpi_allreduce_diagnostics(ordered, RING; op)
    @test reduced(:sum) == (n = 10, flags = [4, 3], part = (5 // 1, [10.0 -10.0]))
    @test reduced(:min) == (n = 1, flags = [true, false], part = (1 // 2, [1.0 -4.0]))
    @test reduced(:max) == (n = 4, flags = [true, true], part = (2 // 1, [4.0 -1.0]))
    @test mpi_allreduce_diagnostics([r // 3, 1 // r], RING) == [10 // 3, 25 // 12]
    @test mpi_allreduce_diagnostics(r - r * im, RING) == 10 - 10im
    @test mpi_allreduce_diagnostics(RANK == 0, RING) === 1

    combine(value, op = :sum) = mpi_allreduce_diagnostics(value, RING; op)
    check_inputs(
        "overflow" => () -> combine(typemax(Int) // 1),
        on_rank(1, "op must be :sum, :min, or :max") => () -> combine(1, RANK == 1 ? :mean : :sum),
        on_rank(1, "leaf type String") => () -> combine(RANK == 1 ? "1" : 1),
        "fixed-size numeric values" => () -> combine(big(1)),
        "require ordered values" => () -> combine(1im, :min),
        "matching diagnostic layouts" => () -> combine(RANK == 1 ? 1 : (1, 1)),
        "layouts and operations" => () -> combine(1, RANK == 1 ? :min : :max),
    )
end

@testset "Bytes arrive in the order of their ranks" begin
    # Rank r sends s copies of r to rank s, so rank 0 receives nothing.
    send = [fill(UInt8(RANK), s) for s = 0:3]
    @test H._mpi_alltoallv_bytes(send, RING.comm) == [fill(UInt8(r), RANK) for r = 0:3]
    RANK == 2 && pop!(send)
    message = on_rank(2, "length 3 must equal communicator size 4")
    @test_throws message H._mpi_alltoallv_bytes(send, RING.comm)
end

# The first six points lie in the box after wrapping. They belong to the ranks 1, 2, 3, 4, 1
# and 3. The image of -eps / 4 rounds to 2, which is the point 0. The second axis has no
# images, so the last two points are lost.
const POINTS = [
    (0.5, 0.5),
    (1.5, 0.5),
    (0.5, 1.5),
    (1.5, 1.5),
    (2.25, 0.5),
    (-eps() / 4, 1.5),
    (0.5, 2.0),
    (1.5, -0.1),
]
const ARRIVED = ((0.5, 0.5), (1.5, 0.5), (0.5, 1.5), (1.5, 1.5), (0.25, 0.5), (0.0, 1.5))
const OWNED = ([1, 5], [2], [3, 6], [4])

# Every value follows from the number of the ion.
function ions(source)
    ps = ParticleSet{2,Float64}(length(POINTS); q = 2.0, m = 3.0)
    ps.id .= 100source .+ eachindex(POINTS)
    ps.tag .= 7 .* ps.id
    ps.weight .= ps.id ./ 8
    foreach(d -> ps.x[d] .= getindex.(POINTS, d), 1:2)
    foreach(c -> ps.v[c] .= c .* ps.id, 1:3)
    return ps
end

@testset "Ions move to the rank that owns their position" begin
    ctx = create_cartesian_communicator(LogicalRankLayout((2, 2); periodic = (true, false)))
    g = FourierGrid((4, 4), (2.0, 2.0))
    me = ctx.logical_rank
    # Rank 4 starts without ions.
    ps = me == 4 ? ParticleSet{2,Float64}(0; q = 2.0, m = 3.0) : ions(me)
    kept = length(OWNED[me])
    # Each of the three sources keeps its own ions and sends the rest of the six.
    exchange = me == 4 ? (sent = 0, received = 3) : (sent = 6 - kept, received = 2kept)
    @test mpi_migrate_particles!(ps, g, ctx) == (; moved = 4 + 5 + 4, lost = 3 * 2, exchange...)

    @test sort(ps.id) == sort([100s + k for s = 1:3 for k in OWNED[me]])
    @test collect(zip(ps.x...)) == [ARRIVED[mod(id, 100)] for id in ps.id]
    @test all(ps.v[c] == c .* ps.id for c = 1:3)
    @test ps.weight == ps.id ./ 8 && ps.tag == 7 .* ps.id
    order = copy(ps.id)
    @test mpi_migrate_particles!(ps, g, ctx) == (moved = 0, lost = 0, sent = 0, received = 0)
    @test ps.id == order
    free_mpi_communicator!(ctx)
end

@testset "Pair IDs on four ranks, $namespace" for namespace in (:shared, :per_species)
    # The source runs serially. Each rank computes the reference independently, but
    # only rank one exports a copy of its population to the transport layer.
    g = FourierGrid((8,), (1.0,))
    rows = [ParticleSet{1,Float64}(0; q, m) for (q, m) in ((-1, 1), (1, 4))]
    st = PairedEMPICStepper(
        g,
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
    for h in (1 / 64, 3 / 64)
        step!(st, h)
    end
    for (s, ref) in enumerate(rows)
        expected = namespace === :shared ? (s:2:128) : (1:64)
        @test ref.id == expected
        empty = ParticleSet{1,Float64}(0; q = ref.q, m = ref.m)
        local_rows = RING.logical_rank == 1 ? deepcopy(ref) : empty
        report = mpi_migrate_particles!(local_rows, g, RING)
        @test report.moved > 0 && iszero(report.lost)
        @test MPI.Allreduce(nparticles(local_rows), +, RING.comm) == 64
        indices = findall(x -> floor(Int, 4x) + 1 == RING.logical_rank, ref.x[1])
        @test allunique(local_rows.id)
        order = sortperm(local_rows.id)
        arrays(ps) = (ps.id, ps.tag, ps.weight, ps.x..., ps.v...)
        for (a, b) in zip(arrays(local_rows), arrays(ref))
            @test isequal(a[order], b[indices])
        end
    end
end

@testset "A migration that fails on one rank changes no rank" begin
    g = FourierGrid((4,), (4.0,))
    # Every ion lies on the next rank.
    function sample(; m = 1.0)
        ps = ParticleSet{1,Float64}(2; m)
        ps.x[1] .= mod(RANK + 1, 4) + 0.5
        return ps
    end
    views(ps) = ParticleSet{1,Float64}(
        map(a -> view(a, :), ps.x),
        map(a -> view(a, :), ps.v),
        view(ps.weight, :),
        view(ps.id, :),
        view(ps.tag, :),
        ps.q,
        ps.m,
    )
    short, lost, nameless = sample(), sample(), sample()
    RANK == 2 && pop!(short.tag)
    RANK == 1 && (lost.x[1][2] = NaN)
    nameless.q = NaN
    broken = MPICartesianCommunicator{1}(MPI.COMM_SELF, RING.layout, 0, 1, (1,), 1)
    for (message, ps, box, ctx) in (
        (on_rank(1, "position x[1][2] must be finite"), lost, g, RING),
        (on_rank(2, "tag"), short, g, RING),
        (on_rank(3, "convert"), RANK == 3 ? views(sample()) : sample(), g, RING),
        ("matching migration grid, charge", sample(; m = RANK == 1 ? 2.0 : 1.0), g, RING),
        ("matching migration grid", sample(), FourierGrid((4,), (RANK == 1 ? 5.0 : 4.0,)), RING),
        ("requires non-NaN charge and mass", nameless, g, RING),
        ("must equal nranks(ctx.layout)", sample(), g, broken),
    )
        arrays = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        before = deepcopy(arrays)
        @test_throws message mpi_migrate_particles!(ps, box, ctx)
        @test all(arrays .=== (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
        @test isequal(arrays, before)
    end
end
