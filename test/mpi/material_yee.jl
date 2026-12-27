# Particles in a conducting box, divided between 4 ranks by slabs along x. The ranks exchange
# exact sums and order them like the serial model, so both must agree in every bit. The tests of
# the serial model check the physics.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/portable_files.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS = YeeGrid((6, 4), (3.0, 3.0))
# The ranks own 2, 1, 2 and 1 of the six cells along x. The upper wall belongs to the last one.
const SLAB = ((0, 1), (1, 1.5), (1.5, 2.5), (2.5, Inf))[RANK+1]
owns(x) = SLAB[1] <= x < SLAB[2]

# In the first step, electron 9 flies through the slab of rank 1 into the cell of electron 4.
# Electron 7 reaches the collecting wall, electron 5 returns from the opposite one and ion 3 from
# the thermal wall. Ion 8 starts between the slabs of ranks 1 and 2.
const ELECTRONS = (
    (9, 1 / 8, (0.25, 0.5), (12, 1, 0.5)),
    (4, 1 / 4, (1.85, 0.55), (-0.5, 0.25, 0)),
    (7, 1 / 8, (1.25, 2), (-16, 2, 0)),
    (5, 1 / 16, (2.75, 2.5), (8, -1, 0.25)),
)
const IONS = ((3, 1 / 8, (2, 0.25), (-4, -4, 1)), (8, 1 / 4, (1.5, 1.5), (0, 0, 0)))
# The schedule names a particle of rank 3 before one of rank 0.
const BIRTHS = map((
    (2, 1, 1, 1, (3.0, 1.0), (-14.0, 0.5, 0.25), 1 / 8, 2),
    (2, 2, 1, -1, (0.0, 2.0), (2.0, -0.5, 0.0), 1 / 16, 1),
    (3, 1, 2, -1, (1.25, 0.0), (0.5, 3.0, 0.0), 1 / 16, 6),
)) do (step, population, axis, side, position, velocity, weight, id)
    tag = UInt32(100 + id)
    (; step, population, axis, side, position, velocity, weight, id = UInt64(id), tag)
end
const SCATTERING = (coulomb_log = 10.0, u_floor = 1e-3, seed = 3)

function box(; speed = 1, dt = 1 / 8, collisions = nothing)
    species = [particles(2, -1, 1, ELECTRONS), particles(2, 2, 4, IONS)]
    foreach(ps -> foreach(v -> v .*= speed, ps.v), species)
    thermal = (law = :thermal, temperature = (2.0, 2.0, 1.0))
    rough = (law = :restitution, coefficient = 1 / 2)
    return MaterialYeePIC(
        CELLS,
        species;
        dt,
        c = 2,
        fixed_charge = [(i + 2j) / 64 for i = 0:6, j = 0:4],
        wall_laws = ((:capture, :specular), (thermal, rough)),
        wall_seed = 5,
        births = BIRTHS,
        collisions,
    )
end

# Each rank holds all fields and charges, but only the particles in its slab.
function check_slab(model, serial, rank, ranks, belongs)
    part, whole = material_yee_snapshot(model), material_yee_snapshot(serial)
    @test (part.rank, part.ranks, part.ownership) == (rank, ranks, :x_slab)
    species = map(ps -> H._subset_particles(ps, findall(belongs, ps.x[1])), whole.species)
    @test isempty(unlike(part[keys(whole)], merge(whole, (; species))))
    d, known = material_yee_diagnostics(model), material_yee_diagnostics(serial)
    @test isempty(unlike(d[keys(known)], known))
    @test d.counts_by_rank[rank+1] == map(ps -> length(ps.id), species)
    return d
end

function check_ranks(model, serial)
    d = check_slab(model, serial, RANK, 4, owns)
    @test isempty(unlike_files(model, serial))
    return d
end

@testset "Four ranks repeat the serial run" for collisions in (nothing, SCATTERING)
    serial = box(; collisions)
    # The particles of rank 0 count. The other ranks give the same configuration.
    model = distributed_material_yee_pic(box(; collisions, speed = RANK == 0))
    @test maxwell_cfl(model) ≈ 1 / 2hypot(2, 4 / 3) rtol = 4eps()
    @test check_ranks(model, serial).counts_by_rank == [[1, 0], [1, 0], [1, 2], [1, 0]]

    step!(serial)
    @test step!(model) === model
    d = check_ranks(model, serial)
    @test first.(d.counts_by_rank) == [0, 0, 3, 0]
    events = [(e.population, e.id, e.kind) for e in d.events]
    @test events == [(1, 7, :capture), (1, 5, :return), (2, 3, :return)]

    foreach(st -> step!(st; substeps = 2), (serial, model))
    d = check_ranks(model, serial)
    @test [e.id for e in d.events if e.kind === :birth] == [2, 1, 6]
    foreach(step!, (serial, model))
    check_ranks(model, serial)
end

@testset "The ranks continue a run from their file" begin
    fresh() = distributed_material_yee_pic(box(; collisions = SCATTERING))
    advance!(model) = step!(model; substeps = 2)
    changed(state) = merge(state, (; phase = :other))
    check_restart(fresh, advance!; refused = ["phase or configuration differs" => changed])
end

@testset "Four ranks upgrade a relativistic return and restart the corrected run" begin
    vn = 0x1p-29
    rows = ((1, 1, (vn / 16, 1), (-vn, nextfloat(0.75, 10), 0)),)
    ps = particles(2, 0, 1, rows)
    wall_laws = (((law = :restitution, coefficient = 0.5), :specular), (:specular, :specular))
    fresh() = MaterialYeePIC(CELLS, ps; dt = 1 / 8, wall_laws, relativistic = true)
    seed = H._my_payload(fresh())
    configuration = merge(seed.configuration, (; policy = :pec_whitney_boris_contacts_v3))
    frame, receipt = H._my_advance(configuration, seed.frame, 1)
    @test only(receipt.events).energy < 0
    in_directory() do directory
        raw, archive = joinpath.(directory, ("old", "updated"))
        RANK == 0 && serialize(raw, merge(seed, (; configuration, frame, receipt)))
        MPI.Barrier(MPI.COMM_WORLD)
        serial = step!(fresh())
        model = load_checkpoint!(distributed_material_yee_pic(fresh()), raw)
        @test only(check_ranks(model, serial).events).energy > 0
        archive_run(archive, model)
        restored = load_archive!(distributed_material_yee_pic(fresh()), archive)
        check_ranks(restored, serial)
        check_ranks(step!(restored), step!(serial))
    end
end

@testset "Four ranks resume on two ranks and return to four" begin
    in_directory() do directory
        raw, archive = joinpath.(directory, ("four", "four-archive"))
        next_raw, next_archive = joinpath.(directory, ("two", "two-archive"))
        fresh() = box(; collisions = SCATTERING)
        serial = step!(fresh())
        full = step!(distributed_material_yee_pic(fresh()))
        save_checkpoint(raw, full)
        archive_run(archive, full)

        # Each pair has an independent root. Both resume just before the
        # scheduled births and exchange their file format for the return.
        comm = MPI.Comm_split(MPI.COMM_WORLD, RANK ÷ 2, -RANK)
        pair = distributed_material_yee_pic(fresh(); comm)
        rank = isodd(RANK) ? 0 : 1
        belongs(x) = rank == 0 ? x < 1.5 : x >= 1.5
        RANK < 2 ? load_checkpoint!(pair, raw) : load_archive!(pair, archive)
        check_slab(pair, serial, rank, 2, belongs)
        foreach(st -> step!(st; substeps = 2), (pair, serial))
        check_slab(pair, serial, rank, 2, belongs)
        RANK < 2 ? archive_run(next_archive, pair) : save_checkpoint(next_raw, pair)
        MPI.free(comm)
        MPI.Barrier(MPI.COMM_WORLD)

        check_ranks(load_checkpoint!(full, next_raw), serial)
        check_ranks(load_archive!(full, next_archive), serial)
        foreach(step!, (full, serial))
        check_ranks(full, serial)
    end
end

@testset "Every rank learns of a call that one rank refuses" begin
    divided = distributed_material_yee_pic
    small = MaterialYeePIC(YeeGrid((3, 4), (3.0, 3.0)), particles(2, 0, 1, ()); dt = 1 / 8)
    check_inputs(
        "at least one x cell per rank" => () -> divided(small),
        on_rank(1, "configuration differs") => () -> divided(box(; dt = faulty(1 / 16, 1 / 8))),
    )
    model = divided(box())
    for (message, call) in (
        "positive representable substep count" => () -> step!(model; substeps = 0),
        on_rank(1, "Yee rank settings differ") => () -> step!(model; substeps = faulty(2, 1)),
        on_rank(1, "an active operation") => () -> occupied(() -> step!(model), model),
    )
        check_rejected(call, message, model)
    end

    # The second step meets two walls, but only one contact is allowed.
    marker = particles(2, 0, 1, ((1, 1, (2, 2), (6, 7, 0)),))
    model = divided(MaterialYeePIC(CELLS, marker; dt = 1 / 8, max_contacts = 1))
    late() = step!(model; substeps = 2)
    check_rejected(late, on_rank(3, "contact budget exhausted"), model)
    @test material_yee_snapshot(step!(model)).step == 1
end
