using HybridPlasmaPIC, MPI, Test

# Ranks own particles by x slab or toroidal sector and replicate the field. They
# exchange exact charge and current sums, so every stored value must equal the
# serial result for any number of ranks.
_slab_total(value, comm) = MPI.Allreduce(value, +, comm)

# Rank zero owns a temporary directory that every rank can read.
function _slab_directory(f, comm)
    root = MPI.Comm_rank(comm) == 0
    dir = MPI.bcast(root ? mktempdir() : "", 0, comm)
    try
        return f(dir)
    finally
        MPI.Barrier(comm)
        root && rm(dir; recursive = true)
    end
end

function _slab_material(; dt = 1 / 2)
    function population(q, m, rows)
        ps = ParticleSet{2,Float64}(length(rows); q, m)
        foreach(d -> copyto!(ps.x[d], [x[d] for (x, _) in rows]), 1:2)
        foreach(c -> copyto!(ps.v[c], [v[c] for (_, v) in rows]), 1:3)
        fill!(ps.weight, 1 / 16)
        ps.id .= eachindex(rows)
        return ps
    end
    # The first marker reaches the collecting wall. The others cross slab faces.
    negative = [
        ((0.75, 1.5), (-1.25, 0.25, 0.5)),
        ((1.875, 2.5), (1.0, -0.5, 0.0)),
        ((4.125, 0.5), (-1.0, 0.75, 0.25)),
    ]
    positive = [((2.875, 1.25), (0.5, 0.0, -0.5)), ((6.75, 3.25), (1.25, 0.5, 0.0))]
    specular = (:specular, :specular)
    return MaterialYeePIC(
        YeeGrid((8, 4), (8.0, 4.0)),
        [population(-1.0, 2.0, negative), population(1.0, 4.0, positive)];
        dt,
        wall_laws = ((:capture, :specular), specular),
    )
end

function _slab_material_check(owned, serial, comm)
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    part, whole = material_yee_snapshot(owned), material_yee_snapshot(serial)
    @test (part.rank, part.ranks, part.time, part.step) == (rank, ranks, whole.time, whole.step)
    @test part.fields.E == whole.fields.E && part.fields.B == whole.fields.B
    for (mine, full) in zip(part.species, whole.species)
        rows = Int[findfirst(==(id), full.id) for id in mine.id]
        @test _slab_total(length(rows), comm) == length(full.id)
        @test mine.x == map(x -> x[rows], full.x) && mine.v == map(v -> v[rows], full.v)
        # Unit cells, with the closing wall in the last one.
        @test all(x -> fld(min(7, floor(Int, x)) * ranks, 8) == rank, mine.x[1])
    end
    a, b = material_yee_diagnostics(owned), material_yee_diagnostics(serial)
    @test a.kinetic_energy == b.kinetic_energy && isequal(a.material, b.material)
    counts = map(ps -> length(ps.id), whole.species)
    @test reduce((x, y) -> x .+ y, a.counts_by_rank) == counts
    return part
end

@testset "Material Yee slabs repeat the serial run" begin
    comm = MPI.COMM_WORLD
    serial, owned = _slab_material(), distributed_material_yee_pic(_slab_material(); comm)
    ids(part) = [(s, id) for (s, ps) in enumerate(part.species) for id in ps.id]
    opening = ids(_slab_material_check(owned, serial, comm))
    for substeps in (1, 1, 2)
        step!(serial; substeps)
        step!(owned; substeps)
        _slab_material_check(owned, serial, comm)
    end
    closing = ids(material_yee_snapshot(owned))
    @test _slab_total(length(setdiff(closing, opening)), comm) > 0
    @test _slab_total(length(closing), comm) == 4

    # The portable file restarts both the serial and the distributed model.
    _slab_directory(comm) do dir
        raw, archive = joinpath(dir, "slabs.chk"), joinpath(dir, "slabs.run")
        save_checkpoint(raw, owned)
        archive_run(archive, owned; rng_seed = 5)
        restored, reader = _slab_material(), distributed_material_yee_pic(_slab_material(); comm)
        load_checkpoint!(restored, raw)
        load_archive!(reader, archive)
        foreach(step!, (serial, restored, reader))
        _slab_material_check(reader, serial, comm)
        _slab_material_check(reader, restored, comm)
        MPI.Barrier(comm)
    end

    # One rank with another timestep stops every rank.
    dt = MPI.Comm_rank(comm) == 1 ? 1 / 4 : 1 / 2
    @test_throws Union{ArgumentError,ErrorException} distributed_material_yee_pic(
        _slab_material(; dt);
        comm,
    )
    @test _slab_total(1, comm) == MPI.Comm_size(comm)
end

function _sector_torus()
    mesh = ToroidalSolidGrid((2, 8); R0 = 3, a = 1, T = Float64)
    t = toroidal_solid_topology(mesh)
    # Start just below a sector face of eight ranks, with (radial, toroidal, axial)
    # velocities. The first ion crosses the whole section, so it must reflect.
    function population(cells, turns, velocity; q, m, weight)
        ps = ParticleSet{3,Float64}(length(cells); q, m)
        for (i, cell) in enumerate(cells)
            corners = [t.meridian[node] for node in t.triangles[cell]]
            foreach(d -> ps.x[d][i] = Float64(sum(c -> c[d], corners) / 3), 1:2)
            ps.x[3][i] = turns[i]
            (s, c), (radial, toroidal, axial) = sincospi(2 * turns[i]), velocity[i]
            ps.v[1][i], ps.v[2][i] = c * radial - s * toroidal, s * radial + c * toroidal
            ps.v[3][i] = axial
            ps.weight[i] = weight[i]
        end
        return ps
    end
    velocity = [(4.0, 0.5, 0.0), (-0.0625, 0.5, 0.03125), (0.0, 0.75, 0.0625), (0.03125, 0.5, 0.0)]
    turns, weight = [0.124, 0.374, 0.624, 0.999], [4, 3, 2, 5]
    ions = population((2, 6, 9, 23), turns, velocity; q = 1, m = 1, weight)
    velocity = [(0.0, 0.5, 0.0), (0.0625, 0.5, -0.0625)]
    electrons = population((15, 20), [0.249, 0.749], velocity; q = -1, m = 1 / 4, weight = [2, 4])
    walls = (particle_boundary = :specular,)
    return init!(ToroidalSolidElectrostaticPIC(mesh, [ions, electrons]; walls...))
end

function _sector_check(owned, serial, comm)
    part, rank = toroidal_solid_local_snapshot(owned), MPI.Comm_rank(comm)
    @test part.potential == serial.potential && part.rank == rank
    for (mine, full) in zip(part.species, serial.owners)
        rows = mine.slots
        @test _slab_total(length(rows), comm) == length(full.id)
        @test mine.id == full.id[rows] && mine.weight == full.weight[rows]
        @test mine.x == map(x -> x[rows], full.x) && mine.v == map(v -> v[rows], full.v)
        @test all(turn -> floor(Int, part.ranks * turn) == rank, mine.x[3])
    end
    a, b = toroidal_solid_diagnostics(owned), toroidal_solid_diagnostics(serial)
    for name in (:time, :step, :charge, :kinetic_energy, :electrostatic_energy, :angular_momentum)
        @test getproperty(a, name) == getproperty(b, name)
    end
    @test a.wall_contacts == b.wall_contacts
    return [(s, slot) for (s, row) in enumerate(part.species) for slot in row.slots]
end

@testset "Toroidal sectors repeat the serial run" begin
    comm = MPI.COMM_WORLD
    serial = _sector_torus()
    owned = distributed_toroidal_solid_electrostatic_pic(_sector_torus(); comm)
    opening = closing = _sector_check(owned, serial, comm)
    for _ = 1:8
        step!(serial, 1 / 16)
        step!(owned, 1 / 16)
        closing = _sector_check(owned, serial, comm)
    end
    @test _slab_total(length(setdiff(closing, opening)), comm) > 0
    @test toroidal_solid_diagnostics(owned).wall_contacts > 0

    _slab_directory(comm) do dir
        raw, archive = joinpath(dir, "torus.chk"), joinpath(dir, "torus.run")
        save_checkpoint(raw, owned)
        archive_run(archive, owned)
        restored, reader = _sector_torus(), _sector_torus()
        load_checkpoint!(restored, raw)
        started = distributed_toroidal_solid_electrostatic_pic(reader; comm, checkpoint = raw)
        load_archive!(owned, archive)
        foreach(st -> step!(st, 1 / 16), (serial, restored, started, owned))
        _sector_check(started, serial, comm)
        _sector_check(owned, restored, comm)
        MPI.Barrier(comm)
    end

    # One rank with another interval stops every rank and keeps the state.
    before = toroidal_solid_local_snapshot(owned).species
    dt = MPI.Comm_rank(comm) == 1 ? 1 / 8 : 1 / 16
    @test_throws Union{ArgumentError,ErrorException} step!(owned, dt)
    @test isequal(toroidal_solid_local_snapshot(owned).species, before)
end
