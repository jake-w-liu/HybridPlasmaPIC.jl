# Particles in a solid torus, divided between 4 ranks by quarters of the turn. The ranks exchange
# exact sums, so the model must agree with the serial one in every bit. The tests of the serial
# model check the physics.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/portable_files.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The place of a particle is (R - 3, Z, turn), and its velocity points along R, along the turn
# and along Z. In the first step, ion 7 crosses the whole quarter of rank 1, ion 3 enters the
# quarter of rank 2, where ion 5 starts on the border, and two electrons go to rank 0. In the
# second step, ion 7 reaches the wall on rank 2 and electron 8 on rank 1.
const DT = 1 / 8
const IONS = (
    (7, 2, (0.8, 0.1, 0.24), (-36, 30, 1)),
    (3, 3, (0.1, 0.2, 0.499), (0, 0.5, 0.1)),
    (5, 5, (-0.3, 0.1, 0.5), (0.1, 0.05, 0)),
)
const ELECTRONS = (
    (2, 4, (0.2, -0.3, 0.999), (0, 0.5, 0)),
    (6, 1, (-0.2, 0.3, 0.26), (0, -6, 0)),
    (8, 2, (0.2, 0.2, 0.3), (0, 0, 5)),
)

function population(q, m, rows)
    cartesian = map(rows) do (id, weight, place, (radial, toroidal, axial))
        s, c = sincospi(2 * place[3])
        id, weight, place, (c * radial - s * toroidal, s * radial + c * toroidal, axial)
    end
    return particles(3, q, m, cartesian)
end
function torus(particle_boundary; options...)
    mesh = ToroidalSolidGrid((2, 8); R0 = 3, a = 1, T = Float64)
    species = [population(1, 2, IONS), population(-1, 1 / 4, ELECTRONS)]
    return ToroidalSolidElectrostaticPIC(mesh, species; particle_boundary, options...)
end
const divided = distributed_toroidal_solid_electrostatic_pic

# Each rank holds the whole field, but only the particles in its quarter.
function check_ranks(model, serial)
    part = toroidal_solid_local_snapshot(model)
    d, known = toroidal_solid_diagnostics(model), toroidal_solid_diagnostics(serial)
    @test (part.rank, part.ranks, part.ownership) == (RANK, 4, :toroidal_turn_sector)
    field = (; known.time, known.step, serial.potential, serial.charge, known.field)
    @test isempty(unlike(part[keys(field)], field))
    slots = map(ps -> findall(turn -> RANK <= 4turn < RANK + 1, ps.x[3]), serial.owners)
    for (mine, ps, rows) in zip(part.species, serial.owners, slots)
        (; x, v, weight, q, m, id, tag) = H._subset_particles(ps, rows)
        expected = (; x, v, weight, q, m, id, tag, slots = rows)
        @test isempty(unlike(mine[keys(expected)], expected))
    end
    # The serial model also compares its energy with that of the rounded Cartesian velocities.
    names = filter(!=(:cartesian_kinetic_rounding), keys(known))
    @test isempty(unlike(d[names], known[names]))
    @test d.counts_by_rank[RANK+1] == length.(slots)
    charges = map((ps, rows) -> ps.q * sum(ps.weight[rows]), serial.owners, slots)
    @test d.charge_by_rank[RANK+1] == sum(charges)
    @test isempty(unlike_files(model, serial))
    return d
end

@testset "Four ranks repeat the run with $boundary walls" for boundary in (:specular, :reject)
    serial, start = init!(torus(boundary)), torus(boundary)
    # Only rank 0 gives the state. The others give the same configuration.
    model = divided(RANK == 0 ? init!(start) : start)
    @test check_ranks(model, serial).counts_by_rank == [[1, 0], [1, 2], [1, 0], [0, 1]]
    step!(serial, DT)
    @test step!(model, DT) === model
    @test check_ranks(model, serial).counts_by_rank == [[0, 2], [0, 1], [3, 0], [0, 0]]
    before = saved_state(model)
    @test step!(model, 0) === model
    @test isempty(differences(saved_state(model), before))
    if boundary === :reject
        message = RANK in (1, 2) ? "exits the grounded polygon" : "another"
        check_rejected(() -> step!(model, DT), message, model)
    else
        for dt in (DT, DT / 2)
            foreach(st -> step!(st, dt), (serial, model))
            @test check_ranks(model, serial).wall_contacts > 0
        end
    end
    in_directory() do directory
        raw, archive = joinpath.(directory, ("raw", "archive"))
        save_checkpoint(raw, model)
        archive_run(archive, model; rng_seed = 1)
        check_ranks(divided(torus(boundary); checkpoint = raw), serial)
        check_ranks(divided(torus(boundary); checkpoint = archive, archive = true), serial)
    end
end

@testset "The ranks agree on contacts at the end of a step" begin
    # Each rank has a neutral particle that reaches the outer wall of a box when the step ends.
    # The box is [2, 4] x [-1, 1]. The contact at Z = 1/8 + k/2^60 is stored at Z = 1/8.
    corners = [(2, -1), (4, -1), (4, 1), (2, 1), (3, 0)]
    mesh = ToroidalSolidGrid(corners, [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]; R0 = 3)
    rows = ntuple(k -> (k, 1, (0.5, k * 2.0^-60, (k - 1) / 4), (4, 0, 1)), 4)
    fresh() = init!(
        ToroidalSolidElectrostaticPIC(
            mesh,
            [population(0, 1, rows)];
            particle_boundary = :specular,
        ),
    )
    serial, model = fresh(), divided(fresh())
    foreach(st -> step!(st, DT), (serial, model))
    @test serial.owners[1].x[1:2] == (ones(4), fill(1 / 8, 4))
    wall = check_ranks(model, serial).last_report.specular
    @test wall.contacts == 4
    @test wall.max_endpoint_snap == 4 // big(2)^60
end

@testset "The ranks continue a run from their file" begin
    fresh() = divided(init!(torus(:specular)))
    changed(state) = merge(state, (; phase = :other))
    refused = [on_rank(0, "unsupported solid toroidal checkpoint family") => changed]
    check_restart(fresh, model -> step!(model, DT); refused)
end

@testset "Every rank learns of a call that one rank refuses" begin
    specular(; options...) = init!(torus(:specular; options...))
    check_inputs(
        "rejecting or elastic" => () -> divided(specular(; normal_restitution = 1 / 2)),
        "requires a checkpoint path" => () -> divided(specular(); archive = true),
        on_rank(1, "PIC rank settings differ") =>
            () -> divided(specular(); checkpoint = faulty("other", nothing)),
        on_rank(1, "rank configurations differ") =>
            () -> divided(specular(; permittivity = faulty(2, 1))),
    )
    model = divided(specular())
    for (message, call) in (
        "timestep must be nonnegative" => () -> step!(model, -DT),
        on_rank(1, "PIC rank settings differ") => () -> step!(model, faulty(DT / 2, DT)),
        on_rank(1, "PIC rank settings differ") =>
            () -> RANK == 1 ? toroidal_solid_diagnostics(model) : step!(model, DT),
        on_rank(1, "an active operation") => () -> occupied(() -> step!(model, DT), model),
    )
        check_rejected(call, message, model)
    end
end

@testset "Individually subnormal-range energies survive sector reduction" begin
    mesh = ToroidalSolidGrid((1, 4); R0 = 3, a = 1)
    tiny = ldexp(1.0, -537)
    rows = ntuple(k -> (k, 1, (0.0, 0.0, (k - 1) / 4), (0, 0, tiny)), 4)
    serial = init!(ToroidalSolidElectrostaticPIC(mesh, [population(0, 1, rows)]))
    model = divided(serial)
    @test check_ranks(model, serial).kinetic_energy == 2 * Rational{BigInt}(tiny)^2
    foreach(st -> step!(st, DT), (serial, model))
    @test check_ranks(model, serial).kinetic_energy == 2 * Rational{BigInt}(tiny)^2
end
