# Charged particles in their electrostatic field, divided between 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
const Q = Rational{BigInt}

plasma() = [population(40; q = -1, m = 1), population(17; q = 2, m = 3)]
electrostatic(species; grid = pencils(), options...) =
    distributed_electrostatic_pic(grid, species; grid_dc = :project, options...)
clock(model) = (model.time[], model.step[], model.last_dt[], model.primed[])
state(model) = contents(model.E, model.rho, model.owners, clock(model))

errors(model, serial, species) = (
    field_error(serial.E, model.E),
    field_error((serial.n0 .- serial.ne,), (model.rho,)),
    particle_error(model.owners, species),
)
small(errors) = all(<=(64eps()), errors)

# What the caller changes between two steps. The total charge stays the same.
function change!(ps)
    ps.x[2] .+= LENGTHS[2] / 2
    ps.q, ps.m = 2ps.q, 5ps.m
    ps.weight ./= 2
end

# In the second run a background makes up for the charge of the particles. With PCS and four
# slices, each particle acts on the cells of all ranks. The number at the end identifies the
# format of the files in the guide.
const MISSING = -sum(ps -> ps.q * sum(ps.weight), plasma()) / prod(LENGTHS)
const RUNS = (
    (CIC(), (2, 2), (1, 4), (; neutrality = :neutralize, background_charge = 1 / 4), 1),
    (TSC(), (4, 1), (2, 2), (; background_charge = MISSING), 2),
    (PCS(), (1, 4), (4, 1), (; charge_rtol = 1), 3),
)
@testset "Four ranks repeat the serial run with $(run[1])" for run in RUNS
    shape, grids..., options, schema = run
    species = plasma()
    serial = init_espic!(ElectrostaticPIC(CELLS, species; shape, options...), species)
    mine, grid = share(species), pencils(; process_grid = grids[1])
    # The start replaces the particle sets that the model was built with.
    model = electrostatic(without_particles(species); grid, shape, options...)
    @test init_espic!(model, mine) === model
    function advance!(dt)
        step_espic!(serial, species, dt)
        @test step_espic!(model, mine, dt) === model
        @test small(errors(model, serial, species))
    end
    foreach(advance!, (1 / 8, 1 / 4))

    # A refresh finds the rank of each particle again. It keeps the clock.
    foreach(change!, (species..., mine...))
    poisson_E!(serial)
    @test poisson_E!(model) === model.E
    @test field_error(serial.E, model.E) <= 64eps()
    @test clock(model) == (3 / 8, 2, 1 / 4, true)
    advance!(1 / 16)

    d, known = electrostatic_diagnostics(model, mine), electrostatic_diagnostics(serial, species)
    @test (d.time, d.step, d.particle_count) == (7 / 16, 3, 57)
    @test d.velocity_time_offset == known.velocity_time_offset
    @test all(name -> ≈(d[name], known[name]; rtol = 64eps()), (:kinetic, :field, :total))
    @test collect(d.momentum) ≈ collect(known.momentum) rtol = 64eps()
    # The sums of the charges are exact in both models.
    @test d.particle_charge == known.particle_charge
    @test d.background_charge == known.background_charge
    @test d.physical_neutrality_residual == d.particle_charge + d.background_charge
    @test d.physical_policy_compensator == known.neutralizing_charge
    scale = sum(ps -> abs(ps.q) * sum(ps.weight), species)
    @test abs(d.deposited_grid_charge - known.deposited_charge) <= 64eps() * scale
    @test d.grid_dc_compensator == -d.deposited_grid_charge
    @test d.declared_volume == prod(Q, LENGTHS)
    @test d.stored_grid_volume == prod(N) * prod(Q, CELLS.dx) != d.declared_volume
    background = Q(model.background_charge) * d.stored_grid_volume
    @test d.background_volume_discrepancy == background - d.background_charge
    @test d.deposition_discrepancy == d.deposited_grid_charge - background - d.particle_charge

    # Ranks with other cells take over the run from its files, and from the model itself.
    grid = pencils(; process_grid = grids[2])
    loaded, moved = [electrostatic(without_particles(species); grid, shape, options...) for _ = 1:2]
    in_directory() do directory
        @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_espic!(moved, model) === moved
    step_espic!(serial, species, 1 / 8)
    for next in (loaded, moved)
        step_espic!(next, next.owners, 1 / 8)
        @test small(errors(next, serial, species))
        @test clock(next) == (9 / 16, 4, 1 / 8, true)
    end
end

@testset "Ranks without particles take part in every step" begin
    species = crowd()
    serial = init_espic!(ElectrostaticPIC(CELLS, species; neutrality = :neutralize), species)
    mine, grid = share(species), pencils(; process_grid = (2, 2))
    model = init_espic!(electrostatic(mine; grid, neutrality = :neutralize), mine)
    @test nparticles(only(model.owners)) == CROWD[1][RANK+1]
    for _ = 1:2
        step_espic!(serial, species, 1 / 8)
        step_espic!(model, mine, 1 / 8)
        @test nparticles(only(model.owners)) == CROWD[2][RANK+1]
        @test small(errors(model, serial, species))
    end
end

@testset "Four ranks continue the run of two" begin
    species = plasma()
    serial = ElectrostaticPIC(CELLS, species; neutrality = :neutralize)
    step_espic!(init_espic!(serial, species), species, 1 / 8)
    in_directory() do directory
        on_two_ranks() do comm
            mine = share(plasma(), 2)
            model = electrostatic(mine; grid = pencils(; comm), neutrality = :neutralize)
            step_espic!(init_espic!(model, mine), mine, 1 / 8)
            save_mpi_checkpoint(directory, model)
        end
        load!(model; options...) = load_mpi_checkpoint!(model, directory; options...)
        fresh(; options...) =
            electrostatic(without_particles(species); neutrality = :neutralize, options...)
        check_inputs(
            "owned_ranges does not match the model" => () -> load!(fresh()),
            "missing required fields: shape" => () -> load!(fresh(; shape = TSC())),
        )
        @test small(errors(load!(fresh(); repartition = true), serial, species))
    end
end

# Each density is the sum of all charges in the cell and the background, rounded once. The sides
# and places are binary numbers here, so the shares of a charge have few digits.
@testset "The density has no rounding error but the last, $name" for (name, tiny) in (
    "with numbers of common sizes" => 0.0,
    "with a charge far below the last digit" => 2.0^-150,
)
    n, dx, rng = (6, 5, 4), (1 / 2, 1.0, 4.0), Xoshiro(1)
    species = map([-1, 2]) do q
        ps = ParticleSet{3,Float64}(52; q, m = 1)
        # They fill half of the box. The last two share a corner of a cell in the other half.
        foreach((x, n, h) -> x .= rand(rng, 0:4n-1, 52) .* (h / 8), ps.x, n, dx)
        ps.weight .= ldexp.(rand(rng, 52), rand(rng, -60:0, 52))
        foreach((x, h) -> x[51:52] .= 3h, ps.x, dx)
        # Together with the background, the first of them lies between two numbers.
        ps.weight[51:52] .= q == 2 ? [2.0^-53, tiny] : 0
        ps
    end
    exact, corners = fill(Q(1), n), Iterators.product((0, 1), (0, 1), (0, 1))
    for ps in species, p in eachindex(ps.weight), corner in corners
        place = getindex.(ps.x, p) ./ dx
        cell = floor.(Int, place)
        part = prod(ifelse.(corner .== 1, place .- cell, 1 .- place .+ cell))
        exact[(mod.(cell .+ corner, n) .+ 1)...] += Q(ps.q) * Q(ps.weight[p]) * Q(part) / 2
    end
    mine = share(species)
    model = electrostatic(
        mine;
        grid = distributed_fourier_grid(n, n .* dx),
        neutrality = :neutralize,
        background_charge = 1,
    )
    init_espic!(model, mine)
    @test exact[4, 4, 4] == 1 + Q(2)^-53 + Q(tiny)
    @test iszero(largest_error(Float64.(exact), model.rho))
end

@testset "Every rank learns of an argument that one rank refuses" begin
    mine = share(plasma())
    build(species = mine; options...) = electrostatic(species; options...)
    check_inputs(
        on_rank(1, "must be CIC(), TSC() or PCS()") => () -> build(; shape = faulty(NGP(), CIC())),
        on_rank(1, "a Vector of 3D ParticleSets") => () -> build(faulty(Tuple(mine), mine)),
        on_rank(1, "neutrality must be") => () -> build(; neutrality = faulty(:none, :require)),
        on_rank(1, "must explicitly be :project") => () -> build(; grid_dc = faulty(1, :project)),
        on_rank(1, "must be real") => () -> build(; background_charge = faulty("1", 1)),
        on_rank(1, "must be real") => () -> build(; charge_rtol = faulty("1", 1)),
        on_rank(1, "must be finite") => () -> build(; background_charge = faulty(Inf, 1)),
        on_rank(1, "finite and non-negative") => () -> build(; charge_rtol = faulty(-1, 1)),
        on_rank(1, "configuration differs") => () -> build(; background_charge = faulty(2, 1)),
        on_rank(1, "nearest rounding") => () -> without_subnormals(build),
        "initialize distributed electrostatic PIC" => () -> step_espic!(build(), mine, 1),
        "requires neutral total charge" => () -> init_espic!(build(), mine),
    )

    # The background and some charges are finite, but not their sum.
    mine[1].weight .= 0
    mine[2].weight .= 1.7e308
    model = build(; neutrality = :neutralize, background_charge = 1.5e308)
    before = state(model)
    @test_throws "stencil moment is not finite" init_espic!(model, mine)
    @test isempty(differences(state(model), before))
end

function started()
    mine = share(plasma())
    model = init_espic!(electrostatic(mine; neutrality = :neutralize), mine)
    return step_espic!(model, mine, 1 / 8)
end

@testset "The previous interval must reach the saved electrostatic clock" begin
    advance!(model, dt) = step_espic!(model, model.owners, dt)
    check_pic_clock(started, advance!, electrostatic_diagnostics, repartition_espic!, 1)
end

@testset "A refused call changes nothing on any rank" begin
    model = started()
    before, owners = state(model), model.owners
    advance!(dt, species = owners) = step_espic!(model, species, dt)
    check_inputs(
        on_rank(1, "dt must be real") => () -> advance!(faulty("1", 1)),
        on_rank(1, "requires finite dt") => () -> advance!(faulty(NaN, 1)),
        on_rank(1, "requires nonnegative dt") => () -> advance!(faulty(-1, 1)),
        on_rank(1, "half steps are not resolved") => () -> advance!(faulty(1e-308, 1)),
        on_rank(1, "does not advance the clock") => () -> advance!(faulty(1e-18, 1)),
        on_rank(1, "configuration differs") => () -> advance!(faulty(2, 1)),
        on_rank(1, "species count changed") => () -> advance!(1, faulty(owners[1:1], owners)),
        on_rank(1, "owners or factors changed") =>
            () -> advance!(1, faulty(deepcopy(owners), owners)),
    )
    @test advance!(0) === model
    @test isempty(differences(state(model), before))

    # Rank 1 holds the cells with small y and large z.
    leave!(ps) = ps.x[2][1] += LENGTHS[2] / 2
    function share_arrays!((a, b))
        foreach(name -> setfield!(b, name, getfield(a, name)), (:x, :v, :weight, :id, :tag))
    end
    advance_far!(m) = step_espic!(m, m.owners, 10)
    diagnose(m) = electrostatic_diagnostics(m, m.owners)
    for (message, operation, damage!) in (
        ("x[2][1] must be finite", advance_far!, m -> m.owners[1].x[2][1] = NaN),
        ("velocity component 3 must be", advance_far!, m -> m.owners[1].v[3][1] = Inf),
        ("weights must be finite", advance_far!, m -> m.owners[2].weight[1] = -1),
        ("components must be independent", advance_far!, m -> m.owners[1].v = m.owners[1].x),
        ("populations must be independent", advance_far!, m -> share_arrays!(m.owners)),
        ("owners or factors changed", advance_far!, m -> m.owners[1].q = 2),
        ("owners or factors changed", diagnose, m -> m.owners[2].m = 2),
        ("canonical grid domain", advance_far!, m -> m.owners[1].x[1][1] = LENGTHS[1]),
        ("lower-cell anchor owner", advance_far!, m -> leave!(m.owners[1])),
        ("lower-cell anchor owner", diagnose, m -> leave!(m.owners[2])),
        ("must be finite", advance_far!, m -> parent(m.E[3])[1] = NaN),
        ("must be finite", poisson_E!, m -> parent(m.rho)[1] = Inf),
        ("clock is invalid", advance_far!, m -> m.time[] = -1),
        ("configuration differs", poisson_E!, m -> m.time[] = 2),
        # The new position exceeds the largest number.
        ("must be finite", advance_far!, m -> m.owners[1].v[1][1] = 1e308),
    )
        damaged = started()
        RANK == 1 && damage!(damaged)
        held = state(damaged)
        @test_throws on_rank(1, message) operation(damaged)
        @test isempty(differences(state(damaged), held))
    end
end

@testset "A model moves only to one with the same physics" begin
    source, grid = started(), pencils(; process_grid = (1, 4))
    destination(grid = grid; options...) =
        electrostatic(without_particles(plasma()); grid, neutrality = :neutralize, options...)
    target = destination()
    before = state(target)
    reversed = MPI.Comm_split(MPI.COMM_WORLD, 0, -RANK) # The ranks in reverse order.
    strange = started()
    RANK == 1 && (parent(strange.rho)[1] += 1) # The third slice, on rank 2, receives this cell.
    move!(target, source) = () -> repartition_espic!(target, source)
    check_inputs(
        "identical or congruent communicators" =>
            move!(destination(pencils(; comm = reversed)), source),
        "matching physical configuration" => move!(destination(; shape = TSC()), source),
        "matching physical configuration" => move!(destination(; background_charge = 1), source),
        "independent source and destination particles" => move!(source, source),
        on_rank(2, "differs from current particle deposition") => move!(target, strange),
    )
    @test isempty(differences(state(target), before))
end

@testset "Live and saved transfers need a different owner for each species" begin
    source, grid = started(), pencils(; process_grid = (1, 4))
    fresh() = electrostatic(without_particles(plasma()); grid, neutrality = :neutralize)
    in_directory() do directory
        save_mpi_checkpoint(directory, source)
        restore!(target) = load_mpi_checkpoint!(target, directory; repartition = true)
        original = state(source)
        for (message, damage!) in (
            ("one particle owner per species", pop!),
            ("distinct particle owners", owners -> owners[2] = owners[1]),
        )
            target = fresh()
            RANK == 1 && damage!(target.owners)
            before = state(target)
            @test_throws on_rank(1, message) repartition_espic!(target, source)
            @test isempty(differences(state(target), before))
            @test_throws on_rank(1, message) restore!(target)
            @test isempty(differences(state(target), before))
            @test !target.initialized[]
        end
        @test isempty(differences(state(source), original))

        # Even unanimous removal must fail before a damaged source replaces a good generation.
        pop!(source.owners)
        @test_throws "species count changed" save_mpi_checkpoint(directory, source)
        @test_throws "species count changed" repartition_espic!(fresh(), source)
        target = fresh()
        @test restore!(target) === target
        counts = MPI.Allreduce(map(nparticles, target.owners), +, MPI.COMM_WORLD)
        @test counts == map(nparticles, plasma())
    end
end
