# Charged particles in electromagnetic fields, divided between 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
const Q = Rational{BigInt}

@testset "One rounding of the pencil charge difference in $T" for T in (Float32, Float64)
    lo, hi = nextfloat(zero(T)), floatmax(T)
    old = T[0, -0.0, floatmin(T), -lo, 1, -1, 1, -1, hi, -hi, hi]
    new = T[
        -0.0,
        0,
        prevfloat(floatmin(T)),
        0,
        eps(T)/4,
        -eps(T)/4,
        -eps(T)/2,
        eps(T)/2,
        prevfloat(hi),
        -prevfloat(hi),
        hi,
    ]
    dst = fill(Complex{T}(NaN), length(old))
    exact = Q.(new) .- Q.(old)
    for scale in (one(T), T(1.25), T(0.5))
        EXT._pencil_density_difference!(dst, old, new, scale)
        @test isequal(dst, Complex{T}.(T.(exact ./ Q(scale))))
    end
    # With a nonunit scale the intermediate can exceed the stored range.
    single = similar(dst, 1)
    EXT._pencil_density_difference!(single, T[-hi], T[hi], T(2))
    @test only(single) == hi
    @test_throws "difference is not finite" EXT._pencil_density_difference!(
        single,
        T[-hi],
        T[hi],
        one(T),
    )
    @test_throws "loses nonzero range" EXT._pencil_density_difference!(single, T[0], T[lo], T(2))
    EXT._pencil_density_difference!(single, T[0], T[lo], floatmin(T))
    @test only(single) == eps(T)
    @test_throws "difference is not finite" EXT._pencil_density_difference!(
        single,
        T[0],
        T[hi],
        T(0.5),
    )
end

plasma() = [population(40; q = -1, m = 1), population(17; q = 2, m = 3)]
# Random numbers contain every wave, also those without a derivative.
const SEED = [rand(Xoshiro(k), N...) .- 1 / 2 for k = 1:6]
const C = 2 # A particle starts with at most 0.87 times this speed.

function electromagnetic(species; grid = pencils(), options...)
    model = distributed_empic(grid, species; grid_dc = :project, c = C, options...)
    foreach(fill_cells!, SEED, (model.E..., model.B...))
    return model
end
clock(model) = (model.time[], model.step[], model.last_dt[], model.primed[])
fields(model) = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
state(model) = contents(fields(model), model.owners, clock(model))

# With `neutrality = :neutralize`, the serial densities also contain the uniform charge that is
# missing. The divided model leaves it out, because it has no field.
function densities(serial, species)
    added = electromagnetic_diagnostics(serial, species).neutralizing_charge / prod(Q, LENGTHS)
    return map(rho -> rho .- Float64(added), (serial.rho_n, serial.rho_np1))
end
errors(model, serial, species) = (
    field_error(serial.E, model.E),
    field_error(serial.B, model.B),
    field_error(serial.J, model.J),
    field_error(densities(serial, species), (model.rho_n, model.rho_np1)),
    particle_error(model.owners, species),
)
small(errors) = all(<=(128eps()), errors)

# Along the axes with 6 and 4 cells, a wave with two cells has no derivative. This is the part of
# a density with such waves and the mean, on two cells along each of these axes.
flat_part(rho) = [sum(rho[i:2:end, :, k:2:end]) / 30 for i = 1:2, k = 1:2]

# The first grid belongs to the run, and the other one to the ranks that take it over. The number
# at the end identifies the format of the files in the guide.
const MISSING = -sum(ps -> ps.q * sum(ps.weight), plasma()) / prod(LENGTHS)
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
const RUNS = (
    (CIC(), WIDE, SLICES, (; neutrality = :neutralize, background_charge = 1 / 4), 1),
    (CIC(), SLICES, WIDE, (; neutrality = :neutralize, relativistic = true), 2),
    (TSC(), ROWS, WIDE, (; background_charge = MISSING, mobile = [true, false], n_sub = 3), 20),
    (PCS(), SLICES, ROWS, (; charge_rtol = 1, relativistic = true, n_sub = 2), 21),
    (PCS(), WIDE, SLICES, (; charge_rtol = 1, mobile = [false, true]), 6),
)
@testset "Four ranks repeat run $run, with $(RUNS[run][1])" for run in eachindex(RUNS)
    shape, process_grid, other, options, schema = RUNS[run]
    species, substeps = plasma(), get(options, :n_sub, 1)
    for (ps, mobile) in zip(species, get(options, :mobile, (true, true)))
        mobile || foreach(v -> fill!(v, 0), ps.v)
    end
    serial = EMPIC(CELLS, species; c = C, shape, options...)
    foreach(copyto!, (serial.E..., serial.B...), SEED)
    init_empic!(serial, species)
    mine, grid = share(species), pencils(; process_grid)
    # The start replaces the particle sets that the model was built with.
    model = electromagnetic(without_particles(species); grid, shape, options...)
    @test init_empic!(model, mine) === model
    start = electromagnetic_diagnostics(model, mine)
    @test start.velocity_time_offset == start.magnetic_time_offset == 0
    @test start.continuity_residual_max === start.continuity_source_max === nothing
    @test start.grid_dc_charge_change == 0

    for fast in (1 / 8, 1 / 16)
        step_empic!(serial, species, substeps * fast)
        @test step_empic!(model, mine, substeps * fast) === model
        @test small(errors(model, serial, species))
    end

    d = electromagnetic_diagnostics(model, mine)
    known = electromagnetic_diagnostics(serial, species)
    @test (d.time, d.step, d.particle_count) == (3substeps / 16, 2, 57)
    @test d.velocity_time_offset == d.magnetic_time_offset == known.magnetic_time_offset
    substeps == 1 || @test (d.n_sub, d.last_dt, d.last_sub_dt) == (substeps, substeps / 16, 1 / 16)
    @test all(name -> ≈(d[name], known[name]; rtol = 128eps()), (:kinetic, :field, :total))
    @test collect(d.momentum) ≈ collect(known.momentum) rtol = 128eps()
    # The sums of the charges are exact in both models.
    @test d.particle_charge == known.particle_charge
    @test d.background_charge == known.background_charge
    @test d.physical_neutrality_residual == d.particle_charge + d.background_charge
    @test d.physical_policy_compensator == known.neutralizing_charge
    scale = sum(ps -> abs(ps.q) * sum(ps.weight), species)
    parts = MPI.gather(sum(Q, parent(model.rho_np1)), MPI.COMM_WORLD)
    RANK == 0 && @test d.deposited_grid_charge == sum(parts) * prod(Q, CELLS.dx)
    @test abs(d.grid_dc_charge_change) <= 64eps() * scale
    @test d.grid_dc_compensator == -d.deposited_grid_charge
    @test d.declared_volume == prod(Q, LENGTHS)
    @test d.stored_grid_volume == prod(N) * prod(Q, CELLS.dx)
    background = Q(model.background_charge) * d.stored_grid_volume
    @test d.background_volume_discrepancy == background - d.background_charge
    @test d.deposition_discrepancy == d.deposited_grid_charge - background - d.particle_charge
    # Gauss's law and the continuity equation hold for the waves with a derivative.
    opening, closing = densities(serial, species)
    @test d.unresolved_density_max ≈ maximum(abs, flat_part(closing)) rtol = 128eps()
    change = closing - opening
    flat, mean = flat_part(change), sum(change) / 120
    curved(I) = change[I] - flat[mod1(I[1], 2), mod1(I[3], 2)] + mean
    source = maximum(abs, curved.(CartesianIndices(change)))
    @test d.continuity_source_max ≈ source rtol = 1e-12
    @test max(d.gauss_residual_max, d.continuity_residual_max) <= 1e-13
    @test d.max_divB ≈ maximum(abs, divergence!(zeros(N), serial.B, CELLS)) rtol = 1e-12

    # Ranks with other cells take over the run from its files, and from the model itself.
    grid = pencils(; process_grid = other)
    loaded, moved =
        [electromagnetic(without_particles(species); grid, shape, options...) for _ = 1:2]
    in_directory() do directory
        @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_empic!(moved, model) === moved
    step_empic!(serial, species, substeps / 8)
    for next in (loaded, moved)
        step_empic!(next, next.owners, substeps / 8)
        @test small(errors(next, serial, species))
        @test clock(next) == (5substeps / 16, 3, substeps / 8, true)
    end
end

@testset "Ranks without particles take part in every step" begin
    species = crowd()
    serial = EMPIC(CELLS, species; c = C, neutrality = :neutralize)
    foreach(copyto!, (serial.E..., serial.B...), SEED)
    init_empic!(serial, species)
    mine, grid = share(species), pencils(; process_grid = (2, 2))
    model = init_empic!(electromagnetic(mine; grid, neutrality = :neutralize), mine)
    @test nparticles(only(model.owners)) == CROWD[1][RANK+1]
    for _ = 1:2
        step_empic!(serial, species, 1 / 8)
        step_empic!(model, mine, 1 / 8)
        @test nparticles(only(model.owners)) == CROWD[2][RANK+1]
        @test small(errors(model, serial, species))
    end
end

@testset "The momenta of two ranks cancel exactly" begin
    # The Lorentz factor is 8/sqrt(43) for one pair and 2 for the other.
    ps = ParticleSet{3,Float64}(4; q = 1, m = 3)
    foreach((x, side) -> x .= side .* [0.1, 0.9, 0.3, 0.6], ps.x, LENGTHS)
    foreach((v, speed) -> v .= [speed, -speed, 1, -1], ps.v, (1, -1 / 2, 1 / 4))
    ps.weight .= 5
    mine = share([ps])
    model = electromagnetic(mine; neutrality = :neutralize, relativistic = true)
    d = electromagnetic_diagnostics(init_empic!(model, mine), mine)
    @test d.momentum == (0, 0, 0)
    kinetic = 2 * 5 * 3 * C^2 * (8 / sqrt(big(43)) + 2 - 2)
    @test d.kinetic == Float64(kinetic)
    @test d.total ≈ d.kinetic + d.field rtol = 2eps()
end

# After one substep, the momentum of this light particle is 5e7*m*C, and the second one makes it
# three times as large. Above 9.5e7*m*C, the rounded speed is that of light.
@testset "A later substep that fails undoes the earlier ones" begin
    function light(n_sub)
        ps = ParticleSet{3,Float64}(1; q = 1, m = 1 / 1.6e9)
        foreach(x -> fill!(x, 0), ps.x)
        ps.weight .= 2.0^-60
        mine, options = share([ps]), (; neutrality = :neutralize, relativistic = true, n_sub)
        model = distributed_empic(pencils(), mine; grid_dc = :project, c = C, options...)
        # The electric field is strongest at the particle, where no magnetic field arises.
        fill_cells!(cell -> cospi(cell[3] / 2), model.E[2])
        return init_empic!(model, mine)
    end
    single, double = light(1), light(2)
    step_empic!(single, single.owners, 1 / 8)
    @test_throws on_rank(0, "subluminal") step_empic!(single, single.owners, 1 / 8)
    before = state(double)
    @test_throws on_rank(0, "subluminal") step_empic!(double, double.owners, 1 / 4)
    @test isempty(differences(state(double), before))
end

"Return a model after a step, or before its first one."
function started(; dt = 1 / 8, options...)
    mine = share(plasma())
    model = electromagnetic(mine; neutrality = :neutralize, options...)
    init_empic!(model, mine)
    return iszero(dt) ? model : step_empic!(model, mine, dt)
end
advance!(model, dt = 1 / 8) = step_empic!(model, model.owners, dt)

@testset "The fast steps must reach the saved electromagnetic clock" for n_sub in (1, 2)
    build() = started(; n_sub)
    check_pic_clock(build, advance!, electromagnetic_diagnostics, repartition_empic!, n_sub)
end

@testset "Without fields, the residuals are the density and its change" begin
    model = started()
    foreach(field -> fill!(parent(field), 0), (model.E..., model.J..., model.rho_n))
    # A field can belong to the wave, but not to the mean.
    fill_cells!(cell -> 1 / 4 + cospi(cell[1] / 3) / 8, model.rho_np1)
    d = electromagnetic_diagnostics(model, model.owners)
    @test [d.unresolved_density_max, d.gauss_residual_max] ≈ [1 / 4, 1 / 8] rtol = 16eps()
    @test d.continuity_residual_max == d.continuity_source_max
    @test d.continuity_source_max ≈ 3 / 8 rtol = 16eps()
end

@testset "Every rank learns of an argument that one rank refuses" begin
    mine, rest = share(plasma()), without_particles(plasma())
    build(species = mine; options...) = electromagnetic(species; options...)
    fast = share(plasma())
    foreach(ps -> fill!(ps.v[2], 2), fast)
    # The waves of a very large box have small wave numbers, which divide the charge.
    grid = distributed_fourier_grid(N, 1e3 .* LENGTHS)
    huge = init_empic!(distributed_empic(grid, rest; grid_dc = :project), rest)
    check_inputs(
        on_rank(1, "must be CIC(), TSC() or PCS()") => () -> build(; shape = faulty(NGP(), CIC())),
        on_rank(1, "a Vector of 3D ParticleSets") => () -> build(faulty(Tuple(mine), mine)),
        on_rank(1, "nothing or a vector of Bool") => () -> build(; mobile = faulty(1, nothing)),
        on_rank(1, "one Boolean per species") => () -> build(; mobile = trues(faulty(3, 2))),
        on_rank(1, "stored zero velocity") => () -> build(; mobile = [true, RANK != 1]),
        on_rank(1, "neutrality must be") => () -> build(; neutrality = faulty(:none, :require)),
        on_rank(1, "must explicitly be :project") => () -> build(; grid_dc = faulty(1, :project)),
        on_rank(1, "relativistic must be Bool") => () -> build(; relativistic = faulty(1, true)),
        on_rank(1, "n_sub must be a positive Int") => () -> build(; n_sub = faulty(0, 1)),
        on_rank(1, "n_sub must be a positive Int") => () -> build(; n_sub = faulty(true, 1)),
        on_rank(1, "n_sub must be a positive Int") => () -> build(; n_sub = faulty(1.0, 1)),
        on_rank(1, "must be real") => () -> build(; c = faulty("2", 2)),
        on_rank(1, "must be real") => () -> build(; background_charge = faulty("1", 1)),
        on_rank(1, "must be real") => () -> build(; charge_rtol = faulty("1", 1)),
        on_rank(1, "c must be finite and positive") => () -> build(; c = faulty(0, 2)),
        on_rank(1, "must be finite") => () -> build(; background_charge = faulty(Inf, 1)),
        on_rank(1, "finite and non-negative") => () -> build(; charge_rtol = faulty(-1, 1)),
        on_rank(1, "subluminal") => () -> build(faulty(fast, mine); relativistic = true),
        on_rank(1, "configuration differs") => () -> build(; n_sub = faulty(2, 1)),
        on_rank(1, "nearest rounding") => () -> without_subnormals(build),
        "initialize distributed electromagnetic PIC" => () -> advance!(build()),
        "requires neutral total charge" => () -> init_empic!(build(), mine),
        "finite FFT multiplier bound" => () -> advance!(huge, 5e-308),
    )
end

@testset "A refused call changes nothing on any rank" begin
    model = started()
    before = state(model)
    limit = maxwell_cfl(model)
    @test limit ≈ 2 / (C * hypot((2pi .* (2, 2, 1) ./ LENGTHS)...)) rtol = 4eps()
    check_inputs(
        on_rank(1, "dt must be real") => () -> advance!(model, faulty("1", 1 / 8)),
        on_rank(1, "requires finite dt") => () -> advance!(model, faulty(NaN, 1 / 8)),
        on_rank(1, "requires nonnegative dt") => () -> advance!(model, faulty(-1, 1 / 8)),
        on_rank(1, "not resolved") => () -> advance!(model, faulty(1e-308, 1 / 8)),
        on_rank(1, "strictly below") => () -> advance!(model, faulty(limit, 1 / 8)),
        on_rank(1, "does not advance the clock") => () -> advance!(model, faulty(1e-18, 1 / 8)),
        on_rank(1, "configuration differs") => () -> advance!(model, faulty(1 / 16, 1 / 8)),
    )
    @test advance!(model, 0) === model
    @test isempty(differences(state(model), before))
    @test_throws "not resolved" advance!(started(; dt = 0, n_sub = 4), 6e-308)

    lose!(ps) = foreach(pop!, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    leave!(ps) = ps.x[2][1] += LENGTHS[2] / 2 # Rank 1 holds the cells with small y.
    diagnose(m) = electromagnetic_diagnostics(m, m.owners)
    start!(m) = init_empic!(m, m.owners)
    rest(; options...) = started(; dt = 0, options...)
    relativistic() = started(; relativistic = true)
    for (message, operation, build, damage!) in (
        ("weights must be finite", advance!, started, m -> m.owners[2].weight[1] = -1),
        ("owners or factors changed", advance!, started, m -> m.owners[1].q = 2),
        ("particle count changed", advance!, started, m -> lose!(m.owners[1])),
        ("subluminal", advance!, relativistic, m -> m.owners[1].v[1][1] = 2),
        ("lower-cell anchor owner", advance!, started, m -> leave!(m.owners[1])),
        ("lower-cell anchor owner", diagnose, started, m -> leave!(m.owners[2])),
        ("must be finite", start!, rest, m -> parent(m.E[3])[1] = NaN),
        ("must be finite", start!, rest, m -> parent(m.B[1])[1] = Inf),
        ("must be finite", advance!, started, m -> parent(m.E[2])[1] = NaN),
        ("must be finite", advance!, started, m -> parent(m.B[3])[1] = NaN),
        ("must be finite", advance!, started, m -> parent(m.J[1])[1] = NaN),
        ("must be finite", advance!, started, m -> parent(m.rho_n)[1] = NaN),
        ("must be finite", advance!, started, m -> parent(m.rho_np1)[1] = NaN),
        ("current must be stored zero", advance!, rest, m -> parent(m.J[2])[1] = 1),
        ("endpoints must be identical", advance!, rest, m -> parent(m.rho_n)[1] += 1),
        ("clock is invalid", advance!, started, m -> m.step[] = -1),
        ("strictly sub-CFL", advance!, started, m -> (m.time[] = 9; m.last_dt[] = 1)),
        ("configuration differs", advance!, started, m -> m.time[] = 9),
    )
        damaged = build()
        RANK == 1 && damage!(damaged)
        held = state(damaged)
        @test_throws on_rank(1, message) operation(damaged)
        @test isempty(differences(state(damaged), held))
    end

    # In very strong fields, the derivatives exceed the largest number, or particles move as fast
    # as light within the rounding error.
    for (message, strength, options) in
        (("materialized curl", 1e308, (;)), ("subluminal", 1e100, (; relativistic = true)))
        strong = rest(; options...)
        foreach(E -> parent(E) .*= strength, strong.E)
        held = state(strong)
        @test_throws message advance!(strong)
        @test isempty(differences(state(strong), held))
    end

    # The change of a density is rounded once and divided by the scale of the transform.
    old, new = distributed_field(model.g), distributed_field(model.g)
    transform(scale) = EXT._pencil_empic_source_forward!(model, old, new, scale, "Transform")
    RANK == 1 && (parent(new)[1] = nextfloat(0.0))
    @test_throws on_rank(1, "loses nonzero range") transform(4.0)
    RANK == 1 && (parent(new)[1] = 1e308; parent(old)[1] = -1e308)
    @test_throws on_rank(1, "difference is not finite") transform(1.0)
end

@testset "The files must fit the model and be states that it can reach" begin
    changed(; changes...) = record -> merge(record, changes)
    # The files of the electrostatic model test these common checks in detail.
    refused = [
        on_rank(1, "checkpoint rank mismatch") => changed(; rank = 0),
        on_rank(1, "n_sub does not match the model") => changed(; n_sub = 2),
    ]
    refused_manifests = ["clock is invalid" => changed(; time = -1.0)]
    check_restart(started, advance!; refused, refused_manifests)

    model = started(; dt = 1 / 4, n_sub = 2)
    check_manifest(
        model,
        "strictly sub-CFL" => changed(; time = 1.0, last_dt = 1.0),
        "common substep history" => changed(; time = 1 / 2),
        "common substep history" => changed(; time = 1 / 8, step = 2),
        "n_sub does not match the model" => changed(; n_sub = 1),
        "schema does not match the model" => changed(; schema = 1),
    )
end

@testset "A model moves only to one with the same physics" begin
    source, grid = started(), pencils(; process_grid = SLICES)
    destination(grid = grid; options...) =
        electromagnetic(without_particles(plasma()); grid, neutrality = :neutralize, options...)
    target = destination()
    before = state(target)
    reversed = MPI.Comm_split(MPI.COMM_WORLD, 0, -RANK) # The ranks in reverse order.
    strange = started()
    RANK == 1 && (parent(strange.rho_np1)[1] += 1) # Rank 2 receives this cell.
    move!(target, source) = () -> repartition_empic!(target, source)
    check_inputs(
        "identical or congruent communicators" =>
            move!(destination(pencils(; comm = reversed)), source),
        "matching physical configuration" => move!(destination(; n_sub = 2), source),
        "matching physical configuration" => move!(destination(; mobile = [true, false]), source),
        "independent source and destination particles" => move!(source, source),
        on_rank(2, "differs from current particle deposition") => move!(target, strange),
    )
    @test isempty(differences(state(target), before))
end
