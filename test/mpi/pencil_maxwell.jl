# Electromagnetic waves in vacuum on fields that are divided between 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
using LinearAlgebra: cross, norm, normalize
include("../support/pencil_fields.jl")

const N, LENGTHS, C = (6, 5, 4), (3.0, 5.0, 7.0), 2
const GRID = distributed_fourier_grid(N, LENGTHS)
const DT = 1 / 8 # The largest stable step is 0.2013.

# The wave vector K, and two directions P and W across it. P is a unit vector.
const MODES = (1, -2, 1)
const K = collect(2pi .* MODES ./ LENGTHS)
const P = normalize(cross(K, [0, 0, 1]))
const W = cross(K, P)
phase(cell) = 2pi * sum(MODES .* cell ./ N)

# A wave with the amplitudes e and b across K. The parts along K have a divergence.
electric(e, q) = ntuple(d -> cell -> e * P[d] * cos(phase(cell)) + q * K[d] * sin(phase(cell)), 3)
magnetic(b, r) = ntuple(d -> cell -> b * W[d] * sin(phase(cell)) + r * K[d] * cos(phase(cell)), 3)

function wave(e = 1, q = 0.1, b = 0.2, r = 0.3; grid = GRID, c = C)
    model = distributed_maxwell_vacuum(grid; c)
    foreach(fill_cells!, electric(e, q), model.fields.E)
    foreach(fill_cells!, magnetic(b, r), model.fields.B)
    return model
end

components(model) = (model.fields.E..., model.fields.B...)
state(model) = contents(model.fields, model.time, model.step)

@testset "A step turns the wave and keeps the part with a divergence" begin
    e, q, b, r = 1, 0.1, 0.2, 0.3
    model, k2 = wave(e, q, b, r), sum(abs2, K)
    # The curls of P*cos and W*sin are -W*sin and -k2*P*cos, and those along K are zero.
    for dt in (DT, DT / 2)
        b += dt / 2 * e
        e -= dt * C^2 * k2 * b
        b += dt / 2 * e
        @test step_maxwell!(model, dt) === model
    end
    @test maximum(largest_error.(electric(e, q), model.fields.E)) <= 64eps()
    @test maximum(largest_error.(magnetic(b, r), model.fields.B)) <= 64eps()
    result = distributed_maxwell_diagnostics(model)
    @test (result.time, result.step) == (3DT / 2, 2)
    # The means of cos^2 and sin^2 are 1/2, and W is as long as K.
    energy = prod(LENGTHS) / 4 * (e^2 + k2 * (q^2 + C^2 * (b^2 + r^2)))
    @test result.energy ≈ energy rtol = 64eps()
    largest(f) = maximum(I -> abs(f(phase(Tuple(I) .- 1))), CartesianIndices(N))
    @test result.max_divE ≈ q * k2 * largest(cos) rtol = 64eps()
    @test result.max_divB ≈ r * k2 * largest(sin) rtol = 64eps()
end

@testset "Without a resolved derivative, a step of any length keeps every bit" begin
    # This is so for two cells along each axis. The first value is -0.0.
    model = distributed_maxwell_vacuum(distributed_fourier_grid((2, 2, 2), (1.0, 2.0, 4.0)))
    numbers = [cell -> -marker(c)(cell) for c = 0:5]
    foreach(fill_cells!, numbers, components(model))
    before = contents(model.fields)
    @test maxwell_cfl(model) == Inf
    @test step_maxwell!(model, 1e3) === model
    @test isempty(differences(contents(model.fields), before))
    @test (model.time[], model.step[]) == (1e3, 1)
    # These few binary digits make the energy exact. Each cell has the volume 1.
    cells = [Tuple(I) .- 1 for I in CartesianIndices((2, 2, 2))]
    @test em_field_energy(model) == sum(number(cell)^2 for number in numbers, cell in cells) / 2
    RANK == 1 && fill!(parent(model.fields.B[3]), 1e200)
    @test em_field_energy(model) == Inf
end

@testset "A refused call changes no field and no clock on any rank" begin
    model = wave()
    before = state(model)
    limit = maxwell_cfl(model)
    # With 6, 5 and 4 cells, the shortest waves with a derivative have the modes 2, 2 and 1.
    @test limit ≈ 2 / (C * norm(2pi .* (2, 2, 1) ./ LENGTHS)) rtol = 4eps()
    step(dt) = step_maxwell!(model, dt)
    build(c) = distributed_maxwell_vacuum(GRID; c)
    check_inputs(
        "strictly below" => () -> step(limit),
        on_rank(1, "dt must be finite and positive") => () -> step(faulty(0, DT)),
        on_rank(1, "dt must be real") => () -> step(faulty("1", DT)),
        on_rank(1, "configuration differs") => () -> step(faulty(DT / 2, DT)),
        on_rank(1, "nearest rounding") => () -> without_subnormals(() -> step(DT)),
        on_rank(1, "c must be finite and positive") => () -> build(faulty(0, 1)),
        on_rank(1, "c must be real") => () -> build(faulty("1", 1)),
        on_rank(1, "configuration differs") => () -> build(faulty(2, 1)),
        on_rank(1, "nearest rounding") => () -> without_subnormals(() -> build(1)),
    )
    @test isempty(differences(state(model), before))
    @test step(prevfloat(limit)) === model

    # The state of rank 1 can be invalid, or differ from that of the other ranks.
    advance!(m) = step_maxwell!(m, DT)
    for (message, operation, damage!) in (
        ("must be finite", advance!, m -> parent(m.fields.B[3])[1] = NaN),
        ("must be finite", em_field_energy, m -> parent(m.fields.E[1])[1] = Inf),
        ("time must be finite", advance!, m -> m.time[] = NaN),
        ("time must be finite", em_field_energy, m -> m.time[] = -1),
        ("step count cannot advance", advance!, m -> m.step[] = typemax(Int)),
        ("step must be nonnegative", em_field_energy, m -> m.step[] = -1),
        ("configuration differs", advance!, m -> m.time[] = 1),
        ("configuration differs", em_field_energy, m -> m.step[] = 1),
    )
        damaged = wave()
        RANK == 1 && damage!(damaged)
        held = state(damaged)
        @test_throws on_rank(1, message) operation(damaged)
        @test isempty(differences(state(damaged), held))
    end

    # The curl of a strong field, or the field after a step, can exceed the largest number.
    for (message, strong, dt) in (
        ("finite materialized curl", wave(1.5e308, 0, 0, 0), DT),
        ("stage is not finite", wave(0, 0, 1e150, 0; c = 1e160), 2e-161),
    )
        held = state(strong)
        @test_throws message step_maxwell!(strong, dt)
        @test isempty(differences(state(strong), held))
    end
end

# The same cells in four slices along z instead of two parts along y and z.
const COPY = MPI.Comm_dup(MPI.COMM_WORLD)
const SLICES = distributed_fourier_grid(N, LENGTHS; comm = COPY, process_grid = (1, 4))

function marked_model(grid)
    model = distributed_maxwell_vacuum(grid; c = C)
    mark!(components(model))
    model.time[], model.step[] = 3, 4
    return model
end
has_marks(model) = is_marked(components(model)) && (model.time[], model.step[]) == (3, 4)

@testset "A restart continues the same fields" begin
    changed(name, value) = record -> merge(record, NamedTuple{(name,)}((value,)))
    refused = [
        on_rank(1, "phase differs from the manifest") => changed(:time, 0.0),
        on_rank(1, "c does not match the model") => changed(:c, 3.0),
        on_rank(1, "fields must be finite") => saved -> (saved.fields.B[3][1] = NaN; saved),
    ]
    clock = "time must be finite, nonnegative and Float64"
    refused_manifests = [
        clock => changed(:time, -1.0),
        clock => changed(:time, Inf),
        clock => changed(:time, 1),
        "step must be a nonnegative Int" => changed(:step, -1),
        "step must be a nonnegative Int" => changed(:step, 1.0),
    ]
    check_restart(wave, model -> step_maxwell!(model, DT); refused, refused_manifests)

    in_directory() do directory
        save_mpi_checkpoint(directory, marked_model(GRID))
        load!(model; options...) = load_mpi_checkpoint!(model, directory; options...)
        sliced = distributed_maxwell_vacuum(SLICES; c = C)
        check_inputs(
            "c does not match the model" => () -> load!(wave(; c = 3)),
            "c does not match the model" => () -> load!(wave(; c = 3); repartition = true),
            "owned_ranges does not match the model" => () -> load!(sliced),
            on_rank(1, "must be Bool") => () -> load!(sliced; repartition = faulty(1, true)),
        )
        # Each slice comes from two files.
        @test load!(sliced; repartition = true) === sliced
        @test has_marks(sliced)
    end
    # A model that has not started can be saved too, but only if its clock agrees on all ranks.
    in_directory() do directory
        unmoved, uneven = wave(), wave()
        RANK == 1 && (uneven.time[] = 1)
        differs = on_rank(1, "configuration differs")
        @test_throws differs save_mpi_checkpoint(directory, uneven)
        save_mpi_checkpoint(directory, unmoved)
        model = load_mpi_checkpoint!(marked_model(GRID), directory)
        @test isempty(differences(state(model), state(unmoved)))
    end
    in_directory() do directory
        on_two_ranks() do comm
            model = marked_model(distributed_fourier_grid(N, LENGTHS; comm))
            save_mpi_checkpoint(directory, model)
        end
        model = distributed_maxwell_vacuum(GRID; c = C)
        @test_throws "nranks does not match the model" load_mpi_checkpoint!(model, directory)
        @test has_marks(load_mpi_checkpoint!(model, directory; repartition = true))
    end
end

@testset "A model can move to another division of the cells" begin
    source, sliced = marked_model(GRID), distributed_maxwell_vacuum(SLICES; c = C)
    @test repartition_maxwell!(sliced, source) === sliced
    @test has_marks(sliced) && has_marks(source)

    # Refused calls keep the destination. The last one has a source that is damaged.
    comm = MPI.Comm_split(MPI.COMM_WORLD, 0, -RANK) # The ranks in reverse order.
    reversed = distributed_maxwell_vacuum(distributed_fourier_grid(N, LENGTHS; comm); c = C)
    faster = distributed_maxwell_vacuum(SLICES; c = 3)
    foreach(fill_cells!, electric(1, 0), source.fields.E)
    source.step[] = 5
    damaged = wave()
    RANK == 1 && (parent(damaged.fields.E[2])[1] = NaN)
    check_inputs(
        "requires two different models" => () -> repartition_maxwell!(sliced, sliced),
        "matching grid, precision and speed" => () -> repartition_maxwell!(faster, source),
        "identical or congruent communicators" => () -> repartition_maxwell!(reversed, source),
        on_rank(1, "must be finite") => () -> repartition_maxwell!(sliced, damaged),
    )
    @test has_marks(sliced)
end
