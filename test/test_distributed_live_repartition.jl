using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Included by test_distributed_models_core.jl after the three checkpoint
# repartition files, whose global bit observers and continuation check it uses.

# Two process grids that use every rank, fit the 4^3 fixture and differ.
function _live_process_grids(comm)
    ranks = MPI.Comm_size(comm)
    narrow = max(1, ranks ÷ 4)
    return (narrow, ranks ÷ narrow), (ranks ÷ narrow, narrow)
end

_live_grid(comm, process_grid) =
    distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm, process_grid)
_live_owned(field) = PencilArrays.range_local(field, PencilArrays.LogicalOrder())

# One rank rejects. Every rank must leave the collective call with an error.
Base.@nospecializeinfer function _live_rejects(@nospecialize(transfer), comm)
    caught = _pencil_caught(transfer)
    @test caught isa Exception
    @test MPI.Allreduce(Int(caught isa ArgumentError), +, comm) >= 1
    return nothing
end

@testset "Live Maxwell transfer between process grids" begin
    comm = MPI.COMM_WORLD
    peers = MPI.Comm_dup(comm)
    first_grid, second_grid = _live_process_grids(comm)
    source = distributed_maxwell_vacuum(_live_grid(comm, first_grid); c = 1.0)
    for c = 1:3
        _pencil_fill_mode!(source.fields.E[c], i -> c * cospi(i[mod1(c + 1, 3)] / 2) / 16)
        _pencil_fill_mode!(source.fields.B[c], i -> c * sinpi(i[mod1(c + 2, 3)] / 2) / 32)
    end
    step_maxwell!(source, 1 / 32)
    expected = _maxwell_repartition_bits(source, comm)

    # A congruent communicator keeps the rank order but is a separate handle.
    model = distributed_maxwell_vacuum(_live_grid(peers, second_grid); c = 1.0)
    fields = (model.fields.E..., model.fields.B...)
    parents, time, step = map(parent, fields), model.time, model.step
    moved = _live_owned(first(fields)) != _live_owned(source.fields.E[1])
    @test MPI.Allreduce(Int(moved), MPI.MAX, comm) == 1
    foreach(a -> fill!(a, NaN), parents)
    time[], step[] = 5 / 8, 3
    before = map(copy, parents)
    unchanged() = isequal(map(parent, fields), before) && time[] == 5 / 8 && step[] == 3

    sample = parent(source.fields.E[1])
    saved = first(sample)
    MPI.Comm_rank(comm) == 1 && (sample[1] = NaN)
    _live_rejects(() -> repartition_maxwell!(model, source), comm)
    MPI.Comm_rank(comm) == 1 && (sample[1] = saved)
    @test unchanged()
    slower = distributed_maxwell_vacuum(_live_grid(comm, second_grid); c = 0.5)
    @test_throws ArgumentError repartition_maxwell!(slower, source)
    @test_throws ArgumentError repartition_maxwell!(source, source)
    @test _maxwell_repartition_bits(source, comm) == expected

    @test repartition_maxwell!(model, source) === model
    @test all(i -> parent(fields[i]) === parents[i], 1:6)
    @test model.time === time && model.step === step && time[] == 1 / 32 && step[] == 1
    @test _maxwell_repartition_bits(model, comm) == expected
    @test _maxwell_repartition_bits(source, comm) == expected
    step_maxwell!(source, 3 / 128)
    step_maxwell!(model, 3 / 128)
    reference = reinterpret(Float64, _maxwell_repartition_bits(source, comm))
    continued = reinterpret(Float64, _maxwell_repartition_bits(model, comm))
    @test time[] == 7 / 128 && step[] == 2
    @test maximum(abs, continued .- reference) <= 512eps(Float64) * maximum(abs, reference)
end

# Move one initialized particle model to the other process grid. `corrupt` gives
# an inadmissible value for the stored density that the transfer must check.
Base.@nospecializeinfer function _live_particle_transfer(
    @nospecialize(build),
    @nospecialize(start!),
    @nospecialize(advance!),
    @nospecialize(transfer!),
    @nospecialize(arrays),
    @nospecialize(density),
    @nospecialize(corrupt),
    @nospecialize(bits),
    comm,
)
    first_grid, second_grid = _live_process_grids(comm)
    source_species = _pencil_charged_species(comm)
    source = build(_live_grid(comm, first_grid), source_species)
    start!(source, source_species)
    advance!(source, source_species, 1 / 32)
    expected = bits(source, source_species, comm)

    species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
    model = build(_live_grid(comm, second_grid), species)
    fields, owner = arrays(model), only(species)
    parents = map(parent, fields)
    phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
    before = _pencil_boundary(fields, species, phase, ())
    moved = _live_owned(density(model)) != _live_owned(density(source))
    @test MPI.Allreduce(Int(moved), MPI.MAX, comm) == 1

    sample = parent(density(source))
    saved = first(sample)
    MPI.Comm_rank(comm) == 1 && (sample[1] = corrupt(saved))
    _live_rejects(() -> transfer!(model, source), comm)
    MPI.Comm_rank(comm) == 1 && (sample[1] = saved)
    @test isequal(_pencil_boundary(fields, species, phase, ()), before)
    @test_throws ArgumentError transfer!(source, source)
    @test bits(source, source_species, comm) == expected

    @test transfer!(model, source) === model
    @test only(species) === owner && only(model.owners) === owner
    @test all(i -> parent(fields[i]) === parents[i], eachindex(fields))
    @test phase === (model.initialized, model.primed, model.last_dt, model.time, model.step)
    @test model.initialized[] && model.primed[] && model.step[] == 1
    @test model.time[] == model.last_dt[] == 1 / 32
    @test bits(model, species, comm) == expected
    @test bits(source, source_species, comm) == expected
    _pencil_inventory(species, density(model), comm)

    advance!(source, source_species, 3 / 128)
    advance!(model, species, 3 / 128)
    @test model.step[] == 2 && model.time[] == 7 / 128 && model.last_dt[] == 3 / 128
    reference = bits(source, source_species, comm)
    _repartition_continuation_check(bits(model, species, comm), reference)
    _pencil_inventory(species, density(model), comm)
    return nothing
end

@testset "Live particle transfer between process grids" begin
    comm = MPI.COMM_WORLD
    neutral = (; grid_dc = :project, background_charge = -1.0, charge_rtol = 0.0)
    @testset "Electrostatic" begin
        _live_particle_transfer(
            (g, species) -> distributed_electrostatic_pic(g, species; neutral...),
            init_espic!,
            step_espic!,
            repartition_espic!,
            model -> (model.E..., model.rho),
            model -> model.rho,
            value -> value + 1 / 64,
            _pencil_global_es_snapshot,
            comm,
        )
    end
    @testset "Electromagnetic" begin
        function start!(model, species)
            _pencil_fill_mode!(model.E[2], i -> cospi(i[1] / 2) / 64)
            _pencil_fill_mode!(model.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
            return init_empic!(model, species)
        end
        _live_particle_transfer(
            (g, species) -> distributed_empic(g, species; c = 1.0, neutral...),
            start!,
            step_empic!,
            repartition_empic!,
            model -> (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1),
            model -> model.rho_np1,
            value -> value + 1 / 64,
            _empic_repartition_bits,
            comm,
        )
    end
    @testset "Isothermal hybrid" begin
        physics = HybridModel(IsothermalElectrons(1 / 8); nfloor = 1 / 16)
        function start!(model, species)
            _pencil_fill_mode!(model.fields.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
            return init!(model, species)
        end
        _live_particle_transfer(
            (g, species) -> distributed_hybrid(g, species, physics),
            start!,
            (model, species, dt) -> step!(model, species, dt; NB = 2),
            repartition_hybrid!,
            model -> begin
                f = model.fields
                (f.B..., f.E..., f.n, f.ui..., f.pe, f.J..., f.gradp..., f.ninv)
            end,
            model -> model.fields.n,
            _ -> 1 / 32,
            _hybrid_repartition_bits,
            comm,
        )
    end
end

# Place `count(y, z)` markers in the first cell along x of every owned (y, z) column.
function _live_columns(count, owned)
    cells = [(y, z) for z in owned[3] for y in owned[2] for _ = 1:count(y, z)]
    ps = ParticleSet{3,Float64}(length(cells); q = 1, m = 1)
    for (p, (y, z)) in enumerate(cells)
        ps.x[1][p], ps.x[2][p], ps.x[3][p] = 1 / 8, (y - 1 / 2) / 4, (z - 1 / 2) / 4
    end
    return [ps]
end

@testset "Rebalancing picks the least loaded process grid" begin
    comm = MPI.COMM_WORLD
    ranks = MPI.Comm_size(comm)
    choices = [(p, ranks ÷ p) for p = 1:min(ranks, 4) if ranks % p == 0 && ranks ÷ p <= 4]
    # Read each layout's real peak from the ranges its own grid assigns.
    grids = [_live_grid(comm, choice) for choice in choices]
    owned = [_live_owned(g.physical) for g in grids]
    for count in ((y, z) -> y == 2 ? 9 : 1, (y, z) -> z == 3 ? 9 : 1, (y, z) -> 2)
        total = sum(count(y, z) for y = 1:4, z = 1:4)
        peaks = map(owned) do box
            MPI.Allreduce(sum(count(y, z) for y in box[2], z in box[3]), MPI.MAX, comm)
        end
        for (current, g) in enumerate(grids)
            species = _live_columns(count, owned[current])
            plan = pencil_rebalance_plan(g, species)
            improves = minimum(peaks) < peaks[current]
            best = improves ? argmin(peaks) : current
            @test plan.process_grid == choices[best]
            @test plan.previous_process_grid == choices[current]
            @test plan.previous_max_markers == peaks[current]
            @test plan.max_markers == minimum(peaks)
            @test plan.total_markers == total && plan.changed == improves
        end
    end
    # Rank 1 holds one marker that belongs to rank 0.
    g, box = first(grids), first(owned)
    species = _live_columns((y, z) -> 1, box)
    corner = MPI.bcast((first(box[2]), first(box[3])), 0, comm)
    if MPI.Comm_rank(comm) == 1
        ps = only(species)
        ps.x[2][1], ps.x[3][1] = (corner .- 1 / 2) ./ 4
    end
    _live_rejects(() -> pencil_rebalance_plan(g, species), comm)
end

@testset "A Fourier grid on part of the ranks" begin
    comm = MPI.COMM_WORLD
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    active = ranks ÷ 2
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    cells = with_active_distributed_fourier_grid(n, L; comm, process_grid = (1, active)) do g, place
        @test (place.parent_rank, place.parent_size) == (rank, ranks)
        @test place.active_count == active && place.process_grid == (1, active)
        @test (g === nothing) == (place.active_comm === nothing) == (rank >= active)
        @test place.active_rank === (rank < active ? rank : nothing)
        if g !== nothing
            @test MPI.Comm_size(place.active_comm) == active
            rho = distributed_field(g)
            E = ntuple(_ -> distributed_field(g), 3)
            # div(E) = rho for one resolved mode along z.
            _pencil_fill_mode!(rho, i -> cospi(i[3] / 2))
            distributed_poisson_field!(E, rho, g)
            @test place.owned == _live_owned(rho)
            field = map(PencilArrays.global_view, E)
            for I in CartesianIndices(field[3])
                @test abs(field[3][I] - sinpi((I[3] - 1) / 2) / 2π) <= 64eps()
                @test abs(field[1][I]) <= 64eps() && abs(field[2][I]) <= 64eps()
            end
        end
        return prod(length, place.owned)
    end
    @test MPI.Allreduce(cells, +, comm) == prod(n)
    @test (cells == 0) == (rank >= active)

    # Two cells per split axis admit at most four ranks.
    count = with_active_distributed_fourier_grid((2, 2, 4), L; comm) do _, place
        place.active_count
    end
    @test count == min(ranks, 4)
    _live_rejects(comm) do
        with_active_distributed_fourier_grid(n, L; comm, process_grid = (1, active)) do _, _
            rank == 0 && throw(ArgumentError("callback failure"))
            return nothing
        end
    end
    @test_throws ArgumentError with_active_distributed_fourier_grid(
        (g, place) -> nothing,
        n,
        L;
        comm,
        process_grid = (1, ranks + 1),
    )
end
