using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Ion injection of the native mixed Hall PIC and restart on another rank count. A sample
# depends only on the seed and the particle ID, so one rank and all ranks must hold the
# same newborn ions bit for bit. Uses the models of the controller and boundary tests.

# Every ion as one column (id, x, v, weight, tag), in ID order on every rank.
function _mhi_markers(sim)
    ps = only(mixed_hall_pic_state(sim).species)
    columns = (Float64.(ps.id), ps.x..., ps.v..., ps.weight, Float64.(ps.tag))
    rows = permutedims(hcat(columns...))
    counts = MPI.Allgather(Cint(length(rows)), sim.op.comm)
    gathered = zeros(size(rows, 1), sum(counts) ÷ size(rows, 1))
    MPI.Allgatherv!(rows, MPI.VBuffer(gathered, counts), sim.op.comm)
    return sortslices(gathered; dims = 2)
end

# Compare the owned part of distributed fields with the same nodes of one-rank fields.
function _mhi_same_fields(split, whole)
    return all(zip(split, whole)) do (a, b)
        part, full = PencilArrays.global_view(a), PencilArrays.global_view(b)
        all(I -> part[I] == full[I], CartesianIndices(part))
    end
end

# Values of a report or phase that `isequal` can compare.
function _mhi_wire(value)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    return ext._mixed_pic_checkpoint_wire(value)
end

@testset "Distributed mixed Hall ion injection" begin
    ensure_mpi_initialized!()
    h, comm = 1 / 8, MPI.COMM_WORLD
    # Cold beams without fields fly straight, 8 ions from the left and 12.5 from the right
    # in every step. Right ions cross the whole domain in 0.8 steps.
    low = OpenHallReservoir(1 / 2, 2.0, 0.0; tangent_drift = (1.0, 0.0), weight = 1 / 64)
    high = OpenHallReservoir(5 / 32, 10.0, 0.0; weight = 1 / 64, tag = UInt32(7))
    build(ranks; options...) = _mhb_model(
        ranks,
        IsothermalElectrons(0.0);
        sources = ((low, high),),
        reservoir_seed = 11,
        max_births = 64,
        max_particles = 256,
        max_draws = 4096,
        options...,
    )
    sim, whole = build(comm), build(MPI.COMM_SELF)
    step!(sim, h)
    step!(whole, h)
    state = mixed_hall_pic_state(sim)
    report = state.report
    @test map(row -> row.count, report.born) == [8, 12]
    @test report.born[1].momentum == (1 // 4, 1 // 8, 0)
    @test report.born[1].kinetic == 5 // 16 && report.born[2].kinetic == 75 // 8
    @test report.born[2].momentum == (-15 // 8, 0, 0)
    phase = state.reservoir_phase
    @test phase.alpha == (0, 1 // 2) && phase.next_index == (85,) && phase.elapsed == 1 // 8

    first_ions = _mhi_markers(sim)
    left, right = first_ions[:, 65:72], first_ions[:, 73:end]
    @test left[1, :] == 65:72 && issubset(right[1, :], 73:84)
    @test left[4:8, :] == repeat([2, 1, 0, 1 / 64, 0], 1, 8)
    @test right[4:8, :] == repeat([-10, 0, 0, 1 / 64, 7], 1, size(right, 2))
    @test all(x -> 0 <= x < 1 / 4, left[2, :]) && all(x -> 0 <= x <= 1, right[2, :])
    @test all(y -> 0 <= y < 1, first_ions[3, :])
    crossed = 12 - size(right, 2)
    @test map(row -> row.count, report.exits) == [crossed, 0]
    @test report.exits[1].kinetic == crossed * 25 // 32
    @test report.ion_after.mass == 1 + 20 // 64 - crossed // 64

    step!(sim, h)
    step!(whole, h)
    second = mixed_hall_pic_state(sim)
    @test map(row -> row.count, second.report.born) == [8, 13]
    @test second.reservoir_phase.alpha == (0, 0)
    @test second.reservoir_phase.next_index == (106,)
    moved = _mhi_markers(sim)
    @test moved[:, 1:64] == first_ions[:, 1:64]
    @test moved[2, 65:72] == left[2, :] .+ 1 / 4
    @test moved[3, 65:72] ≈ mod.(left[3, :] .+ 1 / 8, 1) rtol = 1e-14

    alone = mixed_hall_pic_state(whole)
    @test _mhi_markers(whole) == moved
    stored(fields) = (fields.n, fields.B...)
    @test _mhi_same_fields(stored(second.fields), stored(alone.fields))
    receipt(r) = _mhi_wire((r.born, r.exits, r.reservoir_draws, r.ion_after, r.ion_energy_injected))
    @test isequal(receipt(second.report), receipt(alone.report))

    # A planned birth, particle or draw over its limit leaves the state unchanged.
    limits = (
        (max_births = 19,) => ArgumentError,
        (max_particles = 83,) => ArgumentError,
        (max_draws = Int(report.reservoir_draws) - 1,) =>
            HybridPlasmaPIC.ReservoirDrawBudgetError,
    )
    for (limit, failure) in limits
        limited = build(comm; limit...)
        before = mixed_hall_pic_state(limited)
        @test_throws failure step!(limited, h)
        @test mixed_hall_pic_state(limited) === before
    end

    # The left beam runs only in the first half of the first step, then twice as strong.
    profile = (times = (0, 1 / 16, 1 / 8, 1), multipliers = (1, 0, 2))
    pulsed = build(comm; source_flux_profiles = ((profile, nothing),))
    step!(pulsed, h)
    @test map(row -> row.count, mixed_hall_pic_state(pulsed).report.born) == [4, 12]
    pulse = _mhi_markers(pulsed)[:, 65:68]
    @test pulse[1, :] == 65:68 && all(x -> 1 / 8 <= x < 1 / 4, pulse[2, :])
    step!(pulsed, h)
    @test map(row -> row.count, mixed_hall_pic_state(pulsed).report.born) == [16, 13]
end

# Warm sources on both faces of a magnetized D3 box with evolving electron pressure.
function _mhi_warm_model(comm)
    op = distributed_mixed_shock_operators((5, 8, 8), (1.0, 1.0, 1.0); comm)
    pressure = distributed_field(op)
    fill!(parent(pressure), 1 / 8)
    cells = CartesianIndices((4, 8, 8))
    count = MPI.Comm_rank(comm) == 0 ? length(cells) : 0
    ps = ParticleSet{3,Float64}(count; q = 1, m = 1)
    for p = 1:count
        for d = 1:3
            ps.x[d][p] = (cells[p][d] - 1 / 2) / size(cells, d)
        end
        ps.weight[p], ps.id[p] = 1 / length(cells), UInt64(p)
    end
    source(density, drift, spread) = OpenHallReservoir(
        density,
        drift,
        spread;
        tangent_drift = (1 / 4, 0.0),
        tangent_spread = (1 / 2, 1 / 4),
        weight = 1 / 4096,
    )
    return distributed_mixed_hall_pic(
        op,
        HybridModel(EvolvingElectrons(5 / 3); nfloor = 1 / 16),
        [ps],
        _mhc_field(op);
        pressure,
        electron_inflow_pressure = (1 / 8, 1 / 8),
        sources = ((source(1 / 2, 2.0, 1 / 2), source(1 / 4, 1.0, 1.0)),),
        reservoir_seed = 23,
        max_births = 64,
        max_particles = 1024,
        max_draws = 4096,
    )
end

@testset "Distributed mixed Hall restart on another rank count" begin
    ensure_mpi_initialized!()
    h, comm = 1 / 512, MPI.COMM_WORLD
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    split, whole = _mhi_warm_model(comm), _mhi_warm_model(MPI.COMM_SELF)
    step!(split, h)
    step!(whole, h)
    saved, expected = _mhi_markers(split), _mhi_markers(whole)
    @test size(saved, 2) > 256 && saved[1, :] == expected[1, :]
    @test saved[:, 257:end] == expected[:, 257:end]
    @test maximum(abs, saved - expected) < 1e-13

    directories = MPI.bcast(rank == 0 ? (mktempdir(), mktempdir()) : nothing, 0, comm)
    try
        # From all ranks to one, then from that one back to all.
        save_mpi_checkpoint(directories[1], split)
        alone = _mhi_warm_model(MPI.COMM_SELF)
        ranks > 1 && @test_throws ArgumentError load_mpi_checkpoint!(alone, directories[1])
        load_mpi_checkpoint!(alone, directories[1]; repartition = true)
        rank == 0 && save_mpi_checkpoint(directories[2], alone)
        MPI.Barrier(comm)
        joined = _mhi_warm_model(comm)
        load_mpi_checkpoint!(joined, directories[2]; repartition = true)

        original = mixed_hall_pic_state(split)
        stored(fields) = (fields.B..., fields.pe, fields.n)
        for restored in (alone, joined)
            loaded = mixed_hall_pic_state(restored)
            @test _mhi_markers(restored) == saved
            @test loaded.time === original.time && loaded.step == original.step
            @test isequal(_mhi_wire(loaded.report), _mhi_wire(original.report))
            @test isequal(_mhi_wire(loaded.reservoir_phase), _mhi_wire(original.reservoir_phase))
        end
        @test _mhi_same_fields(stored(original.fields), stored(mixed_hall_pic_state(alone).fields))
        @test _mhc_bits(stored(mixed_hall_pic_state(joined).fields)) ==
              _mhc_bits(stored(original.fields))

        foreach(sim -> step!(sim, h), (split, alone, joined))
        final = _mhi_markers(split)
        for restored in (alone, joined)
            continued = _mhi_markers(restored)
            @test continued[1, :] == final[1, :] && maximum(abs, continued - final) < 1e-13
        end
    finally
        MPI.Barrier(comm)
        rank == 0 && foreach(path -> rm(path; recursive = true), directories)
    end
end
