using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Collisional actual-pencil hybrid with stored-pressure closures. The bare
# native hybrid is the oracle: the ion-only scattering substep follows the
# field, pressure and thermal-work phase, so those stay bitwise equal while
# equal-weight pairs conserve per-cell momentum and energy to rounding.

# Two markers per cell at x offsets 3/8 and 5/8 and the y/z cell centre, with
# dyadic velocities that differ within every cell. Displacements stay inside
# the original cell for the few steps taken here.
function _chy_species(comm)
    count = MPI.Comm_rank(comm) == 0 ? 128 : 0
    ps = ParticleSet{3,Float64}(count; q = 1, m = 1)
    for id = 1:count
        cell = (id - 1) ÷ 2
        i, j, k = cell % 4, (cell ÷ 4) % 4, cell ÷ 16
        offset = isodd(id) ? 3 / 8 : 5 / 8
        ps.x[1][id] = (i + offset) / 4
        ps.x[2][id] = (j + 1 / 2) / 4
        ps.x[3][id] = (k + 1 / 2) / 4
        ps.v[1][id] = (mod(id, 5) - 2) / 8
        ps.v[2][id] = (mod(id, 3) - 1) / 16
        ps.v[3][id] = (mod(id, 7) - 3) / 32
        ps.weight[id] = 1 / 128
        ps.id[id], ps.tag[id] = UInt64(id), UInt32(id)
    end
    return [ps]
end

_chy_fields(f) = (
    f.B...,
    f.E...,
    f.n,
    f.ui...,
    f.pe,
    f.J...,
    f.gradp...,
    f.ninv,
    (hasproperty(f, :E_force) ? f.E_force : ())...,
)

# All models of one composition share a single Fourier workspace, used by one
# caller at a time, so every transform runs through the same plan and buffers.
Base.@nospecializeinfer function _chy_model(
    grid,
    @nospecialize(physics),
    species,
    coulomb_log;
    antenna = nothing,
    dt = 1 / 32,
    options...,
)
    inner = distributed_hybrid(grid, species, physics; antenna)
    _pencil_fill_mode!(inner.fields.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
    _pencil_fill_mode!(inner.fields.pe, i -> 1 / 8)
    coulomb_log === nothing && return inner
    return distributed_collisional_hybrid(
        inner,
        species;
        dt,
        collision_seed = 0x71,
        coulomb_log,
        epsilon0 = 1,
        weight_to_number = 1,
        options...,
    )
end

# Independent global observation: one contributor per raw field sample and
# per particle-ID column.
Base.@nospecializeinfer function _chy_bits(@nospecialize(model), @nospecialize(species), comm)
    arrays = _chy_fields(model.fields)
    fields = zeros(UInt64, 4, 4, 4, length(arrays))
    particles = zeros(UInt64, 9, 128)
    for (c, array) in enumerate(arrays)
        field = PencilArrays.global_view(array)
        for I in CartesianIndices(field)
            fields[Tuple(I)..., c] = reinterpret(UInt64, field[I])
        end
    end
    for ps in species, (p, id) in enumerate(ps.id)
        for d = 1:3
            particles[d, id] = reinterpret(UInt64, ps.x[d][p])
            particles[d+3, id] = reinterpret(UInt64, ps.v[d][p])
        end
        particles[7, id] = reinterpret(UInt64, ps.weight[p])
        particles[8, id] = UInt64(ps.tag[p])
        particles[9, id] += 1
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

# Per floor cell: momentum sum, kinetic sum of |v|² and marker count. Each
# cell has one owning rank, so the global reduction adds only exact zeros.
Base.@nospecializeinfer function _chy_cell_moments(@nospecialize(species), comm)
    moments = zeros(Float64, 4, 64)
    counts = zeros(Int, 64)
    cells = LinearIndices((4, 4, 4))
    for ps in species, p in eachindex(ps.weight)
        cell = cells[ntuple(d -> floor(Int, 4 * ps.x[d][p]) + 1, 3)...]
        for c = 1:3
            moments[c, cell] += ps.v[c][p]
        end
        moments[4, cell] += ps.v[1][p]^2 + ps.v[2][p]^2 + ps.v[3][p]^2
        counts[cell] += 1
    end
    return MPI.Allreduce(moments, +, comm), MPI.Allreduce(counts, +, comm)
end

const _CHY_COLLISION_KEYS = (:split_policy, :source_time, :source_count, :collision_stream)
_chy_ledger(st) = (st.phase, st.source_time, st.source_count, st.collision_epoch)

# Checks the composed schema identity, one active step against the bare twin
# and a same-layout restart, which binds the closure's carried pressure history,
# then the closure-independent wrapper checks: zero-log parity with the bare
# twin, and duplicate-ID rollback and retry.
Base.@nospecializeinfer function _chy_composition(grid, @nospecialize(physics), family, schema)
    comm = MPI.COMM_WORLD
    rank, nranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    h = 1 / 32
    bare_species = _chy_species(comm)
    active_species = _chy_species(comm)
    bare = _chy_model(grid, physics, bare_species, nothing)
    active = _chy_model(grid, physics, active_species, 2.0)

    config = ext._pencil_hybrid_checkpoint_config(active.inner, nranks, active)
    @test config.schema == 10 && config.model === :distributed_collisional_hybrid
    @test config.collision_schema == 2 && config.base_schema == schema
    @test config.composed_model === family && config.composed_schema == schema

    @test init!(bare, bare_species) === bare
    @test init!(active, active_species) === active
    @test _chy_bits(active.inner, active_species, comm) == _chy_bits(bare, bare_species, comm)

    # One active step against the bare twin.
    @test step!(bare, bare_species, h; NB = 2) === bare
    @test step!(active, active_species, h; NB = 2) === active
    reference = _chy_bits(bare, bare_species, comm)
    saved = _chy_bits(active.inner, active_species, comm)
    @test all(==(1), reference[2][9, :])
    @test saved[1][:, :, :, 1:3] == reference[1][:, :, :, 1:3]
    @test saved[1][:, :, :, 11] == reference[1][:, :, :, 11]
    @test saved[2][[1, 2, 3, 7, 8, 9], :] == reference[2][[1, 2, 3, 7, 8, 9], :]
    @test saved[2][4:6, :] != reference[2][4:6, :]
    bare_report = hybrid_diagnostics(bare, bare_species)
    active_report = hybrid_diagnostics(active, active_species)
    @test isequal(active_report.electron_thermal, bare_report.electron_thermal)
    @test active_report.source_time == h && active_report.source_count == 1
    @test active_report.collision_stream.epoch == 0
    sums, counts = _chy_cell_moments(active_species, comm)
    oracle, oracle_counts = _chy_cell_moments(bare_species, comm)
    @test counts == oracle_counts == fill(2, 64)
    @test maximum(abs, sums .- oracle) <= 64eps(Float64) * max(1, maximum(abs, oracle))

    # With every Coulomb log zero the composition is the bare step bitwise and
    # reports only the extra collision keys.
    zero_species = _chy_species(comm)
    zero_log = _chy_model(grid, physics, zero_species, 0.0)
    @test init!(zero_log, zero_species) === zero_log
    @test step!(zero_log, zero_species, h; NB = 2) === zero_log
    @test _chy_bits(zero_log.inner, zero_species, comm) == reference
    zero_report = hybrid_diagnostics(zero_log, zero_species)
    stripped = Base.structdiff(zero_report, NamedTuple{_CHY_COLLISION_KEYS})
    @test isequal(stripped, bare_report)

    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    try
        # Restart continuation through the fixed-interval checkpoint clock.
        @test isfile(save_mpi_checkpoint(directory, active))
        @test step!(active, active_species, h; NB = 2) === active
        expected = _chy_bits(active.inner, active_species, comm)
        expected_report = hybrid_diagnostics(active, active_species)
        restored_species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
        restored = _chy_model(grid, physics, restored_species, 2.0)
        @test load_mpi_checkpoint!(restored, directory) === restored
        @test _chy_bits(restored.inner, restored_species, comm) == saved
        @test restored.inner.step[] == 1 && restored.inner.time[] == restored.inner.last_dt[] == h
        @test restored.phase === :ready && restored.collision_epoch == 0
        @test restored.source_time == h && restored.source_count == 1
        @test step!(restored, restored_species, h; NB = 2) === restored
        @test _chy_bits(restored.inner, restored_species, comm) == expected
        @test isequal(hybrid_diagnostics(restored, restored_species), expected_report)

        # A duplicate positive-weight ID in one cell rejects the step with no
        # public effect; the restored ID then retries on the same stream.
        ps = only(active_species)
        p = findfirst(==(UInt64(1)), ps.id)
        origin = p !== nothing
        @test MPI.Allreduce(Int(origin), +, comm) == 1
        if origin
            q = something(findfirst(==(UInt64(2)), ps.id))
            @test all(d -> floor(Int, 4 * ps.x[d][p]) == floor(Int, 4 * ps.x[d][q]), 1:3)
            ps.id[p] = UInt64(2)
        end
        inner = active.inner
        fields = _chy_fields(inner.fields)
        phase = (
            inner.initialized,
            inner.primed,
            inner.last_dt,
            inner.time,
            inner.step,
            inner._floor_count,
        )
        caches = (inner._species_scalars, inner._population_counts)
        before = _pencil_boundary(fields, active_species, phase, caches)
        ledger = _chy_ledger(active)
        caught = try
            step!(active, active_species, h; NB = 2)
            nothing
        catch err
            err isa Union{ArgumentError,ErrorException} || rethrow()
            err
        end
        @test caught isa (origin ? ArgumentError : ErrorException)
        if caught isa Exception
            marker = origin ? "distinct particle IDs" : "failed on another rank"
            @test occursin(marker, sprint(showerror, caught))
        end
        @test isequal(_pencil_boundary(fields, active_species, phase, caches), before)
        @test _chy_ledger(active) == ledger
        @test isequal(hybrid_diagnostics(active, active_species), expected_report)
        origin && (ps.id[p] = UInt64(1))
        @test step!(active, active_species, h; NB = 2) === active
        @test step!(restored, restored_species, h; NB = 2) === restored
        continued = _chy_bits(restored.inner, restored_species, comm)
        @test _chy_bits(active.inner, active_species, comm) == continued
        report = hybrid_diagnostics(restored, restored_species)
        @test isequal(hybrid_diagnostics(active, active_species), report)
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
    end
    return nothing
end

# Changing the layout reroutes the transforms, so continued values agree to rounding.
# All compared values are at most of order one. Weight, tag and count stay exact.
function _chy_agree(a, b)
    values(x) = reinterpret.(Float64, x)
    distance(x, y) = maximum(abs, values(x) .- values(y))
    return distance(a[1], b[1]) <= 4096eps(Float64) &&
           distance(a[2][1:6, :], b[2][1:6, :]) <= 4096eps(Float64) &&
           a[2][7:9, :] == b[2][7:9, :]
end

# Unequal intervals up to the cap, driven by a pulsed antenna with a finite reservoir.
# The bare hybrid at the same intervals is the oracle for the clock, the carried
# half-step kicks and the antenna work.
Base.@nospecializeinfer function _chy_mixed_intervals(@nospecialize(physics))
    comm = MPI.COMM_WORLD
    root, ranks = MPI.Comm_rank(comm) == 0, MPI.Comm_size(comm)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    narrow = max(1, ranks ÷ 4)
    grids = map(((narrow, ranks ÷ narrow), (ranks ÷ narrow, narrow))) do process_grid
        distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm, process_grid)
    end
    antenna = (
        mode = (1, 0, 0),
        cosine = (0.0, 1 / 64, 0.0),
        sine = (0.0, 0.0, 0.0),
        envelope = (times = (0.0, 1 / 64, 1 / 16), gains = (0.0, 1.0, 0.0)),
        reservoir = (energy = 1 / 4, polarity = 1),
        reservoir_power = (times = (0, 1 // 32, 5 // 64), powers = (0, 4, 2)),
    )
    # Exact supply up to a time inside the second linear piece.
    supplied(t) = 1 // 16 + 4 * (t - 1 // 32) - 64 // 3 * (t - 1 // 32)^2
    intervals = (1 / 64, 1 / 32, 3 / 128)
    advance!(model, species, steps) = foreach(h -> step!(model, species, h; NB = 2), steps)

    bare_species = _chy_species(comm)
    bare = _chy_model(grids[1], physics, bare_species, nothing; antenna)
    init!(bare, bare_species)
    advance!(bare, bare_species, intervals)
    reference, bare_work = _chy_bits(bare, bare_species, comm), antenna_work(bare)
    @test !iszero(bare_work.last)
    @test bare_work.cumulative_reservoir_supply == supplied(9 // 128)
    @test bare_work.last_reservoir_supply == supplied(9 // 128) - supplied(3 // 64)
    @test bare_work.reservoir_energy == 1 // 4 + supplied(9 // 128) - bare_work.total

    zero_species = _chy_species(comm)
    zero_log = _chy_model(grids[1], physics, zero_species, 0.0; antenna, step_policy = :variable)
    init!(zero_log, zero_species)
    opening = _chy_bits(zero_log.inner, zero_species, comm)
    @test step!(zero_log, zero_species, 0.0; NB = 2) === zero_log
    @test _chy_bits(zero_log.inner, zero_species, comm) == opening
    @test _chy_ledger(zero_log) == (:ready, 0.0, 0, 0)
    advance!(zero_log, zero_species, intervals)
    @test _chy_bits(zero_log.inner, zero_species, comm) == reference
    @test isequal(antenna_work(zero_log.inner), bare_work)

    sha, philox = :sha256_cell_channel_counter_v1, :philox4x32_10_cell_channel_counter_v1
    @testset "$split, $collision_stream" for (split, collision_stream, schema) in (
        (:field_then_coulomb, sha, 3),
        (:field_then_coulomb, philox, 5),
        (:coulomb_field_coulomb, sha, 7),
        (:coulomb_field_coulomb, philox, 9),
    )
        options = (; antenna, step_policy = :variable, split, collision_stream)
        species = _chy_species(comm)
        model = _chy_model(grids[1], physics, species, 2.0; options...)
        config = ext._pencil_hybrid_checkpoint_config(model.inner, ranks, model)
        @test config.collision_schema == schema
        init!(model, species)
        synchronous = carried = zero(Rational{BigInt})
        for (count, h) in enumerate(intervals[1:2])
            before = model.source_time
            advance!(model, species, (h,))
            report = hybrid_diagnostics(model, species)
            @test report.collision_time_before == before && report.collision_last_duration == h
            @test report.source_time == before + h && report.source_count == count
            split === :coulomb_field_coulomb || continue
            # Scattering conserves energy in the integer-time frame only.
            work = report.collision_work
            halves = (work.last_initial_synchronous, work.last_endpoint_synchronous)
            @test all(half -> abs(half) <= 64eps(Float64), halves)
            synchronous += sum(halves)
            carried += work.last_initial_carried + work.last_endpoint_carried
            @test work.cumulative_synchronous == synchronous
            @test work.cumulative_carried == carried
        end

        saved, ledger = _chy_bits(model.inner, species, comm), _chy_ledger(model)
        report = hybrid_diagnostics(model, species)
        @test step!(model, species, 0.0; NB = 2) === model
        @test_throws ArgumentError step!(model, species, 3 / 64; NB = 2)
        @test _chy_bits(model.inner, species, comm) == saved && _chy_ledger(model) == ledger
        @test isequal(hybrid_diagnostics(model, species), report)

        directory = MPI.bcast(root ? mktempdir() : "", 0, comm)
        try
            @test isfile(save_mpi_checkpoint(directory, model))
            advance!(model, species, intervals[3:3])
            expected = _chy_bits(model.inner, species, comm)
            @test expected[2][4:6, :] != reference[2][4:6, :]
            function fresh(grid; dt = 1 / 32)
                owners = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
                return _chy_model(grid, physics, owners, 2.0; dt, options...), owners
            end
            other_cap, _ = fresh(grids[1]; dt = 1 / 16)
            @test_throws Exception load_mpi_checkpoint!(other_cap, directory)
            @test other_cap.phase === :uninitialized
            for (grid, repartition) in zip(grids, (false, true))
                restored, owners = fresh(grid)
                @test load_mpi_checkpoint!(restored, directory; repartition) === restored
                @test _chy_bits(restored.inner, owners, comm) == saved
                @test _chy_ledger(restored) == ledger
                @test restored.source_time_before == intervals[1]
                advance!(restored, owners, intervals[3:3])
                continued = _chy_bits(restored.inner, owners, comm)
                @test repartition ? _chy_agree(continued, expected) : continued == expected
            end
        finally
            MPI.Barrier(comm)
            root && rm(directory; recursive = true)
        end
    end
    return nothing
end

# A velocity kick transverse to the relative velocity of a pair has a uniformly random
# direction, so kicks from separate streams are uncorrelated. The score is the sum of their
# products over its standard deviation. A shared stream gives a large positive score.
Base.@nospecializeinfer function _chy_stage_streams(grid, @nospecialize(physics))
    comm = MPI.COMM_WORLD
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    stages = ext._PENCIL_CHY_STAGES
    @testset "Stage kicks are uncorrelated, $collision_stream" for collision_stream in (
        :sha256_cell_channel_counter_v1,
        :philox4x32_10_cell_channel_counter_v1,
    )
        species = _chy_species(comm)
        options = (; split = :coulomb_field_coulomb, collision_stream)
        model = _chy_model(grid, physics, species, 2.0; options...)
        init!(model, species)
        resting = only(species)
        rows = Dict(id => p for (p, id) in enumerate(resting.id))
        velocity(ps, p) = ntuple(d -> ps.v[d][p], 3)
        function kicks(step, family)
            scattered = deepcopy(species)
            ext._pencil_collision_apply!(model, scattered, 1 / 64, step, family, true)
            return map(filter(isodd, resting.id)) do id
                p, q = rows[id], rows[id+1]
                axis = velocity(resting, p) .- velocity(resting, q)
                kick = velocity(only(scattered), p) .- velocity(resting, p)
                return kick .- (sum(kick .* axis) / sum(abs2, axis)) .* axis
            end
        end
        function score(first_kicks, second_kicks)
            totals = zeros(2)
            for (a, b) in zip(first_kicks, second_kicks), (x, y) in zip(a, b)
                totals[1] += sum(x .* y)
                totals[2] += sum(abs2, x) * sum(abs2, y) / 2
            end
            products, variance = MPI.Allreduce(totals, +, comm)
            return products / sqrt(variance)
        end
        opening = [kicks(step, stages.opening) for step = 1:32]
        closing = [kicks(step, stages.closing) for step = 1:32]
        @test abs(score(opening, closing)) < 5
        @test abs(score(closing, opening[2:end])) < 5
        @test score(opening, opening) > 10
    end
    return nothing
end

@testset "Actual-pencil collisional hybrid closure composition" begin
    comm = MPI.COMM_WORLD
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    grid = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
    isothermal = HybridModel(IsothermalElectrons(1 / 8); nfloor = 1 / 16)
    legacy = _chy_model(grid, isothermal, _chy_species(comm), 0.0)
    record = ext._pencil_hybrid_checkpoint_config(legacy.inner, MPI.Comm_size(comm), legacy)
    @test record.schema == 10 && record.base_schema == 1
    composed = (:collision_schema, :composed_model, :composed_schema, :composed_integrator_policy)
    @test !any(key -> haskey(record, key), composed)
    _chy_stage_streams(grid, isothermal)

    # The collisional wrapper never dispatches on the closure, but the base
    # pencil hybrid does: the evolving closure carries the two-entry pressure
    # history, whose step work and rank-file restore validation transport never
    # reaches. One collisional step and a same-layout restore run those paths;
    # the wrapper-only checks stay with transport below.
    evolving_physics = HybridModel(EvolvingElectrons{Float64}(5 / 3); nfloor = 1 / 16)
    evolving_species = _chy_species(comm)
    evolving = _chy_model(grid, evolving_physics, evolving_species, 2.0)
    evolved = ext._pencil_hybrid_checkpoint_config(evolving.inner, MPI.Comm_size(comm), evolving)
    @test evolved.schema == 10 && evolved.model === :distributed_collisional_hybrid
    @test evolved.collision_schema == 2 && evolved.base_schema == 2
    @test evolved.composed_model === :distributed_evolving_pressure_hybrid
    @test evolved.composed_schema == 2
    h = 1 / 32
    @test init!(evolving, evolving_species) === evolving
    @test step!(evolving, evolving_species, h; NB = 2) === evolving
    evolving_bits = _chy_bits(evolving.inner, evolving_species, comm)
    evolving_directory = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : "", 0, comm)
    try
        @test isfile(save_mpi_checkpoint(evolving_directory, evolving))
        evolving_restored_species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
        evolving_restored = _chy_model(grid, evolving_physics, evolving_restored_species, 2.0)
        @test load_mpi_checkpoint!(evolving_restored, evolving_directory) === evolving_restored
        restored_inner = evolving_restored.inner
        @test _chy_bits(restored_inner, evolving_restored_species, comm) == evolving_bits
        @test restored_inner.step[] == 1 && restored_inner.time[] == restored_inner.last_dt[] == h
        @test evolving_restored.phase === :ready
        @test evolving_restored.source_time == h && evolving_restored.source_count == 1
    finally
        MPI.Barrier(comm)
        MPI.Comm_rank(comm) == 0 && rm(evolving_directory; recursive = true)
    end

    # Resistive transport carries pressure history plus the separate ion force
    # and Joule ledger, so its rollback also covers the candidate force. Its
    # RK4 substep bound (1/64)·η·Σk² ≈ 0.03 stays far below the real-axis limit.
    transport = HybridModel(TransportElectrons{Float64}(5 / 3); η = 1 / 64, nfloor = 1 / 16)
    _chy_composition(grid, transport, :distributed_transport_pressure_hybrid, 4)
    @testset "Mixed intervals with a pulsed reservoir antenna" begin
        _chy_mixed_intervals(transport)
    end
end
