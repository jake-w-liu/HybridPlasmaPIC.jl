using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Native mixed Hall PIC step-doubling controller. The independent oracle is the
# public fixed-moment advance on the same operator: a controlled step must equal
# the fine sequence of public RK4 calls bit for bit and sum their exact receipts.

const _MHC_TARGETS = ((0.25, 0.125), (0.25, 0.0625))
const _MHC_SPEEDS = (0.5, 0.25)
const _MHC_FLUX = (intercept = -1 / 32, slope = 12.0)

# Ions at the 8 x 8 cell centres with weight dx*dy deposit unit CIC density at
# every node, including the half-volume x faces.
function _mhc_ions(comm)
    origin = MPI.Comm_rank(comm) == 0
    ps = ParticleSet{2,Float64}(origin ? 64 : 0; q = 1, m = 1)
    if origin
        p = 0
        for j = 1:8, i = 1:8
            p += 1
            ps.x[1][p], ps.x[2][p] = (i - 1 / 2) / 8, (j - 1 / 2) / 8
            ps.weight[p] = 1 / 64
            ps.id[p], ps.tag[p] = UInt64(p), UInt32(p)
        end
    end
    return [ps]
end

# Divergence-free tangential profile (Bx = 0, By = By(x)) with transverse Bz.
function _mhc_field(op)
    B = ntuple(_ -> distributed_field(op), 3)
    profiles = (
        nothing,
        I -> 1 / 4 + cospi((I[1] - 1) / 4) / 16,
        I -> 1 / 8 + sinpi((I[1] - 1) / 8) / 16 + cospi((I[2] - 1) / 4) / 32,
    )
    for c = 2:3
        values = PencilArrays.global_view(B[c])
        for I in CartesianIndices(values)
            values[I] = profiles[c](Tuple(I))
        end
    end
    return B
end

_mhc_operators(comm) = distributed_mixed_shock_operators((9, 8), (1.0, 1.0); comm)

# The operator scratch is single-caller: only constructions that admission
# rejects may share `op` with a live simulation.
function _mhc_model(comm; op = _mhc_operators(comm), evolving = false, kwargs...)
    B = _mhc_field(op)
    if evolving
        physics = HybridModel(EvolvingElectrons(5 / 3); nfloor = 1 / 16)
        pressure = distributed_field(op)
        fill!(parent(pressure), 1 / 8)
        thermal = (
            pressure = pressure,
            electron_inflow_pressure = (1 / 8, 1 / 8),
            electron_thermal_bath = ((outward_flux = _MHC_FLUX,), nothing),
        )
    else
        physics = HybridModel(IsothermalElectrons(1 / 8); nfloor = 1 / 16)
        thermal = NamedTuple()
    end
    sim = distributed_mixed_hall_pic(
        op,
        physics,
        _mhc_ions(comm),
        B;
        targets = _MHC_TARGETS,
        sat_speeds = _MHC_SPEEDS,
        thermal...,
        kwargs...,
    )
    return op, physics, sim
end

_mhc_bits(fields) = map(a -> copy(reinterpret(UInt64, parent(a))), fields)

function _mhc_copy(op, fields)
    return map(fields) do source
        out = distributed_field(op)
        copyto!(parent(out), parent(source))
        out
    end
end

function _mhc_global_max_difference(a, b, comm)
    local_max = maximum(c -> maximum(abs, parent(a[c]) .- parent(b[c])), 1:3)
    return MPI.Allreduce(local_max, MPI.MAX, comm)
end

# Exact composite stage quadrature of the positive (sign = 1) or negative
# (sign = -1) part of an affine outward flux over `count` RK4 intervals.
function _mhc_affine_stage_sum(flux, opening, duration, count, sign)
    Q = HybridPlasmaPIC._exact_rational
    value(s) = max(sign * (Q(flux.intercept) + Q(flux.slope) * s), 0)
    width = duration / count
    total = zero(Rational{BigInt})
    for k = 0:(count-1)
        left = opening + k * width
        total += width * (value(left) + 4 * value(left + width / 2) + value(left + width)) / 6
    end
    return total
end

# Markers every rank can rebuild. With `paired`, opposite velocities at equal
# positions leave exactly zero momentum, which needs the integer sums.
function _mhc_random_markers(paired)
    ps = ParticleSet{2,Float64}(96; q = -0.7, m = 1.3)
    sample(p, c) = mod(p * (0.1 + sqrt(c + 1)), 1)
    for p = 1:96
        site = paired ? cld(p, 2) : p
        ps.x[1][p], ps.x[2][p] = sample(site, 1), sample(site, 2)
        ps.weight[p] = 0.1 + sample(site, 4)
        sign = paired && iseven(p) ? -1 : 1
        foreach(c -> ps.v[c][p] = sign * (sample(site, 5 + c) - 0.4), 1:3)
        ps.id[p], ps.tag[p] = UInt64(p), UInt32(p)
    end
    return ps
end

function _mhc_check_moments(ext, comm, shape, paired)
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    op, _, sim = _mhc_model(comm)
    all_markers = _mhc_random_markers(paired)
    seed = MPI.Comm_rank(comm) == 0 ? all_markers : ParticleSet{2,Float64}(0; q = -0.7, m = 1.3)
    owned = ext._mixed_pencil_migrate_particles(op, [seed], sim.layout)
    volumes = H._open_hall_cell_volumes(op)
    side(I) = H._open_hall_end_node(I[1], op.n[1]) ? 1 : 2
    fields = ntuple(_ -> distributed_field(op), 4)
    certified = ext._pencil_certified_moments!(
        fields,
        side,
        owned,
        op,
        sim.layout,
        (0, 1, 2, 3),
        (0.0, 0.0, 0.0, 0.0),
        volumes,
        shape,
        Val(:fold_x),
        comm,
        "moment test",
    )
    @test certified == !paired
    moments = ext._mixed_pencil_particle_moments(op, owned, sim.layout; shape)
    serial = MixedShockOperators((9, 8), (1.0, 1.0))
    sums = ntuple(_ -> zeros(Q, serial.n), 4)
    H._deposit_exact_charged_moments!(sums, all_markers, serial, shape, Val(:fold_x))
    for (field, sum) in zip((moments.n, moments.momentum...), sums)
        view = PencilArrays.global_view(field)
        @test all(CartesianIndices(view)) do I
            view[I] === H._from_exact(Float64, sum[I] / volumes[side(I)])
        end
    end
    return nothing
end

@testset "Rank-owned moments equal the exact serial sums" begin
    ensure_mpi_initialized!()
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    for shape in (CIC(), TSC()), paired in (false, true)
        _mhc_check_moments(ext, MPI.COMM_WORLD, shape, paired)
    end
end

@testset "A failed trial moves every rank to the next level" begin
    ensure_mpi_initialized!()
    H, comm = HybridPlasmaPIC, MPI.COMM_WORLD
    rank, last_rank = MPI.Comm_rank(comm), MPI.Comm_size(comm) - 1
    ext = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
    vote(err) = ext._mixed_pencil_trial_failure(err, comm)
    retry = H._OpenHallRetry(:pressure_positivity, "cell 3")
    peer = ErrorException("stage failed on another rank")
    expected = (reason = :pressure_positivity, failure = "cell 3")
    @test vote(rank == last_rank ? retry : peer) == expected
    @test vote(rank == last_rank ? ArgumentError("invalid") : retry) === nothing
    gate = H.MixedHallProjectionError("energy gate", nothing)
    @test vote(gate) == (reason = :projection, failure = "energy gate")

    # The outward heat flux reverses within the step. The first full-step stage
    # extrapolates it to a negative pressure, while half the step keeps every stage positive.
    flux = (intercept = 10.0, slope = -8500.0)
    model(; kwargs...) = last(
        _mhc_model(
            comm;
            evolving = true,
            electron_thermal_bath = ((outward_flux = flux,), nothing),
            kwargs...,
        ),
    )
    controls = (field_rtol = 1e-2, pressure_rtol = 5e-2)
    @test_throws ArgumentError step!(model(), 1 / 256)
    failure = try
        step!(model(; max_levels = 0, controls...), 1 / 256)
    catch err
        err
    end
    @test failure isa OpenHallControllerError && failure.reason === :trial_limit
    @test failure.detail.reason === :pressure_positivity
    refined = model(; max_levels = 2, controls...)
    step!(refined, 1 / 256)
    state = mixed_hall_pic_state(refined)
    @test state.step == 1 && state.report.field.controller.level == 1
    @test all(>(0), parent(state.fields.pe))
end

@testset "Native mixed Hall PIC step-doubling controller" begin
    ensure_mpi_initialized!()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    wire = ext._mixed_pic_checkpoint_wire
    Q = HybridPlasmaPIC._exact_rational
    h = 1 / 256

    # Admission fails before any operator scratch is touched, so the rejected
    # constructions share the legacy simulation's operator. The legacy model
    # evolves pressure so that, at the end, it differs from the saved
    # controlled model only by its missing controller.
    shared = _mhc_operators(comm)
    _, _, legacy = _mhc_model(comm; op = shared, evolving = true)

    @testset "Admission" begin
        for kwargs in (
            (field_rtol = 1e-8,),
            (max_levels = -1,),
            (max_levels = 0, field_rtol = 1.0),
            (max_levels = 0, field_rtol = 0.0, field_atol = 0.0),
            (max_levels = 8 * sizeof(Int) - 2,),
            (max_levels = 0, pressure_rtol = 1e-8),
        )
            @test_throws ArgumentError _mhc_model(comm; op = shared, kwargs...)
        end
        @test legacy.controller === nothing
        configuration = ext._mixed_pic_checkpoint_config(legacy)
        # Evolving affine-heat schema 1 + 8, without the controller's + 48.
        @test configuration.schema == 9 && !haskey(configuration, :controller)
        step!(legacy, h)
        @test !haskey(mixed_hall_pic_state(legacy).report.field, :controller)
    end

    # Level-0 discrepancy from the public fixed-moment advance.
    op, physics, probe = _mhc_model(comm; max_levels = 0, field_rtol = 0.5)
    start = mixed_hall_pic_state(probe)
    work =
        distributed_mixed_hall_step_workspace(op; targets = _MHC_TARGETS, sat_speeds = _MHC_SPEEDS)
    B0, n0, ui0 = _mhc_copy(op, start.fields.B), start.fields.n, start.fields.ui
    vector() = ntuple(_ -> distributed_field(op), 3)
    coarse, half, fine = vector(), vector(), vector()
    advance_mixed_hall_field!(coarse, B0, n0, ui0, physics, op, work, h)
    r1 = advance_mixed_hall_field!(half, B0, n0, ui0, physics, op, work, h / 2)
    r2 = advance_mixed_hall_field!(fine, half, n0, ui0, physics, op, work, h / 2)
    quarters = vector()
    copies = _mhc_copy(op, B0)
    receipts = map(1:4) do _
        receipt = advance_mixed_hall_field!(quarters, copies, n0, ui0, physics, op, work, h / 4)
        copies = _mhc_copy(op, quarters)
        receipt
    end
    discrepancy = _mhc_global_max_difference(coarse, fine, comm)
    @test discrepancy > 0
    local_scale = maximum(c -> max(maximum(abs, parent(B0[c])), maximum(abs, parent(fine[c]))), 1:3)
    scale = MPI.Allreduce(local_scale, MPI.MAX, comm)

    @testset "Level 0 accepts the public fine pair" begin
        # The probe owns `op`; it is idle while the oracle above runs.
        step!(probe, h)
        state = mixed_hall_pic_state(probe)
        report = state.report.field
        @test report.controller.level == 0 && report.controller.segments == 1
        @test report.dt === h && state.step == 1
        @test _mhc_bits(state.fields.B) == _mhc_bits(fine)
        @test isequal(
            wire(report.field),
            wire(HybridPlasmaPIC._open_hall_field_add(r1.field, r2.field)),
        )
        @test report.magnetic_energy_before == r1.magnetic_energy_before
        @test report.magnetic_energy_after == r2.magnetic_energy_after
        @test report.faces.sat_work == map(+, r1.faces.sat_work, r2.faces.sat_work)
        # Coarse-fine differences of nearby values are exact (Sterbenz), so
        # the controller's exact maximum matches the oracle to rounding.
        @test abs(Float64(report.controller.error) - discrepancy) <= 4eps(discrepancy)
        @test report.controller.tolerance == Q(0.5) * Q(scale)
        @test 0 < report.controller.error <= report.controller.tolerance
        @test iszero(report.controller.pressure_error)
        @test iszero(report.controller.pressure_tolerance)
        configuration = ext._mixed_pic_checkpoint_config(probe)
        @test configuration.schema == 49
        @test configuration.controller.max_levels == 0
    end

    @testset "Tolerance below the discrepancy accepts level 1" begin
        _, _, below =
            _mhc_model(comm; max_levels = 1, field_rtol = 0.0, field_atol = discrepancy / 2)
        step!(below, h)
        state = mixed_hall_pic_state(below)
        report = state.report.field
        @test report.controller.level == 1 && report.controller.segments == 2
        @test report.controller.error <= report.controller.tolerance == Q(discrepancy / 2)
        @test report.dt === h
        @test _mhc_bits(state.fields.B) == _mhc_bits(quarters)
        total = foldl(
            HybridPlasmaPIC._open_hall_field_add,
            map(r -> r.field, receipts);
            init = HybridPlasmaPIC._OpenHallFieldLedger(),
        )
        @test isequal(wire(report.field), wire(total))
        @test report.magnetic_energy_before == receipts[1].magnetic_energy_before
        @test report.magnetic_energy_after == receipts[4].magnetic_energy_after
    end

    # A zero pressure gate rejects level 0 on its pressure discrepancy, which
    # the field gate admits. The rejection detail carries that exact level-0
    # discrepancy, so it also sets the restart simulation's tolerance below.
    _, _, strict = _mhc_model(
        comm;
        evolving = true,
        max_levels = 0,
        field_rtol = 1e-3,
        pressure_rtol = 0.0,
        pressure_atol = 0.0,
    )
    before = mixed_hall_pic_state(strict)
    held = before.fields
    bits = _mhc_bits((held.B..., held.E..., held.n, held.pe))
    positions = map(ps -> map(copy, ps.x), before.species)
    caught = try
        step!(strict, h)
        nothing
    catch err
        err isa OpenHallControllerError || rethrow()
        err
    end

    @testset "Exhausted levels reject the step on every rank" begin
        @test caught isa OpenHallControllerError
        @test caught.level == 0 && caught.reason === :trial_limit
        @test caught.detail.segment == 1 && iszero(caught.detail.tolerance)
        @test caught.detail.pressure_error > 0
        @test mixed_hall_pic_state(strict) === before
        @test _mhc_bits((held.B..., held.E..., held.n, held.pe)) == bits
        @test map(ps -> map(copy, ps.x), before.species) == positions
        @test MPI.Allreduce(1, +, comm) == MPI.Comm_size(comm)
    end

    @testset "Evolved pressure, affine heat quadrature and restart" begin
        # Half the level-0 pressure discrepancy forces at least one split.
        controls = (
            evolving = true,
            max_levels = 2,
            field_rtol = 1e-3,
            pressure_rtol = 0.0,
            pressure_atol = Float64(caught.detail.pressure_error) / 2,
        )
        _, _, sim = _mhc_model(comm; controls...)
        step!(sim, h)
        state = mixed_hall_pic_state(sim)
        field = state.report.field
        L = field.controller.level
        @test 1 <= L <= 2 && field.controller.segments == 1 << L
        @test field.controller.pressure_error <= field.controller.pressure_tolerance
        intervals = 2 << L
        heat = field.thermal.boundary_heat
        # Face area dy * ny = 1/8 * 8 = 1.
        removed = _mhc_affine_stage_sum(_MHC_FLUX, Q(0), Q(h), intervals, 1)
        supplied = _mhc_affine_stage_sum(_MHC_FLUX, Q(0), Q(h), intervals, -1)
        @test removed > 0 && supplied > 0
        @test heat.ideal_removed[1] == removed
        @test heat.ideal_inward[1] == supplied
        net = Q(h) * (2 * Q(_MHC_FLUX.intercept) + Q(_MHC_FLUX.slope) * Q(h)) / 2
        @test heat.ideal_outward[1] == removed - supplied == net
        @test all(iszero, (heat.ideal_removed[2], heat.ideal_inward[2]))
        @test state.heat_phase.elapsed == Q(h)
        @test state.heat_phase.cumulative.outward[1] == removed
        @test field.thermal.energy_after - field.thermal.energy_before ==
              field.thermal.ledger.delta_energy

        configuration = ext._mixed_pic_checkpoint_config(sim)
        @test configuration.schema == 57
        @test configuration.controller_policy === :native_step_doubling_projected_rk4_v1
        directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
        try
            save_mpi_checkpoint(directory, sim)
            # On this communicator the saved and destination pencils match, so
            # repartition = true runs the stricter repartition manifest
            # validation and then the same matching-layout restore as the
            # default; the default manifest path runs in the legacy rejection.
            _, _, restored = _mhc_model(comm; controls...)
            @test load_mpi_checkpoint!(restored, directory; repartition = true) === restored
            loaded = mixed_hall_pic_state(restored)
            @test loaded.time === state.time && loaded.step == state.step
            @test _mhc_bits((loaded.fields.B..., loaded.fields.pe)) ==
                  _mhc_bits((state.fields.B..., state.fields.pe))
            @test isequal(wire(loaded.report), wire(state.report))
            @test isequal(wire(loaded.heat_phase), wire(state.heat_phase))
            # The restored simulation advances to check its private state.
            step!(restored, h)
            @test mixed_hall_pic_state(restored).report.field.controller.level in 0:2
            @test mixed_hall_pic_state(restored).step == 2
            # The legacy simulation rejects the controlled configuration.
            @test_throws ArgumentError load_mpi_checkpoint!(legacy, directory)
        finally
            MPI.Barrier(comm)
            rank == 0 && rm(directory; recursive = true)
        end
    end
end
