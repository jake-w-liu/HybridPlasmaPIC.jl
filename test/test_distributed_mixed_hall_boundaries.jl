using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# Ion walls, thin sheaths, the electron thermostat and Robin baths of the native mixed
# Hall PIC. As in the serial test/test_open_hall_boundaries.jl, resting ions of unit
# density without magnetic field leave a straight flight or a small ordinary
# differential equation. Uses the unit-density ions of the controller test.

const _MHB_MOVERS = (
    (id = 65, x = (1 / 16, 9 / 16), v = (-4.0, 2.0, 0.0)),
    (id = 66, x = (15 / 16, 7 / 16), v = (4.0, 2.0, 0.0)),
)

function _mhb_model(comm, closure; movers = (), options...)
    op = _mhc_operators(comm)
    function uniform(value)
        field = distributed_field(op)
        fill!(parent(field), value)
        return field
    end
    B = ntuple(_ -> uniform(0.0), 3)
    rest = only(_mhc_ions(comm))
    count = nparticles(rest)
    extra = count == 0 ? 0 : length(movers)
    ps = ParticleSet{2,Float64}(count + extra; q = 1, m = 1)
    for (target, source) in zip((ps.x..., ps.weight, ps.id), (rest.x..., rest.weight, rest.id))
        copyto!(target, source)
    end
    for (k, mover) in enumerate(movers[1:extra])
        p = count + k
        ps.x[1][p], ps.x[2][p] = mover.x
        ps.v[1][p], ps.v[2][p], ps.v[3][p] = mover.v
        ps.weight[p], ps.id[p] = 1 / 64, mover.id
    end
    pressure = nothing
    if closure isa EvolvingElectrons
        pressure = uniform(1.0)
        options = merge((electron_inflow_pressure = (1.0, 1.0),), NamedTuple(options))
    end
    physics = HybridModel(closure; nfloor = 1 / 16)
    return distributed_mixed_hall_pic(op, physics, [ps], B; pressure, options...)
end

# The marker with this ID sits on exactly one rank; nothing stands for a marker that left.
function _mhb_marker(sim, id)
    ps = only(mixed_hall_pic_state(sim).species)
    row = zeros(6)
    for p in eachindex(ps.id)
        ps.id[p] == id || continue
        row .+= (1, ps.x[1][p], ps.x[2][p], ps.v[1][p], ps.v[2][p], ps.weight[p])
    end
    MPI.Allreduce!(row, +, sim.op.comm)
    @test row[1] in (0, 1)
    return iszero(row[1]) ? nothing : Tuple(row[2:6])
end

function _mhb_snapshot(sim)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    wire = ext._mixed_pic_checkpoint_wire
    state = mixed_hall_pic_state(sim)
    ps, fields = only(state.species), state.fields
    evolved = fields.pe === nothing ? () : (fields.pe,)
    heat = map(wire, (state.heat_phase, state.thermostat_cumulative))
    return (
        map(copy, (ps.x..., ps.v..., ps.weight, ps.id)),
        _mhc_bits((fields.B..., fields.E..., fields.n, evolved...)),
        state.time,
        state.step,
        wire(state.report),
        heat,
    )
end

# A second model restored after the first step must reproduce the next one.
function _mhb_test_restart(build, sim, h)
    comm = sim.op.comm
    directory = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : "", 0, comm)
    try
        save_mpi_checkpoint(directory, sim)
        restored = build()
        load_mpi_checkpoint!(restored, directory)
        @test isequal(_mhb_snapshot(restored), _mhb_snapshot(sim))
        step!(sim, h)
        step!(restored, h)
        @test isequal(_mhb_snapshot(restored), _mhb_snapshot(sim))
    finally
        MPI.Barrier(comm)
        MPI.Comm_rank(comm) == 0 && rm(directory; recursive = true)
    end
end

@testset "Distributed mixed Hall ion walls" begin
    ensure_mpi_initialized!()
    h, comm = 1 / 8, MPI.COMM_WORLD
    # Each mover starts 1/16 from its face and travels 1/2 along x.
    reflected = ((7 / 16, 13 / 16, 4, 2, 1 / 64), (9 / 16, 11 / 16, -4, 2, 1 / 64))
    function first_step(options)
        build() = _mhb_model(comm, IsothermalElectrons(0.0); movers = _MHB_MOVERS, options...)
        sim = build()
        step!(sim, h)
        result = (
            map(mover -> _mhb_marker(sim, mover.id), _MHB_MOVERS)...,
            mixed_hall_pic_state(sim).report,
        )
        _mhb_test_restart(build, sim, h)
        return result
    end

    left, right, report = first_step((ion_boundary = (:specular, :specular),))
    @test (left, right) == reflected
    @test map(row -> row.contacts, report.ion_wall) == [1, 1]
    @test map(row -> row.normal_impulse, report.ion_wall) == [-1 // 8, 1 // 8]
    @test all(iszero(row.count) for row in report.exits)

    # A quarter of the right marker stays in the wall.
    left, right, report = first_step((ion_boundary = (:specular, 1 / 4),))
    @test left == reflected[1] && right == (9 / 16, 11 / 16, -4, 2, 3 / 256)
    row = report.ion_wall[2]
    @test row.absorbed.mass == row.absorbed.charge == 1 // 256
    @test row.absorbed.momentum == (1 // 64, 1 // 128, 0) && row.absorbed.kinetic == 5 // 128
    @test report.ion_before.mass - report.ion_after.mass == 1 // 256

    # The normal energy per unit charge is 8: a barrier of 9 reflects, one of 3 does not.
    left, right, report = first_step((ion_sheath_potential = (9.0, 3.0),))
    @test left == reflected[1] && right === nothing
    blocked, collected = report.ion_wall
    @test blocked.blocked_contacts == 1 && blocked.blocked_normal_energy == 1 // 8
    @test iszero(blocked.sheath_work) && iszero(collected.blocked_contacts)
    @test collected.collected_normal_energy == 1 // 8 && collected.sheath_work == -3 // 64
    @test collected.material_normal_energy == 5 // 64 && collected.material_energy == 7 // 64
    @test report.exits[2].count == 1 && report.exits[2].kinetic == 5 // 32
end

function _mhb_rk4(f, y, h)
    k1 = f(0.0, y)
    k2 = f(h / 2, y .+ h / 2 .* k1)
    k3 = f(h / 2, y .+ h / 2 .* k2)
    k4 = f(h, y .+ h .* k3)
    return y .+ h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

@testset "Distributed mixed Hall thermostat and baths" begin
    ensure_mpi_initialized!()
    h, comm = 1 / 8, MPI.COMM_WORLD
    # One face layer holds 3p/32 of heat, so this coefficient exchanges it at unit rate.
    # The left bath has the same heat capacity.
    capacity = coefficient = 3 / 32
    baths = (
        (; coefficient, temperature = 2.0, heat_capacity = capacity),
        (; coefficient, temperature = (initial = 2.0, asymptote = 1.5, timescale = 0.5)),
    )
    thermostat = (rate = 1.0, temperature = 0.5)
    build() = _mhb_model(
        comm,
        EvolvingElectrons(5 / 3);
        electron_thermal_bath = baths,
        electron_temperature_relaxation = thermostat,
    )
    sim = build()
    step!(sim, h)
    # Pressures at the left face, inside and at the right face, and the left bath temperature.
    relaxing(t) = (0.5 * 2 + t * 1.5) / (0.5 + t)
    rate(t, (low, inside, high, bath)) =
        (0.5 - low + bath - low, 0.5 - inside, 0.5 - high + relaxing(t) - high, low - bath)
    low, inside, high, bath = _mhb_rk4(rate, (1.0, 1.0, 1.0, 2.0), h)
    state = mixed_hall_pic_state(sim)
    values = PencilArrays.global_view(state.fields.pe)
    @test all(CartesianIndices(values)) do I
        expected = I[1] == 1 ? low : I[1] == 9 ? high : inside
        isapprox(values[I], expected; rtol = 1e-14)
    end
    thermal = state.report.field.thermal
    heat = thermal.boundary_heat
    @test capacity * 2 + Float64(heat.ideal_outward[1]) ≈ capacity * bath rtol = 1e-14
    @test heat.ideal_joint_entropy > 0
    source = thermal.thermostat
    @test iszero(source.heating) && source.cooling > 0
    # Seven inner layers hold twice the heat of a face layer.
    gained = capacity * (low + high + 14 * inside - 16)
    @test Float64(thermal.energy_after - thermal.energy_before) ≈ gained rtol = 1e-13
    @test Float64(-source.cooling - sum(heat.ideal_outward)) ≈ gained rtol = 1e-13
    _mhb_test_restart(build, sim, h)
end
