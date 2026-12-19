module TestImplicitHybridHeating
using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const TOL = 512 * eps()
const PULSE = (times = (0.0, 1.0, 2.0), gains = (0.0, 1.0, 0.0))

# One ion of unit charge per node of a unit-spaced grid, so the density is one.
function build(
    closure;
    cells = (4,),
    pressure = 1.0,
    field = (1.0, 0.5, 0.0),
    speed = 0.0,
    mass = 1.0,
    η = 0.0,
    settings...,
)
    D = length(cells)
    grid = FourierGrid(cells, Float64.(cells))
    ps = ParticleSet{D,Float64}(prod(cells); q = 1.0, m = mass)
    ps.weight .= 1.0
    for (p, I) in enumerate(CartesianIndices(cells))
        foreach(d -> ps.x[d][p] = I[d] - 1, 1:D)
        foreach(c -> ps.v[c][p] = speed * sinpi((I[1] - 1) / 2 + c / 4), 1:3)
    end
    species = [ps]
    st = ImplicitHybridStepper(
        grid,
        HybridModel(closure; η),
        CIC(),
        species;
        nonlinear_atol = TOL,
        nonlinear_rtol = 0.0,
        settings...,
    )
    foreach(fill!, st.fields.B, field)
    st.fields.pe .= pressure
    return st, species
end

heat(st, species) = implicit_hybrid_diagnostics(st, species).external_heat
state(st, species) = deepcopy((
    st.fields.pe,
    st.fields.B,
    st.fields.E,
    [(ps.x, ps.v, ps.weight) for ps in species],
    st.time[],
    st.step[],
    st.heat_phase,
))

# Resting ions and a uniform or alternating pressure exert no force. Only the
# prescribed dose then changes the pressure. Both sources supply unit total power.
@testset "Each step delivers the exact envelope integral" begin
    steps = (3 / 4, 1 / 2, 1.0, 1 / 4)
    # The pulse integral reaches 9/32, 23/32, 1 and 1 after these steps.
    doses = ((nothing, Q.(steps)), (PULSE, Q.((9 // 32, 7 // 16, 9 // 32, 0))))
    for start in (0.0, 1.0), power in (1 / 4, [1 / 2, 0.0, 1 / 2, 0.0]), (envelope, dose) in doses
        st, species = build(
            EvolvingElectrons(2.0);
            pressure = start,
            electron_heat_power_density = power,
            electron_heat_envelope = envelope,
        )
        init!(st, species)
        for k in eachindex(steps)
            step!(st, species, steps[k])
            total, report = sum(dose[1:k]), heat(st, species)
            @test report.last_work == st.last_report.external_heat_work == dose[k]
            @test report.cumulative_work == total && report.elapsed == sum(Q, steps[1:k])
            @test maximum(abs, st.fields.pe .- (start .+ power .* Float64(total))) <= 8k * TOL
        end
        @test heat(st, species).reservoir === nothing
    end
end

@testset "A finite reservoir stops at its energy limit" begin
    profile = [1 / 2, 0.0, 1 / 2, 0.0]
    st, species = build(
        EvolvingElectrons(2.0);
        electron_heat_power_density = profile,
        electron_heat_envelope = PULSE,
        electron_heat_energy_limit = 1 / 2,
    )
    init!(st, species)
    delivered = Q(0)
    for (dt, dose) in ((3 / 4, Q(9 // 32)), (1 / 2, Q(7 // 32)), (1.0, Q(0)))
        step!(st, species, dt)
        delivered += dose
        report = heat(st, species)
        @test report.last_work == dose
        @test report.reservoir.remaining_energy == 1 // 2 - delivered
        @test maximum(abs, st.fields.pe .- (1 .+ profile .* Float64(delivered))) <= 32 * TOL
    end

    # Zero power keeps a reservoir full and is otherwise the model without a source.
    moving = (pressure = [1.0, 1.125, 1.0, 0.875], speed = 1 / 16)
    closure = EvolvingElectrons(2.0)
    full, ions = build(
        closure;
        moving...,
        electron_heat_power_density = 0.0,
        electron_heat_energy_limit = 1 / 2,
    )
    idle, idle_ions = build(closure; moving..., electron_heat_power_density = 0.0)
    plain, plain_ions = build(closure; moving...)
    for (st, species) in ((full, ions), (idle, idle_ions), (plain, plain_ions))
        init!(st, species)
        step!(st, species, 1 / 16)
    end
    @test heat(full, ions).reservoir.remaining_energy == 1 // 2
    @test idle.external_heat === nothing
    @test isequal(state(idle, idle_ions), state(plain, plain_ions))
    @test isequal(state(full, ions)[1:6], state(plain, plain_ions)[1:6])
end

@testset "Heated ions and fields close the energy balance" begin
    st, species = build(
        TransportElectrons(2.0);
        pressure = [1.0, 1.125, 1.0, 0.875],
        speed = 1 / 16,
        η = 1 / 8,
        electron_heat_power_density = [1 / 8, 0.0, 1 / 4, 1 / 16],
    )
    function energies()
        kinetic = sum(v -> sum(x -> Q(x)^2, v), species[1].v) / 2
        magnetic = sum(b -> sum(x -> Q(x)^2, b), st.fields.B) / 2
        return (kinetic, magnetic, sum(Q, st.fields.pe))
    end
    init!(st, species)
    for dt in (1 / 16, 1 / 32)
        before = energies()
        step!(st, species, dt)
        change, report = energies() .- before, st.last_report
        pressure = report.pressure
        @test change == (pressure.delta_kinetic, pressure.delta_magnetic, pressure.delta_electron)
        @test report.external_heat_work == Q(7 // 16) * Q(dt) && report.joule_work > 0
        @test sum(change) - report.external_heat_work == sum(pressure.defects)
        @test abs(pressure.pressure_residual_energy) <= 8 * TOL
    end
end

@testset "Rejected solves and settings" begin
    st, species = build(
        EvolvingElectrons(2.0);
        electron_heat_power_density = 1 / 4,
        electron_heat_energy_limit = 1.0,
        max_newton = 0,
    )
    init!(st, species)
    before = state(st, species)
    @test_throws ImplicitHybridConvergenceError step!(st, species, 1 / 16)
    @test isequal(state(st, species), before)
    @test heat(st, species).reservoir.remaining_energy == 1

    evolving = EvolvingElectrons(2.0)
    for settings in (
        (electron_heat_envelope = PULSE,),
        (electron_heat_energy_limit = 1.0,),
        (electron_heat_power_density = -1.0,),
        (electron_heat_power_density = [1.0, 1.0, 1.0, -1.0],),
        (
            electron_heat_power_density = 1.0,
            electron_heat_envelope = (times = (0.0, 1.0), gains = (1.0, -1.0)),
        ),
    )
        @test_throws ArgumentError build(evolving; settings...)
    end
    @test_throws DimensionMismatch build(evolving; electron_heat_power_density = ones(3))
    @test_throws ArgumentError build(IsothermalElectrons(1.0); electron_heat_power_density = 1.0)
end

# Very heavy ions stay at rest, so a pressure wave only conducts. The magnetic
# field (3, 4) weights the two diagonal waves by (3 + 4)^2/25 and (3 - 4)^2/25.
@testset "Field-aligned conduction of oblique waves" begin
    parallel, perpendicular = 1 / 4, 1 / 16
    closure =
        FieldAlignedConductingElectrons(2.0; κ_parallel = parallel, κ_perpendicular = perpendicular)
    for sign in (1, -1)
        wave = [cospi((i + sign * j) / 2) / 8 for i = 0:3, j = 0:3]
        st, species = build(
            closure;
            cells = (4, 4),
            pressure = 1 .+ wave,
            field = (3.0, 4.0, 0.0),
            mass = 2.0^60,
        )
        init!(st, species)
        along = (3 + 4sign)^2 / 25
        rate = (π / 2)^2 * (2 * perpendicular + (parallel - perpendicular) * along)
        dt = 1 / 4
        factor = (1 - rate * dt / 2) / (1 + rate * dt / 2)
        for k = 1:4
            step!(st, species, dt)
            @test maximum(abs, st.fields.pe .- (1 .+ factor^k .* wave)) <= 8k * TOL
        end
    end

    moving = (pressure = [1.0, 1.125, 1.0, 0.875], speed = 1 / 16)
    equal = FieldAlignedConductingElectrons(2.0; κ_parallel = 1 / 8, κ_perpendicular = 1 / 8)
    results = map((equal, ConductingElectrons(2.0; κ = 1 / 8))) do law
        st, species = build(law; moving...)
        init!(st, species)
        foreach(dt -> step!(st, species, dt), (1 / 16, 1 / 32))
        return state(st, species)
    end
    @test isequal(results...)
    @test_throws ArgumentError init!(build(closure; field = (0.0, 0.0, 0.0))...)
end

const PROFILE = [1 / 8, 0.0, 1 / 4, 1 / 16]
const ALIGNED = FieldAlignedConductingElectrons(2.0; κ_parallel = 1 / 8, κ_perpendicular = 1 / 32)
const LIMITED = FluxLimitedConductingElectrons(2.0; kappa = 1 / 8, electron_mass = 1 / 2)

@testset "Restart, schema $schema" for (schema, closure, power, limit) in (
    (44, EvolvingElectrons(2.0), 1 / 4, nothing),
    (86, EvolvingElectrons(2.0), PROFILE, nothing),
    (128, EvolvingElectrons(2.0), 1 / 4, 1 / 256),
    (170, EvolvingElectrons(2.0), PROFILE, 1 / 1024),
    (19, ConductingElectrons(2.0; κ = 1 / 8), nothing, nothing),
    (27, ALIGNED, nothing, nothing),
    (35, LIMITED, nothing, nothing),
    (195, ALIGNED, PROFILE, 1 / 1024),
)
    # Both limits are reached during the second step.
    make(scale = 1) = build(
        closure;
        pressure = [1.0, 1.125, 1.0, 0.875],
        speed = 1 / 16,
        electron_heat_power_density = power === nothing ? nothing : scale .* power,
        electron_heat_envelope = power === nothing ? nothing : PULSE,
        electron_heat_energy_limit = limit,
    )
    st, species = make()
    init!(st, species)
    step!(st, species, 1 / 16)
    limit === nothing || @test heat(st, species).reservoir.remaining_energy > 0
    step!(st, species, 1 / 32)
    limit === nothing || @test iszero(heat(st, species).reservoir.remaining_energy)
    raw_copy, archive_copy, other = make(), make(), make(2)
    mktempdir() do dir
        raw, archive = joinpath(dir, "state.chk"), joinpath(dir, "state.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 1)
        @test deserialize(raw).schema == schema
        load_checkpoint!(raw_copy..., raw)
        load_archive!(archive_copy..., archive)
        power === nothing || @test_throws ArgumentError load_checkpoint!(other..., raw)
    end
    for target in (raw_copy, archive_copy)
        @test isequal(state(target...), state(st, species))
    end
    step!(st, species, 1 / 64)
    for target in (raw_copy, archive_copy)
        step!(target..., 1 / 64)
        @test isequal(state(target...), state(st, species))
    end
end
end # module
