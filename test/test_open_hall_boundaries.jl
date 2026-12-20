using Test
using Random
using HybridPlasmaPIC

# Ion walls, thin sheaths, the electron thermostat and boundary heat of the serial
# open Hall model. Without magnetic field, and with one resting ion per node, every
# expected value is a straight flight or a small ordinary differential equation.

function _ohb_model(::Type{T}, closure; mover = nothing, cells = 3, options...) where {T}
    op = MixedShockOperators((3, cells), (T(2), T(cells)))
    nodes = prod(op.n)
    p = ParticleSet{2,T}(nodes + (mover !== nothing))
    for (i, I) in enumerate(CartesianIndices(op.n))
        for d = 1:2
            p.x[d][i] = op.coordinates[d][I[d]]
        end
        p.weight[i] = op.sbp.H[I[1]] * op.dx[2]
    end
    if mover !== nothing
        for d = 1:2
            p.x[d][end] = mover.x[d]
        end
        for c = 1:3
            p.v[c][end] = mover.v[c]
        end
        p.weight[end] = mover.weight
    end
    closed = OpenHallReservoir(zero(T), zero(T), zero(T))
    species = [p]
    st = OpenHallHybrid(
        op,
        HybridModel(closure),
        species,
        [(closed, closed)];
        rng = Xoshiro(5),
        max_levels = 0,
        max_births = 1,
        max_particles = 32,
        max_draws = 64,
        options...,
    )
    init!(st, species)
    return st, species
end

# Plain values, so that records holding big integers compare by value.
_ohb_plain(x::Union{Number,Symbol,Nothing}) = x
_ohb_plain(x::Union{Tuple,NamedTuple,AbstractArray}) = map(_ohb_plain, x)
_ohb_plain(x) = map(name -> _ohb_plain(getfield(x, name)), fieldnames(typeof(x)))

function _ohb_snapshot(st, p, records)
    fields = deepcopy(HybridPlasmaPIC._hybrid_field_state(st.fields))
    particles = map(copy, (p.x..., p.v..., p.weight, p.id, p.tag))
    return (particles, fields, st.time[], st.step[], _ohb_plain(records(st)))
end

# Restart from the first step must reproduce the second one.
function _ohb_test_restart(st, species, h, records)
    mktempdir() do directory
        path = joinpath(directory, "hall.bin")
        save_checkpoint(path, st, species)
        saved = _ohb_snapshot(st, species[1], records)
        step!(st, species, h)
        second = _ohb_snapshot(st, species[1], records)
        @test !isequal(second, saved)
        load_checkpoint!(st, species, path)
        @test isequal(_ohb_snapshot(st, species[1], records), saved)
        step!(st, species, h)
        @test isequal(_ohb_snapshot(st, species[1], records), second)
    end
end

_ohb_walls(st) = open_hall_diagnostics(st).source.ion_wall
const _OHB_RIGHT = 2

@testset "Open Hall ion walls in $T" for T in (Float32, Float64)
    cold, h = IsothermalElectrons(zero(T)), T(1 / 8)
    # The ion starts 1/8 from the right face and travels 1/2.
    mover = (x = (T(15 / 8), T(3 / 2)), v = (T(4), T(2), zero(T)), weight = T(1 / 8))
    model(; ion = mover, options...) = _ohb_model(T, cold; mover = ion, options...)
    moved(p) = (p.x[1][end], p.x[2][end], p.v[1][end], p.v[2][end], p.weight[end])

    st, species = model(ion_boundary = (:specular, :specular))
    step!(st, species, h)
    @test moved(species[1]) == (13 / 8, 7 / 4, -4, 2, 1 / 8)
    row = _ohb_walls(st).last[_OHB_RIGHT]
    @test row.contacts == 1 && row.normal_impulse == 1 && iszero(row.normal_position_rounding)
    @test iszero(st.last_exits[_OHB_RIGHT].count)
    _ohb_test_restart(st, species, h, _ohb_walls)

    # Five units of travel cross the box twice more: right, left, right.
    fast = merge(mover, (v = (T(40), T(2), zero(T)),))
    st, species = model(ion = fast, ion_boundary = (:specular, :specular))
    step!(st, species, h)
    @test moved(species[1])[[1, 3]] == (9 / 8, -40)
    left, right = _ohb_walls(st).last
    @test (left.contacts, right.contacts) == (1, 2)
    @test (left.normal_impulse, right.normal_impulse) == (-10, 20)

    # A quarter of the weight stays in the wall with its momentum and energy.
    st, species = model(ion_boundary = (:absorbing, 1 / 4))
    step!(st, species, h)
    @test moved(species[1]) == (13 / 8, 7 / 4, -4, 2, 3 / 32)
    row = _ohb_walls(st).last[_OHB_RIGHT]
    @test row.absorbed.mass == row.absorbed.charge == 1 // 32
    @test row.absorbed.momentum == (1 // 8, 1 // 16, 0) && row.absorbed.kinetic == 5 // 16
    @test row.incident_mass == 1 // 8 && row.reflection.normal_impulse == 3 // 4
    @test iszero(row.absolute_mass_rounding) && iszero(row.depletions)
    _ohb_test_restart(st, species, h, _ohb_walls)

    # A trajectory over the contact limit is refused without any change.
    st, species = model(ion = fast, ion_boundary = (1 / 4, 1 / 4), max_ion_wall_contacts = 2)
    before = _ohb_snapshot(st, species[1], _ohb_walls)
    @test_throws ArgumentError step!(st, species, h)
    @test isequal(_ohb_snapshot(st, species[1], _ohb_walls), before)

    # The normal energy per unit charge is 8. A barrier of 9 reflects the ion, and one of
    # 3 lets it reach the material with 3 units less energy.
    st, species = model(ion_sheath_potential = (nothing, 9))
    step!(st, species, h)
    @test moved(species[1]) == (13 / 8, 7 / 4, -4, 2, 1 / 8)
    row = _ohb_walls(st).last[_OHB_RIGHT]
    @test row.blocked_contacts == 1 && row.blocked_charge == 1 // 8
    @test row.blocked_normal_energy == 1 && iszero(row.sheath_work)
    _ohb_test_restart(st, species, h, _ohb_walls)

    st, species = model(ion_sheath_potential = (nothing, 3))
    step!(st, species, h)
    @test nparticles(species[1]) == 9 && st.last_exits[_OHB_RIGHT].count == 1
    @test st.last_exits[_OHB_RIGHT].kinetic == 5 // 4
    row = _ohb_walls(st).last[_OHB_RIGHT]
    @test row.collected_normal_energy == 1 && row.sheath_work == -3 // 8
    @test row.material_normal_energy == 5 // 8 && row.material_energy == 7 // 8
    _ohb_test_restart(st, species, h, _ohb_walls)

    @test_throws ArgumentError model(ion_boundary = (3 / 2, :absorbing))
    @test_throws ArgumentError model(ion_boundary = (:absorbing,))
    @test_throws ArgumentError model(ion_sheath_potential = (nothing, Inf))
end

# The controller keeps two half RK4 steps.
function _ohb_rk4(f, y, h)
    for k = 0:1
        t, w = k * h / 2, h / 2
        k1 = f(t, y)
        k2 = f(t + w / 2, y + w / 2 * k1)
        k3 = f(t + w / 2, y + w / 2 * k2)
        k4 = f(t + w, y + w * k3)
        y += w / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return y
end

# Uniform unit pressure and density. Only the heat source under test changes them.
# Reflecting faces keep the ions that a pressure gradient pushes outward.
function _ohb_warm(; cells = 3, options...)
    return _ohb_model(
        Float64,
        EvolvingElectrons(5 / 3);
        cells,
        ion_boundary = (:specular, :specular),
        pe = ones(3, cells),
        electron_inflow_pressure = (1.0, 1.0),
        pressure_rtol = 1 / 100,
        options...,
    )
end
_ohb_thermal(st) = open_hall_diagnostics(st).electron_pressure

@testset "Open Hall electron temperature relaxation" begin
    h = 1 / 4
    # Both storage forms of the two profiles.
    for (rate, temperature) in ((1.0, fill(2.0, 3, 3)), (fill(1.0, 3, 3), 2.0))
        st, species = _ohb_warm(electron_temperature_relaxation = (; rate, temperature))
        step!(st, species, h)
        expected = _ohb_rk4((t, p) -> 2 - p, 1.0, h)
        @test st.fields.pe ≈ fill(expected, 3, 3) rtol = 1e-14
        thermostat = _ohb_thermal(st).thermostat
        # The volume is 6 and the internal energy density is 3p/2.
        @test Float64(thermostat.last_net_work) ≈ 9 * (expected - 1) rtol = 1e-13
        @test iszero(thermostat.history.last.cooling)
        @test abs(thermostat.last_storage_defect) < 1e-14
        _ohb_test_restart(st, species, h, st -> _ohb_thermal(st).thermostat)
    end
    st, species = _ohb_warm(electron_temperature_relaxation = (rate = 1.0, temperature = 0.5))
    step!(st, species, h)
    cooled = _ohb_thermal(st).thermostat.history.last
    @test iszero(cooled.heating) && cooled.cooling > 0 && all(<(1), st.fields.pe)
    @test_throws ArgumentError _ohb_warm(
        electron_temperature_relaxation = (rate = -1.0, temperature = 1.0),
    )
    @test _ohb_warm(
        electron_temperature_relaxation = (rate = 0.0, temperature = 1.0),
    )[1].thermal.thermostat === nothing
end

# A face cell has area 1 and volume 1/2, so inward power W raises its pressure at 4W/3.
@testset "Open Hall boundary heat" begin
    h, g = 1 / 4, 3 / 8
    relaxing = (initial = 2.0, asymptote = 1.5, timescale = 0.5)
    affine = (intercept = 3 / 16, slope = 1 / 4)
    bath(t) = (0.5 * 2 + t * 1.5) / (0.5 + t)
    cases = (
        ((coefficient = g, temperature = 2.0), _ohb_rk4((t, p) -> 4 / 3 * g * (2 - p), 1.0, h)),
        (
            (coefficient = g, temperature = relaxing),
            _ohb_rk4((t, p) -> 4 / 3 * g * (bath(t) - p), 1.0, h),
        ),
        ((outward_flux = 3 / 16,), 1 - h / 4),
        ((outward_flux = affine,), _ohb_rk4((t, p) -> -4 / 3 * (3 / 16 + t / 4), 1.0, h)),
    )
    for (face, expected) in cases, side = 1:2
        faces = side == 1 ? (face, nothing) : (nothing, face)
        st, species = _ohb_warm(electron_thermal_bath = faces)
        step!(st, species, h)
        heated = side == 1 ? 1 : 3
        @test st.fields.pe[heated, :] ≈ fill(expected, 3) rtol = 1e-14
        @test all(isone, st.fields.pe[setdiff(1:3, heated), :])
        heat = _ohb_thermal(st).bath
        # Three face cells hold 3p/4 each.
        @test Float64(heat.last_net_outward) ≈ -9 / 4 * (expected - 1) rtol = 1e-13
        robin = haskey(face, :coefficient)
        @test (heat.history.last.ideal_joint_entropy > 0) == robin
        _ohb_test_restart(st, species, h, st -> _ohb_thermal(st).bath)
    end

    # A bath with the heat capacity of the three face cells loses what they gain.
    finite = (coefficient = g, temperature = 2.0, heat_capacity = 9 / 4)
    st, species = _ohb_warm(electron_thermal_bath = (finite, nothing))
    step!(st, species, h)
    # The temperature difference relaxes at twice the fixed-bath rate.
    difference = _ohb_rk4((t, u) -> -8 / 3 * g * u, 1.0, h)
    @test st.fields.pe[1, :] ≈ fill(1 + (1 - difference) / 2, 3) rtol = 1e-14
    heat = _ohb_thermal(st).bath
    @test Float64(heat.finite_reservoirs[1].temperature) ≈ 2 - (1 - difference) / 2 rtol = 1e-14
    @test heat.finite_reservoirs[2] === nothing
    @test heat.finite_reservoirs[1].last_energy_change == heat.last_net_outward < 0
    _ohb_test_restart(st, species, h, st -> _ohb_thermal(st).bath)

    @test_throws ArgumentError _ohb_warm(electron_thermal_bath = ((coefficient = -1.0,), nothing))
end

# Donor pressure with electrons at rest leaves only conduction and bath exchange.
@testset "Open Hall donor pressure with a finite bath: $transport" for (transport, cells) in (
    (:planar_donor, 1),
    (:multidimensional_donor, 3),
)
    h, capacity = 1 / 4, 3 / 4 * cells
    bath = (coefficient = 3 / 8, temperature = 2.0, heat_capacity = capacity)
    model(; options...) = _ohb_warm(;
        cells,
        electron_pressure_transport = transport,
        electron_thermal_bath = (bath, nothing),
        options...,
    )
    energy(st) = open_hall_diagnostics(st).electron_pressure
    plasma(st) = 3 / 2 * sum(st.op.sbp.H .* st.fields.pe)

    # Bath and face cells approach their common temperature 3/2 at unit rate.
    st, species = model()
    step!(st, species, h)
    @test st.fields.pe[1, :] ≈ fill(3 / 2 - exp(-h) / 2, cells) atol = 2e-5
    @test all(isone, st.fields.pe[2:3, :])
    reservoir = energy(st).bath.finite_reservoirs[1]
    @test plasma(st) + Float64(reservoir.energy) ≈ 3cells + 2capacity rtol = 1e-14
    _ohb_test_restart(st, species, h, st -> energy(st).bath)

    # Conduction carries the heat inward and leaves the same total.
    st, species = model(electron_conductivity = 1 / 8)
    step!(st, species, h)
    @test all(st.fields.pe[1, :] .> st.fields.pe[2, :] .> st.fields.pe[3, :] .> 1)
    reservoir = energy(st).bath.finite_reservoirs[1]
    @test plasma(st) + Float64(reservoir.energy) ≈ 3cells + 2capacity rtol = 1e-14
    entropy = open_hall_diagnostics(st; donor_entropy = true).electron_pressure.donor_entropy
    @test entropy.interior.production > 0 && entropy.faces[1].production > 0
    @test iszero(entropy.faces[2].gross_heat) && iszero(entropy.total.cold_heat)
    _ohb_test_restart(st, species, h, st -> (energy(st).bath, energy(st).conduction.history))

    # Heat entering a cold plasma has no finite entropy production.
    st, species = model(pe = zeros(3, cells))
    step!(st, species, h)
    @test all(>(0), st.fields.pe[1, :]) && all(iszero, st.fields.pe[2:3, :])
    entropy = open_hall_diagnostics(st; donor_entropy = true).electron_pressure.donor_entropy
    @test entropy.total.production === :positive_infinity && entropy.total.cold_heat > 0
end

# Coarse and fine trials at fixed moments, each from its own first stage.
function _ohb_separate_trials(st, h, segments)
    H, n, ui = HybridPlasmaPIC, st.fields.n, st.fields.ui
    donor, bath = H._open_hall_multidim_donor(st), H._open_hall_electron_bath(st)
    trial! = donor === nothing ? H._open_hall_rk4! : H._open_hall_multidim_ssp!
    geometry = if donor !== nothing
        H._open_hall_multidim_thermal_geometry(st, donor.graph, n)
    elseif H._open_hall_planar_donor(st) !== nothing
        H._open_hall_planar_geometry(st, ui, n)
    end
    function advance(input, duration)
        B, pe = map(similar, input.B), similar(input.pe)
        receipt = trial!(
            st,
            B,
            input.B,
            duration,
            n,
            ui,
            pe,
            input.pe,
            nothing,
            input.bath_energy,
            geometry,
        )
        return (; B, pe, receipt.bath_energy, receipt.field, receipt.thermal)
    end
    history = H._open_hall_bath_cumulative(H._open_hall_bath_history(bath))
    state = (
        B = map(copy, st.fields.B),
        pe = copy(st.fields.pe),
        bath_energy = H._open_hall_finite_bath_energies(bath, history),
    )
    field, thermal = H._OpenHallFieldLedger(), H._OpenHallThermalLedger()
    error = zero(Rational{BigInt})
    for _ = 1:segments
        coarse = advance(state, h / segments)
        for _ = 1:2
            state = advance(state, h / 2segments)
            field = H._open_hall_field_add(field, state.field)
            thermal = H._open_hall_thermal_add(thermal, state.thermal)
        end
        error = max(error, H._exact_max_difference(coarse.pe, state.pe))
    end
    return (; state.B, state.pe, state.bath_energy, field, thermal, error)
end

# The half steps of a segment reuse its first stage. After a rejected level, its first half
# step is also the first full step of the next one.
@testset "Open Hall controller reuses equal stages: $transport" for (transport, cells) in (
    (:centered, 3),
    (:planar_donor, 1),
    (:multidimensional_donor, 3),
)
    H, h = HybridPlasmaPIC, 1 / 4
    # The transverse variation vanishes at the faces, where no normal current may flow.
    Bz = [0.1 / i + (i == 2) * 0.02 * cospi(2 * (j - 1) / cells) for i = 1:3, j = 1:cells]
    By = [0.05 * (2 - i) for i = 1:3, j = 1:cells]
    bath = (coefficient = 3 / 8, temperature = 2.0, heat_capacity = 3 / 4 * cells)
    policy = transport === :centered ? (;) : (; electron_pressure_transport = transport)
    model(; options...) = first(
        _ohb_warm(;
            cells,
            B = (zeros(3, cells), By, Bz),
            sat_speeds = (0.5, 0.5),
            field_rtol = 0.5,
            electron_thermal_bath = (bath, nothing),
            electron_conductivity = 1 / 8,
            policy...,
            options...,
        ),
    )
    # Half the pressure error of one segment forces the next level.
    limit = Float64(_ohb_separate_trials(model(), h, 1).error) / 2
    @test limit > 0
    st = model(max_levels = 1, pressure_rtol = 0.0, pressure_atol = limit)
    expected = _ohb_separate_trials(st, h, 2)
    flow = H._open_hall_field_flow!(st, h)
    @test flow.level == 1 && !isequal(flow.B, st.fields.B)
    @test isequal(flow.B, expected.B) && isequal(flow.pressure, expected.pe)
    @test flow.pressure_error == expected.error
    @test _ohb_plain(flow.ledger) == _ohb_plain(expected.field)
    @test _ohb_plain(flow.thermal) == _ohb_plain(expected.thermal)
    @test flow.bath_energy == expected.bath_energy
    # Eleven rates for a segment and eight where its full step is already known. Every
    # trial of four stages projects the field four times.
    work = st.work
    @test work.rhs_evaluations == work.rate_projections == 11 + 8 + 11
    @test work.field_projections == 12 + 8 + 12
end
