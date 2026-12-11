include("toroidal_solid_electrostatic_orbits.jl")

struct _TSEMotion{T}
    x::NTuple{3,Vector{T}}
    radial::Vector{T}
    axial::Vector{T}
end

struct _TSEPhase{T}
    motion::Vector{_TSEMotion{T}}
    potential::Vector{T}
    charge::Vector{_CompositeQ}
    field::NamedTuple
end

const _TSEStepReport = @NamedTuple{
    before::NTuple{2,_CompositeQ},
    after::NTuple{2,_CompositeQ},
    ideal_kick::_CompositeQ,
    kick_rounding::_CompositeQ,
    drift_rounding::_CompositeQ,
    field_change::_CompositeQ,
    wall_work::_CompositeQ,
}

"""
    ToroidalSolidElectrostaticPIC(mesh, species;
        permittivity=1, rtol=sqrt(eps(T)), atol=0)

Synchronous axisymmetric electrostatic PIC on a solid toroidal meridian.
Particles use regular `(R-R0,Z-Z0,toroidal_turn)` chart positions and
Cartesian velocity views. The mover carries exact specific axial angular
momentum through grounded Poisson solves and free flight. A flight that
exits the polygon rejects the entire step.
"""
mutable struct ToroidalSolidElectrostaticPIC{T} <: AbstractModel
    const mesh::ToroidalSolidGrid{T}
    const owners::Vector{_ElectrostaticHostParticle{3,T}}
    const potential::Vector{T}
    const charge::Vector{_CompositeQ}
    const epsilon::T
    const rtol::T
    const atol::T
    const _columns::Vector{Tuple}
    const _factors::Vector{NTuple{2,T}}
    const _weights::Vector{Vector{T}}
    const _walls::Vector{NTuple{3,_CompositeQ}}
    const _configuration::NamedTuple
    _ell::Vector{Vector{_CompositeQ}}
    _current::Union{Nothing,_TSEPhase{T}}
    _opening::Union{Nothing,_TSEPhase{T}}
    time::T
    step::Int
    last_dt::T
    opening_time::T
    initial_energy::_CompositeQ
    cumulative_work::NTuple{4,_CompositeQ}
    last_report::Union{Nothing,_TSEStepReport}
    const _busy::Threads.Atomic{Bool}
end

_tse_zero_work() = ntuple(_ -> zero(_CompositeQ), Val(4))
_tse_work(r) = (r.ideal_kick, r.kick_rounding, r.drift_rounding, r.field_change)
_tse_point(row, i) = ntuple(d -> row.x[d][i], Val(3))

function _tse_geometry_record(mesh)
    elements = [
        (nodes = e.nodes, gradient = e.gradient, volume = e.volume, lump = e.lump)
        for e in mesh._elements
    ]
    return (;
        mesh.R0, mesh.a, mesh.Z0, mesh.radial_rings, mesh.poloidal_cells, mesh.free,
        meridian = mesh._meridian, elements, volume = mesh._volume, scale = mesh._operator_scale,
    )
end

function _tse_configuration(mesh, factors, weights, epsilon, rtol, atol)
    return (;
        geometry = _tse_geometry_record(mesh), factors, weights, epsilon, rtol, atol,
        field = :grounded_axisymmetric_p1_torus,
        orbits = :carried_axial_momentum_grounded_polygon_reject,
    )
end

function ToroidalSolidElectrostaticPIC(
    mesh::ToroidalSolidGrid{T}, species::AbstractVector;
    permittivity = 1, rtol = sqrt(eps(T)), atol = 0,
) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(species)
    isempty(species) && throw(ArgumentError("solid toroidal PIC requires at least one population"))
    for p in species
        _tah_particle_storage(p, T)
        isfinite(p.q) && isfinite(p.m) && p.m > 0 &&
            all(w -> isfinite(w) && w >= 0, p.weight) ||
            throw(ArgumentError("solid toroidal PIC requires finite charge, positive mass and nonnegative weights"))
    end
    owners = _ElectrostaticHostParticle{3,T}[p for p in species]
    columns = Tuple[_tah_particle_arrays(p) for p in owners]
    _tah_independent(Any[array for row in columns for array in row])
    factors = NTuple{2,T}[(p.q, p.m) for p in owners]
    weights = [copy(p.weight) for p in owners]
    epsilon = _tah_initial_scalar("solid toroidal permittivity", permittivity, T; positive = true)
    relative = _tah_initial_scalar("solid toroidal relative tolerance", rtol, T)
    absolute = _tah_initial_scalar("solid toroidal absolute tolerance", atol, T)
    0 <= relative < 1 && absolute >= 0 && (relative > 0 || absolute > 0) ||
        throw(ArgumentError("solid toroidal PIC requires a positive Poisson residual tolerance"))
    owned = deepcopy(mesh)
    configuration = deepcopy(_tse_configuration(owned, factors, weights, epsilon, relative, absolute))
    n = first(gridsize(owned))
    return ToroidalSolidElectrostaticPIC(
        owned, owners, zeros(T, n), zeros(_CompositeQ, n), epsilon, relative, absolute,
        columns, factors, weights, _tse_polygon_walls(owned), configuration,
        [zeros(_CompositeQ, length(w)) for w in weights], nothing, nothing,
        zero(T), 0, zero(T), zero(T), zero(_CompositeQ), _tse_zero_work(), nothing,
        Threads.Atomic{Bool}(false),
    )
end

function _tse_acquire(st)
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("solid toroidal PIC already has an active operation"))
    return nothing
end

function _tse_storage(st::ToroidalSolidElectrostaticPIC{T}, species) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(species)
    length(species) == length(st.owners) || throw(DimensionMismatch("solid toroidal population count changed"))
    for (k, p) in enumerate(species)
        _tah_particle_storage(p, T)
        p === st.owners[k] && isequal((p.q, p.m), st._factors[k]) &&
            isequal(p.weight, st._weights[k]) &&
            all(pair -> first(pair) === last(pair), zip(_tah_particle_arrays(p), st._columns[k])) ||
            throw(ArgumentError("solid toroidal fixed population storage, charge, mass or weights changed"))
    end
    configuration = _tse_configuration(st.mesh, st._factors, st._weights, st.epsilon, st.rtol, st.atol)
    isequal(configuration, st._configuration) && st._walls == _tse_polygon_walls(st.mesh) ||
        throw(ArgumentError("solid toroidal geometry or configuration changed"))
    length(st.potential) == length(st.charge) == first(gridsize(st.mesh)) ||
        throw(DimensionMismatch("solid toroidal public field storage changed"))
    return nothing
end

function _tse_charge(st, motion)
    Q = _exact_rational
    charge = zeros(_CompositeQ, first(gridsize(st.mesh)))
    for (k, row) in enumerate(motion)
        q = Q(st._factors[k][1])
        for i in eachindex(row.radial)
            meridian = (Q(row.x[1][i]), Q(row.x[2][i]))
            _tsm_deposit_marker!(charge, st.mesh, meridian, q * Q(st._weights[k][i]))
        end
    end
    return charge
end

function _tse_refresh(st::ToroidalSolidElectrostaticPIC{T}, motion) where {T}
    charge = _tse_charge(st, motion)
    potential = zeros(T, length(charge))
    field = toroidal_solid_poisson!(
        potential, st.mesh, charge; permittivity = st.epsilon, rtol = st.rtol, atol = st.atol,
    )
    return _TSEPhase(motion, potential, charge, field)
end

function _tse_initial_motion(st::ToroidalSolidElectrostaticPIC{T}) where {T}
    Q = _exact_rational
    motion = _TSEMotion{T}[]
    angular = Vector{_CompositeQ}[]
    for p in st.owners
        v_r, v_z = similar(p.v[1]), copy(p.v[3])
        ell = Vector{_CompositeQ}(undef, length(v_r))
        for i in eachindex(v_r)
            point = ntuple(d -> p.x[d][i], Val(3))
            meridian, turn = _tsm_chart_point(st.mesh, point)
            _tsm_locate_index(st.mesh, meridian)
            velocity = ntuple(d -> p.v[d][i], Val(3))
            all(isfinite, velocity) || throw(ArgumentError("solid toroidal velocity must be finite"))
            vx, vy, _ = map(Q, velocity)
            sine, cosine = _exact_unit_circle(_tah_trig(turn)...)
            v_r[i] = _tah_round(T, cosine * vx + sine * vy, "solid toroidal initial radial velocity")
            ell[i] = (Q(st.mesh.R0) + meridian[1]) * (cosine * vy - sine * vx)
        end
        push!(motion, _TSEMotion(map(copy, p.x), v_r, v_z))
        push!(angular, ell)
    end
    return motion, angular
end

function _tse_cartesian_velocity(mesh::ToroidalSolidGrid{T}, row, ell, i) where {T}
    Q = _exact_rational
    sine, cosine = _exact_unit_circle(_tah_trig(row.x[3][i])...)
    radial = Q(row.radial[i])
    toroidal = ell[i] / (Q(mesh.R0) + Q(row.x[1][i]))
    return (
        _tah_round(T, radial * cosine - toroidal * sine, "solid toroidal Cartesian velocity"),
        _tah_round(T, radial * sine + toroidal * cosine, "solid toroidal Cartesian velocity"),
        row.axial[i],
    )
end

function _tse_kinetic(st, motion, angular)
    Q = _exact_rational
    energy = zero(_CompositeQ)
    axis = Q(st.mesh.R0)
    for (k, row) in enumerate(motion), i in eachindex(row.radial)
        R = axis + Q(row.x[1][i])
        speed2 = Q(row.radial[i])^2 + Q(row.axial[i])^2 + (angular[k][i] / R)^2
        energy += Q(st._weights[k][i]) * Q(st._factors[k][2]) * speed2 / 2
    end
    return energy
end

function _tse_kick!(st, motion, field, half)
    Q = _exact_rational
    ideal = zero(_CompositeQ)
    for (k, row) in enumerate(motion)
        charge, mass = map(Q, st._factors[k])
        ratio = -half * charge / mass
        for i in eachindex(row.radial)
            meridian = (Q(row.x[1][i]), Q(row.x[2][i]))
            d_r, d_z = _tse_gather_gradient(st.mesh, field, meridian)
            vr, vz = Q(row.radial[i]), Q(row.axial[i])
            next_r, next_z = vr + ratio * d_r, vz + ratio * d_z
            T = eltype(row.radial)
            row.radial[i] = _tah_round(T, next_r, "solid toroidal radial kick")
            row.axial[i] = _tah_round(T, next_z, "solid toroidal axial kick")
            ideal += mass * Q(st._weights[k][i]) * (next_r^2 + next_z^2 - vr^2 - vz^2) / 2
        end
    end
    return ideal
end

function _tse_advance(st, old, angular, duration)
    h = _exact_rational(duration)
    motion = deepcopy(old.motion)
    initial = _tse_kinetic(st, motion, angular)
    opening = _tse_kick!(st, motion, _tse_gradient(st.mesh, old.potential), h / 2)
    after_kick = _tse_kinetic(st, motion, angular)
    for (k, row) in enumerate(motion), i in eachindex(row.radial)
        point, radial = _tse_free_drift(
            st.mesh, st._walls, _tse_point(row, i), row.radial[i], row.axial[i], angular[k][i], h,
        )
        for d = 1:3
            row.x[d][i] = point[d]
        end
        row.radial[i] = radial
    end
    after_drift = _tse_kinetic(st, motion, angular)
    next = _tse_refresh(st, motion)
    sum(next.charge) == sum(old.charge) ||
        throw(ArgumentError("solid toroidal source-free particle charge changed"))
    closing = _tse_kick!(st, motion, _tse_gradient(st.mesh, next.potential), h / 2)
    final = _tse_kinetic(st, motion, angular)
    ideal = opening + closing
    kick_rounding = after_kick - initial + final - after_drift - ideal
    return next, _TSEStepReport((
        (initial, old.field.energy), (final, next.field.energy),
        ideal, kick_rounding, after_drift - after_kick, next.field.energy - old.field.energy,
        zero(_CompositeQ),
    ))
end

function _tse_prepared_velocities(st, phase, angular)
    return map(phase.motion, angular) do row, ell
        [_tse_cartesian_velocity(st.mesh, row, ell, i) for i in eachindex(ell)]
    end
end

function _tse_ready(st, species)
    _tse_storage(st, species)
    phase = st._current
    phase === nothing && throw(ArgumentError("initialize the solid toroidal PIC before evolution"))
    velocity = _tse_prepared_velocities(st, phase, st._ell)
    for (k, p) in enumerate(st.owners)
        isequal(p.x, phase.motion[k].x) &&
            all(i -> isequal(ntuple(d -> p.v[d][i], Val(3)), velocity[k][i]), eachindex(p.weight)) ||
            throw(ArgumentError("solid toroidal particle views changed; call init!"))
    end
    isequal(st.potential, phase.potential) && isequal(st.charge, phase.charge) ||
        throw(ArgumentError("solid toroidal public field views changed"))
    _tse_kinetic(st, phase.motion, st._ell) + phase.field.energy - st.initial_energy ==
        sum(st.cumulative_work) || throw(ArgumentError("solid toroidal energy ledger changed"))
    return phase
end

function _tse_publish!(
    st, phase, angular, velocity, opening, time, count, h, opening_time, initial, work, report,
)
    for (k, p) in enumerate(st.owners)
        foreach(copyto!, p.x, phase.motion[k].x)
        for i in eachindex(p.weight), d = 1:3
            p.v[d][i] = velocity[k][i][d]
        end
    end
    copyto!(st.potential, phase.potential)
    copyto!(st.charge, phase.charge)
    st._current, st._opening, st._ell = phase, opening, angular
    st.time, st.step, st.last_dt = time, count, h
    st.opening_time = opening_time
    st.initial_energy, st.cumulative_work, st.last_report = initial, work, report
    return st
end

function init!(st::ToroidalSolidElectrostaticPIC{T}, species::AbstractVector = st.owners) where {T}
    _tse_acquire(st)
    try
        _tse_storage(st, species)
        motion, angular = _tse_initial_motion(st)
        phase = _tse_refresh(st, motion)
        velocity = _tse_prepared_velocities(st, phase, angular)
        initial = _tse_kinetic(st, motion, angular) + phase.field.energy
        return _tse_publish!(
            st, phase, angular, velocity, nothing, zero(T), 0, zero(T), zero(T),
            initial, _tse_zero_work(), nothing,
        )
    finally
        st._busy[] = false
    end
end

function step!(st::ToroidalSolidElectrostaticPIC{T}, species::AbstractVector, dt::Real) where {T}
    _tse_acquire(st)
    try
        old = _tse_ready(st, species)
        h = _tah_initial_scalar("solid toroidal time step", dt, T)
        h >= 0 || throw(ArgumentError("solid toroidal time step must be nonnegative"))
        iszero(h) && return st
        time, count = _validated_step_clock(st.time, st.step, h)
        next, report = _tse_advance(st, old, st._ell, h)
        work = map(+, st.cumulative_work, _tse_work(report))
        sum(report.after) - st.initial_energy == sum(work) ||
            throw(ArgumentError("solid toroidal completed work ledger differs"))
        velocity = _tse_prepared_velocities(st, next, st._ell)
        return _tse_publish!(
            st, next, st._ell, velocity, old, time, count, h, st.time, st.initial_energy, work, report,
        )
    finally
        st._busy[] = false
    end
end

step!(st::ToroidalSolidElectrostaticPIC, dt::Real) = step!(st, st.owners, dt)

"Grounded electrostatic energy and conserved canonical phase inventories."
function toroidal_solid_diagnostics(st::ToroidalSolidElectrostaticPIC, species::AbstractVector = st.owners)
    _tse_acquire(st)
    try
        phase = _tse_ready(st, species)
        Q = _exact_rational
        angular_momentum = zero(_CompositeQ)
        for k in eachindex(st.owners), i in eachindex(st._ell[k])
            angular_momentum += Q(st._factors[k][2]) * Q(st._weights[k][i]) * st._ell[k][i]
        end
        kinetic = _tse_kinetic(st, phase.motion, st._ell)
        return deepcopy((
            time = st.time, step = st.step, last_dt = st.last_dt, charge = sum(phase.charge),
            angular_momentum = angular_momentum, kinetic_energy = kinetic,
            electrostatic_energy = phase.field.energy,
            cartesian_kinetic_rounding = _kinetic_energy_rational(st.owners) - kinetic,
            initial_energy = st.initial_energy,
            cumulative_work = NamedTuple{(:ideal_kick, :kick_rounding, :drift_rounding, :field_change)}(
                st.cumulative_work,
            ),
            cumulative_energy_change = sum(st.cumulative_work),
            field = phase.field, last_report = st.last_report,
        ))
    finally
        st._busy[] = false
    end
end
