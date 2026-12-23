function _ayc_ion_trial(
    coupling,
    electric,
    magnetic,
    start,
    before,
    proposed,
    charge,
    factor,
    h,
    path_level = nothing,
)
    after = map(_exact_rational, proposed)
    midpoint_velocity = map((u, v) -> (u + v) / 2, before, after)
    drift = map(v -> h * v, midpoint_velocity)
    lifted = map(_periodic_represented_lift, map(+, start, drift), coupling.topology.L)
    trajectory = AdaptiveYeeTrajectory(start, map(entry -> entry.lifted, lifted), charge)
    fields = _ayc_orbit_fields(coupling, electric, magnetic, trajectory, path_level)

    # Pair the original midpoint force with the actual stored endpoints.
    force = map(+, fields.electric, _ayc_cross(midpoint_velocity, fields.magnetic))
    impulse_factor = h * factor
    velocity_residual = map((dv, f) -> dv - impulse_factor * f, map(-, after, before), force)
    displacement = map(-, trajectory.finish, trajectory.start)
    drift_residual = map(-, drift, displacement)
    return (;
        position = map(entry -> entry.wrapped, lifted),
        winding = map(entry -> entry.winding, lifted),
        trajectory,
        fields.electric,
        fields.magnetic,
        fields.electric_integral,
        midpoint_velocity,
        velocity_residual,
        drift_residual,
    )
end

function _ayc_ion_within_tolerances(trial, position_tolerance, velocity_tolerance)
    return maximum(abs, trial.drift_residual) <= position_tolerance &&
           maximum(abs, trial.velocity_residual) <= velocity_tolerance
end

function _ayc_ion_orbit_result(
    orbit,
    velocity,
    before,
    charge,
    mass,
    dt,
    position_tolerance,
    velocity_tolerance,
    iterations,
)
    after = map(_exact_rational, velocity)
    kinetic_before = mass * _ayc_dot(before, before) / 2
    kinetic_after = mass * _ayc_dot(after, after) / 2
    kinetic_change = kinetic_after - kinetic_before
    electric_work = charge * orbit.electric_integral
    velocity_residual_work = mass * _ayc_dot(orbit.midpoint_velocity, orbit.velocity_residual)
    drift_residual_work =
        orbit.electric === nothing ? zero(_CompositeQ) :
        charge * _ayc_dot(orbit.electric, orbit.drift_residual)
    kinetic_change == electric_work + velocity_residual_work + drift_residual_work ||
        throw(ArgumentError("adaptive Yee ion orbit violated the exact kinetic work identity"))
    receipt = (;
        dt,
        iterations,
        position_tolerance,
        velocity_tolerance,
        orbit.velocity_residual,
        orbit.drift_residual,
        kinetic_before,
        kinetic_after,
        kinetic_change,
        electric_work,
        velocity_residual_work,
        drift_residual_work,
    )
    return (;
        orbit.position,
        velocity,
        orbit.winding,
        orbit.trajectory,
        electric_average = orbit.electric,
        magnetic_average = orbit.magnetic,
        receipt,
    )
end

function _ayc_ion_state_valid(position, velocity, charge, mass)
    return all(isfinite, position) &&
           all(isfinite, velocity) &&
           isfinite(charge) &&
           isfinite(mass) &&
           mass > 0
end

"""
    adaptive_yee_ion_orbit(coupling, electric, magnetic, position, velocity, charge, mass, dt;
                           position_atol, velocity_atol, max_iterations)

Propose a nonrelativistic ion orbit in a fixed fully periodic adaptive Yee
field. Position, velocity, macrocharge and positive macromass use the mesh
IEEE precision. Return the stored endpoint, its lifted trajectory and winding,
exact averaged fields and an exact work receipt. The tolerances apply to
the infinity norms of the original position and velocity residuals in their
respective units. A zero duration returns the original state and zero work
with no field evaluation and both field averages set to `nothing`. Inputs
are read-only.
"""
function adaptive_yee_ion_orbit(
    coupling::AdaptiveYeeCoupling{T},
    electric::AbstractVector,
    magnetic::AbstractVector,
    position::NTuple{3,T},
    velocity::NTuple{3,T},
    charge::T,
    mass::T,
    dt::_AycScalar;
    position_atol::_AycScalar,
    velocity_atol::_AycScalar,
    max_iterations::Integer,
) where {T}
    _amv_mode(T)
    topology = coupling.topology
    all(topology.periodic_axes) ||
        throw(ArgumentError("adaptive Yee ion orbit requires all axes to be periodic"))
    _ayc_ion_state_valid(position, velocity, charge, mass) ||
        throw(ArgumentError("adaptive Yee ion orbit requires finite state and positive mass"))
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("adaptive Yee ion orbit requires finite nonnegative dt"))
    stored_dt =
        iszero(dt) ? (signbit(dt) ? -zero(T) : zero(T)) : _from_exact(T, _exact_rational(dt))
    isfinite(stored_dt) && (iszero(dt) || !iszero(stored_dt)) ||
        throw(ArgumentError("adaptive Yee ion orbit dt is outside represented range"))
    isfinite(position_atol) &&
        position_atol >= 0 &&
        isfinite(velocity_atol) &&
        velocity_atol >= 0 ||
        throw(ArgumentError("adaptive Yee ion orbit requires finite nonnegative tolerances"))
    1 <= max_iterations < typemax(Int) ||
        throw(ArgumentError("adaptive Yee ion orbit iteration limit must be in 1:(typemax(Int)-1)"))

    start = map(_exact_rational, position)
    _camr_locate(coupling.mesh, start)
    e = _ayt_values(electric, length(topology.edges))
    b = _ayt_values(magnetic, length(topology.faces))
    position_tolerance, velocity_tolerance = map(_exact_rational, (position_atol, velocity_atol))
    ion = (; position, velocity, charge, mass)
    controls = (;
        stored_dt,
        h = _exact_rational(stored_dt),
        position_tolerance,
        velocity_tolerance,
        limit = Int(max_iterations),
    )
    return _ayc_ion_orbit_prepared(coupling, e, b, ion, start, controls)
end

const _AYC_IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

# Broyden's update of the approximate inverse of the derivative of v - kick(v), after `step`
# in v changed that difference by `change`. If the two are not aligned, start again from half
# of the identity.
function _ayc_broyden(inverse, step, change)
    image = map(row -> _ayc_dot(row, change), inverse)
    scale = _ayc_dot(step, image)
    scale > 0 || return map(row -> map(x -> x / 2, row), _AYC_IDENTITY)
    missed = map(-, step, image)
    left = ntuple(j -> sum(i -> step[i] * inverse[i][j], 1:3), Val(3))
    return map((row, m) -> map((x, l) -> x + m * l / scale, row, left), inverse, missed)
end

# The caller admits the periodic complex, original ion state, finite exact
# field cochains and represented integration controls before entering here.
# A `path_level` holds the level of the starting cell and becomes the deepest
# level on the accepted path.
function _ayc_ion_orbit_prepared(
    coupling::AdaptiveYeeCoupling{T},
    e::AbstractVector{_CompositeQ},
    b::AbstractVector{_CompositeQ},
    ion,
    start::_AdaptiveYeePoint,
    controls,
    path_level = nothing,
) where {T}
    position, velocity = ion.position, ion.velocity
    before = map(_exact_rational, velocity)
    q, m = _exact_rational(ion.charge), _exact_rational(ion.mass)
    (; stored_dt, h, position_tolerance, velocity_tolerance, limit) = controls
    if iszero(h)
        zero_vector = ntuple(_ -> zero(_CompositeQ), Val(3))
        orbit = (;
            position,
            winding = ntuple(_ -> zero(BigInt), Val(3)),
            trajectory = AdaptiveYeeTrajectory(start, start, q),
            electric = nothing,
            magnetic = nothing,
            electric_integral = zero(_CompositeQ),
            midpoint_velocity = before,
            velocity_residual = zero_vector,
            drift_residual = zero_vector,
        )
        return _ayc_ion_orbit_result(
            orbit,
            velocity,
            before,
            q,
            m,
            stored_dt,
            position_tolerance,
            velocity_tolerance,
            0,
        )
    end

    factor = q / m
    proposed = velocity
    # The normal electric field jumps at the faces of the tetrahedra. For an ion that crosses
    # such a face slowly, repeated kicks alone alternate between two velocities, so the
    # velocity follows a quasi-Newton iteration. Its first step is the plain kick.
    inverse = _AYC_IDENTITY
    previous = nothing
    starting_level = path_level === nothing ? nothing : path_level[]
    for iteration = 1:limit
        path_level === nothing || (path_level[] = starting_level)
        trial = _ayc_ion_trial(coupling, e, b, start, before, proposed, q, factor, h, path_level)
        if _ayc_ion_within_tolerances(trial, position_tolerance, velocity_tolerance)
            return _ayc_ion_orbit_result(
                trial,
                proposed,
                before,
                q,
                m,
                stored_dt,
                position_tolerance,
                velocity_tolerance,
                iteration,
            )
        end

        iteration == limit && break
        # With trial fields fixed, the canonical Boris rotation solves the
        # midpoint velocity equation.
        kick, _ = _boris_kick_parts(before..., trial.electric..., trial.magnetic..., factor, h)
        defect = map((a, b) -> _from_exact(Float64, a - _exact_rational(b)), kick, proposed)
        if previous !== nothing
            step = map((a, b) -> Float64(a) - Float64(b), proposed, previous.velocity)
            inverse = _ayc_broyden(inverse, step, map(-, previous.defect, defect))
        end
        previous = (; velocity = proposed, defect)
        updated = map((v, row) -> T(v + _ayc_dot(row, defect)), proposed, inverse)
        all(isfinite, updated) ||
            throw(OverflowError("adaptive Yee ion orbit velocity exceeds represented range"))
        updated == proposed &&
            throw(ErrorException("adaptive Yee ion orbit stagnated above tolerance"))
        proposed = updated
    end
    throw(ErrorException("adaptive Yee ion orbit did not converge within its iteration limit"))
end
