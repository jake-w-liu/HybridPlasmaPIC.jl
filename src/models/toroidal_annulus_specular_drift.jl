const _TAHDriftPoint = NTuple{3,_CompositeQ}
const _TAHDriftInterval = NTuple{2,_CompositeQ}

struct _TAHSpecularDriftEvent{T}
    wall::Symbol
    face::Int
    time::_CompositeQ
    exact_contact_time::_TAHDriftInterval
    position::_TAHDriftPoint
    anchor_displacement::_TAHDriftPoint
    anchor_error::NTuple{3,_TAHDriftInterval}
    incoming_velocity::NTuple{3,T}
    outgoing_velocity::NTuple{3,T}
    specific_wall_impulse::_TAHDriftPoint
    specific_velocity_rounding_work::_CompositeQ
end

_tah_drift_point(point::_TAHDriftPoint, velocity::_TAHDriftPoint, time::_CompositeQ) =
    map((x, u) -> x + time * u, point, velocity)

function _tah_drift_dyadic(value, bits)
    scale = BigInt(1) << bits
    d = denominator(value)
    whole, fraction = fldmod(numerator(value) * scale, d)
    twice = 2 * fraction
    if twice > d || (twice == d && isodd(whole))
        whole += 1
    end
    return whole // scale
end

# A same-side stereographic chart keeps its denominator away from the
# opposite pole. Dyadic parameters give exactly unit rational directions.
function _tah_drift_circle(lateral, radial, radius, bits)
    q = _tah_drift_dyadic(lateral / (radius + abs(radial)), bits)
    square = q^2
    side = radial < 0 ? -1 : 1
    return (2 * q / (1 + square), side * (1 - square) / (1 + square))
end

function _tah_drift_wall_anchor(ray, major, radius, kappa, R_center, Z_center, bits, delta)
    x, y, z = ray
    lateral = (z - Z_center) / kappa
    center = iszero(delta) ? R_center : R_center + delta * lateral^2 / radius
    su, cu = _tah_drift_circle(lateral, major - center, radius, bits)
    sv, cv = _tah_drift_circle(y, x, major, bits)
    radial = R_center + radius * cu
    normal_z = su / kappa
    if !iszero(delta)
        radial += radius * delta * su^2
        normal_z *= 1 - 2delta * cu
    end
    anchor = (radial * cv, radial * sv, Z_center + kappa * radius * su)
    normal = (cu * cv, cu * sv, normal_z)
    return anchor, normal
end

function _tah_drift_anchor_error(anchor, point, velocity, lo, hi)
    left = _tah_drift_point(point, velocity, lo)
    right = _tah_drift_point(point, velocity, hi)
    return map((a, b, c) -> minmax(a - b, a - c), anchor, left, right)
end

function _tah_drift_anchor(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    outgoing::Union{Nothing,_TAHDriftPoint},
    root::_TAHSpecularRoot,
    face::Int,
    budget::_TAHDriftPoint,
) where {T}
    Q = _exact_rational
    kappa = Q(mesh.elongation)
    wall = face == 1 ? mesh.r_inner : mesh.r_outer
    radius = Q(wall)
    R_center = _tah_radial_center(mesh, radius)
    Z_center = _tah_vertical_center(mesh, radius)
    delta = Q(mesh.triangularity)
    major_term, center_term = if iszero(delta)
        (first(_tah_contact_terms(mesh, p, v, wall)), nothing)
    else
        terms = _tah_triangular_contact_terms(mesh, p, v, wall)
        (terms.base, terms.center)
    end
    bits = precision(T)
    while true
        lo, hi = root.bracket
        if lo == hi
            z = zero(_CompositeQ)
            return (;
                time = lo,
                point = _tah_drift_point(p, v, lo),
                displacement = (z, z, z),
                error = ((z, z), (z, z), (z, z)),
            )
        end
        mid = (lo + hi) / 2
        center = center_term === nothing ? R_center : _tah_contact_eval(center_term, mid)
        if center > 0
            major = _tah_contact_eval(major_term, mid) / (2 * center)
            middle = _tah_drift_point(p, v, mid)
            point, normal = _tah_drift_wall_anchor(
                middle,
                major,
                radius,
                kappa,
                R_center,
                Z_center,
                bits,
                delta,
            )
            bounds = _tah_drift_anchor_error(point, p, v, lo, hi)
            if lo > 0 &&
               all(d -> max(abs(bounds[d][1]), abs(bounds[d][2])) <= budget[d], 1:3) &&
               root.outward * _tah_dot(normal, v) > 0 &&
               (outgoing === nothing || root.outward * _tah_dot(normal, outgoing) < 0)
                # Stop before the crossing and record the displacement to
                # the represented point on the exact material wall.
                ray = _tah_drift_point(p, v, lo)
                return (; time = lo, point, displacement = map(-, point, ray), error = bounds)
            end
        end
        root.bracket = _tah_contact_refine(root.polynomial, root.outward, (lo, hi), mid)
        bits = Base.checked_add(bits, 1)
    end
end

"""
    toroidal_annulus_specular_drift(mesh, point, velocity, duration; max_wall_contacts=4096)

Propagate the complete stationary-specular Cartesian drift in the annulus,
including the time left after each contact. A
`Rational{BigInt}` position can be passed back without conversion. Other
position components, velocity and duration are initially stored in mesh
precision. The returned position and clock are exact rationals for this
represented drift and the final velocity uses mesh precision.

An identified rational crossing resumes from the actual line contact.
Other crossings use a rational, exactly-on-wall anchor with a signed
coordinate error enclosure and strict incident/outgoing orientation.
The event receipt reports the anchor displacement and the isolated arrival
time. The drift rejects an adverse grazing event or an exhausted contact
budget. The operation has no simulation state or RNG to publish.
"""
function toroidal_annulus_specular_drift(
    mesh::ToroidalAnnulusGrid{T},
    point::NTuple{3,Real},
    velocity::NTuple{3,Real},
    duration::Real;
    max_wall_contacts::Integer = 4096,
) where {T}
    p, v, h = _tah_cartesian_flight(mesh, point, velocity, duration; exact_point = true)
    return _tah_run_specular_drift(mesh, p, v, h, max_wall_contacts)
end

"""
    toroidal_annulus_specular_drift(mesh, phase::ToroidalAnnulusMaterialPhase, velocity, duration; max_wall_contacts=4096)

Run the same Cartesian material drift from a checked material phase and add
its final synchronized chart phase to the result as `phase`. Drift always
starts from `phase.position`. The logical view is prepared from the exact
endpoint and never converted back into a flight position.
"""
function toroidal_annulus_specular_drift(
    mesh::ToroidalAnnulusGrid{T},
    phase::ToroidalAnnulusMaterialPhase{T},
    velocity::NTuple{3,Real},
    duration::Real;
    max_wall_contacts::Integer = 4096,
) where {T}
    p, v, h = _tah_cartesian_flight(mesh, phase.position, velocity, duration; exact_point = true)
    _tah_material_validate(mesh, phase)
    drift = _tah_run_specular_drift(mesh, p, v, h, max_wall_contacts)
    return merge(drift, (; phase = _tah_material_phase(mesh, drift.position)))
end

function _tah_drift_anchor_budget(mesh::ToroidalAnnulusGrid{T}) where {T}
    Q = _exact_rational
    xy = _tah_major_coordinate(mesh, mesh.r_outer, 1)
    vertical = (Q(mesh.elongation) + abs(Q(mesh.vertical_shift))) * Q(mesh.r_outer)
    return map(x -> _exact_binary_scale(x, -precision(T)), (xy, xy, vertical))
end

_tah_drift_events(::Type{T}, ::Nothing) where {T} = _TAHSpecularDriftEvent{T}[]
_tah_drift_event(event, heat, ::Nothing) = event

function _tah_drift_contact(mesh, p, v, h, result, budget, ::Nothing, ordinal)
    reflection, root = _tah_specular_at_contact(mesh, p, v, h, result...)
    outgoing = reflection.outgoing_velocity
    stored = map(_exact_rational, outgoing)
    anchor = _tah_drift_anchor(mesh, p, v, stored, root, reflection.contact.face, budget)
    return (;
        anchor,
        root,
        outgoing,
        stored,
        impulse = reflection.specific_wall_impulse,
        rounding = reflection.specific_velocity_rounding_work,
        heat = zero(_CompositeQ),
    )
end

function _tah_run_specular_drift(
    mesh::ToroidalAnnulusGrid,
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    h::_CompositeQ,
    max_wall_contacts::Integer,
)
    return _tah_run_wall_drift(mesh, p, v, h, max_wall_contacts, nothing)
end

function _tah_run_wall_drift(
    mesh::ToroidalAnnulusGrid{T},
    p::_TAHDriftPoint,
    v::_TAHDriftPoint,
    h::_CompositeQ,
    max_wall_contacts::Integer,
    law,
    budget::_TAHDriftPoint = _tah_drift_anchor_budget(mesh),
    allowance = nothing,
) where {T}
    0 <= max_wall_contacts <= typemax(Int) ||
        throw(ArgumentError("annular wall contact limit must be a nonnegative Int"))
    incoming = map(x -> _from_exact(T, x), v)
    remaining = h
    events = _tah_drift_events(T, law)
    z = zero(_CompositeQ)
    impulse = displacement = (z, z, z)
    rounding = heat = z
    while true
        result = _tah_annular_contact(mesh, p, v, remaining)
        if result === nothing
            return (;
                position = _tah_drift_point(p, v, remaining),
                velocity = incoming,
                duration = h,
                events,
                anchor_displacement = displacement,
                specific_ion_impulse = map(-, impulse),
                specific_wall_impulse = impulse,
                specific_wall_heat = -heat,
                specific_velocity_rounding_work = rounding,
            )
        end
        length(events) < max_wall_contacts ||
            throw(ArgumentError("annular wall contact budget exhausted"))
        # A parallel range can borrow only its reserved share of the step budget.
        # Stop before changing this marker if it needs more. Count even a contact
        # whose wall law fails, so the ordered merge can identify the first error.
        if allowance !== nothing
            iszero(allowance[]) && return nothing
            allowance[] -= 1
        end
        contact = first(result)
        collision =
            _tah_drift_contact(mesh, p, v, remaining, result, budget, law, length(events) + 1)
        anchor, outgoing = collision.anchor, collision.outgoing
        elapsed = h - remaining
        arrival = map(t -> elapsed + t, collision.root.bracket)
        event = _TAHSpecularDriftEvent{T}(
            contact.wall,
            contact.face,
            elapsed + anchor.time,
            arrival,
            anchor.point,
            anchor.displacement,
            anchor.error,
            incoming,
            outgoing,
            collision.impulse,
            collision.rounding,
        )
        push!(events, _tah_drift_event(event, collision.heat, law))
        impulse = map(+, impulse, collision.impulse)
        displacement = map(+, displacement, anchor.displacement)
        rounding += collision.rounding
        heat += collision.heat
        remaining -= anchor.time
        p, v, incoming = anchor.point, collision.stored, outgoing
    end
end
