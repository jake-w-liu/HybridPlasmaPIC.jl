function _tse_specular_leg(mesh, point, vr, vz, ell)
    Q = _exact_rational
    R = Q(mesh.R0) + Q(point[1])
    z = Q(point[2])
    u, w, vphi = Q(vr), Q(vz), ell / R
    perpendicular2 = u^2 + vphi^2
    return (;
        R,
        z,
        u,
        w,
        vphi,
        D = (R^2, 2R * u, perpendicular2),
        radial_numerator = (R * u, perpendicular2),
        speed_bound = abs(u) + abs(w) + abs(vphi),
    )
end

function _tse_facet_terms(leg, wall)
    nr, nz, bound = wall
    b0, b1 = bound - nz * leg.z, -nz * leg.w
    squared = (b0^2 - nr^2 * leg.D[1], 2b0 * b1 - nr^2 * leg.D[2], b1^2 - nr^2 * leg.D[3])
    return b0, b1, squared
end

function _tse_facet_contact(::Type{T}, leg, wall, h) where {T}
    nr = first(wall)
    b0, b1, squared = _tse_facet_terms(leg, wall)
    z = zero(_CompositeQ)
    if iszero(nr)
        b1 < 0 || return nothing
        time = -b0 / b1
        return 0 <= time <= h ? _TAHSpecularRoot(_CompositeQ[b0, b1], -1, (time, time)) : nothing
    end

    side = cmp(nr, 0)
    start, finish = side * b0, side * (b0 + h * b1)
    max(start, finish) >= 0 || return nothing
    lo = start >= 0 ? z : -b0 / b1
    hi = finish >= 0 ? h : -b0 / b1
    lo < hi || return nothing

    # The other squared factor has sign(n_R) at a physical root. Search
    # only where b has that sign, and orient the physical interior positive.
    a, b, c = map(x -> side * x, squared)
    _tse_quadratic_value(a, b, c, hi) > 0 &&
        _tse_nonnegative_quadratic(a, b, c, lo, hi) &&
        return nothing
    shifted = _tah_contact_trim!(_CompositeQ[_tse_quadratic_value(a, b, c, lo), b+2c*lo, c])
    bracket = _tah_contact_first_exit(shifted, -1, hi - lo)
    bracket === nothing && return nothing
    polynomial = _tah_contact_trim!(_CompositeQ[a, b, c])
    bracket, _ = _tah_contact_machine_bracket(T, polynomial, -1, map(t -> t + lo, bracket))
    contact = _TAHSpecularRoot(polynomial, -1, bracket)
    affine = _tah_contact_trim!(_CompositeQ[b0, b1])
    return _tah_specular_sign(contact, affine) == side ? contact : nothing
end

function _tse_compare_contacts!(a, b)
    a.bracket[2] < b.bracket[1] && return -1
    b.bracket[2] < a.bracket[1] && return 1
    common = _tah_specular_gcd(a.polynomial, b.polynomial)
    sturm = length(common) > 1 ? _tah_contact_sturm(common) : nothing
    while true
        alo, ahi = a.bracket
        blo, bhi = b.bracket
        lo, hi = max(alo, blo), min(ahi, bhi)
        if lo <= hi && sturm !== nothing
            shared =
                lo == hi ? iszero(_tah_contact_eval(common, lo)) :
                _tah_contact_root_count(sturm, lo, hi) > 0
            shared && return 0
        end
        ahi <= blo && return -1
        bhi <= alo && return 1
        a.bracket = _tah_contact_refine(a.polynomial, -1, a.bracket)
        b.bracket = _tah_contact_refine(b.polynomial, -1, b.bracket)
    end
end

function _tse_contact_on_facet(root, leg, wall)
    nr = first(wall)
    b0, b1, squared = _tse_facet_terms(leg, wall)
    b_sign = _tah_specular_sign(root, _tah_contact_trim!(_CompositeQ[b0, b1]))
    iszero(nr) && return iszero(b_sign)
    b_sign == cmp(nr, 0) || return false
    return iszero(_tah_specular_sign(root, _tah_contact_trim!(_CompositeQ[squared...])))
end

@inline _tse_wall_plane(::Nothing, face) = face
@inline _tse_wall_plane(imported::_TSMImported, face) = imported.wall_plane[face]

function _tse_imported_contact_face(mesh, imported, representative, root, leg, wall)
    horizontal = iszero(first(wall))
    axis = _exact_rational(mesh.R0)
    for face in eachindex(imported.wall_plane)
        imported.wall_plane[face] == representative || continue
        a, b = _tse_wall_edge(mesh, face)
        if horizontal
            lo, hi = minmax((axis + a[1])^2, (axis + b[1])^2)
            D0, D1, D2 = leg.D
            below = _tah_contact_trim!(_CompositeQ[D0-lo, D1, D2])
            above = _tah_contact_trim!(_CompositeQ[D0-hi, D1, D2])
        else
            lo, hi = minmax(a[2], b[2])
            below = _tah_contact_trim!(_CompositeQ[leg.z-lo, leg.w])
            above = _tah_contact_trim!(_CompositeQ[leg.z-hi, leg.w])
        end
        _tah_specular_sign(root, below) > 0 && _tah_specular_sign(root, above) < 0 && return face
    end
    throw(ArgumentError("solid toroidal contact reaches an imported facet junction"))
end

function _tse_first_specular(::Type{T}, mesh, walls, leg, h) where {T}
    if _boris_accuracy_mode()
        certified = map(_bounded, (leg.z, leg.w, h))
        _tse_certainly_inside(walls, map(_bounded, leg.D), certified...) && return nothing
    end
    first_contact, face = nothing, 0
    tied = false
    imported = mesh._imported
    for (i, wall) in enumerate(walls)
        _tse_wall_plane(imported, i) == i || continue
        candidate = _tse_facet_contact(T, leg, wall, h)
        candidate === nothing && continue
        order = first_contact === nothing ? -1 : _tse_compare_contacts!(candidate, first_contact)
        if order < 0
            first_contact, face, tied = candidate, i, false
        elseif iszero(order)
            tied = true
        end
    end
    first_contact === nothing && return nothing
    tied && throw(ArgumentError("solid toroidal specular flight reaches a polygon corner"))
    for (i, wall) in enumerate(walls)
        i != face &&
            _tse_wall_plane(imported, i) == i &&
            _tse_contact_on_facet(first_contact, leg, wall) &&
            throw(ArgumentError("solid toroidal specular flight reaches a polygon corner"))
    end
    if imported !== nothing
        face = _tse_imported_contact_face(mesh, imported, face, first_contact, leg, walls[face])
    end
    return first_contact, face
end

function _tse_specular_velocity(::Type{T}, wall, leg, root) where {T}
    nr, nz, bound = wall
    if iszero(nr)
        nr_dot = nz * leg.w
        nr_dot > 0 ||
            throw(ArgumentError("solid toroidal wall contact has no strictly outward velocity"))
        t = first(root.bracket)
        major2 = _tse_quadratic_value(leg.D..., t)
        major2 > 0 ||
            throw(ArgumentError("solid toroidal wall contact has nonpositive major radius"))
        radial = leg.radial_numerator[1] + t * leg.radial_numerator[2]
        next_r = _sqrt_from_exact(T, radial^2 / major2, Int128(0), RoundNearest, radial < 0)
        isfinite(next_r) ||
            throw(ArgumentError("solid toroidal reflected radial velocity is not finite"))
        return next_r, _tah_round(T, -leg.w, "solid toroidal reflected axial velocity")
    end
    radial = _CompositeQ[abs(nr) * x for x in leg.radial_numerator]
    side = cmp(nr, 0)
    major = _CompositeQ[side*(bound-nz*leg.z), -side*nz*leg.w]
    axial = map(x -> leg.w * x, major)
    outward = _tah_specular_polynomial_add(map(x -> nr * x, radial), nz, axial)
    _tah_specular_sign(root, outward) > 0 ||
        throw(ArgumentError("solid toroidal grazing contact has no strictly outward velocity"))
    norm2 = nr^2 + nz^2
    difference = nz^2 - nr^2
    denominator = map(x -> norm2 * x, major)
    nr_nz = -2nr * nz
    next_r = _tah_specular_round(
        T,
        root,
        _tah_specular_polynomial_add(map(x -> difference * x, radial), nr_nz, axial),
        denominator,
    )
    next_z = _tah_specular_round(
        T,
        root,
        _tah_specular_polynomial_add(map(x -> -difference * x, axial), nr_nz, radial),
        denominator,
    )
    return next_r, next_z
end

function _tse_restitution_incident(::Type{T}, wall, leg, root) where {T}
    nr, nz, bound = wall
    if iszero(nr)
        nz * leg.w > 0 ||
            throw(ArgumentError("solid toroidal restitution requires strictly outward incidence"))
        t = first(root.bracket)
        major2 = _tse_quadratic_value(leg.D..., t)
        major2 > 0 || throw(ArgumentError("solid toroidal contact has nonpositive major radius"))
        radial = leg.radial_numerator[1] + t * leg.radial_numerator[2]
        stored = _sqrt_from_exact(T, radial^2 / major2, Int128(0), RoundNearest, radial < 0)
        isfinite(stored) || throw(ArgumentError("solid toroidal incident velocity is not finite"))
        return (_exact_rational(stored), leg.w)
    end
    radial = _CompositeQ[abs(nr) * x for x in leg.radial_numerator]
    side = cmp(nr, 0)
    major = _CompositeQ[side*(bound-nz*leg.z), -side*nz*leg.w]
    outward = _tah_specular_polynomial_add(map(x -> nr * x, radial), nz * leg.w, major)
    _tah_specular_sign(root, outward) > 0 ||
        throw(ArgumentError("solid toroidal restitution requires strictly outward incidence"))
    return (_exact_rational(_tah_specular_round(T, root, radial, major)), leg.w)
end

function _tse_passive_meridian_store(::Type{T}, normal, ideal, energy_cap) where {T}
    Q = _exact_rational
    outgoing = map(v -> _tah_round(T, v, "solid toroidal restituted velocity"), ideal)
    if sum(v -> Q(v)^2, outgoing) > energy_cap
        outgoing = map(outgoing, ideal) do stored, value
            return abs(Q(stored)) > abs(value) ? copysign(prevfloat(abs(stored)), stored) : stored
        end
    end
    velocity = map(Q, outgoing)
    sum(abs2, velocity) <= energy_cap && _tsm_dot(normal, velocity) < 0 ||
        throw(ArgumentError("solid toroidal restitution cannot store a passive inward velocity"))
    return outgoing, velocity
end

function _tse_restitution_departure(::Type{T}, normal, incoming, coefficient, leg, ell, R) where {T}
    projection = _tsm_dot(normal, incoming)
    projection > 0 ||
        throw(ArgumentError("solid toroidal represented restitution incidence must point outward"))
    norm2 = sum(abs2, normal)
    scale = (1 + coefficient) * projection / norm2
    ideal = map((velocity, n) -> velocity - scale * n, incoming, normal)
    # The first cap makes the rounded meridional response passive. The
    # second also covers the represented azimuthal energy at the anchor.
    available = leg.u^2 + leg.w^2 + leg.vphi^2 - (ell / R)^2
    energy_cap = min(sum(abs2, incoming), available)
    outgoing, velocity = _tse_passive_meridian_store(T, normal, ideal, energy_cap)
    heat = (1 - coefficient^2) * projection^2 / (2 * norm2)
    actual = (available - sum(abs2, velocity)) / 2
    return (; outgoing, impulse = map(-, incoming, velocity), heat, actual)
end

function _tse_tangential_departure(
    ::Type{T},
    normal,
    incoming,
    coefficient,
    tangential,
    leg,
    ell,
    R,
) where {T}
    projection = _tsm_dot(normal, incoming)
    projection > 0 ||
        throw(ArgumentError("solid toroidal represented restitution incidence must point outward"))
    norm2 = sum(abs2, normal)
    normal_velocity = map(n -> n * projection / norm2, normal)
    poloidal = map(-, incoming, normal_velocity)
    ep, et = tangential
    ideal = map((t, n) -> ep * t - coefficient * n, poloidal, normal_velocity)
    next_ell = et * ell
    phi, next_phi = ell / R, next_ell / R
    available = leg.u^2 + leg.w^2 + leg.vphi^2 - next_phi^2
    energy_cap = min(sum(abs2, incoming), available)
    outgoing, velocity = _tse_passive_meridian_store(T, normal, ideal, energy_cap)
    heat = (
        (1 - coefficient^2) * projection^2 / (2 * norm2),
        (1 - ep^2) * sum(abs2, poloidal) / 2,
        (phi^2 - next_phi^2) / 2,
    )
    impulse = (map(-, incoming, velocity)..., phi - next_phi)
    return (;
        outgoing,
        impulse,
        angular_impulse = ell - next_ell,
        heat,
        next_ell,
        actual = (available - sum(abs2, velocity)) / 2,
    )
end

function _tse_wall_edge(mesh, face)
    next = mod1(face + 1, mesh.poloidal_cells)
    return mesh._meridian[mesh.free+face], mesh._meridian[mesh.free+next]
end

function _tse_imported_segment_contains(mesh, face, nr, point)
    mesh._imported === nothing && return true
    d = iszero(nr) ? 1 : 2
    a, b = _tse_wall_edge(mesh, face)
    lo, hi = minmax(a[d], b[d])
    return lo < point[d] < hi
end

function _tse_certify_anchor(mesh, walls, face, anchor)
    Q = _exact_rational
    major, z = Q(mesh.R0) + anchor[1], anchor[2]
    nr, nz, bound = walls[face]
    plane = _tse_wall_plane(mesh._imported, face)
    strict_others = all(eachindex(walls)) do i
        _tse_wall_plane(mesh._imported, i) == plane ||
            walls[i][1] * major + walls[i][2] * z < walls[i][3]
    end
    major > 0 &&
        nr * major + nz * z == bound &&
        strict_others &&
        _tse_imported_segment_contains(mesh, face, nr, anchor) ||
        throw(ArgumentError("solid toroidal specular anchor lies outside its selected facet"))
    return nothing
end

function _tse_horizontal_anchor(mesh, leg, a, b, t, budget)
    Q = _exact_rational
    axis = Q(mesh.R0)
    major2 = _tse_quadratic_value(leg.D..., t)
    lo, hi = minmax(axis + a[1], axis + b[1])
    lo^2 < major2 < hi^2 ||
        throw(ArgumentError("solid toroidal horizontal contact is a corner or outside its facet"))
    numerator_root, denominator_root = isqrt(numerator(major2)), isqrt(denominator(major2))
    if numerator_root^2 == numerator(major2) && denominator_root^2 == denominator(major2)
        return (numerator_root // denominator_root - axis, a[2]), zero(_CompositeQ)
    end
    while hi - lo > 2budget
        mid = (lo + hi) / 2
        cmp2 = cmp(mid^2, major2)
        iszero(cmp2) && return (mid - axis, a[2]), zero(_CompositeQ)
        lo, hi = cmp2 < 0 ? (mid, hi) : (lo, mid)
    end
    return ((lo + hi) / 2 - axis, a[2]), (hi - lo) / 2
end

function _tse_specular_anchor(mesh, walls, leg, root, face)
    Q = _exact_rational
    axis = Q(mesh.R0)
    budget = _exact_binary_scale(Q(mesh.a), -precision(typeof(mesh.a)))
    nr, nz, bound = walls[face]
    a, b = _tse_wall_edge(mesh, face)
    if iszero(nr)
        time = first(root.bracket)
        point, error = _tse_horizontal_anchor(mesh, leg, a, b, time, budget)
        _tse_certify_anchor(mesh, walls, face, point)
        return (; time, point, time_width = zero(_CompositeQ), error, omitted = zero(_CompositeQ))
    end

    lower_z, upper_z = minmax(a[2], b[2])
    while true
        lo, hi = root.bracket
        mid = (lo + hi) / 2
        z = leg.z + mid * leg.w
        candidate = ((bound - nz * z) / nr - axis, z)
        time_width = hi - lo
        error = time_width * abs(leg.w) * (1 + abs(nz / nr)) / 2
        omitted = time_width * leg.speed_bound
        if lower_z < z < upper_z &&
           (lo > 0 || iszero(time_width)) &&
           error <= budget &&
           omitted <= budget
            _tse_certify_anchor(mesh, walls, face, candidate)
            return (; time = lo, point = candidate, time_width, error, omitted)
        end
        iszero(time_width) &&
            throw(ArgumentError("solid toroidal exact contact is outside its facet"))
        root.bracket = _tah_contact_refine(root.polynomial, -1, root.bracket, mid)
    end
end

function _tse_store_wall_point(
    mesh::ToroidalSolidGrid{T},
    walls,
    point,
    face,
    vr,
    vz,
    passive = nothing,
) where {T}
    Q = _exact_rational
    axis = Q(mesh.R0)
    nr, nz, _ = walls[face]
    nr * Q(vr) + nz * Q(vz) < 0 ||
        throw(ArgumentError("solid toroidal specular endpoint has no inward release"))
    xr, zr = map(value -> _tah_round(T, value, "solid toroidal specular endpoint"), point)
    best, best_error = nothing, nothing
    plane = _tse_wall_plane(mesh._imported, face)
    for x in (xr, prevfloat(xr), nextfloat(xr)), z in (zr, prevfloat(zr), nextfloat(zr))
        isfinite(x) && isfinite(z) || continue
        xq, zq = Q(x), Q(z)
        _tse_imported_segment_contains(mesh, face, nr, (xq, zq)) || continue
        major = axis + xq
        if passive !== nothing
            major > 0 && passive.ell_squared <= passive.available_speed_squared * major^2 ||
                continue
        end
        admitted = all(eachindex(walls)) do j
            radial, axial, bound = walls[j]
            value = radial * major + axial * zq
            _tse_wall_plane(mesh._imported, j) == plane ? value <= bound : value < bound
        end
        admitted || continue
        error = (xq - point[1])^2 + (zq - point[2])^2
        if best_error === nothing || error < best_error
            best, best_error = (x, z), error
        end
    end
    if best === nothing
        message =
            passive === nothing ? "no admitted neighboring store" :
            "no admitted passive neighboring store"
        throw(ArgumentError("solid toroidal wall endpoint has $message"))
    end
    _tsm_locate_index(mesh, map(Q, best))
    return best, sum(abs, map(-, map(Q, best), point))
end

function _tse_specular_drift(
    mesh::ToroidalSolidGrid{T},
    walls,
    point,
    vr,
    vz,
    ell,
    h,
    budget,
    restitution = nothing;
    absorbers = nothing,
) where {T}
    Q = _exact_rational
    opening_duration = h
    count = 0
    work = time_width = position_bound = omitted = endpoint_snap = zero(_CompositeQ)
    while true
        leg = _tse_specular_leg(mesh, point, vr, vz, ell)
        contact = _tse_first_specular(T, mesh, walls, leg, h)
        if contact === nothing
            ending, radial = _tse_free_drift(mesh, walls, point, vr, vz, ell, h)
            return ending,
            radial,
            vz,
            (; count, work, time_width, position_bound, omitted, endpoint_snap, ell)
        end
        count < budget || throw(ArgumentError("solid toroidal specular contact budget exhausted"))
        count += 1
        root, face = contact
        wall = walls[face]
        nr, nz, _ = wall
        if absorbers !== nothing && absorbers[face]
            capture = _tse_absorption_contact(T, mesh, walls, leg, root, face, point, ell)
            work += capture.rounding
            time_width = max(time_width, capture.anchor.time_width)
            position_bound = max(position_bound, capture.anchor.error)
            omitted = max(omitted, capture.anchor.omitted)
            absorbed = (;
                facet = face,
                ordinal = count,
                elapsed = opening_duration - h + capture.anchor.time,
                time_width = capture.anchor.time_width,
                meridian = capture.anchor.point,
                turn = capture.turn,
                velocity = capture.velocity,
                ell,
            )
            return point,
            vr,
            vz,
            (;
                count,
                work,
                time_width,
                position_bound,
                omitted,
                endpoint_snap,
                ell,
                absorbed,
                collection_rounding = capture.rounding,
            )
        end
        if restitution === nothing
            next_r, next_z = _tse_specular_velocity(T, wall, leg, root)
            nr * Q(next_r) + nz * Q(next_z) < 0 || throw(
                ArgumentError("solid toroidal rounded reflection has no strictly inward velocity"),
            )
            anchor = _tse_specular_anchor(mesh, walls, leg, root, face)
            R = Q(mesh.R0) + anchor.point[1]
            work += (Q(next_r)^2 + Q(next_z)^2 + (ell / R)^2 - (leg.u^2 + leg.w^2 + leg.vphi^2)) / 2
        else
            incident = _tse_restitution_incident(T, wall, leg, root)
            anchor = _tse_specular_anchor(mesh, walls, leg, root, face)
            R = Q(mesh.R0) + anchor.point[1]
            exchange = if haskey(restitution, :thermal)
                _tse_thermal_departure(
                    T,
                    (nr, nz),
                    incident,
                    restitution,
                    leg,
                    ell,
                    R,
                    anchor.point,
                    face,
                    count,
                    opening_duration - h + anchor.time,
                    anchor.time_width,
                )
            elseif restitution.tangential === nothing
                _tse_restitution_departure(T, (nr, nz), incident, restitution.coefficient, leg, ell, R)
            else
                _tse_tangential_departure(
                    T,
                    (nr, nz),
                    incident,
                    restitution.coefficient,
                    restitution.tangential,
                    leg,
                    ell,
                    R,
                )
            end
            next_r, next_z = exchange.outgoing
            _tse_record_restitution!(restitution, face, exchange)
            work += _tse_ideal_impact_heat(exchange.heat) - exchange.actual
            ell = get(exchange, :next_ell, ell)
        end
        _tse_admitted_flight(walls, leg.D, leg.z, leg.w, anchor.time) ||
            throw(ArgumentError("solid toroidal specular contact follows an inadmissible flight"))
        x, y = leg.R + anchor.time * leg.u, anchor.time * leg.vphi
        turn = _tse_drift_turn(T, point[3], x, y)
        time_width = max(time_width, anchor.time_width)
        position_bound = max(position_bound, anchor.error)
        omitted = max(omitted, anchor.omitted)
        h -= anchor.time
        if iszero(h)
            passive =
                if restitution !== nothing &&
                   !haskey(restitution, :thermal) &&
                   restitution.tangential !== nothing
                    (
                        ell_squared = ell^2,
                        available_speed_squared = leg.u^2 + leg.w^2 + leg.vphi^2 - Q(next_r)^2 -
                                                  Q(next_z)^2,
                    )
                else
                    nothing
                end
            stored, endpoint_snap =
                _tse_store_wall_point(mesh, walls, anchor.point, face, next_r, next_z, passive)
            return (stored..., turn),
            next_r,
            next_z,
            (; count, work, time_width, position_bound, omitted, endpoint_snap, ell)
        end
        point, vr, vz = (anchor.point..., turn), next_r, next_z
    end
end
