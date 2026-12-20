# The logical radial interval is an annulus, with normalized periodic turns.
# This does not reinterpret the cell-centred solid-axis ToroidalGrid.
const _TahDirection = NTuple{2,_CompositeQ}
const _TahAngularDirections = NTuple{2,Vector{_TahDirection}}

struct ToroidalAnnulusGrid{T,O}
    op::O
    n::NTuple{3,Int}
    L::NTuple{3,T}
    dx::NTuple{3,T}
    R0::T
    r_inner::T
    r_outer::T
    elongation::T
    Z0::T
    vertical_shift::T
    radial_shift::T
    triangularity::T
    tau::T
    r::Vector{T}
    R::Matrix{T}
    su::Vector{T}
    cu::Vector{T}
    sv::Vector{T}
    cv::Vector{T}
    _directions::Union{Nothing,_TahAngularDirections}

    function ToroidalAnnulusGrid(
        op::O,
        n::NTuple{3,Int},
        L::NTuple{3,T},
        dx::NTuple{3,T},
        R0::T,
        r_inner::T,
        r_outer::T,
        elongation::T,
        Z0::T,
        vertical_shift::T,
        radial_shift::T,
        triangularity::T,
        tau::T,
        r::Vector{T},
        R::Matrix{T},
        su::Vector{T},
        cu::Vector{T},
        sv::Vector{T},
        cv::Vector{T},
        directions::Union{Nothing,_TahAngularDirections},
    ) where {T,O}
        return new{T,O}(
            op,
            n,
            L,
            dx,
            R0,
            r_inner,
            r_outer,
            elongation,
            Z0,
            vertical_shift,
            radial_shift,
            triangularity,
            tau,
            r,
            R,
            su,
            cu,
            sv,
            cv,
            directions,
        )
    end
end

function _tah_round(::Type{T}, value, context; preserve_nonzero = false) where {T}
    result = _from_exact(T, value)
    isfinite(result) && (!preserve_nonzero || iszero(value) || !iszero(result)) ||
        throw(ArgumentError("$context is outside its materialized range"))
    return result
end

function _tah_trig(turn::T) where {T}
    isfinite(turn) || throw(ArgumentError("toroidal turn must be finite"))
    wrapped = _periodic_coordinate(turn, zero(T), one(T), one(T))
    return sincospi(T(2) * wrapped)
end

function _tah_basis(su, cu, sv, cv)
    Q = _exact_rational
    s, c, v, w = Q(su), Q(cu), Q(sv), Q(cv)
    return ((c * w, c * v, s), (-s * w, -s * v, c), (-v, w, zero(_CompositeQ)))
end
function _tah_poloidal(mesh, j)
    directions = mesh._directions
    return directions === nothing ? (mesh.su[j], mesh.cu[j]) : directions[1][j]
end

function _tah_basis(mesh::ToroidalAnnulusGrid, I::CartesianIndex{3})
    directions = mesh._directions
    su, cu = _tah_poloidal(mesh, I[2])
    sv, cv = directions === nothing ? (mesh.sv[I[3]], mesh.cv[I[3]]) : directions[2][I[3]]
    return _tah_basis(su, cu, sv, cv)
end

_tah_vertically_shifted(mesh) = !iszero(mesh.Z0) || !iszero(mesh.vertical_shift)
_tah_radially_shifted(mesh) = !iszero(mesh.radial_shift)
_tah_triangular(mesh) = !iszero(mesh.triangularity)
_tah_shifted(mesh) =
    _tah_vertically_shifted(mesh) || _tah_radially_shifted(mesh) || _tah_triangular(mesh)
_tah_orthogonal(mesh) =
    isone(mesh.elongation) &&
    iszero(mesh.vertical_shift) &&
    !_tah_radially_shifted(mesh) &&
    !_tah_triangular(mesh)

function _tah_triangular_section_margin(kappa, radial_shift, vertical_shift, triangularity)
    Q = _exact_rational
    delta = abs(Q(triangularity))
    delta < 1 // 2 || return zero(_CompositeQ)
    reduced_shift = Q(vertical_shift) / Q(kappa)
    # |sin θ cos θ| ≤ 1/2 bounds the angular deformation term.
    headroom = 1 - delta * (1 // 2 + abs(reduced_shift))
    shift2 = Q(radial_shift)^2 + reduced_shift^2
    headroom > 0 && shift2 < headroom^2 || return zero(_CompositeQ)
    # Rational lower bound for kappa*(headroom-sqrt(shift2)).
    return Q(kappa) * (headroom^2 - shift2) / (2headroom)
end

function _tah_nested_section(kappa, radial_shift, vertical_shift, triangularity = 0)
    iszero(triangularity) ||
        return _tah_triangular_section_margin(kappa, radial_shift, vertical_shift, triangularity) >
               0
    iszero(radial_shift) && return abs(vertical_shift) < kappa
    Q = _exact_rational
    return Q(radial_shift)^2 + (Q(vertical_shift) / Q(kappa))^2 < 1
end

function _tah_major_coordinate(R0, radial_shift, r, cosine, triangularity = 0)
    Q = _exact_rational
    c = Q(cosine)
    direction = iszero(radial_shift) ? c : Q(radial_shift) + c
    # Shaped angles use exact unit directions, so sin(theta)^2 = 1-c^2.
    iszero(triangularity) || (direction += Q(triangularity) * (1 - c^2))
    return Q(R0) + Q(r) * direction
end

_tah_major_coordinate(mesh, r, cosine) =
    _tah_major_coordinate(mesh.R0, mesh.radial_shift, r, cosine, mesh.triangularity)

function _tah_radial_center(mesh, r)
    center = _exact_rational(mesh.R0)
    _tah_radially_shifted(mesh) || return center
    return center + _exact_rational(mesh.radial_shift) * _exact_rational(r)
end

function _tah_radial_clearance(R0, radial_shift, outer)
    iszero(radial_shift) && return outer < R0
    # Nesting implies radial_shift < 1, so the inboard radius decreases outward.
    return _tah_major_coordinate(R0, radial_shift, outer, -1) > 0
end

function _tah_factors(tau, r, R, section_jacobian)
    Q = _exact_rational
    h = (one(_CompositeQ), Q(tau) * Q(r), Q(tau) * Q(R))
    return h, Q(section_jacobian) * prod(h)
end

function _tah_triangular_derivatives(mesh, sine, cosine)
    Q = _exact_rational
    s, c = Q(sine), Q(cosine)
    kappa, delta = Q(mesh.elongation), Q(mesh.triangularity)
    return (
        radial_R = Q(mesh.radial_shift) + c + delta * s^2,
        radial_Z = Q(mesh.vertical_shift) + kappa * s,
        angle_R = -s + 2delta * s * c,
        angle_Z = kappa * c,
    )
end

function _tah_section_jacobian(mesh, sine, cosine)
    Q = _exact_rational
    if _tah_triangular(mesh)
        d = _tah_triangular_derivatives(mesh, sine, cosine)
        return d.radial_R * d.angle_Z - d.radial_Z * d.angle_R
    end
    gain = Q(mesh.elongation)
    _tah_radially_shifted(mesh) && (gain *= 1 + Q(mesh.radial_shift) * Q(cosine))
    iszero(mesh.vertical_shift) && return gain
    return gain + Q(mesh.vertical_shift) * Q(sine)
end

function _tah_metric(mesh::ToroidalAnnulusGrid, I::CartesianIndex{3})
    sine, cosine = _tah_poloidal(mesh, I[2])
    section = _tah_section_jacobian(mesh, sine, cosine)
    return _tah_factors(mesh.tau, mesh.r[I[1]], mesh.R[I[1], I[2]], section)
end

function _tah_scale_direction(direction, scale, vertical)
    x, y, z = direction
    return (scale * x, scale * y, scale * z * vertical)
end

_tah_scale_frame(basis, scales, vertical) =
    map((direction, scale) -> _tah_scale_direction(direction, scale, vertical), basis, scales)

function _tah_primal(mesh, basis, h)
    Q = _exact_rational
    if _tah_triangular(mesh)
        d = _tah_triangular_derivatives(mesh, basis[1][3], basis[2][3])
        ep = basis[3]
        ex, ey = ep[2], -ep[1]
        return (
            (ex * d.radial_R, ey * d.radial_R, d.radial_Z),
            (h[2] * ex * d.angle_R, h[2] * ey * d.angle_R, h[2] * d.angle_Z),
            map(x -> x * h[3], ep),
        )
    end
    frame = _tah_scale_frame(basis, h, Q(mesh.elongation))
    a, b, c = frame
    if !_tah_radially_shifted(mesh)
        iszero(mesh.vertical_shift) && return frame
        return ((a[1], a[2], a[3] + Q(mesh.vertical_shift)), b, c)
    end
    shift = Q(mesh.radial_shift)
    radial = (a[1] + shift * basis[3][2], a[2] - shift * basis[3][1], a[3] + Q(mesh.vertical_shift))
    return (radial, b, c)
end

function _tah_reciprocal(mesh, basis, h)
    Q = _exact_rational
    kappa = Q(mesh.elongation)
    iszero(mesh.vertical_shift) &&
        !_tah_radially_shifted(mesh) &&
        !_tah_triangular(mesh) &&
        return _tah_scale_frame(basis, map(inv, h), inv(kappa))
    sine, cosine = basis[1][3], basis[2][3]
    ep = basis[3]
    ex, ey = ep[2], -ep[1]
    if _tah_triangular(mesh)
        d = _tah_triangular_derivatives(mesh, sine, cosine)
        inv_section = inv(d.radial_R * d.angle_Z - d.radial_Z * d.angle_R)
        poloidal = inv_section / h[2]
        return (
            (ex * d.angle_Z * inv_section, ey * d.angle_Z * inv_section, -d.angle_R * inv_section),
            (-ex * d.radial_Z * poloidal, -ey * d.radial_Z * poloidal, d.radial_R * poloidal),
            map(x -> x / h[3], ep),
        )
    end
    section = _tah_section_jacobian(mesh, sine, cosine)
    radial_scale = kappa * cosine / section
    poloidal_denominator = h[2] * section
    poloidal_scale = -(kappa * sine + Q(mesh.vertical_shift)) / poloidal_denominator
    dr_R = _tah_radially_shifted(mesh) ? cosine + Q(mesh.radial_shift) : cosine
    return (
        (ex * radial_scale, ey * radial_scale, sine / section),
        (ex * poloidal_scale, ey * poloidal_scale, dr_R / poloidal_denominator),
        map(x -> x / h[3], ep),
    )
end

_tah_transform(frame, coordinates) = ntuple(c -> sum(frame[d][c] * coordinates[d] for d = 1:3), 3)

# The logical metric (g11, g12, g22, g33); g12 = g21 and the toroidal direction is
# orthogonal to the section.
function _tah_metric_tensor(mesh, I, h)
    _tah_orthogonal(mesh) && return (h[1]^2, zero(_CompositeQ), h[2]^2, h[3]^2)
    sine, cosine = _tah_poloidal(mesh, I[2])
    if _tah_triangular(mesh)
        d = _tah_triangular_derivatives(mesh, sine, cosine)
        rr = d.radial_R^2 + d.radial_Z^2
        ru = h[2] * (d.radial_R * d.angle_R + d.radial_Z * d.angle_Z)
        uu = h[2]^2 * (d.angle_R^2 + d.angle_Z^2)
        return (rr, ru, uu, h[3]^2)
    end
    kappa = _exact_rational(mesh.elongation)
    dr_R = _tah_radially_shifted(mesh) ? cosine + _exact_rational(mesh.radial_shift) : cosine
    dr_z = kappa * sine + _exact_rational(mesh.vertical_shift)
    du_z = kappa * cosine
    rr = dr_R^2 + dr_z^2
    ru = h[2] * (dr_z * du_z - sine * dr_R)
    uu = h[2]^2 * (sine^2 + du_z^2)
    return (rr, ru, uu, h[3]^2)
end

# Exact products; a zero cross term contributes nothing.
function _tah_tensor_apply((rr, ru, uu, tt), values)
    iszero(ru) && return (rr * values[1], uu * values[2], tt * values[3])
    return (rr * values[1] + ru * values[2], ru * values[1] + uu * values[2], tt * values[3])
end

_tah_metric_apply(mesh, I, h, values) = _tah_tensor_apply(_tah_metric_tensor(mesh, I, h), values)

# The exact metric factors, Jacobian, cell volume and metric tensor of each radial and
# poloidal ring; every toroidal index shares them.
function _tah_ring_geometry(mesh::ToroidalAnnulusGrid)
    return map(CartesianIndices((mesh.n[1], mesh.n[2]))) do ring
        I = CartesianIndex(ring[1], ring[2], 1)
        scales, J = _tah_metric(mesh, I)
        volume = _tah_volume(mesh, I, J)
        return (; scales, J, volume, tensor = _tah_metric_tensor(mesh, I, scales))
    end
end

# The exact primal and reciprocal frames of every node.
function _tah_node_frames(mesh::ToroidalAnnulusGrid, rings)
    return map(CartesianIndices(mesh.n)) do I
        scales = rings[I[1], I[2]].scales
        basis = _tah_basis(mesh, I)
        primal = _tah_primal(mesh, basis, scales)
        return (; primal, dual = _tah_reciprocal(mesh, basis, scales))
    end
end

function _tah_area_vector(mesh, I)
    Q = _exact_rational
    kappa = Q(mesh.elongation)
    # The fixed-r tangents contain no radial center derivative. The shift
    # factor in J cancels its reciprocal in J*grad(xi).
    measure =
        kappa *
        Q(mesh.tau)^2 *
        Q(mesh.r[I[1]]) *
        Q(mesh.R[I[1], I[2]]) *
        Q(mesh.dx[2]) *
        Q(mesh.dx[3])
    if _tah_triangular(mesh)
        basis = _tah_basis(mesh, I)
        s, c = basis[1][3], basis[2][3]
        ex, ey = basis[3][2], -basis[3][1]
        vertical = s * (1 - 2Q(mesh.triangularity) * c)
        return (measure * c * ex, measure * c * ey, measure * vertical / kappa)
    end
    return _tah_scale_direction(_tah_basis(mesh, I)[1], measure, inv(kappa))
end

function _tah_vertical_center(mesh, r)
    axis = _exact_rational(mesh.Z0)
    iszero(mesh.vertical_shift) && return axis
    return axis + _exact_rational(mesh.vertical_shift) * _exact_rational(r)
end

function _tah_height(mesh, r, sine)
    Q = _exact_rational
    relative = Q(mesh.elongation) * Q(r) * Q(sine)
    _tah_vertically_shifted(mesh) || return relative
    return _tah_vertical_center(mesh, r) + relative
end

_tah_centered_vertical(mesh, z, r) =
    (_exact_rational(z) - _tah_vertical_center(mesh, r)) / _exact_rational(mesh.elongation)

function _tah_section_center_at_height(mesh, r, vertical)
    center = _tah_radial_center(mesh, r)
    _tah_triangular(mesh) || return center
    Q = _exact_rational
    return center + Q(mesh.triangularity) * vertical^2 / Q(r)
end

function _tah_triangular_bounds(mesh::ToroidalAnnulusGrid{T}) where {T}
    Q = _exact_rational
    inner, outer = Q(mesh.r_inner), Q(mesh.r_outer)
    # Both radial extrema have sine = 0 when |triangularity| < 1/2.
    inboard, outboard =
        _tah_major_coordinate(mesh, outer, -1), _tah_major_coordinate(mesh, outer, 1)
    in_outer = _tah_round(T, inboard, "annular inboard radius"; preserve_nonzero = true)
    out_outer = _tah_round(T, outboard, "annular outboard radius")
    lower, upper = min(inboard, Q(in_outer)), max(outboard, Q(out_outer))
    margin = _tah_triangular_section_margin(
        mesh.elongation,
        mesh.radial_shift,
        mesh.vertical_shift,
        mesh.triangularity,
    )
    scale = Q(mesh.tau)^2
    _tah_round(
        T,
        scale * inner * lower * margin,
        "annular minimum Jacobian";
        preserve_nonzero = true,
    )
    _tah_round(
        T,
        scale * outer * upper * (2Q(mesh.elongation) - margin),
        "annular maximum Jacobian",
    )
    in_inner = _tah_round(T, _tah_major_coordinate(mesh, inner, -1), "inner inboard radius")
    out_inner = _tah_round(T, _tah_major_coordinate(mesh, inner, 1), "inner outboard radius")
    in_inner > in_outer && out_inner < out_outer ||
        throw(ArgumentError("annular triangular walls collapse at a major-radius extremum"))
    return nothing
end

function _tah_volume(
    mesh::ToroidalAnnulusGrid,
    I::CartesianIndex{3},
    J = last(_tah_metric(mesh, I)),
)
    return J *
           _exact_rational(mesh.op.sbp.H[I[1]]) *
           _exact_rational(mesh.dx[2]) *
           _exact_rational(mesh.dx[3])
end

"""
    ToroidalAnnulusGrid((Nr, Nu, Nv); R0, r_inner, r_outer, elongation=1, Z0=0,
        vertical_shift=0, radial_shift=0, triangularity=0, T=Float64)

Nonsingular toroidal annulus with a shaped cross section, an SBP radial
interval and periodic normalized turns. The cylindrical coordinates are
`R0 + r*(radial_shift + cos(2π*u) + triangularity*sin(2π*u)^2)` and
`Z0 + r*(vertical_shift + elongation*sin(2π*u))`. The surfaces must
remain nested and have positive major radius. The orientation is sigma=-1.
"""
function ToroidalAnnulusGrid(
    n::NTuple{3,Integer};
    R0,
    r_inner,
    r_outer,
    elongation = 1,
    Z0 = 0,
    vertical_shift = 0,
    radial_shift = 0,
    triangularity = 0,
    T::Type = Float64,
)
    T in (Float32, Float64) || throw(ArgumentError("toroidal annulus requires Float32 or Float64"))
    _mixed_mode(T)
    all(k -> k >= 3, n) && all(isodd, Base.tail(n)) ||
        throw(ArgumentError("annular radial size must be >=3; periodic sizes must be odd and >=3"))
    major = _require_finite_positive_real("toroidal major radius", R0, T)
    inner = _require_finite_positive_real("annular inner radius", r_inner, T)
    outer = _require_finite_positive_real("annular outer radius", r_outer, T)
    shape = _require_finite_positive_real("annular vertical elongation", elongation, T)
    axis = _require_finite_real("annular vertical axis", Z0, T)
    shift = _require_finite_real("annular vertical shift", vertical_shift, T)
    radial = _require_finite_real("annular radial shift", radial_shift, T)
    triangle = _require_finite_real("annular triangularity", triangularity, T)
    (iszero(axis) == iszero(Z0)) &&
        (iszero(shift) == iszero(vertical_shift)) &&
        (iszero(radial) == iszero(radial_shift)) &&
        (iszero(triangle) == iszero(triangularity)) ||
        throw(ArgumentError("annular axis and shaping parameters must survive conversion"))
    _tah_nested_section(shape, radial, shift, triangle) ||
        throw(ArgumentError("annular shaping requires a positive nested-section margin"))
    inner < outer || throw(ArgumentError("require 0 < r_inner < r_outer"))
    _tah_radial_clearance(major, radial, outer) ||
        throw(ArgumentError("annular major radius must remain positive at the outer inboard point"))
    ell = _tah_round(
        T,
        _exact_rational(outer) - _exact_rational(inner),
        "annular width";
        preserve_nonzero = true,
    )
    op = MixedShockOperators(n, (ell, one(T), one(T)))
    tau = T(2pi)
    r = T[
        _tah_round(T, _exact_rational(inner) + _exact_rational(x), "annular node") for
        x in op.coordinates[1]
    ]
    all(i -> r[i] < r[i+1], 1:(length(r)-1)) && isequal(r[end], outer) || throw(
        ArgumentError("annular radius nodes must remain distinct and retain the outer radius"),
    )
    su, cu = Vector{T}(undef, op.n[2]), Vector{T}(undef, op.n[2])
    sv, cv = Vector{T}(undef, op.n[3]), Vector{T}(undef, op.n[3])
    for j in eachindex(su)
        su[j], cu[j] = _tah_trig(op.coordinates[2][j])
    end
    for k in eachindex(sv)
        sv[k], cv[k] = _tah_trig(op.coordinates[3][k])
    end
    directions = if isone(shape) && iszero(shift) && iszero(radial) && iszero(triangle)
        nothing
    else
        poloidal = _TahDirection[_exact_unit_circle(su[j], cu[j]) for j in eachindex(su)]
        toroidal = _TahDirection[_exact_unit_circle(sv[k], cv[k]) for k in eachindex(sv)]
        (poloidal, toroidal)
    end
    R = Matrix{T}(undef, op.n[1], op.n[2])
    for j in axes(R, 2), i in axes(R, 1)
        cosine = directions === nothing ? _exact_rational(cu[j]) : directions[1][j][2]
        R[i, j] = _tah_round(
            T,
            _tah_major_coordinate(major, radial, r[i], cosine, triangle),
            "annular major coordinate";
            preserve_nonzero = true,
        )
        R[i, j] > zero(T) || throw(ArgumentError("annular major coordinate must be positive"))
    end
    mesh = ToroidalAnnulusGrid(
        op,
        op.n,
        op.L,
        op.dx,
        major,
        inner,
        outer,
        shape,
        axis,
        shift,
        radial,
        triangle,
        tau,
        r,
        R,
        su,
        cu,
        sv,
        cv,
        directions,
    )
    _tah_geometry(mesh)
    return mesh
end

gridsize(mesh::ToroidalAnnulusGrid) = mesh.n

function _tah_geometry(mesh::ToroidalAnnulusGrid{T}) where {T}
    _mixed_storage(mesh.op)
    mesh.n == mesh.op.n &&
        isequal(mesh.L, mesh.op.L) &&
        isequal(mesh.dx, mesh.op.dx) &&
        0 < mesh.r_inner < mesh.r_outer &&
        isfinite(mesh.R0) &&
        isfinite(mesh.r_outer) &&
        isfinite(mesh.elongation) &&
        mesh.elongation > 0 &&
        isfinite(mesh.Z0) &&
        isfinite(mesh.vertical_shift) &&
        isfinite(mesh.radial_shift) &&
        isfinite(mesh.triangularity) &&
        _tah_nested_section(
            mesh.elongation,
            mesh.radial_shift,
            mesh.vertical_shift,
            mesh.triangularity,
        ) &&
        _tah_radial_clearance(mesh.R0, mesh.radial_shift, mesh.r_outer) &&
        isequal(mesh.tau, T(2pi)) &&
        isequal(
            mesh.L[1],
            _tah_round(
                T,
                _exact_rational(mesh.r_outer) - _exact_rational(mesh.r_inner),
                "annular width",
            ),
        ) &&
        mesh.L[2] == one(T) &&
        mesh.L[3] == one(T) || throw(ArgumentError("annular immutable geometry changed"))
    length(mesh.r) == mesh.n[1] &&
        size(mesh.R) == (mesh.n[1], mesh.n[2]) &&
        length(mesh.su) == length(mesh.cu) == mesh.n[2] &&
        length(mesh.sv) == length(mesh.cv) == mesh.n[3] ||
        throw(DimensionMismatch("annular metric cache sizes changed"))
    directions = mesh._directions
    _tah_orthogonal(mesh) == (directions === nothing) ||
        throw(ArgumentError("annular angular cache differs from its geometry"))
    if directions !== nothing
        length(directions[1]) == mesh.n[2] && length(directions[2]) == mesh.n[3] ||
            throw(DimensionMismatch("annular shaped angular cache sizes changed"))
    end
    vertical = zero(T)
    lower, upper = mesh.Z0, mesh.Z0
    for i in eachindex(mesh.r)
        expected = _tah_round(
            T,
            _exact_rational(mesh.r_inner) + _exact_rational(mesh.op.coordinates[1][i]),
            "annular radius",
        )
        isequal(mesh.r[i], expected) || throw(ArgumentError("annular radius cache changed"))
        i == 1 || mesh.r[i-1] < mesh.r[i] || throw(ArgumentError("annular nodes collapsed"))
        if directions !== nothing
            z = _tah_round(
                T,
                _exact_rational(mesh.elongation) * _exact_rational(expected),
                "annular vertical node";
                preserve_nonzero = true,
            )
            vertical < z || throw(ArgumentError("annular vertical radius nodes collapsed"))
            vertical = z
        end
        if _tah_vertically_shifted(mesh)
            south = _tah_round(T, _tah_height(mesh, expected, -1), "annular lower extremum")
            north = _tah_round(T, _tah_height(mesh, expected, 1), "annular upper extremum")
            south < lower <= upper < north ||
                throw(ArgumentError("annular shifted vertical extrema collapsed"))
            lower, upper = south, north
        end
    end
    isequal(mesh.r[end], mesh.r_outer) || throw(ArgumentError("annular outer node changed"))
    if _tah_triangular(mesh)
        _tah_triangular_bounds(mesh)
    elseif _tah_radially_shifted(mesh)
        inboard = _tah_round(
            T,
            _tah_major_coordinate(mesh, mesh.r_outer, -1),
            "annular outer inboard point";
            preserve_nonzero = true,
        )
        inboard > 0 || throw(ArgumentError("annular outer inboard point must have positive radius"))
    end
    for j in eachindex(mesh.su)
        isequal((mesh.su[j], mesh.cu[j]), _tah_trig(mesh.op.coordinates[2][j])) ||
            throw(ArgumentError("annular poloidal cache changed"))
        if directions !== nothing
            isequal(directions[1][j], _exact_unit_circle(mesh.su[j], mesh.cu[j])) ||
                throw(ArgumentError("annular shaped poloidal cache changed"))
        end
        cosine = _tah_poloidal(mesh, j)[2]
        for i in eachindex(mesh.r)
            expected = _tah_round(
                T,
                _tah_major_coordinate(mesh, mesh.r[i], cosine),
                "annular major coordinate",
            )
            isequal(mesh.R[i, j], expected) && expected > zero(T) ||
                throw(ArgumentError("annular major-coordinate cache changed"))
        end
    end
    for k in eachindex(mesh.sv)
        isequal((mesh.sv[k], mesh.cv[k]), _tah_trig(mesh.op.coordinates[3][k])) ||
            throw(ArgumentError("annular toroidal cache changed"))
        if directions !== nothing
            isequal(directions[2][k], _exact_unit_circle(mesh.sv[k], mesh.cv[k])) ||
                throw(ArgumentError("annular shaped toroidal cache changed"))
        end
    end
    return nothing
end

function _tah_mesh_arrays(mesh::ToroidalAnnulusGrid)
    arrays =
        Any[mesh.r, mesh.R, mesh.su, mesh.cu, mesh.sv, mesh.cv, _mixed_operator_arrays(mesh.op)...]
    mesh._directions === nothing || append!(arrays, mesh._directions)
    for work in mesh.op.transverse
        _visit_checkpoint_objects((work.plan, work.iplan)) do object
            object isa AbstractArray && !any(a -> a === object, arrays) && push!(arrays, object)
        end
    end
    return arrays
end

function _tah_point_geometry(mesh::ToroidalAnnulusGrid{T}, point) where {T}
    length(point) == 3 ||
        throw(DimensionMismatch("annular logical point requires three coordinates"))
    xi, u, v = ntuple(d -> _require_finite_real("annular logical coordinate", point[d], T), 3)
    0 <= xi <= mesh.L[1] || throw(ArgumentError("annular logical radius is outside [0,ell]"))
    su, cu = _tah_trig(u)
    sv, cv = _tah_trig(v)
    if mesh._directions !== nothing
        su, cu = _exact_unit_circle(su, cu)
        sv, cv = _exact_unit_circle(sv, cv)
    end
    r = _tah_round(
        T,
        _exact_rational(mesh.r_inner) + _exact_rational(xi),
        "annular particle radius",
    )
    R = _tah_round(
        T,
        _tah_major_coordinate(mesh, r, cu),
        "annular particle major coordinate";
        preserve_nonzero = true,
    )
    r > 0 && R > 0 || throw(ArgumentError("annular point is singular"))
    h, J = _tah_factors(mesh.tau, r, R, _tah_section_jacobian(mesh, su, cu))
    basis = _tah_basis(su, cu, sv, cv)
    dual = _tah_reciprocal(mesh, basis, h)
    return (; r, R, J, dual, toroidal = basis[3], trig = (su, cu, sv, cv))
end

function _tah_cartesian_point(mesh, geometry)
    Q = _exact_rational
    su, cu, sv, cv = map(Q, geometry.trig)
    radius = Q(geometry.r)
    if _tah_orthogonal(mesh)
        x, y, z = _toroidal_cartesian_point(Q(mesh.R0), radius, su, cu, sv, cv)
        return (x, y, z + Q(mesh.Z0))
    end
    major = Q(geometry.R)
    return (major * cv, major * sv, _tah_height(mesh, radius, su))
end

function to_cartesian(mesh::ToroidalAnnulusGrid{T}, point::NTuple{3,Real}) where {T}
    _tah_geometry(mesh)
    geo = _tah_point_geometry(mesh, point)
    cartesian = _tah_cartesian_point(mesh, geo)
    return map(x -> _tah_round(T, x, "annular Cartesian coordinate"), cartesian)
end

function _tah_compare_shaped_radius(base, cross2, target)
    difference = base - target^2
    return difference < 0 ? -1 : cmp(difference^2, cross2)
end

# The meridional sections are nested. At any trial radius, compute
# the sign of the level function without rounding sqrt(X² + Y²).
function _tah_radius_level(mesh, major2, z)
    Q = _exact_rational
    R0, kappa = Q(mesh.R0), Q(mesh.elongation)
    vertical = (Q(z) - Q(mesh.Z0)) / kappa
    shift = Q(mesh.vertical_shift) / kappa
    if _tah_triangular(mesh)
        return function (radius)
            y = vertical - shift * radius
            # This point is outside the vertical support of this trial shell.
            abs(y) > radius && return 1
            center = _tah_section_center_at_height(mesh, radius, y)
            return _tah_compare_meridional_level(major2, center, y, radius)
        end
    end
    if _tah_radially_shifted(mesh)
        radial_shift = Q(mesh.radial_shift)
        return function (radius)
            center = R0 + radial_shift * radius
            return _tah_compare_meridional_level(major2, center, vertical - shift * radius, radius)
        end
    end
    radial = major2 + R0^2
    cross2 = 4 * R0^2 * major2
    if iszero(shift)
        base = radial + vertical^2
        return radius -> _tah_compare_shaped_radius(base, cross2, radius)
    end
    return radius ->
        _tah_compare_shaped_radius(radial + (vertical - shift * radius)^2, cross2, radius)
end

function _tah_compare_meridional_level(major2, center, y, radius)
    base = major2 + center^2 + y^2
    cross2 = 4 * center^2 * major2
    center >= 0 && return _tah_compare_shaped_radius(base, cross2, radius)
    # The rounder can probe beyond the admitted shells. A negative trial
    # center makes the square-root term additive.
    difference = base - radius^2
    return difference > 0 ? 1 : -cmp(difference^2, cross2)
end

function _tah_shaped_meridian(mesh::ToroidalAnnulusGrid{T}, x, y, z, major) where {T}
    Q = _exact_rational
    R2, R0 = Q(x)^2 + Q(y)^2, Q(mesh.R0)
    level = _tah_radius_level(mesh, R2, z)
    level(Q(mesh.r_inner)) >= 0 && level(Q(mesh.r_outer)) <= 0 ||
        throw(ArgumentError("Cartesian point is outside the admitted shaped annulus"))
    compare(n, e) = level(_exact_binary_scale(Q(n), Int(e)))
    lo, hi = exponent(mesh.r_inner), exponent(mesh.r_outer) + 1
    one_integer = BigInt(1)
    while hi - lo > 1
        middle = (lo + hi) >> 1
        if compare(one_integer, middle) < 0
            hi = middle
        else
            lo = middle
        end
    end
    radius = _round_exact_comparison(T, Int128(lo), compare, false)
    # The rationalized meridional component feeds only the angle. The radius
    # and its wall admission are rounded from the original nested root.
    radial = (R2 - R0^2) / (Q(major) + R0)
    vertical = _tah_centered_vertical(mesh, z, radius)
    return radius,
    _tah_round(T, radial, "annular meridian R"),
    _tah_round(T, vertical, "annular meridian Z")
end

function to_logical(mesh::ToroidalAnnulusGrid{T}, point::NTuple{3,Real}) where {T}
    _tah_geometry(mesh)
    x, y, z = ntuple(d -> _require_finite_real("annular Cartesian coordinate", point[d], T), 3)
    if _tah_shifted(mesh)
        return _tah_material_phase(mesh, map(_exact_rational, (x, y, z))).logical
    end
    major = hypot(x, y)
    isfinite(major) && major > 0 ||
        throw(ArgumentError("Cartesian point has no admitted toroidal major radius"))
    if isone(mesh.elongation)
        radial, vertical = major - mesh.R0, z
        r = hypot(radial, vertical)
    else
        r, radial, vertical = _tah_shaped_meridian(mesh, x, y, z, major)
    end
    isfinite(r) && mesh.r_inner <= r <= mesh.r_outer ||
        throw(ArgumentError("Cartesian point is outside the admitted toroidal annulus"))
    xi = _tah_round(T, _exact_rational(r) - _exact_rational(mesh.r_inner), "annular inverse radius")
    u = _periodic_coordinate(atan(vertical, radial) / mesh.tau, zero(T), one(T), one(T))
    v = _periodic_coordinate(atan(y, x) / mesh.tau, zero(T), one(T), one(T))
    return (xi, u, v)
end
