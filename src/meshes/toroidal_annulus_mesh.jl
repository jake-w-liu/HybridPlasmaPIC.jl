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

# The values of a formula, each rounded once from its exact value. They are first formed in
# certified double-doubles, and from rationals only where a rounding stays undecided.
@inline function _tah_settle(formula::F, ::Type{T}, context; preserve_nonzero = false) where {F,T}
    if _boris_accuracy_mode()
        values = formula(_BoundedNumber())
        rounded = map(x -> _bounded_round(T, x), values)
        settled = map(values, rounded) do x, (value, certain)
            certain && isfinite(value) && (!iszero(value) || iszero(x.value[1]))
        end
        all(settled) && return map(first, rounded)
    end
    return map(x -> _tah_round(T, x, context; preserve_nonzero), formula(_ExactNumber()))
end

function _tah_trig(turn::T) where {T}
    isfinite(turn) || throw(ArgumentError("toroidal turn must be finite"))
    wrapped = _periodic_coordinate(turn, zero(T), one(T), one(T))
    return sincospi(T(2) * wrapped)
end

function _tah_poloidal(mesh, j)
    directions = mesh._directions
    return directions === nothing ? (mesh.su[j], mesh.cu[j]) : directions[1][j]
end
function _tah_toroidal(mesh, k)
    directions = mesh._directions
    return directions === nothing ? (mesh.sv[k], mesh.cv[k]) : directions[2][k]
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

@inline function _tah_major_coordinate(
    R0,
    radial_shift,
    r,
    cosine,
    triangularity,
    number = _ExactNumber(),
)
    c = number(cosine)
    direction = iszero(radial_shift) ? c : number(radial_shift) + c
    # Shaped angles use exact unit directions, so sin(theta)^2 = 1-c^2.
    iszero(triangularity) || (direction += number(triangularity) * (number(1.0) - c * c))
    return number(R0) + number(r) * direction
end

_tah_major_coordinate(mesh, r, cosine, number = _ExactNumber()) =
    _tah_major_coordinate(mesh.R0, mesh.radial_shift, r, cosine, mesh.triangularity, number)

function _tah_radial_center(mesh, r)
    center = _exact_rational(mesh.R0)
    _tah_radially_shifted(mesh) || return center
    return center + _exact_rational(mesh.radial_shift) * _exact_rational(r)
end

function _tah_radial_clearance(R0, radial_shift, outer)
    iszero(radial_shift) && return outer < R0
    # Nesting implies radial_shift < 1, so the inboard radius decreases outward.
    return _tah_major_coordinate(R0, radial_shift, outer, -1, 0) > 0
end

# A frame holds the (R, Z) components of its radial and of its poloidal direction, and the
# length of its toroidal direction.
const _TAHFrame{S} = Tuple{NTuple{2,S},NTuple{2,S},S}

# The metric of one ring: the derivatives of a point along the logical coordinates, their
# reciprocal frame, the metric tensor (g11, g12, g22, g33) and the Jacobian.
struct _TAHSection{S}
    primal::_TAHFrame{S}
    dual::_TAHFrame{S}
    tensor::NTuple{4,S}
    J::S
end

@inline function _tah_section(number, mesh, sine, cosine, r, R)
    s, c, unit, tau = number(sine), number(cosine), number(1.0), number(mesh.tau)
    hu, hv = tau * number(r), tau * number(R)
    if _tah_orthogonal(mesh)
        # The rounded directions of a circular section count as unit vectors.
        primal = ((c, s), (-(hu * s), hu * c), hv)
        dual = ((c, s), (-(s / hu), c / hu), unit / hv)
        return _TAHSection(primal, dual, (unit, number(0.0), hu * hu, hv * hv), hu * hv)
    end
    kappa, bend = number(mesh.elongation), number(mesh.triangularity) * s
    along = (number(mesh.radial_shift) + c + bend * s, number(mesh.vertical_shift) + kappa * s)
    around = ((bend + bend) * c - s, kappa * c)
    area = along[1] * around[2] - along[2] * around[1]
    step = hu * area
    primal = (along, (hu * around[1], hu * around[2]), hv)
    dual =
        ((around[2] / area, -(around[1] / area)), (-(along[2] / step), along[1] / step), unit / hv)
    product(a, b) = a[1] * b[1] + a[2] * b[2]
    mixed, square = hu * product(along, around), hu * hu * product(around, around)
    tensor = (product(along, along), mixed, square, hv * hv)
    return _TAHSection(primal, dual, tensor, step * hv)
end

function _tah_nodal_section(number, mesh, i, j)
    sine, cosine = _tah_poloidal(mesh, j)
    return _tah_section(number, mesh, sine, cosine, mesh.r[i], mesh.R[i, j])
end

# A vector with the given components along the directions of a frame. `turn` holds the
# toroidal sine and cosine.
@inline function _tah_cartesian(frame, (s, c), a)
    radial = frame[1][1] * a[1] + frame[2][1] * a[2]
    vertical = frame[1][2] * a[1] + frame[2][2] * a[2]
    around = frame[3] * a[3]
    return (c * radial - s * around, s * radial + c * around, vertical)
end

# The scalar products of a Cartesian vector with the directions of a frame.
@inline function _tah_components(frame, (s, c), v)
    radial, around = c * v[1] + s * v[2], c * v[2] - s * v[1]
    return (
        frame[1][1] * radial + frame[1][2] * v[3],
        frame[2][1] * radial + frame[2][2] * v[3],
        frame[3] * around,
    )
end

@inline _tah_tensor_apply((rr, ru, uu, tt), a) =
    (rr * a[1] + ru * a[2], ru * a[1] + uu * a[2], tt * a[3])

# The metric of every node, exact and certified. All nodes of a ring share one section and one
# cell volume.
struct _TAHMetric
    exact::Matrix{_TAHSection{_CompositeQ}}
    certified::Matrix{_TAHSection{_BoundedDouble}}
    exact_turns::Vector{NTuple{2,_CompositeQ}}
    certified_turns::Vector{NTuple{2,_BoundedDouble}}
    volumes::Matrix{_CompositeQ}
    _TAHMetric(
        exact::Matrix{_TAHSection{_CompositeQ}},
        certified::Matrix{_TAHSection{_BoundedDouble}},
        exact_turns::Vector{NTuple{2,_CompositeQ}},
        certified_turns::Vector{NTuple{2,_BoundedDouble}},
        volumes::Matrix{_CompositeQ},
    ) = new(exact, certified, exact_turns, certified_turns, volumes)
end

function _tah_metric(mesh::ToroidalAnnulusGrid)
    rings, turns = CartesianIndices((mesh.n[1], mesh.n[2])), 1:mesh.n[3]
    exact, certified = _ExactNumber(), _BoundedNumber()
    sections = [_tah_nodal_section(exact, mesh, I[1], I[2]) for I in rings]
    return _TAHMetric(
        sections,
        [_tah_nodal_section(certified, mesh, I[1], I[2]) for I in rings],
        [map(exact, _tah_toroidal(mesh, k)) for k in turns],
        [map(certified, _tah_toroidal(mesh, k)) for k in turns],
        [_tah_volume(mesh, I, sections[I].J) for I in rings],
    )
end

# The section of a node and its toroidal direction.
@inline _tah_node(metric::_TAHMetric, ::_ExactNumber, I) =
    metric.exact[I[1], I[2]], metric.exact_turns[I[3]]
@inline _tah_node(metric::_TAHMetric, ::_BoundedNumber, I) =
    metric.certified[I[1], I[2]], metric.certified_turns[I[3]]

# The logical area of a wall node.
_tah_face_measure(mesh) = _exact_rational(mesh.dx[2]) * _exact_rational(mesh.dx[3])

function _tah_area_vector(mesh, I)
    section = _tah_nodal_section(_ExactNumber(), mesh, I[1], I[2])
    turn = map(_exact_rational, _tah_toroidal(mesh, I[3]))
    return _tah_area_vector(section, turn, _tah_face_measure(mesh))
end

function _tah_area_vector(section::_TAHSection, (sine, cosine), face_measure)
    measure = section.J * face_measure
    radial, vertical = section.dual[1]
    return (measure * radial * cosine, measure * radial * sine, measure * vertical)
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
    I,
    J = _tah_nodal_section(_ExactNumber(), mesh, I[1], I[2]).J,
)
    return J * _exact_rational(mesh.op.sbp.H[I[1]]) * _tah_face_measure(mesh)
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

# Shaped sections use directions of exactly unit length.
@inline _tah_direction(number, mesh, sine, cosine) =
    _tah_orthogonal(mesh) ? (number(sine), number(cosine)) : _unit_circle(number, sine, cosine)

# The represented radii and the rounded directions of a logical point.
@inline function _tah_point_radii(mesh::ToroidalAnnulusGrid{T}, point) where {T}
    length(point) == 3 ||
        throw(DimensionMismatch("annular logical point requires three coordinates"))
    xi, u, v = ntuple(d -> _require_finite_real("annular logical coordinate", point[d], T), 3)
    0 <= xi <= mesh.L[1] || throw(ArgumentError("annular logical radius is outside [0,ell]"))
    su, cu = _tah_trig(u)
    sv, cv = _tah_trig(v)
    r = only(_tah_settle(T, "annular particle radius") do number
        (number(mesh.r_inner) + number(xi),)
    end)
    R = only(_tah_settle(T, "annular particle major coordinate"; preserve_nonzero = true) do number
        _, cosine = _tah_direction(number, mesh, su, cu)
        (_tah_major_coordinate(mesh, r, cosine, number),)
    end)
    r > 0 && R > 0 || throw(ArgumentError("annular point is singular"))
    return r, R, (su, cu), (sv, cv)
end

function _tah_point_geometry(mesh::ToroidalAnnulusGrid, point)
    r, R, poloidal, toroidal = _tah_point_radii(mesh, point)
    exact = _ExactNumber()
    if !_tah_orthogonal(mesh)
        poloidal, toroidal = _exact_unit_circle(poloidal...), _exact_unit_circle(toroidal...)
    end
    section = _tah_section(exact, mesh, poloidal..., r, R)
    sv, cv = map(exact, toroidal)
    return (;
        r,
        R,
        section,
        toroidal = (-sv, cv, zero(_CompositeQ)),
        trig = (poloidal..., toroidal...),
    )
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
