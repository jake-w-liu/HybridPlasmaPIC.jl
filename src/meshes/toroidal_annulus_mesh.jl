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

function _tah_factors(tau, r, R, elongation)
    Q = _exact_rational
    h = (one(_CompositeQ), Q(tau) * Q(r), Q(tau) * Q(R))
    return h, Q(elongation) * prod(h)
end

_tah_metric(mesh::ToroidalAnnulusGrid, I::CartesianIndex{3}) =
    _tah_factors(mesh.tau, mesh.r[I[1]], mesh.R[I[1], I[2]], mesh.elongation)

function _tah_scale_direction(direction, scale, vertical)
    x, y, z = direction
    return (scale * x, scale * y, scale * z * vertical)
end

_tah_scale_frame(basis, scales, vertical) =
    map((direction, scale) -> _tah_scale_direction(direction, scale, vertical), basis, scales)

_tah_primal(mesh, basis, h) = _tah_scale_frame(basis, h, _exact_rational(mesh.elongation))
_tah_reciprocal(mesh, basis, h) =
    _tah_scale_frame(basis, map(inv, h), inv(_exact_rational(mesh.elongation)))

_tah_transform(frame, coordinates) = ntuple(c -> sum(frame[d][c] * coordinates[d] for d = 1:3), 3)

function _tah_metric_apply(mesh, I, h, values)
    isone(mesh.elongation) && return ntuple(c -> h[c]^2 * values[c], 3)
    sine, cosine = _tah_poloidal(mesh, I[2])
    elongation2 = _exact_rational(mesh.elongation)^2
    rr = cosine^2 + elongation2 * sine^2
    ru = h[2] * (elongation2 - 1) * sine * cosine
    uu = h[2]^2 * (sine^2 + elongation2 * cosine^2)
    return (rr * values[1] + ru * values[2], ru * values[1] + uu * values[2], h[3]^2 * values[3])
end

function _tah_area_vector(mesh, I)
    _, J = _tah_metric(mesh, I)
    Q = _exact_rational
    measure = J * Q(mesh.dx[2]) * Q(mesh.dx[3])
    return _tah_scale_direction(_tah_basis(mesh, I)[1], measure, inv(Q(mesh.elongation)))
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
    ToroidalAnnulusGrid((Nr, Nu, Nv); R0, r_inner, r_outer, elongation=1, T=Float64)

Nonsingular toroidal annulus with elliptical cross section, an SBP radial
interval and periodic normalized turns. Positive vertical elongation scales
the physical Z coordinate. Unit elongation selects the circular map.
The logical orientation is sigma=-1.
"""
function ToroidalAnnulusGrid(
    n::NTuple{3,Integer};
    R0,
    r_inner,
    r_outer,
    elongation = 1,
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
    inner < outer < major || throw(ArgumentError("require 0 < r_inner < r_outer < R0"))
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
    directions = if isone(shape)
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
            _exact_rational(major) + _exact_rational(r[i]) * cosine,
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
        0 < mesh.r_inner < mesh.r_outer < mesh.R0 &&
        isfinite(mesh.elongation) &&
        mesh.elongation > 0 &&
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
    isone(mesh.elongation) == (directions === nothing) ||
        throw(ArgumentError("annular angular cache differs from its geometry"))
    if directions !== nothing
        length(directions[1]) == mesh.n[2] && length(directions[2]) == mesh.n[3] ||
            throw(DimensionMismatch("annular shaped angular cache sizes changed"))
    end
    vertical = zero(T)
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
    end
    isequal(mesh.r[end], mesh.r_outer) || throw(ArgumentError("annular outer node changed"))
    for j in eachindex(mesh.su)
        isequal((mesh.su[j], mesh.cu[j]), _tah_trig(mesh.op.coordinates[2][j])) ||
            throw(ArgumentError("annular poloidal cache changed"))
        if directions !== nothing
            isequal(directions[1][j], _exact_unit_circle(mesh.su[j], mesh.cu[j])) ||
                throw(ArgumentError("annular shaped poloidal cache changed"))
        end
        cosine = _exact_rational(_tah_poloidal(mesh, j)[2])
        for i in eachindex(mesh.r)
            expected = _tah_round(
                T,
                _exact_rational(mesh.R0) + _exact_rational(mesh.r[i]) * cosine,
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
        _exact_rational(mesh.R0) + _exact_rational(r) * _exact_rational(cu),
        "annular particle major coordinate";
        preserve_nonzero = true,
    )
    r > 0 && R > 0 || throw(ArgumentError("annular point is singular"))
    h, J = _tah_factors(mesh.tau, r, R, mesh.elongation)
    basis = _tah_basis(su, cu, sv, cv)
    dual = _tah_reciprocal(mesh, basis, h)
    return (; r, R, J, dual, toroidal = basis[3], trig = (su, cu, sv, cv))
end

function _tah_cartesian_point(mesh, geometry)
    Q = _exact_rational
    su, cu, sv, cv = map(Q, geometry.trig)
    radius = Q(geometry.r)
    if isone(mesh.elongation)
        return _toroidal_cartesian_point(Q(mesh.R0), radius, su, cu, sv, cv)
    end
    major = Q(geometry.R)
    return (major * cv, major * sv, Q(mesh.elongation) * radius * su)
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

function _tah_shaped_meridian(mesh::ToroidalAnnulusGrid{T}, x, y, z, major) where {T}
    Q = _exact_rational
    R2, R0 = Q(x)^2 + Q(y)^2, Q(mesh.R0)
    vertical = Q(z) / Q(mesh.elongation)
    # r² = R² + R0² + (Z/κ)² - 2R0*sqrt(R²). Classify the
    # original Cartesian sample without rounding that square root.
    base = R2 + R0^2 + vertical^2
    cross2 = 4 * R0^2 * R2
    _tah_compare_shaped_radius(base, cross2, Q(mesh.r_inner)) >= 0 &&
        _tah_compare_shaped_radius(base, cross2, Q(mesh.r_outer)) <= 0 ||
        throw(ArgumentError("Cartesian point is outside the admitted shaped annulus"))
    compare(n, e) = _tah_compare_shaped_radius(base, cross2, _exact_binary_scale(Q(n), Int(e)))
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
    return radius,
    _tah_round(T, radial, "annular meridian R"),
    _tah_round(T, vertical, "annular meridian Z")
end

function to_logical(mesh::ToroidalAnnulusGrid{T}, point::NTuple{3,Real}) where {T}
    _tah_geometry(mesh)
    x, y, z = ntuple(d -> _require_finite_real("annular Cartesian coordinate", point[d], T), 3)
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
