struct ToroidalAnnulusMaterialPhase{T}
    position::NTuple{3,_CompositeQ}
    logical::NTuple{3,T}
    wall::Symbol
end

function _tah_exact_cartesian_component(::Type{T}, x) where {T}
    if x isa _CompositeQ
        isfinite(x) || throw(ArgumentError("annular Cartesian position must be finite"))
        return x
    end
    return _exact_rational(_require_finite_real("annular Cartesian position", x, T))
end

function _tah_material_turn(::Type{T}, lateral, radial) where {T}
    scale = max(abs(lateral), abs(radial))
    scale > 0 || throw(ArgumentError("annular material angle is singular"))
    y = _from_exact(Float64, lateral / scale)
    x = _from_exact(Float64, radial / scale)
    turn = _periodic_coordinate(T(atan(y, x) / (2pi)), zero(T), one(T), one(T))
    return iszero(turn) ? zero(T) : turn
end

function _tah_material_offset(mesh::ToroidalAnnulusGrid{T}, level, inner) where {T}
    Q = _exact_rational
    compare(n, e) = level(inner + _exact_binary_scale(Q(n), Int(e)))
    lo = Int128(exponent(nextfloat(zero(T)))) - 2
    # The exact annulus width lies strictly below twice its positive store.
    hi = Int128(exponent(mesh.L[1])) + 2
    while hi - lo > 1
        middle = (lo + hi) >> 1
        if compare(BigInt(1), middle) < 0
            hi = middle
        else
            lo = middle
        end
    end
    return _round_exact_comparison(T, lo, compare, false)
end

function _tah_radial_view(mesh::ToroidalAnnulusGrid{T}, level, low, high) where {T}
    Q = _exact_rational
    inner, outer = Q(mesh.r_inner), Q(mesh.r_outer)
    iszero(low) && return (zero(T), :inner, inner)
    iszero(high) && return (mesh.L[1], :outer, outer)
    xi = _tah_material_offset(mesh, level, inner)
    0 <= xi <= mesh.L[1] || throw(ArgumentError("annular material radial view is unrepresentable"))
    return xi, :interior, clamp(inner + Q(xi), inner, outer)
end

function _tah_material_phase(mesh::ToroidalAnnulusGrid{T}, point) where {T}
    Q = _exact_rational
    all(isfinite, point) || throw(ArgumentError("annular material position must be finite"))
    x, y, z = point
    major2 = x^2 + y^2
    level = _tah_radius_level(mesh, major2, z)
    low, high = level(Q(mesh.r_inner)), level(Q(mesh.r_outer))
    low >= 0 && high <= 0 && major2 > 0 || throw(
        ArgumentError("annular material position starts outside the closed Cartesian annulus"),
    )
    xi, wall, radius = _tah_radial_view(mesh, level, low, high)
    vertical = _tah_centered_vertical(mesh, z, radius)
    # Rationalize R−R_center before approximating its positive denominator. Its
    # sign and range through a cancellation do not depend on the rounded root.
    major = _scaled_positive_rational_root(Float64, major2, RoundNearest)
    center = _tah_section_center_at_height(mesh, radius, vertical)
    radial = (major2 - center^2) / (major + center)
    u = _tah_material_turn(T, vertical, radial)
    v = _tah_material_turn(T, y, x)
    return ToroidalAnnulusMaterialPhase(point, (xi, u, v), wall)
end

function _tah_material_validate(mesh, phase)
    checked = _tah_material_phase(mesh, phase.position)
    isequal(phase.logical, checked.logical) && phase.wall === checked.wall ||
        throw(ArgumentError("annular material logical view differs from its Cartesian owner"))
    return nothing
end

function _tah_material_embed(mesh::ToroidalAnnulusGrid{T}, point) where {T}
    xi, u, v = map(x -> _require_finite_real("annular material logical coordinate", x, T), point)
    0 <= xi <= mesh.L[1] ||
        throw(ArgumentError("annular material logical radius is outside its interval"))
    Q = _exact_rational
    # An interior store is strictly below the exact width. The stored outer
    # endpoint explicitly owns the original outer radius.
    r = xi == mesh.L[1] ? Q(mesh.r_outer) : Q(mesh.r_inner) + Q(xi)
    su, cu = _exact_unit_circle(_tah_trig(u)...)
    sv, cv = _exact_unit_circle(_tah_trig(v)...)
    R = _tah_major_coordinate(mesh, r, cu)
    return (R * cv, R * sv, _tah_height(mesh, r, su))
end

"""
    toroidal_annulus_material_phase(mesh, point; coordinates=:cartesian)

Prepare an exact Cartesian material position and its deterministic logical
mesh view. Cartesian inputs in `Rational{BigInt}` retain their exact values.
Other Cartesian components use mesh precision before exact lifting. With
`coordinates=:logical`, embed the stored logical seed with exact rational
directions and classify the resulting Cartesian position. `wall` records
exact physical membership independently of the rounded logical radius.
"""
function toroidal_annulus_material_phase(
    mesh::ToroidalAnnulusGrid{T},
    point::NTuple{3,Real};
    coordinates::Symbol = :cartesian,
) where {T}
    _tah_geometry(mesh)
    if coordinates === :logical
        position = _tah_material_embed(mesh, point)
    elseif coordinates === :cartesian
        position = map(x -> _tah_exact_cartesian_component(T, x), point)
    else
        throw(ArgumentError("annular material coordinates must be :cartesian or :logical"))
    end
    return _tah_material_phase(mesh, position)
end

function _tah_material_cic_axis(nodes, x, period, periodic)
    Q = _exact_rational
    n = length(nodes)
    i = searchsortedlast(nodes, x)
    if i == n && !periodic
        return (; nodes = (n - 1, n), weights = (zero(_CompositeQ), one(_CompositeQ)))
    end
    j, upper = i == n ? (1, period) : (i + 1, nodes[i+1])
    lo, hi = Q(nodes[i]), Q(upper)
    lo <= Q(x) < hi || throw(ArgumentError("annular material CIC axis is unresolved"))
    f = (Q(x) - lo) / (hi - lo)
    return (; nodes = (i, j), weights = (1 - f, f))
end

_tah_material_cic(mesh, logical) =
    ntuple(d -> _tah_material_cic_axis(mesh.op.coordinates[d], logical[d], mesh.L[d], d != 1), 3)

"""
    toroidal_annulus_material_stencil(mesh, phase)

Return the exact complementary CIC axis weights and one-based indices
for the material phase's logical view. The physical outer node is closed
and both angular axes wrap across their stored periodic seam. The same
weights can be used for deposit and gather.
"""
function toroidal_annulus_material_stencil(
    mesh::ToroidalAnnulusGrid{T},
    phase::ToroidalAnnulusMaterialPhase{T},
) where {T}
    _tah_geometry(mesh)
    _tah_material_validate(mesh, phase)
    return _tah_material_cic(mesh, phase.logical)
end
