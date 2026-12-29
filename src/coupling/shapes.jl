# deposit.jl — particle ⇄ grid coupling on the collocated periodic mesh.
#
# Deposition and gathering share ONE shape function (`_stencil1d`), so they are
# exact transposes of each other (the deposit/gather adjoint identity holds to
# roundoff). Grid nodes sit at (i−1)·dx, i=1..n, periodic; the FourierGrid
# supplies n and dx (no FFT needed here, just the mesh geometry).

"Tensor-product particle shapes. Touched nodes per axis: NGP 1, CIC 2, TSC 3, PCS 4."
abstract type ShapeFunction end
struct NGP <: ShapeFunction end
struct CIC <: ShapeFunction end
struct TSC <: ShapeFunction end

"""
    PCS()

Piecewise cubic spline particle shape with four nodes per axis. The
tensor-product stencil is centered at the particle, from one node before
the lower cell anchor to two nodes after it. Short periodic axes retain
each wrapped contribution. Open Hall folds the normal stencil at the walls.
"""
struct PCS <: ShapeFunction end

"""
    YeeTriangularCloud(half_width)

Finite physical-width triangular charge cloud for the closed 1D Yee
charge/current/voltage operators, [`yee_longitudinal_field`](@ref), and the
compatible-periodic CPU [`ImplicitYeeEMPICStepper`](@ref).
[`AdaptiveCompositeElectrostaticPIC`](@ref) uses one such cloud per axis in
grounded or all-axis periodic 2D/3D tensor coupling. The positive finite
Float32/Float64 half-width is retained without conversion to grid precision.
Hold it fixed under mesh refinement. Closed-wall coupling retains particle-bound
endpoint tails. Compatible Yee and adaptive periodic models have distinct
periodization policies: adaptive Q1 coupling sums arbitrary-width image bands.
See `docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md` and
`docs/PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md` for the adaptive contracts.
This shape is separate from the default point/CIC model and is not supported by
the collocated periodic deposit/gather or device APIs. See the bounded-particle
and compatible-periodic model contracts for their distinct admitted domains.
"""
struct YeeTriangularCloud{T<:Union{Float32,Float64}}
    half_width::T
    function YeeTriangularCloud(a::T) where {T<:Union{Float32,Float64}}
        isfinite(a) && _exact_rational(a) > 0 ||
            throw(ArgumentError("Yee cloud half-width must be finite and positive"))
        return new{T}(a)
    end
end

# Exact primitive R and cumulative P of the triangular density. Every cloud
# operator uses this same cumulative A and derivative g, in physical geometry.
@inline function _yee_cloud_primitives(t, a)
    if t <= -a
        return zero(t), zero(t)
    elseif t <= 0
        r = (t + a)^2 / (2a^2)
        return r * (t + a) / 3, r
    elseif t < a
        r = (a - t)^2 / (2a^2)
        return t + r * (a - t) / 3, one(t) - r
    end
    return t, one(t)
end

# A comparison of two fractions multiplies them crosswise. The sign of one needs no product.
@inline _is_positive(x) = x > zero(x)
@inline _is_positive(x::Rational) = !signbit(x) && !iszero(x)

# Cumulative R only. Charge and current deposition discard the derivative P;
# keeping it out avoids an entire rational branch and allocation per endpoint.
@inline function _yee_cloud_R(t, a, twoa2)
    above = t + a
    _is_positive(above) || return zero(t)
    _is_positive(t) || return above * above / twoa2 * above / 3
    below = a - t
    _is_positive(below) || return t
    return t + below * below / twoa2 * below / 3
end

# Cumulative derivative P only, used by the stationary work-adjoint gather.
@inline function _yee_cloud_P(t, a, twoa2)
    above = t + a
    _is_positive(above) || return zero(t)
    _is_positive(t) || return above * above / twoa2
    below = a - t
    return _is_positive(below) ? one(t) - below * below / twoa2 : one(t)
end

@inline function _yee_cloud_edge(x, lower, h, a)
    left = _yee_cloud_primitives(x - lower, a)
    right = _yee_cloud_primitives(x - lower - h, a)
    return (left[1] - right[1]) / h, (left[2] - right[2]) / h
end

# One further primitive U'=R supplies exact nodal path averages. Existing
# A/g keep their original arithmetic; inputs here are original rationals.
@inline _yee_cloud_path_primitive(t, a) = _yee_cloud_path_primitive(t, a, 24a^2)
@inline function _yee_cloud_path_primitive(t, a, denom)
    if t <= -a
        return zero(t)
    elseif t <= 0
        return (t + a)^4 / denom
    elseif t < a
        return ((t + a)^4 - 2 * t^4) / denom
    end
    # Beyond the cloud, the three fourth powers cancel exactly to t²/2 + a²/12.
    return t^2 / 2 + denom / 288
end
@inline function _yee_cloud_integrated_edge(x, lower, h, a)
    return (_yee_cloud_path_primitive(x - lower, a) - _yee_cloud_path_primitive(x - lower - h, a)) /
           h
end

# Outside this exact span both endpoint cumulatives equal the same saturated
# constant and their derivatives vanish. Clip before Int conversion: widths can
# exceed the domain, while positive a keeps the first retained edge below n.
@inline function _yee_cloud_edge_span(x, y, h, a, n)
    lower = max(zero(h), min(x, y) - a)
    upper = min(n * h, max(x, y) + a)
    return floor(Int, lower / h):min(n - 1, floor(Int, upper / h))
end

@inline width(::NGP) = 1
@inline width(::CIC) = 2
@inline width(::TSC) = 3
@inline width(::PCS) = 4

@inline _periodic_cell_position(x, L, dx) = mod(x, L) / dx

# Explicit geometry policy shared by exact deposition and vector gather.
@inline _stencil_node_index(st, n, o, ::Val{:periodic}) =
    ntuple(d -> _wrapped_cell(st[d][1] + o[d] - 1, n[d]), length(n))
@inline _stencil_node_index(st, n, o, ::Val{:fold_x}) = ntuple(
    d -> d == 1 ? clamp(st[d][1] + o[d], 1, n[d]) : _wrapped_cell(st[d][1] + o[d] - 1, n[d]),
    length(n),
)

Base.@propagate_inbounds @inline function _particle_cell_position(
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    d::Int,
    p::Int,
) where {D,T}
    x = ps.x[d][p]
    isfinite(x) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
    return _periodic_cell_position(x, g.L[d], g.dx[d])
end

Base.@propagate_inbounds @inline _particle_stencil(shape, ps, g, d, p) =
    _stencil1d(shape, _particle_cell_position(ps, g, d, p))

# Adding a small negative periodic remainder to the full width can
# erase the entire outside weight. Keep a signed distance to node n
# instead, including the rounding in L/n. An exact translation keeps
# the same arithmetic as its primary image.
@inline function _periodic_spline_stencil(shape, x::T, L::T, h::T, n::Int) where {T}
    z = 0 <= x < L ? x : rem(x, L)
    iszero(z) && return _stencil1d(shape, zero(T))
    z > 0 && return _stencil1d(shape, z / h)
    primary, tail = _eft_fast_two_sum(L, z)
    iszero(tail) && return _stencil1d(shape, primary / h)
    origin = T(fma(-Float64(n), Float64(h), Float64(L)))
    r = (origin + z) / h
    base, weights = _stencil1d(shape, abs(r))
    r < 0 && return n + 1 - base - length(weights), reverse(weights)
    return base, weights
end

Base.@propagate_inbounds @inline function _particle_stencil(
    shape::Union{CIC,TSC,PCS},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    d::Int,
    p::Int,
) where {D,T<:Union{Float32,Float64}}
    x = ps.x[d][p]
    isfinite(x) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
    return _periodic_spline_stencil(shape, x, g.L[d], g.dx[d], g.n[d])
end

# At a false half tie the exact gap may be smaller than the least
# subnormal. With nearest rounding its negative sign still survives.
@inline function _ngp_primary_node(x, h)
    s = x / h
    # Above 2^23 a Float32 quotient has no fractional bit, and
    # above 2^24 even the nearest integer may be unrepresentable.
    if s isa Float32 && s >= 0x1p23
        return _ngp_primary_node(Float64(x), Float64(h))
    elseif s >= 0x1p52
        return floor(Int, _exact_rational(x) / _exact_rational(h) + 1 // 2)
    end
    a = floor(s)
    r = s - a
    up = if r == oftype(r, 0.5)
        !signbit(fma(-(Float64(a) + 0.5), Float64(h), Float64(x)))
    else
        r > oftype(r, 0.5)
    end
    return Int(a) + Int(up)
end

@inline function _ngp_periodic_node(x, L, h)
    z = 0 <= x < L ? x : rem(x, L)
    z >= 0 && return _ngp_primary_node(z, h)
    # L + rem(x,L) may itself round to the wrong side. Keep the
    # remainder until comparison with the represented physical knot.
    u, v = _eft_two_sum(Float64(L), Float64(z))
    iszero(v) && return _ngp_primary_node(u, Float64(h))
    a = floor(u / Float64(h))
    gap = fma(-(a + 0.5), Float64(h), u)
    if a >= 0x1p52 || gap == -v
        Q = _exact_rational
        return floor(Int, (Q(L) + Q(z)) / Q(h) + 1 // 2)
    end
    return Int(a) + Int(gap > -v)
end

Base.@propagate_inbounds @inline function _particle_stencil(
    ::NGP,
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    d::Int,
    p::Int,
) where {D,T<:Union{Float32,Float64}}
    x = ps.x[d][p]
    isfinite(x) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
    return _ngp_periodic_node(x, g.L[d], g.dx[d]), (one(T),)
end

function _validate_particle_positions(ps::ParticleSet{D}) where {D}
    _check_particle_storage_axes(ps)
    @inbounds for p in eachindex(ps.weight), d = 1:D
        isfinite(ps.x[d][p]) || throw(ArgumentError("particle position x[$d][$p] must be finite"))
    end
    return nothing
end

# 1-D stencil at fractional cell position s: returns (base, weights), where the
# touched nodes are base, base+1, … (0-based, to be wrapped mod n). Weights sum
# to 1 (partition of unity) for every s.
# Round before integer conversion so CPU and device stencils share the same
# upward-tie policy without rounding a just-below-half coordinate onto the tie.
@inline _ngp_node(s) = round(s, RoundNearestTiesUp)

@inline function _stencil1d(::NGP, s::T) where {T}
    c = Int(_ngp_node(s))
    return (c, (one(T),))
end
@inline function _cic_weights(
    s::T,
    integer_base::Integer,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    f = _scalar_sub(ops, s, integer_base)
    return (_scalar_sub(ops, one(T), f), f)
end
@inline function _stencil1d(::CIC, s::T) where {T}
    i0 = floor(Int, s)
    return (i0, _cic_weights(s, i0))
end

@inline _tsc_square(::_DefaultScalarOps, value) = value^2
@inline _tsc_square(ops::_ScalarOps, value) = _scalar_mul(ops, value, value)

@inline function _tsc_weights(
    s::T,
    integer_center::Integer,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    δ = _scalar_sub(ops, s, integer_center)
    half = T(0.5)
    left = _scalar_sub(ops, half, δ)
    right = _scalar_add(ops, half, δ)
    return (
        _scalar_mul(ops, half, _tsc_square(ops, left)),
        _scalar_sub(ops, T(0.75), _tsc_square(ops, δ)),
        _scalar_mul(ops, half, _tsc_square(ops, right)),
    )
end

# Half the mean square of a linear face weight along a straight chart leg.
@inline function _tsc_half_mean_square(a::T, b::T, ops::_ScalarOps) where {T}
    end_squares = _scalar_add(ops, _tsc_square(ops, a), _tsc_square(ops, b))
    total = _scalar_add(ops, end_squares, _scalar_mul(ops, a, b))
    return _scalar_div(ops, total, T(6))
end

@inline function _tsc_chart_average(
    opening::NTuple{2,T},
    closing::NTuple{2,T},
    ops::_ScalarOps,
) where {T}
    left = _tsc_half_mean_square(opening[1], closing[1], ops)
    right = _tsc_half_mean_square(opening[2], closing[2], ops)
    center = _scalar_sub(ops, one(T), _scalar_add(ops, left, right))
    return left, center, right
end

@inline function _stencil1d(::TSC, s::T) where {T}
    c = round(Int, s)
    return (c - 1, _tsc_weights(s, c))
end

# Direct cubic B-spline tails avoid cancellation near the knots.
@inline _pcs_inner(x::T) where {T} = (T(4) - x^2 * (T(6) - T(3) * x)) / T(6)

@inline function _stencil1d(::PCS, s::T) where {T}
    anchor = floor(Int, s)
    f = s - anchor
    r = one(T) - f
    return (anchor - 1, (r^3 / T(6), _pcs_inner(f), _pcs_inner(r), f^3 / T(6)))
end

# Bounded CIC uses the closed physical interval [0,L]. Its exact coordinate is
# N*x/L, independently of the rounded stored dx used by the Maxwell field rows.
# These endpoint shapes do not select a particle force or trajectory.
@inline function _yee_cic_fraction(terms::Tuple, denominator::Float64)
    value = 0.0
    for term in _eft_expansion(terms)
        value += term
    end
    error = _eft_abs_sum_bound((terms..., -value))
    iszero(value) && iszero(error) && return 0.0, true
    threshold = max(0.0, prevfloat(0x1p-53 * abs(value)))
    value > error && (iszero(error) || error <= threshold) || return 0.0, false
    fraction = value / denominator
    return fraction, floatmin(Float64) <= fraction <= 1.0
end

# Validation admits IEEE coordinates even when a collection or vector load is
# abstractly typed. Express that scalar domain before conversion/scaling.
@inline function _yee_cic_stencil(x::Union{Float32,Float64}, g::YeeGrid{1}, ::Val{false})
    n, length = g.n[1], Float64(g.L[1])
    iszero(x) && return 0, (1.0, 0.0), true
    x == g.L[1] && return n - 1, (0.0, 1.0), true
    n <= 0x1p53 || return 0, (0.0, 0.0), false
    scale = exponent(length)
    normalized_length = ldexp(length, -scale)
    normalized_x = ldexp(Float64(x), -scale)
    ldexp(normalized_x, scale) == x || return 0, (0.0, 0.0), false
    product, product_error = _eft_two_product(normalized_x, Float64(n))
    # Two 53-bit factors have at most 106 bits. At this floor their last
    # possible product/residual bit is normal, so the FMA product is exact.
    product >= 0x1p-916 || return 0, (0.0, 0.0), false
    cell, _ = _stencil1d(CIC(), product / normalized_length)
    0 <= cell <= n || return 0, (0.0, 0.0), false
    cell == n && (cell -= 1)
    lower, lower_error = _eft_two_product(Float64(cell), normalized_length)
    upper, upper_error = _eft_two_product(Float64(cell + 1), normalized_length)
    right, right_ok =
        _yee_cic_fraction((product, product_error, -lower, -lower_error), normalized_length)
    left, left_ok =
        _yee_cic_fraction((upper, upper_error, -product, -product_error), normalized_length)
    return cell, (left, right), left_ok && right_ok
end

@inline function _yee_cic_stencil(x::Union{Float32,Float64}, g::YeeGrid{1}, ::Val{true})
    n = g.n[1]
    s = _exact_rational(n) * _exact_rational(x) / _exact_rational(g.L[1])
    if s == n
        return n - 1, (zero(s), one(s)), true
    end
    cell, weights = _stencil1d(CIC(), s)
    return cell, weights, true
end

@inline function _yee_cic_displacement(a, b, g::YeeGrid{1}, ::Val{false})
    scale = exponent(Float64(g.L[1]))
    difference = Float64(b) - Float64(a)
    normalized = ldexp(difference, -scale)
    ldexp(normalized, scale) == difference || return 0.0, false
    product = normalized * Float64(g.n[1])
    coefficient = product / ldexp(Float64(g.L[1]), -scale)
    return coefficient, isfinite(coefficient) && floatmin(Float64) <= coefficient <= 1.0
end

@inline function _yee_cic_displacement(a, b, g::YeeGrid{1}, ::Val{true})
    value =
        _exact_rational(g.n[1]) * (_exact_rational(b) - _exact_rational(a)) /
        _exact_rational(g.L[1])
    return value, true
end

# Nonnegative normalized cell overlaps for an ordered path a <= b. Interior
# crossed cells have weight one; the two returned weights own its endpoint
# cells. When both endpoints share a cell, only the first weight is used.
@inline function _yee_cic_path_stencil(a, b, g::YeeGrid{1}, exact)
    lower, left, lower_ok = _yee_cic_stencil(a, g, exact)
    upper, right, upper_ok = _yee_cic_stencil(b, g, exact)
    lower_ok && upper_ok || return lower, upper, (zero(left[1]), zero(right[2])), false
    if lower == upper
        displacement, admitted = _yee_cic_displacement(a, b, g, exact)
        return lower, upper, (displacement, zero(displacement)), admitted
    end
    return lower, upper, (left[1], right[2]), true
end
