# Residual arithmetic for the one canonical relativistic Boris expression.
# This private payload is used only by that expression and the double-double
# replay of the nonrelativistic one, in nearest/gradual IEEE arithmetic. It
# reuses the existing priming residual owners.
struct _RelBorisBound <: Number
    center::_DoubleFloat64
    radius::Float64
end

@inline _rel_boris_ball(a::_RelBorisBound) = (a.center, a.radius)
@inline _rel_boris_dd(x) = _RelBorisBound(_rel_prime_word(x), 0.0)
@inline _rel_boris_dd_ball(a::_RelPrimeBall) = _RelBorisBound(a[1], a[2])
@inline _rel_boris_valid(a) = _rel_prime_ball_valid(_rel_boris_ball(a))
@inline _rel_boris_zero(a) = iszero(a.radius) && all(iszero, _rel_boris_ball(a)[1])
@inline _rel_boris_upper(a) = _eft_add_upper(_rel_prime_abs_upper(_rel_boris_ball(a)[1]), a.radius)
@inline _rel_boris_lower(a) =
    max(0.0, prevfloat(_rel_prime_abs_lower(_rel_boris_ball(a)[1]) - a.radius))

Base.one(::Type{_RelBorisBound}) = _rel_boris_dd(1)

@inline Base.:+(a::_RelBorisBound, b::_RelBorisBound) =
    _rel_boris_dd_ball(_rel_prime_ball_add(_rel_boris_ball(a), _rel_boris_ball(b)))
@inline Base.:-(a::_RelBorisBound) = _rel_boris_dd_ball(_rel_prime_ball_negate(_rel_boris_ball(a)))
@inline Base.:-(a::_RelBorisBound, b::_RelBorisBound) = a + (-b)
@inline function Base.:*(a::_RelBorisBound, b::_RelBorisBound)
    (_rel_boris_zero(a) || _rel_boris_zero(b)) && return _rel_boris_dd(0)
    return _rel_boris_dd_ball(_rel_prime_ball_mul(_rel_boris_ball(a), _rel_boris_ball(b)))
end
@inline function Base.:/(a::_RelBorisBound, b::_RelBorisBound)
    _rel_boris_lower(b) > 0 && _rel_boris_zero(a) && return _rel_boris_dd(0)
    return _rel_boris_dd_ball(_rel_prime_ball_div(_rel_boris_ball(a), _rel_boris_ball(b)))
end
@inline Base.sqrt(a::_RelBorisBound) =
    _rel_boris_zero(a) ? _rel_boris_dd(0) :
    _rel_boris_dd_ball(_rel_prime_ball_sqrt(_rel_boris_ball(a)))

for operation in (:+, :-, :*, :/)
    @eval begin
        @inline Base.$operation(a::_RelBorisBound, b::Integer) = $operation(a, _rel_boris_dd(b))
        @inline Base.$operation(a::Integer, b::_RelBorisBound) = $operation(_rel_boris_dd(a), b)
    end
end

@inline _rel_boris_factor(factor::_BorisSpeciesFactors) =
    _rel_boris_dd(factor.q) / _rel_boris_dd(factor.m)
@inline _rel_boris_factor(factor::Number) = _rel_boris_dd(factor)

@inline function _rel_boris_distance(a, x)
    isfinite(x) || return Inf
    delta = _rel_prime_ball_sub(_rel_boris_ball(a), _rel_prime_ball(x))
    return _eft_add_upper(_rel_prime_abs_upper(delta[1]), delta[2])
end

@inline function _rel_boris_norm(a)
    squared = a[1] * a[1] + a[2] * a[2] + a[3] * a[3]
    return sqrt(squared)
end

@inline function _rel_boris_scale_lower(values, initial, parts)
    electric = (parts[2], parts[3], parts[4])
    gamma = _rel_boris_upper(parts[11])
    isfinite(gamma) && gamma > 0 || return 0.0
    output_lower = _rel_boris_lower(_rel_boris_norm(values))
    initial_lower = _rel_boris_lower(_rel_boris_norm(initial))
    electric_lower = _rel_boris_lower(_rel_boris_norm(electric))
    lower = max(initial_lower, electric_lower)
    divided = iszero(lower) ? 0.0 : max(0.0, prevfloat(lower / gamma))
    return max(output_lower, divided)
end

# Whether each enclosed value is within four ulps of the result at the scale `lower`. A
# value without a bound has an infinite distance.
@inline function _rel_boris_accuracy_ok(out::NTuple{3,T}, values, lower) where {T}
    e = iszero(lower) ? exponent(floatmin(T)) : max(exponent(lower), exponent(floatmin(T)))
    tolerance = ldexp(1.0, e - precision(T) + 3)
    return all(1:3) do i
        error = _rel_boris_distance(values[i], out[i])
        isfinite(error) &&
            error <= tolerance &&
            _boris_upper_add(abs(Float64(out[i])), error) <= Float64(floatmax(T))
    end
end

# First-order certificate at the momentum scale P = max(norm(γv), norm(hE)) over
# the final Lorentz factor. When γv and hE nearly cancel, P/(cγ) multiplies the
# relative error of γ. Its limit keeps the neglected terms inside the margin of
# `_first_order_within`, as does the limit on the error of the initial factor.
@inline _boris_rel_first_order_accurate(ginit, v, E, B, factor, dt, c) = false
@inline function _boris_rel_first_order_accurate(
    ginit::T,
    v::NTuple{3,T},
    E::NTuple{3,T},
    B::NTuple{3,T},
    factor,
    dt::T,
    c::T,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return false
    _first_order_at_rest(v, E, factor, dt) && return true
    qm, normal = _first_order_factor(factor)
    c * c >= floatmin(T) / eps(T) || return false
    words, resolved = _lorentz_factor_words(v, c)
    resolved || return false
    gamma = _BorisFirstOrder{T}(ginit, T((words[1] - Float64(ginit)) + words[2]))
    abs(gamma.error) <= 32 * eps(T) * ginit || return false
    initial = map(x -> gamma * _first_order(x), v)
    C = _first_order(c)
    out, parts = _boris_rel_momentum(
        initial...,
        map(_first_order, (E..., B...))...,
        qm,
        _first_order(dt),
        C * C,
    )
    h, kx, ky, kz, gm, _, _, _, t2, _, gf = map(x -> x.value, parts)
    momentum = max(_boris_norm_lower(map(x -> x.value, initial)), _boris_norm_lower((kx, ky, kz)))
    steady = _first_order_half_step(h, normal, factor, dt)
    (steady & (t2 <= one(T)) & (momentum <= 16 * abs(c) * min(gm, gf))) || return false
    speed = _boris_norm_lower(map(x -> x.value, out))
    return _first_order_within(out, max(speed, momentum / gf))
end

# This is a bounded, residual-certified repair; the inherited extreme replay
# remains separate. Each value has an enclosure, not an assumed DD error bound.
@noinline function _boris_rel_dd_attempt(out::NTuple{3,T}, v, E, B, factor, dt::T, c::T) where {T}
    _boris_accuracy_mode() || return out, false
    iszero(c) && return out, false
    all(_rel_prime_dd_operand, (v..., E..., B..., _boris_factor_operands(factor)..., dt, c)) ||
        return out, false
    gamma = _rel_prime_gamma_ball(v, c)
    _rel_prime_ball_valid(gamma) || return out, false
    G = _rel_boris_dd_ball(gamma)
    initial = map(x -> G * _rel_boris_dd(x), v)
    fields = map(_rel_boris_dd, (E..., B...))
    coefficient = _rel_boris_factor(factor)
    C = _rel_boris_dd(c)
    values, parts =
        _boris_rel_momentum(initial..., fields..., coefficient, _rel_boris_dd(dt), C * C)
    all(_rel_boris_valid, (initial..., values..., parts...)) || return out, false
    lower = _rel_boris_scale_lower(values, initial, parts)
    _supported_relativistic_output(out, c) &&
        _rel_boris_accuracy_ok(out, values, lower) &&
        return out, true
    candidate = map(x -> T(x.center[1] + x.center[2]), values)
    return candidate,
    _supported_relativistic_output(candidate, c) &&
    _rel_boris_accuracy_ok(candidate, values, lower)
end
