# kinematics_range.jl — normwise range repair shared by the particle kinematics.
#
# Contract (docs/PARTICLE_KINEMATICS_RANGE_PLAN.md):
# - Ordinary inputs keep the native operation order, so results are bitwise
#   those of the plain formulas.
# - A cheap guard over the native intermediates flags intermediate overflow or
#   underflow. Flagged Float16/Float32/Float64 expressions use wider or exact
#   arithmetic; drift and Euler overflow classification is exact. Other types keep
#   native semantics, and non-finite inputs keep IEEE propagation.
# - Accuracy is a few ulps of the operation scale (|v|, |h E| for kicks and
#   |x| + |dt v| for drifts). Componentwise accuracy of a nearly cancelling
#   component is not certified.
# - A wide result that does not fit T is returned as ±Inf for the caller's
#   finiteness policy; leapfrog priming instead raises an ArgumentError.

const _RangeGuardedFloat = Union{Float16,Float32,Float64}

# A full-time EM RHS keeps the complete scaled increment, not a rounded rate
# or a finite Boris momentum map. The caller admits each materialized output.
function _em_lorentz_scaled_parts(
    v::NTuple{3,T},
    E::NTuple{3,T},
    B::NTuple{3,T},
    factor,
    H::Rational{BigInt},
    c::T,
    ::Val{rel};
    radiation = nothing,
) where {T<:Union{Float32,Float64},rel}
    all(isfinite, (v..., E..., B..., _boris_factor_operands(factor)..., c)) &&
        c > 0 &&
        H > 0 &&
        denominator(H) > 0 || throw(
        ArgumentError("full-time Lorentz operands must be finite with positive c and interval"),
    )
    factor isa _BorisSpeciesFactors &&
        !_stored_positive(factor.m) &&
        throw(ArgumentError("full-time Lorentz mass must be positive"))
    rel &&
        !_supported_relativistic_output(v, c) &&
        throw(ArgumentError("full-time Lorentz input is outside the supported velocity domain"))
    Q = _exact_rational
    V, A, M = map(x -> map(Q, x), (v, E, B))
    coefficient = H * _boris_exact_factor(factor)
    _, parts = _euler_kick_parts(V..., A..., M..., coefficient, Val(:predict))
    increment = (parts[4], parts[5], parts[6])
    if rel
        gap = _exact_lorentz_gap(v..., c)
        gap > 0 || throw(ArgumentError("full-time Lorentz input has a nonpositive exact gap"))
        c2 = Q(c)^2
        parallel = coefficient * sum(i -> V[i] * A[i], 1:3) / c2
        if radiation !== nothing
            isfinite(radiation) && radiation >= 0 || throw(
                ArgumentError("full-time radiation coefficient must be finite and nonnegative"),
            )
            chi2 = iszero(radiation) ? zero(gap) : _radiation_exact_invariant(V, A, M, c2)
            chi2 >= 0 ||
                throw(ArgumentError("full-time exact radiation invariant must be nonnegative"))
            drag = H * Q(radiation) * chi2
            # Dividing the radial momentum derivative by gamma^3 supplies the
            # same sqrt(gap) factor as the Lorentz packet's final rounding.
            adjusted = ntuple(i -> increment[i] - (parallel + drag) * V[i], 3)
            momentum_scale = drag / gap
            return (
                packet = (coefficient = adjusted, gap = gap),
                transfer = (
                    energy = momentum_scale * sum(abs2, V),
                    momentum = map(v -> momentum_scale * v, V),
                ),
            )
        end
        adjusted = ntuple(i -> increment[i] - parallel * V[i], 3)
        return (coefficient = adjusted, gap = gap)
    end
    radiation === nothing ||
        throw(ArgumentError("full-time radiation requires relativistic motion"))
    return (coefficient = increment, gap = one(Rational{BigInt}))
end

function _em_lorentz_pair_output(
    v0::NTuple{3,T},
    p0,
    p1,
    c::T,
    ::Val{rel},
) where {T<:Union{Float32,Float64},rel}
    Q = _exact_rational
    packets = p1 === nothing ? (p0,) : (p0, p1)
    weight = p1 === nothing ? one(Rational{BigInt}) : BigInt(1) // BigInt(2)
    for packet in packets
        packet isa NamedTuple &&
            keys(packet) == (:coefficient, :gap) &&
            packet.coefficient isa NTuple{3,Rational{BigInt}} &&
            packet.gap isa Rational{BigInt} &&
            all(x -> denominator(x) > 0, (packet.coefficient..., packet.gap)) &&
            (rel ? 0 < packet.gap <= 1 : packet.gap == 1) ||
            throw(ArgumentError("full-time Lorentz increment layout differs"))
    end
    return ntuple(3) do component
        origin = Q(v0[component])
        if !rel
            increment = weight * sum(p -> p.coefficient[component], packets)
            iszero(increment) ? v0[component] : _kinematics_round(T, origin + increment)
        else
            rational = origin
            radicands, coefficients = Rational{BigInt}[], Rational{BigInt}[]
            for packet in packets
                rational += _combine_relativistic_radical!(
                    radicands,
                    coefficients,
                    packet.gap,
                    weight * packet.coefficient[component],
                )
            end
            rational == origin && all(iszero, coefficients) ? v0[component] :
            _finish_relativistic_energy(T, rational, radicands, coefficients)
        end
    end
end

# The single rounding back to T: an IEEE conversion or a correctly rounded
# exact conversion, including subnormal results and overflow to ±Inf.
@inline _kinematics_round(::Type{T}, x::AbstractFloat) where {T} = T(x)
_kinematics_round(::Type{T}, x::Rational{BigInt}) where {T} = _from_exact(T, x)
_kinematics_round(::Type{T}, x::BigFloat) where {T} = _from_exact(T, _exact_rational(x))

# A finite product that is normal, or an exact zero produced by a zero factor.
# An underflowed product of nonzero factors would silently drop a kick.
@inline _kinematics_product_in_range(p::T, a::T, b::T) where {T} =
    isfinite(p) & ((abs(p) >= floatmin(T)) | (iszero(p) & (iszero(a) | iszero(b))))

# Relativistic expressions contain square roots, so their flagged evaluations
# use 256-bit BigFloat. The setprecision/setrounding do-block scopes are
# task-local on the supported Julia versions (ScopedValue based, checked on
# 1.12.7 and 1.13.3); the global MPFR state is never changed. Only arithmetic
# and sqrt are used, which do not touch MPFR's shared constant caches.
const _KINEMATICS_BIGFLOAT_BITS = 256
_kinematics_bigfloat(f) =
    setprecision(BigFloat, _KINEMATICS_BIGFLOAT_BITS) do
        setrounding(f, BigFloat, RoundNearest)
    end

# A rounded gap 1 - β² is well conditioned when β² <= 1/2: the gap
# is at least 1/2, so errors in the positive norm sum are not magnified by
# cancellation. Faster particles resolve a scaled gap or retain exact-gap replay.
@inline _lorentz_gap_in_range(β2) = β2 <= oftype(β2, 0.5)

# The historical Lorentz factor is retained when its subtraction is well
# conditioned. Faster IEEE particles first resolve the scaled gap with the
# shared error-free/double-word arithmetic; an unresolved gap retains the
# existing exact-gap replay. The flag belongs to the factor, not the input
# speed, so a corrected factor may pass the ordinary momentum range guard.
@inline _native_lorentz_factor(β2) = one(β2) / sqrt(one(β2) - β2)

@inline function _conditioned_lorentz_factor(v::NTuple{3,T}, c::T, β2::T) where {T}
    native = _native_lorentz_factor(β2)
    (!(T <: _RangeGuardedFloat) || _lorentz_gap_in_range(β2)) && return native, true
    return _scaled_lorentz_factor(native, v, c)
end

@inline function _lorentz_gap_words(v::NTuple{3,T}, c::T) where {T}
    cf = abs(Float64(c))
    kc = exponent(cf)
    ĉ = ldexp(cf, -kc)
    v̂ = map(x -> ldexp(Float64(x), -kc), v)
    all(isfinite, v̂) || return ĉ, (0.0, 0.0), ntuple(_ -> 0.0, 8)
    c2 = _eft_two_product(ĉ, ĉ)
    p1 = _eft_two_product(v̂[1], v̂[1])
    p2 = _eft_two_product(v̂[2], v̂[2])
    p3 = _eft_two_product(v̂[3], v̂[3])
    squares = (c2[2], c2[1], -p1[2], -p1[1], -p2[2], -p2[1], -p3[2], -p3[1])
    return ĉ, _eft_sum_dd(squares), squares
end

@inline function _lorentz_factor_words(v::NTuple{3,T}, c::T) where {T}
    ĉ, gap, _ = _lorentz_gap_words(v, c)
    # At most a few minimum-subnormal quanta can be lost by scaled products
    # and their low parts. Above 2^-900 this is far below double-word relative
    # precision; sqrt corrections down to roughly 2^-1006 remain normal and
    # gamma is below roughly 2^450. Reject unresolved gaps instead of clipping.
    gap[1] >= 0x1p-900 || return (0.0, 0.0), false
    gamma = _dd_div((ĉ, 0.0), _dd_sqrt(gap))
    return gamma, all(isfinite, gamma)
end

@noinline function _scaled_lorentz_factor(native::T, v::NTuple{3,T}, c::T) where {T}
    words, resolved = _lorentz_factor_words(v, c)
    resolved || return native, false
    gamma = T(words[1] + words[2])
    return gamma, isfinite(gamma)
end

# 1 - |v|²/c² from the stored operands. The rounded test β² < 1 accepts speeds
# within rounding of c, where any rounded gap can vanish or change sign.
function _exact_lorentz_gap(vx, vy, vz, c)
    Q = _exact_rational
    c2 = Q(c)^2
    return (c2 - (Q(vx)^2 + Q(vy)^2 + Q(vz)^2)) / c2
end

# The shared supported velocity domain. Keep the historical rounded-norm
# admission, resolving only its accepted near-boundary side from the original
# stored components. This deliberately does not admit rounded beta² >= 1.
# Division, squaring and two positive additions contribute at most five
# relative-rounding factors in normal IEEE arithmetic. The eight-epsilon band
# also covers tiny underflowed contributions; resolve it from the original
# components rather than a second rounded v/c tuple.
@noinline function _subluminal_velocity_exact(v, c)
    return sum(x -> _exact_rational(x)^2, v) < _exact_rational(c)^2
end

@inline function _subluminal_velocity_supported(v, c, beta2)
    valid = all(isfinite, v) && isfinite(beta2) && beta2 < one(c)
    if valid && c isa AbstractFloat && one(c) - beta2 <= oftype(c, 8) * eps(typeof(c))
        return _subluminal_velocity_exact(v, c)
    end
    return valid
end

@inline function _subluminal_velocity_parts(v, c)
    bx, by, bz = v[1] / c, v[2] / c, v[3] / c
    beta2 = bx * bx + by * by + bz * bz
    return beta2, _subluminal_velocity_supported(v, c, beta2)
end

@inline _supported_relativistic_output(v, c) =
    !(c isa AbstractFloat) || last(_subluminal_velocity_parts(v, c))

@inline function _publish_relativistic_velocity(out, c, context, operands, particle = 0)
    # Preserve the existing IEEE propagation policy for unsupported nonfinite
    # operands. Finite physical stages must publish in the supported domain.
    (!(c isa AbstractFloat) || !all(isfinite, operands)) && return out
    _supported_relativistic_output(out, c) || _throw_relativistic_output(context, particle)
    return out
end

@noinline function _throw_relativistic_output(context, particle)
    location = iszero(particle) ? context : "$context particle $particle"
    throw(
        ArgumentError(
            "$location: rounded output is outside the supported subluminal velocity domain",
        ),
    )
end

# ---------------------------------------------------------------- drift

@inline _particle_coordinate_native(x, v, dt, ops::_ScalarOps = _DefaultScalarOps()) =
    _scalar_add(ops, x, _scalar_mul(ops, dt, v))

"""
    _particle_coordinate(x, v, dt)

Particle drift `x + dt*v` (pass the stored `dt/2` for a midpoint) in the native
operation order. Finite native results inside half the maximum are certified
in range, as are finite results with a zero displacement factor. Other
finite-input cases use the same expression with exact rational
operands to classify nearest-even overflow. A valid finite native result keeps
its bits; a nonfinite native result is rounded from the exact expression once.
This also resolves cancellation at the overflow endpoint without an intermediate
wider-float rounding. Nonfinite inputs retain their native IEEE propagation.
"""
@inline function _particle_coordinate(x::T, v::T, dt::T) where {T}
    position = _particle_coordinate_native(x, v, dt)
    T <: _RangeGuardedFloat || return position
    # A finite zero-factor drift is exactly x in real arithmetic. Otherwise,
    # two rounded operations are in range inside half the maximum. Preserve
    # the native result, including its signed-zero bits, in either case.
    isfinite(position) &&
        (abs(position) <= floatmax(T) / 2 || iszero(v) || iszero(dt)) &&
        return position
    return _particle_coordinate_repair(position, x, v, dt)
end

@noinline function _particle_coordinate_repair(position::T, x::T, v::T, dt::T) where {T}
    (isfinite(x) & isfinite(v) & isfinite(dt)) || return position
    exact = _particle_coordinate_native(_exact_rational(x), _exact_rational(v), _exact_rational(dt))
    rounded = _kinematics_round(T, exact)
    return isfinite(position) && isfinite(rounded) ? position : rounded
end

# ---------------------------------------------------------------- Euler half-kicks

# Forward-Euler Lorentz half-kick u ∓ (h*qm)*(E + u×B) in the historical
# operation order: `:prime` backs a loaded velocity up a half step (leapfrog
# priming), `:predict` advances it (carried-E predictor). `hq` is the caller's
# loop-invariant product h*qm. Returns the result and the guarded intermediates.
@inline function _euler_kick_parts(
    ux::T,
    uy::T,
    uz::T,
    ex::T,
    ey::T,
    ez::T,
    bx::T,
    by::T,
    bz::T,
    hq::T,
    ::Val{mode},
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T,mode}
    ax = _scalar_add(ops, ex, _scalar_sub(ops, _scalar_mul(ops, uy, bz), _scalar_mul(ops, uz, by)))
    ay = _scalar_add(ops, ey, _scalar_sub(ops, _scalar_mul(ops, uz, bx), _scalar_mul(ops, ux, bz)))
    az = _scalar_add(ops, ez, _scalar_sub(ops, _scalar_mul(ops, ux, by), _scalar_mul(ops, uy, bx)))
    kx = _scalar_mul(ops, hq, ax)
    ky = _scalar_mul(ops, hq, ay)
    kz = _scalar_mul(ops, hq, az)
    out =
        mode === :prime ?
        (_scalar_sub(ops, ux, kx), _scalar_sub(ops, uy, ky), _scalar_sub(ops, uz, kz)) :
        (_scalar_add(ops, ux, kx), _scalar_add(ops, uy, ky), _scalar_add(ops, uz, kz))
    return out, (ax, ay, az, kx, ky, kz)
end

# With h*qm normal (or an exact zero from a zero factor) and no overflow, each
# underflowing product adds absolute error at most floatmin*eps/2, and the
# products inside E + u×B are amplified by |h*qm|. Their total stays below
# floatmin*eps*(1 + |h*qm|), which the scale threshold keeps under eps*S/256.
@inline function _euler_kick_in_range(out::NTuple{3,T}, parts, u, h::T, factor, hq::T) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    ax, ay, az, kx, ky, kz = parts
    S = max(abs(u[1]), abs(u[2]), abs(u[3]), abs(kx), abs(ky), abs(kz))
    return _euler_factor_in_range(factor, T) &
           _kinematics_product_in_range(hq, h, qm) &
           isfinite(ax) &
           isfinite(ay) &
           isfinite(az) &
           isfinite(out[1]) &
           isfinite(out[2]) &
           isfinite(out[3]) &
           (iszero(S) | (S >= floatmin(T) * T(256) * (one(T) + abs(hq))))
end

@inline function _euler_kick(u::NTuple{3,T}, e, b, h::T, factor, hq::T, ::Val{mode}) where {T,mode}
    out, parts = _euler_kick_parts(u..., e..., b..., hq, Val(mode))
    range = _euler_kick_in_range(out, parts, u, h, factor, hq)
    range && _euler_first_order_accurate(parts, u, e, b, h, factor, hq, Val(mode)) && return out
    range && _euler_accuracy_scalar(out, u, e, b, h, factor, hq) && return out
    return _euler_kick_repair(out, u, e, b, h, factor, Val(mode), range)
end

# Replay the canonical expression exactly. A wider intermediate alone cannot
# distinguish nearest-overflow ties from finite neighbors. Retain an admitted
# native result only within four ulps of the exact electric/magnetic term scale.
@noinline function _euler_kick_repair(
    out::NTuple{3,T},
    u,
    e,
    b,
    h::T,
    factor,
    ::Val{mode},
    retain_native::Bool = false,
) where {T,mode}
    all(isfinite, (u..., e..., b..., h)) || return out
    qm = _boris_native_factor(factor)
    (!(factor isa _BorisSpeciesFactors) && !isfinite(qm)) && return out
    U, E, B = map(x -> map(_exact_rational, x), (u, e, b))
    H = _exact_rational(h) * _boris_exact_factor(factor)
    exact, _ = _euler_kick_parts(U..., E..., B..., H, Val(mode))
    u2 = sum(abs2, U)
    scale2 = max(u2, H^2 * sum(abs2, E), H^2 * u2 * sum(abs2, B))
    if retain_native && _boris_exact_native_ok(out, exact, scale2)
        return out
    end
    kicked = map(x -> _kinematics_round(T, x), exact)
    mode === :prime &&
        !all(isfinite, kicked) &&
        throw(
            ArgumentError(
                "leapfrog priming: the half-step backed-up velocity exceeds the range of $T; rescale the units or reduce dt",
            ),
        )
    return kicked
end

# Electrostatic priming of one velocity component, v - (h*qm)*E, in the
# historical order. Joint range/accuracy admission uses the same bounds with
# zero magnetic field. Unresolved finite inputs use exact stored operands.
@inline function _es_prime_component(v::T, E::T, h::T, factor, hq::T) where {T}
    k = hq * E
    out = v - k
    T <: _RangeGuardedFloat || return out
    qm = _boris_native_factor(factor)
    S = max(abs(v), abs(k))
    range =
        _euler_factor_in_range(factor, T) &
        _kinematics_product_in_range(hq, h, qm) &
        isfinite(out) &
        (iszero(S) | (S >= floatmin(T) * T(256)))
    z = zero(T)
    range &&
        _euler_accuracy_scalar((out, z, z), (v, z, z), (E, z, z), (z, z, z), h, factor, hq) &&
        return out
    return _es_prime_component_repair(out, v, E, h, factor, range)
end

@noinline function _es_prime_component_repair(
    out::T,
    v::T,
    E::T,
    h::T,
    factor,
    retain_native::Bool = false,
) where {T}
    all(isfinite, (v, E, h)) || return out
    qm = _boris_native_factor(factor)
    (!(factor isa _BorisSpeciesFactors) && !isfinite(qm)) && return out
    V, electric = _exact_rational(v), _exact_rational(E)
    kick = (_exact_rational(h) * _boris_exact_factor(factor)) * electric
    exact = V - kick
    scale2 = max(V^2, kick^2)
    z = zero(T)
    qzero = zero(exact)
    if retain_native && _boris_exact_native_ok((out, z, z), (exact, qzero, qzero), scale2)
        return out
    end
    primed = _kinematics_round(T, exact)
    isfinite(primed) || throw(
        ArgumentError(
            "electrostatic priming: the half-step backed-up velocity exceeds the range of $T; rescale the units or reduce dt",
        ),
    )
    return primed
end

# ---------------------------------------------------------------- relativistic priming

# Guard for the momentum back-up u = γ0 v0 - h*qm*(E + v0×B) and v = u/γ(u).
# Underflowing products inside E + v0×B are amplified by |qm| and then |h|; the
# total stays below floatmin*eps*(1 + |h|)*(1 + |qm|), which the scale
# threshold keeps under eps*S/256 for S = max(|γ0 v0|, |h a|).
@inline function _rel_prime_in_range(
    out::NTuple{3,T},
    g,
    a,
    k,
    gm,
    h::T,
    factor,
    c2::T,
    gap_resolved::Bool,
) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    tiny = floatmin(T)
    S = max(abs(g[1]), abs(g[2]), abs(g[3]), abs(k[1]), abs(k[2]), abs(k[3]))
    βout = map(x -> x / sqrt(c2), out)
    publication_resolved = _lorentz_gap_in_range(sum(abs2, βout))
    return _euler_factor_in_range(factor, T) &
           gap_resolved &
           publication_resolved &
           isfinite(c2) &
           (c2 >= tiny) &
           isfinite(h) &
           ((abs(h) >= tiny) | iszero(h)) &
           isfinite(a[1]) &
           isfinite(a[2]) &
           isfinite(a[3]) &
           isfinite(gm) &
           isfinite(out[1]) &
           isfinite(out[2]) &
           isfinite(out[3]) &
           (iszero(S) | (S >= tiny * T(256) * (one(T) + abs(h)) * (one(T) + abs(qm))))
end

@inline _rel_prime_exact_coefficient(qm::Number) = true

# Wide evaluation of the same back-up. (|u|/c)² can exceed the range of the
# next IEEE format for extreme c, so every flagged type uses 256-bit BigFloat
# with the exact Lorentz gap and original species ratio. Planar callers pass
# exact zeros for absent components. The separately rounded output tuple may
# lie outside the supported velocity domain. Callers check publication.
@noinline function _rel_prime_repair(
    out::NTuple{3,T},
    v0,
    e,
    b,
    factor,
    h::T,
    c::T,
    exact_coefficient = nothing,
) where {T}
    all(isfinite, (v0..., e..., b..., _boris_factor_operands(factor)..., h, c)) || return out
    qm = _boris_native_factor(factor)
    # The existing DD enclosure certifies the supplied scalar coefficient.
    # A species may use it only for an exact quotient in the EFT's native
    # context; otherwise retain the rational ratio in BigFloat replay.
    exact_coefficient === nothing && (exact_coefficient = _rel_prime_exact_coefficient(factor))
    dd_mode = !(factor isa _BorisSpeciesFactors) || _boris_accuracy_mode()
    if T <: _RangeGuardedFloat && exact_coefficient && dd_mode
        candidate, resolved = _rel_prime_dd_attempt(out, v0, e, b, qm, h, c)
        resolved && return candidate
    end
    gap = _exact_lorentz_gap(v0..., c)
    gap > 0 || throw(ArgumentError("leapfrog priming: input velocity must satisfy |v| < c"))
    wide = _kinematics_bigfloat() do
        W = BigFloat
        g0 = inv(sqrt(W(gap)))
        vx, vy, vz = map(W, v0)
        ex, ey, ez = map(W, e)
        bx, by, bz = map(W, b)
        Qm = factor isa _BorisSpeciesFactors ? W(_boris_exact_factor(factor)) : W(qm)
        H = W(h)
        ax = Qm * (ex + (vy * bz - vz * by))
        ay = Qm * (ey + (vz * bx - vx * bz))
        az = Qm * (ez + (vx * by - vy * bx))
        umx = g0 * vx - H * ax
        umy = g0 * vy - H * ay
        umz = g0 * vz - H * az
        gm = sqrt(one(W) + (umx * umx + umy * umy + umz * umz) / W(c)^2)
        (umx / gm, umy / gm, umz / gm)
    end
    return map(x -> _kinematics_round(T, x), wide)
end

# ---------------------------------------------------------------- batch certificates

# Batch owners run one fused reduction over their inputs (no calls, no writes)
# and admit the whole batch to the native loop when a global bound proves that
# every particle passes its per-particle guard; that loop is the historical code
# and vectorizes. Otherwise the guarded loop runs on the untouched inputs and
# returns the same native value for every particle its guard admits.
@inline _batch_sample(a::AbstractVector, p, ::Type{T}) where {T} = T(@inbounds a[p])
@inline _batch_sample(a::Number, p, ::Type{T}) where {T} = T(a)
@inline _batch_nonzero_min(m, s) = min(m, ifelse(iszero(s), oftype(s, Inf), s))
@inline _abs3(a, b, c) = max(abs(a), abs(b), abs(c))

# Kernels selected by a certificate: Val(false) is the native expression.
@inline _kick_eval(::Val{false}, args...) = _boris_kick_native(args...)
@inline _kick_eval(::Val{true}, args...) = boris_kick(args...)
@inline _rel_kick_eval(::Val{false}, args...) = _boris_rel_native(args...)
@inline _rel_kick_eval(::Val{true}, args...) = _boris_rel(args...)
@inline _coordinate_eval(::Val{false}, x, v, dt) = _particle_coordinate_native(x, v, dt)
@inline _coordinate_eval(::Val{true}, x, v, dt) = _particle_coordinate(x, v, dt)

# max|v|, max|E|, max|B| and the smallest nonzero Boris guard scale
# S_p = max(|v_p|, |h E_p|) (same h*E products). Fields are per-particle vectors
# or uniform numbers; samples are converted to T as the kick loops do.
@inline function _boris_scale_record(
    v::NTuple{3,T},
    e::NTuple{3,T},
    b::NTuple{3,T},
    hk::T,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    av = _abs3(v...)
    emax = _abs3(e...)
    bmax = _abs3(b...)
    scale = max(
        av,
        _abs3(_scalar_mul(ops, hk, e[1]), _scalar_mul(ops, hk, e[2]), _scalar_mul(ops, hk, e[3])),
    )
    return (vmax = av, emax = emax, bmax = bmax, scale = scale)
end

@inline function _boris_batch_scales(v, E, B, h::T, indices) where {T}
    vmax = emax = bmax = zero(T)
    smin = T(Inf)
    @inbounds for p in indices
        ex, ey, ez = _batch_sample(E[1], p, T), _batch_sample(E[2], p, T), _batch_sample(E[3], p, T)
        bx, by, bz = _batch_sample(B[1], p, T), _batch_sample(B[2], p, T), _batch_sample(B[3], p, T)
        sample = (_batch_sample(v[1], p, T), _batch_sample(v[2], p, T), _batch_sample(v[3], p, T))
        row = _boris_scale_record(sample, (ex, ey, ez), (bx, by, bz), h)
        vmax = max(vmax, row.vmax)
        emax = max(emax, row.emax)
        bmax = max(bmax, row.bmax)
        smin = _batch_nonzero_min(smin, row.scale)
    end
    return vmax, emax, bmax, smin
end

# Uniform-field kick plus drift (push_uniform!): one fused pass over velocities
# and positions. With uniform fields S_p = max(|v_p|, K), K = max|h E_i|.
# With Val(false) the caller has shown K itself passes the scale threshold, so
# every S_p >= K does and only the maxima are reduced.
@inline function _uniform_batch_scales(
    v,
    x::NTuple{D},
    K::T,
    indices,
    ::Val{scale},
) where {D,T,scale}
    vmax = xmax = zero(T)
    smin = scale ? T(Inf) : K
    vx, vy, vz = v
    @inbounds for p in indices
        av = _abs3(vx[p], vy[p], vz[p])
        vmax = max(vmax, av)
        scale && (smin = _batch_nonzero_min(smin, max(av, K)))
        xmax = max(xmax, _abs_at(x, p, T))
    end
    return vmax, smin, xmax
end

# max_d |x[d][p]|, unrolled over the coordinate tuple (keeps the loop vectorizable).
@inline _abs_at(::Tuple{}, p, ::Type{T}) where {T} = zero(T)
@inline _abs_at(x::Tuple, p, ::Type{T}) where {T} =
    max(abs(@inbounds first(x)[p]), _abs_at(Base.tail(x), p, T))

# Every particle passes the Boris guard (boris.jl) when h is admissible and, with
# k = 2|h|max|E| >= |h E_i| and tau = 2|h|max|B| >= |t_i| (the factor 2 covers
# roundings): tau <= sqrt(floatmax)/4 gives |t|² <= floatmax/4, so |t|² is finite
# and f = 2/(1 + |t|²) >= 8/floatmax >= floatmin; |v⁻| <= max|v| + k,
# |v⁻×t| <= 2|v⁻|tau, |s| <= 1 and |v′×s| <= 2|v′| bound every intermediate and
# output by 10(max|v| + k)(1 + 2tau) < bound = 4(max|v| + k)(1 + 2tau)² <=
# floatmax/4; and tau_p <= tau, so S_p >= smin >= 256 floatmin (1 + tau) passes
# the scale test. Returns the certificate and a bound on the kicked |v|.
@inline function _boris_batch_certificate(
    h::T,
    qm::T,
    dt::T,
    vmax::T,
    emax::T,
    bmax::T,
    smin::T,
) where {T}
    T <: _RangeGuardedFloat || return true, zero(T)
    k = 2 * (abs(h) * emax)
    tau = 2 * (abs(h) * bmax)
    bound = 4 * (vmax + k) * (1 + 2tau)^2
    ok =
        _kinematics_product_in_range(h, qm, dt) &
        (tau <= sqrt(floatmax(T)) / 4) &
        (bound <= floatmax(T) / 4) &
        (smin >= floatmin(T) * T(256) * (one(T) + tau))
    return ok, 4bound
end

# Relativistic Boris: the rounded test β² < 1 leaves 1 - β² >= eps/2, so
# γ0 <= G/2 with G = 2 sqrt(2/eps) and |u| <= G max|v|; γ⁻ >= 1 only shrinks t,
# so the nonrelativistic bounds hold with w = G max|v| + k. |u⁻|²/c² and
# |u⁺|²/c² are below 3(2.5 bound)²/c² <= floatmax when bound²/c² <= floatmax/32,
# so γ⁻ and γ⁺ are finite. This does not certify the separately rounded
# output tuple: native callers still check its supported domain. γ0 >= 1
# makes |u_p| >= |v_p|, so the
# velocity-based smin bounds the momentum scale from below. The additional
# vmax <= c/4 condition gives β² <= 3/16, so no native batch bypasses the
# Lorentz-gap conditioning guard.
@inline function _boris_rel_batch_certificate(
    h::T,
    factor,
    dt::T,
    c::T,
    vmax::T,
    emax::T,
    bmax::T,
    smin::T,
) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    c2 = c * c
    k = 2 * (abs(h) * emax)
    tau = 2 * (abs(h) * bmax)
    bound = 4 * (2 * sqrt(2 / eps(T)) * vmax + k) * (1 + 2tau)^2
    return _euler_factor_in_range(factor, T) &
           (vmax <= c / 4) &
           isfinite(c2) &
           (c2 >= floatmin(T)) &
           _kinematics_product_in_range(h, qm, dt) &
           (tau <= sqrt(floatmax(T)) / 4) &
           (bound <= floatmax(T) / 4) &
           ((bound * bound) / c2 <= floatmax(T) / 32) &
           (smin >= floatmin(T) * T(256) * (one(T) + tau))
end

@inline _batch_kick_magnitude(e, factor::Number, ops::_ScalarOps = _DefaultScalarOps()) =
    abs(_scalar_mul(ops, factor, e))
@inline _batch_kick_magnitude(e, factor::Tuple, ops::_ScalarOps = _DefaultScalarOps()) =
    abs(_scalar_mul(ops, factor[1], _scalar_mul(ops, factor[2], e)))

# A prepass remains valid only if writes cannot change later velocity or field
# reads. Matching injective velocity storage permits aligned in-place updates;
# other overlap retains the existing guarded sequential loop. Cross-component
# overlap is also unsafe for the component-first electrostatic priming loop.
@inline function _euler_batch_storage_safe(output, v, E, B)
    for (c, w) in enumerate(output)
        for (k, a) in enumerate(v)
            a isa AbstractArray || continue
            c == k && w === a && _particle_batch_injective(w) && continue
            _particle_arrays_mightalias(w, a) && return false
        end
        for fields in (E, B), a in fields
            a isa AbstractArray && _particle_arrays_mightalias(w, a) && return false
        end
    end
    return true
end

# Euler half-kick scales: max|u|, max|E|, max|B| and the smallest nonzero lower
# bound σ_p of the guard scale S_p = max(|u_p|, |k_p|): |u_p| for a moving
# particle and, for u_p = 0, exactly |k_p| = |factor E_p| because then
# E + u×B = E ± 0. `factor` is h*qm, or (h, qm) for the relativistic h*(qm*E).
@inline function _euler_scale_record(
    u::NTuple{3,T},
    e::NTuple{3,T},
    b::NTuple{3,T},
    factor,
    ops::_ScalarOps = _DefaultScalarOps(),
) where {T}
    av = _abs3(u...)
    emax = _abs3(e...)
    bmax = _abs3(b...)
    ak = max(
        _batch_kick_magnitude(e[1], factor, ops),
        _batch_kick_magnitude(e[2], factor, ops),
        _batch_kick_magnitude(e[3], factor, ops),
    )
    scale = ifelse(iszero(av), ak, av)
    return (vmax = av, emax = emax, bmax = bmax, scale = scale)
end

@inline function _euler_batch_scales(u, E, B, factor, indices, ::Type{T}) where {T}
    umax = emax = bmax = zero(T)
    smin = T(Inf)
    @inbounds for p in indices
        ex, ey, ez = _batch_sample(E[1], p, T), _batch_sample(E[2], p, T), _batch_sample(E[3], p, T)
        bx, by, bz = _batch_sample(B[1], p, T), _batch_sample(B[2], p, T), _batch_sample(B[3], p, T)
        sample = (_batch_sample(u[1], p, T), _batch_sample(u[2], p, T), _batch_sample(u[3], p, T))
        row = _euler_scale_record(sample, (ex, ey, ez), (bx, by, bz), factor)
        umax = max(umax, row.vmax)
        emax = max(emax, row.emax)
        bmax = max(bmax, row.bmax)
        smin = _batch_nonzero_min(smin, row.scale)
    end
    return umax, emax, bmax, smin
end

# |E + u×B| <= max|E| + 2 max|u| max|B| and every intermediate and result of
# u ∓ h qm (E + u×B) is below bound/4 <= floatmax/16 (the factor 4 covers the
# roundings); S_p >= σ_p >= smin passes the range threshold. The final bound
# independently admits full normwise accuracy and a finite exact margin.
@inline function _euler_batch_certificate(h::T, factor, hq::T, umax, emax, bmax, smin) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    bound = 4 * (umax + abs(hq) * (emax + 2 * (umax * bmax)))
    return _euler_factor_in_range(factor, T) &
           _kinematics_product_in_range(hq, h, qm) &
           (bound <= floatmax(T) / 4) &
           (smin >= floatmin(T) * T(256) * (one(T) + abs(hq))) &&
           _euler_batch_accuracy(h, factor, hq, umax, emax, bmax, smin)
end

# Relativistic back-up (guard _rel_prime_in_range): |a| <= A = 2|qm|(max|E| +
# 2 max|u| max|B|), |γ0 v0| <= G max|u| with G as above, |um| <= w/4 and
# |um|²/c² <= w²/c² <= floatmax/32, so a, γ and the result (|v| < c) are finite;
# γ0 >= 1 makes σ_p a lower bound of max(|γ0 v0|, |h a|). Requiring
# umax <= c/4 also proves the Lorentz gap is well conditioned for every row.
@inline function _rel_prime_batch_certificate(h::T, factor, c::T, umax, emax, bmax, smin) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    c2 = c * c
    A = 2 * (abs(qm) * (emax + 2 * (umax * bmax)))
    w = 4 * (2 * sqrt(2 / eps(T)) * umax + abs(h) * A)
    return _euler_factor_in_range(factor, T) &
           (umax <= c / 4) &
           isfinite(c2) &
           (c2 >= floatmin(T)) &
           isfinite(h) &
           ((abs(h) >= floatmin(T)) | iszero(h)) &
           (w <= min(c, floatmax(T) / 4)) &
           ((w * w) / c2 <= floatmax(T) / 32) &
           (smin >= floatmin(T) * T(256) * (one(T) + abs(h)) * (one(T) + abs(qm)))
end

# Electrostatic priming v - (h*qm)*E: joint range/accuracy admission from one
# reduction, retaining the guard's per-component scale lower bound.
@inline function _es_prime_batch_certificate(v, E, h::T, factor, hq::T, C, indices) where {T}
    T <: _RangeGuardedFloat || return true
    qm = _boris_native_factor(factor)
    vmax = emax = zero(T)
    smin = T(Inf)
    @inbounds for c = 1:C, p in indices
        a, e = v[c][p], E[c][p]
        vmax = max(vmax, abs(a))
        emax = max(emax, abs(e))
        smin = _batch_nonzero_min(smin, max(abs(a), abs(hq * e)))
    end
    return _euler_factor_in_range(factor, T) &
           _kinematics_product_in_range(hq, h, qm) &
           (4 * (vmax + abs(hq) * emax) <= floatmax(T) / 4) &
           (smin >= floatmin(T) * T(256)) &&
           _euler_batch_accuracy(h, factor, hq, vmax, emax, zero(T), smin)
end

# max|a| over a tuple of arrays, each over its own indices (drift certificates).
@inline function _coordinate_batch_max(arrays::Tuple, ::Type{T}) where {T}
    amax = zero(T)
    for a in arrays
        @inbounds for p in eachindex(a)
            amax = max(amax, abs(a[p]))
        end
    end
    return amax
end

# x + dt*v cannot overflow when max|x| + |dt| max|v| <= floatmax/2 (the product
# and sum roundings add at most 2eps relative), so the native coordinate is the
# guarded one. Midpoints use dt/2 and are covered.
@inline _coordinate_batch_certified(xmax::T, dt::T, vbound::T) where {T} =
    !(T <: _RangeGuardedFloat) || (xmax + abs(dt) * vbound <= floatmax(T) / 2)

# A pre-pass bound is valid only while earlier particle writes cannot change
# later reads. Repeated-index views and overlapping components keep sequential semantics
# and use the per-coordinate guard instead of rejecting the population.
@inline function _coordinate_batch_certified(
    ps::ParticleSet{D,T},
    xmax::T,
    dt::T,
    vbound::T,
) where {D,T}
    T <: _RangeGuardedFloat || return true
    return _coordinate_batch_certified(xmax, dt, vbound) &&
           all(_particle_batch_injective, ps.x) &&
           !_particle_components_mightalias(ps)
end

# Shock steppers gather fields inside their push loops with interpolation
# weights that are nonnegative and sum to one, so every sample is at most
# 2 max|grid| in magnitude. A particle at rest has the unknown scale |h E_p|, so
# it is certified only when the grid electric field vanishes identically.
function _shock_batch_certified(ps::ParticleSet{D,T}, Egrid::Tuple, Bgrid::Tuple, dt::T) where {D,T}
    T <: _RangeGuardedFloat || return true
    emax = 2 * _coordinate_batch_max(Egrid, T)
    bmax = 2 * _coordinate_batch_max(Bgrid, T)
    vmax = zero(T)
    vmin = vmin_nonzero = T(Inf)
    vx, vy, vz = ps.v
    @inbounds for p in eachindex(ps.weight)
        av = _abs3(vx[p], vy[p], vz[p])
        vmax = max(vmax, av)
        vmin = min(vmin, av)
        vmin_nonzero = _batch_nonzero_min(vmin_nonzero, av)
    end
    smin = iszero(emax) ? vmin_nonzero : vmin
    kick, vbound = _boris_batch_admission(ps, one(T) * dt / 2, one(T), dt, vmax, emax, bmax, smin)
    return kick &&
           _coordinate_batch_certified(ps, _coordinate_batch_max(ps.x, T), dt, vbound) &&
           !any(a -> _mightalias_particle_storage(a, ps), Egrid) &&
           !any(a -> _mightalias_particle_storage(a, ps), Bgrid)
end
