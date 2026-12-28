# Both PEC movers publish positions, physical velocities and Maxwell
# fields at integer endpoints. Changing the next interval has no phase
# conversion. Keep its coefficients local to the proposed trajectory.
const _CYP_ORIGIN = (time = 0.0, step = 0, dt = 0.0)
_cyp_variable(cfg) = haskey(cfg, :variable_dt)

# Check the fine interval before halving. prevfloat(2floatmin()) / 2
# rounds up to floatmin() even though the variable clock excludes that step.
function _cyp_fine_duration(h, subcycles, variable)
    fine, s = _yee_fine_duration(h, subcycles, _CH, _CYP_CONTEXT)
    if variable && fine < 2floatmin(Float64)
        throw(ArgumentError("$_CYP_CONTEXT variable fine interval has a subnormal half duration"))
    end
    return fine, s
end

# A power-of-two change commutes with rounding for normal coefficients
# away from the subnormal boundary. Confirm both strict CFL inequalities
# by monotonicity. A rounded tie or a range endpoint takes the exact path.
_cyp_normal(x) = floatmin(Float64) < abs(x) < Inf
function _cyp_rescale(cfg, h)
    isfinite(h) && h >= floatmin(Float64) && significand(h) == significand(cfg.dt) || return nothing
    power = exponent(h) - exponent(cfg.dt)
    fine = ldexp(get(cfg, :fine_dt, cfg.dt), power)
    2floatmin(Float64) <= fine < cfg.cfl && fine * cfg.c < only(cfg.dx) || return nothing
    a, b = cfg.magnetic_factor, cfg.electric_factor
    alpha, beta = ldexp(a, power), ldexp(b, power)
    all(_cyp_normal, (a, b, alpha, beta)) && alpha * beta < 0.5 || return nothing
    active = (; cfg..., dt = h, magnetic_factor = alpha, electric_factor = beta)
    haskey(cfg, :fine_dt) && (active = (; active..., fine_dt = fine))
    if !haskey(cfg, :implicit) && _cye_rel_policy(cfg) !== nothing
        rel = cfg.relativistic_mover
        safe(x) = iszero(x) || (_cyp_normal(x) && _cyp_normal(ldexp(x, power)))
        all(k -> safe(k.electric) && safe(k.magnetic), rel.kicks) || return nothing
        kicks = map(rel.kicks) do k
            (; electric = ldexp(k.electric, power), magnetic = ldexp(k.magnetic, power))
        end
        active = (; active..., relativistic_mover = (; rel..., kicks))
    end
    return active
end

function _cyp_active(cfg, h)
    h == cfg.dt && return cfg
    _cyp_variable(cfg) || throw(ArgumentError("$_CYP_CONTEXT requires its fixed interval"))
    scaled = _cyp_rescale(cfg, h)
    scaled === nothing || return scaled
    return _cyp_rebuild(cfg, h)
end

function _cyp_rebuild(cfg, h)
    fine, s = _cyp_fine_duration(h, get(cfg, :subcycles, 1), _cyp_variable(cfg))
    alpha, beta = _cyv_factors(fine, cfg.c, cfg.cfl, only(cfg.dx))
    active = (; cfg..., dt = h, magnetic_factor = alpha, electric_factor = beta)
    s > 1 && (active = (; active..., fine_dt = fine))
    if !haskey(cfg, :implicit) && _cye_rel_policy(cfg) !== nothing
        factors = map(t -> _CH._BorisSpeciesFactors(t...), cfg.factors)
        rel = _cye_rel_configuration(factors, fine, cfg.c)
        active = (; active..., relativistic_mover = rel)
    end
    return active
end

# Bound every possible macro step using the smallest normal half-step
# and the strict fine CFL. A valid constructor interval already proves
# that the odd part of s fits in a Float64 significand. Exact division
# requires that same odd part to divide the macro significand.
function _cyp_bounds(s, cfl)
    count = Float64(s)
    low = count * (2floatmin(Float64))
    fine = prevfloat(cfl)
    high = count * fine
    if !isfinite(high)
        high = floatmax(Float64)
    elseif fma(count, fine, -high) < 0
        high = prevfloat(high)
    end
    return low, _cye_divisible_floor(high, s)
end

function _cye_divisible_floor(high, s)
    odd = s >> trailing_zeros(s)
    odd == 1 && return high
    digits = Int(ldexp(significand(high), 52))
    drop = mod(digits, odd)
    if digits - drop < 1 << 52
        # No multiple in this exponent band. The preceding band ends
        # at the largest 53-bit significand.
        high = prevfloat(ldexp(1.0, exponent(high)))
        drop = mod((1 << 53) - 1, odd)
    end
    return prevfloat(high, drop)
end

# Earlier durations are not stored. Repeating their minimum or maximum
# bounds the opening time by monotonicity of rounded addition. Invert
# this bound on the represented duration lattice, using the constructor
# interval as a known admissible point. Below the reference clock, the
# largest duration that stays below the opening must lie between the
# minimum and the reference. Above it, take the smallest that reaches
# the opening. All coefficient range checks are monotone on each side.
function _cye_history_duration(reference, start, prior, low, high, s; lower_bound = false)
    finish(h) = _CH._fixed_step_replayed_time(h, prior, 0.0; saturate = true, lower_bound)
    nominal = finish(reference)
    lower_bound && start >= nominal && return reference
    start == nominal && return reference
    below = start < nominal
    if below
        finish(low) <= start || return nothing
        high = reference
    else
        finish(high) >= start || return nothing
        low = reference
    end
    # A macro significand must be divisible by the odd part of s.
    # Project *before* comparing so a gap in this lattice cannot turn
    # into a spurious coefficient failure on a valid history.
    duration(bits) = _cye_divisible_floor(reinterpret(Float64, bits), s)
    l, r = reinterpret(UInt64, low), reinterpret(UInt64, high)
    while r - l > 1
        m = l + ((r - l) >> 1)
        time = finish(duration(m))
        if time < start || (below && time == start)
            l = m
        else
            r = m
        end
    end
    return duration(below ? l : r)
end

# When the clock can stall, repeating the minimum duration gives a
# stronger bound if every addition must also advance. Check both bounds:
# the saturated maximum can be below the strictly advancing minimum
# for a single duration. Before 2^51 steps the clock is at most 2^52
# durations and its half spacing is smaller than the duration.
function _cye_history_bounds(reference, start, prior, low, high, s)
    args = (reference, start, prior, low, high, s)
    bound = _cye_history_duration(args...)
    bound === nothing && return nothing
    prior <= 1 << 51 && return (bound,)
    lower = _cye_history_duration(args...; lower_bound = true)
    lower === nothing && return nothing
    return lower == reference || lower == bound ? (bound,) : (bound, lower)
end

# There is one clock addition per macro interval. The opening of the
# latest step is stored, so replay never subtracts nearly equal times.
function _cyp_clock(cfg, time, step, interval)
    step isa Int && step >= 0 && time isa Float64 && interval isa typeof(_CYP_ORIGIN) ||
        return false
    if !_cyp_variable(cfg)
        return isequal(interval, _CYP_ORIGIN) &&
               isequal(time, _CH._fixed_step_replayed_time(cfg.dt, step))
    end
    step == 0 && return isequal(interval, _CYP_ORIGIN) && isequal(time, 0.0)
    start, prior, h = interval
    prior == step - 1 &&
        _ch_supported(start) &&
        _ch_supported(h) &&
        h > 0 &&
        start < time &&
        isequal(start + h, time) &&
        _CH._resolved_step_clock_interval(time, step, h) || return false
    _cyp_active(cfg, h)
    prior == 0 && return isequal(start, 0.0)
    if prior == 1
        # The first duration is still known exactly.
        _cyp_active(cfg, start)
        return true
    end
    s = get(cfg, :subcycles, 1)
    low, high = _cyp_bounds(s, cfg.cfl)
    # Retain the strict advance bound even if a sequence of minimum
    # durations would stall on a very long history.
    count = min(prior, 1 << 51)
    lower = _CH._fixed_step_replayed_time(low, count)
    start >= nextfloat(lower, prior - count) || return false
    bounds = _cye_history_bounds(cfg.dt, start, prior, low, high, s)
    bounds === nothing && return false
    for bound in bounds
        _cyp_active(cfg, bound)
    end
    return true
end
