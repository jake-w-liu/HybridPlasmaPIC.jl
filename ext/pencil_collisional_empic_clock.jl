# Positive source intervals span the same represented duration as all field
# substeps together. The public clock still follows native fast additions.
function _pencil_cem_fast_interval(inner::DistributedEMPIC{T}, h::T; exact = true) where {T}
    fast = HybridPlasmaPIC._require_resolved_dt(
        "distributed collisional EMPIC dt/n_sub",
        _pencil_empic_fast_dt(h, inner.n_sub),
    )
    zero(T) < fast < inner._cfl || throw(
        ArgumentError("the collisional EMPIC fast timestep must be positive and strictly sub-CFL"),
    )
    if exact && inner.n_sub > 1
        Q = HybridPlasmaPIC._exact_rational
        inner.n_sub * Q(fast) == Q(h) || throw(
            ArgumentError("collisional EMPIC macro interval must tile exactly with its fast steps"),
        )
    end
    return fast
end

function _pencil_cem_step_clock(st::DistributedCollisionalEMPIC{T}, dt, context) where {T}
    inner = st.inner
    if inner.n_sub == 1
        h, time, step, elapsed = _pencil_collision_step_clock(st, dt, T, context)
        return h, h, time, step, elapsed
    end
    h = _pencil_collision_step_interval(st, dt, T, context)
    if HybridPlasmaPIC._particle_stored_zero(h)
        return h, zero(T), st.source_time, st.source_count, st.source_elapsed
    end
    fast = _pencil_cem_fast_interval(inner, h)
    step = Base.checked_add(st.source_count, 1)
    Base.checked_mul(step, inner.n_sub)
    _pencil_collision_validate_count(st, step)
    time = HybridPlasmaPIC._fixed_step_replayed_time(fast, inner.n_sub, st.source_time)
    elapsed =
        st.step_policy === :variable ? st.source_elapsed + HybridPlasmaPIC._exact_rational(h) :
        st.source_elapsed
    return h, fast, time, step, elapsed
end

# A variable record retains the exact represented interval sum and enough of
# the native rounded clock to replay the last macro. Earlier steps are bounded
# by the duration cap and the sum of maximum half-ulp rounding errors.
function _pencil_cem_validate_fast_elapsed(
    st::DistributedCollisionalEMPIC{T},
    elapsed,
    opening,
    time::T,
    count,
    interval,
) where {T}
    Q = HybridPlasmaPIC._exact_rational
    elapsed isa Rational{BigInt} &&
        0 < denominator(elapsed) <= denominator(Q(nextfloat(zero(T)))) &&
        ispow2(denominator(elapsed)) &&
        opening isa T &&
        isfinite(opening) &&
        opening >= zero(T) ||
        throw(ArgumentError("invalid subcycled collisional EMPIC clock witness"))
    if iszero(count)
        iszero(elapsed) && iszero(opening) ||
            throw(ArgumentError("unstepped subcycled collisional EMPIC requires zero source time"))
        return nothing
    end
    interval <= st.dt ||
        throw(ArgumentError("collisional EMPIC interval exceeds its saved macro cap"))
    fast = _pencil_cem_fast_interval(st.inner, interval)
    earlier_steps = Base.checked_mul(count, st.inner.n_sub) - st.inner.n_sub
    before = elapsed - Q(interval)
    minimum_fast = Q(2 * floatmin(T))
    earlier_steps * minimum_fast <= before <= (count - 1) * Q(st.dt) || throw(
        ArgumentError("subcycled collisional EMPIC elapsed time differs from its step history"),
    )
    (count == 1 ? iszero(opening) : opening > zero(T)) && opening < time ||
        throw(ArgumentError("invalid subcycled collisional EMPIC opening clock"))
    replayed = HybridPlasmaPIC._fixed_step_replayed_time(fast, st.inner.n_sub, opening)
    isequal(replayed, time) ||
        throw(ArgumentError("subcycled collisional EMPIC latest fast clock does not replay"))

    # Each earlier macro tiled exactly. Dividing their sum by n_sub must
    # therefore leave a sum of resolved fast intervals.
    HybridPlasmaPIC._empic_valid_interval_sum(before / st.inner.n_sub, T) ||
        throw(ArgumentError("earlier EMPIC intervals cannot tile with this subcycle count"))
    if count == 2
        # The single earlier macro is uniquely determined by the receipt.
        first_macro = HybridPlasmaPIC._from_exact(T, before)
        Q(first_macro) == before ||
            throw(ArgumentError("first EMPIC interval was not representable"))
        first_fast = _pencil_cem_fast_interval(st.inner, first_macro)
        first_time = HybridPlasmaPIC._fixed_step_replayed_time(first_fast, st.inner.n_sub)
        isequal(first_time, opening) ||
            throw(ArgumentError("first EMPIC fast clock does not replay"))
        return nothing
    end

    if count > 2
        # If the earlier requests exhausted their joint cap, every one
        # of them is known. The cap itself must then tile exactly.
        if before == (count - 1) * Q(st.dt)
            cap = _pencil_cem_fast_interval(st.inner, st.dt)
            latest = HybridPlasmaPIC._fixed_step_replayed_time(cap, earlier_steps)
            isequal(opening, latest) ||
                throw(ArgumentError("earlier EMPIC clocks differ from the exhausted cap"))
            return nothing
        end
        cap = _pencil_empic_fast_dt(st.dt, st.inner.n_sub)
        low = HybridPlasmaPIC._resolved_clock_lower_bound(T, earlier_steps)
        high =
            HybridPlasmaPIC._fixed_step_replayed_time(cap, earlier_steps, zero(T); saturate = true)
        low <= opening <= high ||
            throw(ArgumentError("earlier EMPIC clocks violate the fast-step bounds"))
    end

    # The spacing immediately above the latest opening clock bounds the
    # rounding lattice spacing at all earlier nonnegative represented clocks.
    spacing = Q(nextfloat(opening)) - Q(opening)
    abs(Q(opening) - before) <= earlier_steps * spacing / 2 ||
        throw(ArgumentError("subcycled collisional EMPIC clock exceeds the rounded elapsed bound"))
    return nothing
end

function _pencil_cem_validate_fixed_clock(st, time, count, last_dt)
    (count == 0 || isequal(last_dt, st.dt)) ||
        throw(ArgumentError("distributed collisional EMPIC carried interval differs from fixed dt"))
    steps = Base.checked_mul(count, st.inner.n_sub)
    fast = _pencil_cem_fast_interval(st.inner, st.dt)
    replayed = HybridPlasmaPIC._fixed_step_replayed_time(fast, steps)
    isequal(replayed, time) || throw(
        ArgumentError("distributed collisional EMPIC clock differs from its fixed fast intervals"),
    )
    return nothing
end

function _pencil_cem_validate_clock(st, time, count, last_dt, elapsed, opening)
    _pencil_collision_validate_count(st, count)
    if st.step_policy === :fixed
        return _pencil_cem_validate_fixed_clock(st, time, count, last_dt)
    end
    if st.inner.n_sub > 1
        return _pencil_cem_validate_fast_elapsed(st, elapsed, opening, time, count, last_dt)
    end
    return _pencil_collision_validate_elapsed(st, elapsed, time, count, last_dt)
end
