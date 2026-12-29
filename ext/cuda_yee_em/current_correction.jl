# Discrete Helmholtz projection on the periodic D1 face complex. Only the
# harmonic (constant) part of the deposited longitudinal current is free.
mutable struct _CYEProjection{T}
    accepted::Vector{_CXVector{T}}
    trial::Vector{_CXVector{T}}
    defect::_CHF
    prefix::_CHF
end

function _cye_projection(n, subcycles, T = Float64)
    bank() = [_cx_array(T, (n,)) for _ = 1:subcycles]
    return _CYEProjection(bank(), bank(), _ch_float(n), _ch_float(n))
end

function _cye_projection_arrays(st)
    p = st.projection
    p === nothing && return ()
    stages = get(st.configuration, :subcycles, 1)
    length(p.accepted) == length(p.trial) == stages ||
        throw(ArgumentError("CUDA Yee EM longitudinal current history length changed"))
    return Iterators.flatten((p.accepted, p.trial, (p.defect, p.prefix)))
end

function _cye_defect!(status, residual, before, after, current, dx, n)
    i = _ch_index()
    if i <= n
        j = _cye_previous(i, n)
        @inbounds begin
            change, ok1 = _cye_sum(Float64(after[i]), -Float64(before[i]))
            source, ok2 = _cye_product(change, Float64(dx))
            divergence, ok3 = _cye_sum(Float64(current[i]), -Float64(current[j]))
            value, ok4 = _cye_sum(source, divergence)
            ok1 && ok2 && ok3 && ok4 || _ch_flag!(status, 5, i, 1)
            residual[i] = value
        end
    end
    return nothing
end

function _cye_remove_mean!(status, residual, dc, n)
    i = _ch_index()
    if i <= n
        @inbounds value, ok = _cye_sum(residual[i], -dc)
        ok || _ch_flag!(status, 5, i, 1)
        @inbounds residual[i] = value
    end
    return nothing
end

function _cye_correct_faces!(status, out, change, raw, prefix, average, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            delta, ok1 = _cye_sum(average, -prefix[i])
            wide, ok2 = _cye_sum(Float64(raw[i]), delta)
            face, stored = _cye_store(wide, eltype(out))
            measured, ok3 = _cye_sum(Float64(face), -Float64(raw[i]))
            _ch_supported(prefix[i]) && ok1 && ok2 && stored && ok3 || _ch_flag!(status, 5, i, 1)
            out[i] = face
            change[i] = measured
        end
    end
    return nothing
end

function _cye_current_mean(a)
    total = sum(a)
    average = total / length(a)
    _ch_supported(total) && _ch_supported(average) && (_ch_zero(total) || !_ch_zero(average)) ||
        throw(ArgumentError("CUDA Yee EM projection mean exceeds the native range"))
    return average
end

function _cye_project!(st, out, raw, before, after)
    p = st.projection
    n, dx = only(st.g.n), only(st.g.dx)
    r, prefix = p.defect, p.prefix
    _ch_launch!(st, "Yee continuity defect", _cye_defect!, n, r, before, after, raw, dx)
    if iszero(maximum(abs, r))
        copyto!(out, raw)
        return nothing
    end

    # Work in impulse units. An unbalanced DC component has no periodic
    # inverse. Reject it separately and check all original rows after rounding.
    scale = max(
        Float64(maximum(abs, raw)),
        Float64(dx) * max(maximum(abs, before), maximum(abs, after)),
    )
    limit = st.configuration.correction_rtol * scale
    dc = _cye_current_mean(r)
    _ch_supported(scale) && _ch_supported(limit) && limit > 0 && abs(dc) <= limit ||
        throw(ArgumentError("CUDA Yee EM longitudinal projection has unresolved mean charge"))
    _ch_launch!(st, "Yee compatible defect", _cye_remove_mean!, n, r, dc)
    accumulate!(+, prefix, r)
    center = _cye_current_mean(prefix)
    _ch_launch!(st, "Yee corrected faces", _cye_correct_faces!, n, out, r, raw, prefix, center)
    abs(_cye_current_mean(r)) <= limit ||
        throw(ArgumentError("CUDA Yee EM longitudinal projection changed the harmonic current"))
    _ch_launch!(st, "Yee corrected continuity", _cye_defect!, n, r, before, after, out, dx)
    maximum(abs, r) <= limit ||
        throw(ArgumentError("CUDA Yee EM corrected face current failed the continuity bound"))
    return nothing
end

function _cye_projection_history!(arrays, s, n)
    raw = s.raw_longitudinal
    stages = iszero(s.step) ? 0 : get(s.configuration, :subcycles, 1)
    T = typeof(s.configuration.dt)
    raw isa Vector{Vector{T}} && length(raw) == stages ||
        throw(ArgumentError("CUDA Yee EM raw face history differs from its accepted phase"))
    for row in raw
        _ch_host_vector(row, T, n)
        _ch_host_supported((row,))
        push!(arrays, row)
    end
    return nothing
end

function _cye_restore_projection!(st, saved, previous, fields, last_impulse, cycles)
    n = only(st.g.n)
    opening = previous
    replay = st.candidate_impulse[1]
    for (k, row) in enumerate(saved.raw_longitudinal)
        raw = st.projection.trial[k]
        copyto!(raw, row)
        closing = k == length(saved.raw_longitudinal) ? fields : cycles.accepted.fields[k]
        impulse = cycles === nothing ? last_impulse : cycles.accepted.impulses[k]
        _cye_project!(st, replay, raw, opening.rho, closing.rho)
        _ch_launch!(
            st,
            "Yee longitudinal projection replay",
            _cye_replay_fields!,
            n,
            (replay,),
            (impulse[1],),
        )
        opening = closing
    end
    return nothing
end

function _cye_projection_report(s)
    Q = _CH._exact_rational
    n, dx = only(s.configuration.n), Q(only(s.configuration.dx))
    opening = s.previous
    before = after = peak = mean_error = work = zero(dx)
    for (k, raw) in enumerate(s.raw_longitudinal)
        closing = k == length(s.raw_longitudinal) ? s.fields : s.subcycle_history.fields[k]
        impulse =
            hasproperty(s, :subcycle_history) ? s.subcycle_history.impulses[k] : s.last_impulse
        corrected = impulse[1]
        total = zero(dx)
        for i = 1:n
            j = _cye_previous(i, n)
            charge = Q(closing.rho[i]) - Q(opening.rho[i])
            before = max(before, abs(charge + (Q(raw[i]) - Q(raw[j])) / dx))
            after = max(after, abs(charge + (Q(corrected[i]) - Q(corrected[j])) / dx))
            delta = Q(corrected[i]) - Q(raw[i])
            peak = max(peak, abs(delta))
            work += dx * delta * (Q(opening.E[1][i]) + Q(closing.E[1][i])) / 2
            total += delta
        end
        mean_error = max(mean_error, abs(total / n))
        opening = closing
    end
    return (
        last_uncorrected_continuity_error = before,
        last_corrected_continuity_error = after,
        last_max_face_correction = peak,
        last_max_mean_current_change = mean_error,
        last_current_correction_work = work,
    )
end
