# Scalar pressure travels with the electron fluid. Only n and ui
# stay fixed during a magnetic subcycle. Both current and electron
# velocity must be evaluated on every trial field.
_cx_live(c) = haskey(c, :adiabatic)
# Joule increments can all round away against a warm background. Carry
# the low part of the pressure across RK subcycles and accepted steps.
# The FFT inputs, forces and stage rates keep the grid precision.
_cx_pressure_carry(c) = _cx_transport(c) && _cx_diffusive(c)
_cx_accumulator(n, c) = _cx_pressure_carry(c) ? (pressure_error = _cx_array(Float64, n),) : (;)
_cx_accumulator_arrays(a) = haskey(a, :pressure_error) ? (a.pressure_error,) : ()

function _cx_opening(T, n, c)
    _cx_live(c) || return nothing
    return (;
        B = _cx_vectors(T, n),
        pe = _cx_array(T, n),
        n = _cx_array(T, n),
        ui = _cx_vectors(T, n),
        _cx_accumulator(n, c)...,
    )
end
_cx_opening_arrays(a) =
    a === nothing ? () : (a.B..., a.pe, a.n, a.ui..., _cx_accumulator_arrays(a)...)
function _cx_pressure_work(T, n, c)
    _cx_live(c) || return nothing
    return (
        ue = ntuple(_ -> _cx_array(T, n), length(n)),
        div = _cx_array(T, n),
        rates = ntuple(_ -> _cx_array(T, n), 4),
    )
end
_cx_pressure_arrays(w) = w === nothing ? () : (w.ue..., w.div, w.rates...)

function _cx_divergence_mode!(status, out, inputs, ik, component, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            value = zero(eltype(out))
            for d in eachindex(ik)
                value += _cx_derivative(status, i, ik, I, d, inputs[d][i])
            end
            isfinite(value) || _ch_flag!(status, 8, i, component)
            out[i] = value
        end
    end
    return nothing
end

function _cx_electron_velocity!(status, ue, ui, J, n, count)
    i = _ch_index()
    if i <= count
        @inbounds for d in eachindex(ue)
            speed = CUDA.div_rn(J[d][i], n[i])
            value = CUDA.sub_rn(ui[d][i], speed)
            _ch_supported(speed) &&
                (iszero(J[d][i]) || !iszero(speed)) &&
                _cht_add_ok(ui[d][i], -speed, value) || _ch_flag!(status, 10, i, d)
            ue[d][i] = value
        end
    end
    return nothing
end

# Joule heating is nonnegative. Scale the norm before squaring so
# eta*|J|^2 can be represented even when |J|^2 cannot. The fractional
# factors have magnitude in [1/2,1), including for a small gamma-1.
@inline function _cx_ohmic_heat(j, eta, gamma)
    peak = max(abs(j[1]), abs(j[2]), abs(j[3]))
    iszero(peak) && return zero(gamma), true
    a, ae = _ch_pressure_fraction(Float64(peak))
    b, be = _ch_pressure_fraction(Float64(eta))
    c, ce = _ch_pressure_fraction(CUDA.sub_rn(Float64(gamma), 1.0))
    norm = 0.0
    for x in j
        r = CUDA.div_rn(Float64(x), Float64(peak))
        norm = CUDA.fma_rn(r, r, norm)
    end
    scaled = CUDA.mul_rn(CUDA.mul_rn(a, a), CUDA.mul_rn(b, c))
    heat = typeof(gamma)(ldexp(CUDA.mul_rn(scaled, norm), Int32(2) * ae + be + ce))
    return heat, _ch_supported(heat) && heat > 0
end

# A resolved RK sum cannot recover an advection or compression term
# already lost in the individual rates. Use the same rounded products
# as the ordinary path, keeping each direction separate until the sum.
const _CX_OHMIC_RATE_POLICY = 2

@inline function _cx_ohmic_balance(i, grad, ue, compression, heat)
    terms = ntuple(Val(3)) do d
        d <= length(grad) ? -Float64(@inbounds CUDA.mul_rn(ue[d][i], grad[d][i])) : 0.0
    end
    advection = _cx_expand(_cx_expand((terms[1],), terms[2]), terms[3])
    total = _cx_expand(_cx_expand(advection, -Float64(compression)), Float64(heat))
    return _cx_sum_terms(typeof(heat), total)
end

function _cx_pressure_rate!(status, rate, p, grad, ue, div, gamma, conducting, ohmic, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            advection = peak = zero(gamma)
            for d in eachindex(grad)
                term, ok = _cht_product(ue[d][i], grad[d][i])
                peak = max(peak, abs(term))
                updated = CUDA.add_rn(advection, term)
                ok && _cht_add_ok(advection, term, updated) || _ch_flag!(status, 10, i, d)
                advection = updated
            end
            weighted, a = _cht_product(gamma, p[i])
            compression, b = _cht_product(weighted, div[i])
            value = CUDA.sub_rn(-advection, compression)
            a && b && _cht_add_ok(-advection, -compression, value) || _ch_flag!(status, 10, i, 4)
            if ohmic !== nothing
                J, eta = ohmic
                heat, ok = _cx_ohmic_heat((J[1][i], J[2][i], J[3][i]), eta, gamma)
                combined = CUDA.add_rn(value, heat)
                ok && _cht_add_ok(value, heat, combined) || _ch_flag!(status, 10, i, 7)
                value = combined
                peak = max(peak, abs(compression), abs(heat))
                legacy = length(ohmic) == 3 && ohmic[3] == _CH_POLICY
                if !legacy && abs(value) < CUDA.mul_rn(typeof(gamma)(0.125), peak)
                    value = _cx_ohmic_balance(i, grad, ue, compression, heat)
                    _ch_supported(value) || _ch_flag!(status, 10, i, 7)
                end
            end
            if conducting
                combined = CUDA.add_rn(value, rate[i])
                _cht_add_ok(value, rate[i], combined) || _ch_flag!(status, 10, i, 6)
                value = combined
            end
            rate[i] = value
        end
    end
    return nothing
end

@inline function _cx_pressure_pair_ok(p::T, low) where {T}
    _ch_supported(low) || return false
    iszero(low) && return true
    total = CUDA.add_rn(Float64(p), low)
    iszero(p) && return false
    isequal(T(total), p) || return false
    # The Float32 remainder comes from subtracting the public word
    # from a Float64 sum. It must reproduce exactly that difference.
    return T === Float64 || CUDA.sub_rn(total, Float64(p)) == low
end

function _cx_check_accumulator!(status, p, wide, initial, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            low = wide[i]
            _cx_pressure_pair_ok(p[i], low) && (!initial || isequal(low, 0.0)) ||
                _ch_flag!(status, 10, i, 8)
        end
    end
    return nothing
end

# A nonzero weighted sum can lose most of its significant bits without
# tripping a range guard. Keep the original range checks and expand the
# four signed rates if cancellation costs at least three bits. The public
# pressure and its remainder must use the same reduced rate.
@inline function _cx_reduced_rate(k1, k2, k3, k4)
    pair = _cx_expand((k1,), CUDA.mul_rn(2.0, k2))
    words = _cx_expand(_cx_expand(pair, CUDA.mul_rn(2.0, k3)), k4)
    return _cx_sum_terms(Float64, words)
end

@inline function _cx_pressure_cancellation(k1, k2, k3, k4)
    b, c = CUDA.mul_rn(2.0, k2), CUDA.mul_rn(2.0, k3)
    net = CUDA.add_rn(CUDA.add_rn(CUDA.add_rn(k1, b), c), k4)
    return abs(net) < CUDA.mul_rn(0.125, max(abs(k1), abs(b), abs(c), abs(k4)))
end

@inline function _cx_pressure_sum(p::Float32, low, rates, op)
    base = CUDA.add_rn(Float64(p), low)
    wide = map(Float64, rates)
    r = _ch_affine_candidate(op, base, wide)
    if length(wide) == 4 && r.resolved && _cx_pressure_cancellation(wide...)
        r = _ch_affine_candidate(op, base, (_cx_reduced_rate(wide...),))
    end
    value = Float32(r.value)
    return value, CUDA.sub_rn(r.value, Float64(value)), r.resolved && r.value >= 0
end

@inline function _cx_pressure_sum(p::Float64, low, rates, op)
    r = _ch_affine_candidate(op, p, rates)
    # Certification relative to p does not certify a much smaller increment.
    delta = _ch_affine_candidate(op, 0.0, rates)
    if length(rates) == 4 && r.resolved && (!delta.resolved || _cx_pressure_cancellation(rates...))
        net = _cx_reduced_rate(rates...)
        delta = _ch_affine_candidate(op, 0.0, (net,))
        delta.resolved || return 0.0, 0.0, false
        r = _ch_affine_candidate(op, p, (net,))
    end
    high, tail = _cx_two_sum(p, delta.value)
    correction = delta.resolved && high == r.value ? CUDA.add_rn(low, tail) : low
    value, remainder = _cx_two_sum(r.value, correction)
    return value, remainder, r.resolved
end

function _cx_advance_pressure!(status, trial, p, wide, rates, op, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            v = map(a -> a[i], rates)
            if wide === nothing
                r = _ch_affine_candidate(op, p[i], v)
                value, ok = r.value, r.resolved
            else
                value, rem, ok = _cx_pressure_sum(p[i], wide[i], v, op)
                ok &= _cx_pressure_pair_ok(value, rem)
                length(rates) == 4 && (wide[i] = rem)
            end
            ok && _ch_supported(value) && value >= 0 || _ch_flag!(status, 10, i, 5)
            trial[i] = value
        end
    end
    return nothing
end

# Faraday and the species push both need the separate products when
# a large ideal field cancels a resistive term.
@inline function _cx_ideal_terms(load, source, c)
    u, B, J, gradp, inverse = source
    j = c == 3 ? 1 : c + 1
    k = c == 1 ? 3 : c - 1
    b1, b2, q = load(B[j]), load(B[k]), load(inverse)
    m1 = CUDA.mul_rn(load(u[j]), b2)
    m2 = CUDA.mul_rn(load(u[k]), b1)
    h1 = CUDA.mul_rn(load(J[j]), b2)
    h2 = CUDA.mul_rn(load(J[k]), b1)
    cross, cross_tail = _cx_two_sum(h1, -h2)
    hall = CUDA.mul_rn(cross, q)
    hall_tail = CUDA.mul_rn(cross_tail, q)
    pressure = c <= length(gradp) ? CUDA.mul_rn(load(gradp[c]), q) : zero(q)
    return (-m1, m2, hall, hall_tail, -pressure)
end

# When a curl component has a large derivative-null background, subtract
# its reference from the individual terms before combining them. Forming
# the total field first can round away a whole Hall or resistive mode.
@inline function _cx_curl_terms(load, source, c)
    _, _, J, _, _, eta, hyper, lap = source
    ideal = _cx_ideal_terms(load, source, c)
    # The specialized D1 current Laplacian stores only y and z.
    hyperdrag = if lap === nothing || (length(lap) == 2 && c == 1)
        zero(eta)
    else
        CUDA.mul_rn(hyper, load(lap[length(lap) == 2 ? c - 1 : c]))
    end
    terms = (ideal..., CUDA.mul_rn(eta, load(J[c])), -hyperdrag)
    return length(source) == 8 ? terms : (terms..., CUDA.mul_rn(eta, load(source[9][c])))
end

@inline function _cx_curl_difference(source, i, I, c)
    a = _cx_curl_terms(x -> (@inbounds x[i]), source, c)
    b = _cx_curl_terms(x -> _ch_null_reference(x, I, Val(:curl), c), source, c)
    high = low = 0.0
    for j in eachindex(a)
        delta, err = _cx_two_sum(Float64(a[j]), -Float64(b[j]))
        high, tail = _cx_two_sum(high, delta)
        low = CUDA.add_rn(low, CUDA.add_rn(err, tail))
    end
    return CUDA.add_rn(high, low)
end

function _cx_curl_input!(status, out, field, decision, c, source, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            scale, threshold = decision[1], decision[1+c]
            value = field[i]
            if threshold >= 0
                I = CartesianIndices(field)[i]
                ref = _ch_null_reference(field, I, Val(:curl), c)
                if abs(ref) > threshold
                    delta = _cx_curl_difference(source, i, I, c)
                    value = eltype(field)(delta)
                    _ch_supported(value) && (iszero(delta) || !iszero(value)) ||
                        _ch_flag!(status, 8, i, c)
                end
            end
            scaled = isone(scale) ? value : CUDA.div_rn(value, scale)
            if !isfinite(value) || _CH.SpectralOperators._fft_input_loses_nonzero(value, scaled)
                _ch_flag!(status, 8, i, c)
            end
            out[i] = complex(scaled)
        end
    end
    return nothing
end

function _cx_coupled_rhs!(st, phase, B, p, stage, hb, heat_policy)
    w = st.work
    a = w.adiabatic
    n = length(p)
    _cx_spectral!(st, w.gradp, (p,))
    _cx_ohm!(st, w, B, phase.ui)
    ohmic = _cx_diffusive(st.configuration)
    source =
        ohmic ?
        (phase.ui, B, w.J, w.gradp, w.ninv, st.configuration.eta, st.configuration.etaH, w.lap) :
        nothing
    _cx_spectral!(st, w.rates[stage], w.E; source)
    _ch_launch!(st, "Faraday", _ch_negate!, n, w.rates[stage])
    _ch_launch!(st, "electron velocity", _cx_electron_velocity!, n, a.ue, phase.ui, w.J, phase.n)
    _cx_spectral!(st, (a.div,), a.ue, Val(:divergence))
    conductive = _cx_heat!(st, a.rates[stage], p, phase.n, B, hb, heat_policy)
    _ch_launch!(
        st,
        "adiabatic pressure rate",
        _cx_pressure_rate!,
        n,
        a.rates[stage],
        p,
        w.gradp,
        a.ue,
        a.div,
        st.configuration.adiabatic.gamma,
        conductive,
        _cx_diffusive(st.configuration) ? (w.J, st.configuration.eta, heat_policy) : nothing,
    )
    return nothing
end

function _cx_evolve_pressure!(st, B, p, phase, h, heat_policy = _cx_policy(st); wide = nothing)
    w = st.work
    a = w.adiabatic
    foreach(copyto!, B, phase.B)
    copyto!(p, phase.pe)
    if haskey(phase, :pressure_error)
        _ch_launch!(
            st,
            "opening pressure accumulator",
            _cx_check_accumulator!,
            length(p),
            p,
            phase.pressure_error,
            iszero(h),
        )
        copyto!(wide, phase.pressure_error)
    end
    _ch_launch!(
        st,
        "opening pressure and density",
        _cht_density_inverse!,
        length(p),
        w.ninv,
        phase.n,
        p,
        st.configuration.nfloor,
    )
    iszero(h) && return nothing
    bound = _cx_frozen_rates(st, B, h, phase.ui)
    hb = h / st.NB
    _cx_heat_interval(st, phase.n, hb)
    half, whole, finish = _CH._RK4Affine(hb, 2), _CH._RK4Affine(hb, 1), _CH._RK4Affine(hb, 6)
    ph, pw, pf = if wide === nothing
        half, whole, finish
    else
        map(d -> _CH._RK4Affine(Float64(hb), d), (2, 1, 6))
    end
    for _ = 1:st.NB
        for stage = 1:3
            op = stage == 3 ? whole : half
            _cx_coupled_rhs!(
                st,
                phase,
                stage == 1 ? B : w.trial,
                stage == 1 ? p : w.pe,
                stage,
                hb,
                heat_policy,
            )
            _ch_launch!(
                st,
                "magnetic trial",
                _ch_affine!,
                length(p),
                w.trial,
                B,
                (w.rates[stage],),
                op,
            )
            _ch_launch!(
                st,
                "pressure trial",
                _cx_advance_pressure!,
                length(p),
                w.pe,
                p,
                wide,
                (a.rates[stage],),
                stage == 3 ? pw : ph,
            )
        end
        _cx_coupled_rhs!(st, phase, w.trial, w.pe, 4, hb, heat_policy)
        _ch_launch!(st, "magnetic finish", _ch_affine!, length(p), B, B, w.rates, finish)
        _ch_launch!(
            st,
            "pressure finish",
            _cx_advance_pressure!,
            length(p),
            p,
            p,
            wide,
            a.rates,
            pf,
        )
        _cx_direction(st, B)
    end
    return bound
end

# The otherwise idle frozen arrays hold a second, independently recomputed
# endpoint. Never reuse either the opening record or the accepted fields.
function _cx_replay_pressure!(st, f, h, heat_policy, rates)
    r = f.opening
    w = st.work
    _ch_launch!(
        st,
        "pressure history",
        _ch_vector_values!,
        length(f.pe),
        (r.B..., r.pe, r.n, r.ui...),
    )
    _cx_magnetic(st, r.B)
    # Moment scatter is complete and raw[1] is independent Float64 storage.
    wide = haskey(r, :pressure_error) ? w.raw[1] : nothing
    replay = _cx_evolve_pressure!(st, w.frozen_ui, w.frozen_n, r, h, heat_policy; wide)
    if wide !== nothing
        _ch_launch!(
            st,
            "pressure accumulator replay",
            _cye_replay_fields!,
            length(f.pe),
            (wide,),
            (f.pressure_error,),
        )
    end
    isequal(replay, rates) || throw(ArgumentError("CUDA transport opening magnetic rates differ"))
    actual, expected = (w.frozen_ui..., w.frozen_n), (f.B..., f.pe)
    _ch_launch!(st, "coupled pressure replay", _cye_replay_fields!, length(f.pe), actual, expected)
    if iszero(h)
        _ch_launch!(
            st,
            "initial pressure moments",
            _cye_replay_fields!,
            length(f.pe),
            (r.n, r.ui...),
            (f.n, f.ui...),
        )
    end
    return nothing
end
