# Scalar pressure travels with the electron fluid. Only n and ui
# stay fixed during a magnetic subcycle. Both current and electron
# velocity must be evaluated on every trial field.
_cx_live(c) = haskey(c, :adiabatic)
function _cx_opening(T, n, c)
    _cx_live(c) || return nothing
    return (
        B = _cx_vectors(T, n),
        pe = _cx_array(T, n),
        n = _cx_array(T, n),
        ui = _cx_vectors(T, n),
    )
end
_cx_opening_arrays(a) = a === nothing ? () : (a.B..., a.pe, a.n, a.ui...)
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

function _cx_pressure_rate!(status, rate, p, grad, ue, div, gamma, conducting, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            advection = zero(gamma)
            for d in eachindex(grad)
                term, ok = _cht_product(ue[d][i], grad[d][i])
                updated = CUDA.add_rn(advection, term)
                ok && _cht_add_ok(advection, term, updated) || _ch_flag!(status, 10, i, d)
                advection = updated
            end
            weighted, a = _cht_product(gamma, p[i])
            compression, b = _cht_product(weighted, div[i])
            value = CUDA.sub_rn(-advection, compression)
            a && b && _cht_add_ok(-advection, -compression, value) || _ch_flag!(status, 10, i, 4)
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

function _cx_advance_pressure!(status, trial, p, rates, op, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            r = _ch_affine_candidate(op, p[i], map(a -> a[i], rates))
            r.resolved && _ch_supported(r.value) && r.value >= 0 || _ch_flag!(status, 10, i, 5)
            trial[i] = r.value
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
    _cx_spectral!(st, w.rates[stage], w.E)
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
    )
    return nothing
end

function _cx_evolve_pressure!(st, B, p, phase, h, heat_policy = _cx_policy(st))
    w = st.work
    a = w.adiabatic
    foreach(copyto!, B, phase.B)
    copyto!(p, phase.pe)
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
    hb = h / st.NB
    _cx_heat_interval(st, phase.n, hb)
    half, whole, finish = _CH._RK4Affine(hb, 2), _CH._RK4Affine(hb, 1), _CH._RK4Affine(hb, 6)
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
                (a.rates[stage],),
                op,
            )
        end
        _cx_coupled_rhs!(st, phase, w.trial, w.pe, 4, hb, heat_policy)
        _ch_launch!(st, "magnetic finish", _ch_affine!, length(p), B, B, w.rates, finish)
        _ch_launch!(st, "pressure finish", _cx_advance_pressure!, length(p), p, p, a.rates, finish)
        _cx_direction(st, B)
    end
    return nothing
end

# The otherwise idle frozen arrays hold a second, independently recomputed
# endpoint. Never reuse either the opening record or the accepted fields.
function _cx_replay_pressure!(st, f, h, heat_policy)
    r = f.opening
    w = st.work
    _ch_launch!(st, "pressure history", _ch_vector_values!, length(f.pe), _cx_opening_arrays(r))
    _cx_magnetic(st, r.B)
    _cx_evolve_pressure!(st, w.frozen_ui, w.frozen_n, r, h, heat_policy)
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
