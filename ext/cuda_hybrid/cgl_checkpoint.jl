const _CH_CGL_FIELD_KEYS = (:magnitude, :parallel, :stress, :divergence)
const _CH_CGL_OPENING_KEYS = (:opening_time, :B, :density, :velocity)

_chg_host_fields(g) = (
    magnitude = Array(g.magnitude),
    parallel = Array(g.parallel),
    stress = map(Array, g.stress),
    divergence = map(Array, g.divergence),
)

function _chg_host_checkpoint(st)
    cgl = st.cgl::_CHCGL
    opening = cgl.previous
    latest = if st.step == 0
        nothing
    else
        (
            opening_time = cgl.opening_time,
            B = map(Array, opening.B),
            density = Array(opening.density),
            velocity = map(Array, opening.velocity),
        )
    end
    return (fields = _chg_host_fields(cgl.accepted), latest = latest)
end

function _chg_admit_checkpoint(s, st, arrays)
    _ch_keys(s.gyrotropic, (:fields, :latest))
    f = s.gyrotropic.fields
    _ch_keys(f, _CH_CGL_FIELD_KEYS)
    f.stress isa NTuple{3,Vector{Float64}} && f.divergence isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("CUDA hybrid CGL stress and divergence require three host components"))
    physical = (f.magnitude, f.parallel, f.stress..., f.divergence...)
    foreach(a -> _ch_host_vector(a, Float64, st.g.n[1]), physical)
    _ch_host_supported(physical)
    all(>=(_CH_CGL_MINIMUM_B), f.magnitude) && all(>=(0), f.parallel) ||
        throw(ArgumentError("CUDA hybrid checkpoint CGL magnitude or parallel pressure is invalid"))
    append!(arrays, physical)
    opening = s.gyrotropic.latest
    if s.step == 0
        opening === nothing ||
            throw(ArgumentError("CUDA hybrid initial CGL phase has no opening history"))
        return nothing
    end
    _ch_keys(opening, _CH_CGL_OPENING_KEYS)
    t = opening.opening_time
    t isa Float64 &&
        isfinite(t) &&
        0 <= t < s.time &&
        _ch_rk4_opening(t, s.step, s.configuration.NB) ||
        throw(ArgumentError("CUDA hybrid CGL opening clock is invalid"))
    _ch_fixed_step(s.last_dt, s.configuration.NB)
    time, count = _CH._validated_step_clock(t, s.step - 1, s.last_dt)
    isequal(time, s.time) && count == s.step ||
        throw(ArgumentError("CUDA hybrid CGL opening clock and accepted interval differ"))
    opening.B isa NTuple{3,Vector{Float64}} && opening.velocity isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("CUDA hybrid CGL opening B and velocity require three host components"))
    frozen = (opening.B..., opening.density, opening.velocity...)
    foreach(a -> _ch_host_vector(a, Float64, st.g.n[1]), frozen)
    _ch_host_supported(frozen)
    all(>=(st.model.nfloor), opening.density) && isequal(opening.B[1], s.fields.B[1]) || throw(
        ArgumentError("CUDA hybrid CGL frozen density or opening Bx is outside the saved phase"),
    )
    append!(arrays, frozen)
    return nothing
end

# Reproduce the latest magnetic cycle before writing or adopting a
# record. Only private B and stage storage may change if replay fails.
function _chg_replay_stages!(st, history, fields, h, policy)
    w, B = st.work, st.candidate.B
    foreach(copyto!, B, history.B)
    copyto!(w.frozen_n, history.density)
    foreach(copyto!, w.frozen_ui, history.velocity)
    _chg_density_inverse!(st, w.ninv, w.frozen_n)
    rhs!(s, out, b) = _ch_rhs!(s, out, b, policy)
    _ch_advance_B!(st, B, h, rhs!)
    _ch_launch!(
        st,
        "CUDA hybrid latest CGL magnetic RK4 stages do not replay",
        _cye_replay_fields!,
        length(fields.n),
        B,
        fields.B,
    )
    return nothing
end

function _chg_replay!(st, s, fields)
    w, count = st.work, st.g.n[1]
    extras = _chg_fields(count)
    _chg_density_inverse!(st, w.ninv, fields.n)
    _chg_stage!(
        st,
        extras,
        w.pe,
        w.gradp[1],
        w.E,
        w.J,
        fields.B,
        fields.n,
        fields.ui,
        w.ninv,
        s.policy,
    )
    isequal(Array(w.pe), s.fields.pe) &&
        isequal(Array(w.gradp[1]), s.fields.gradp[1]) &&
        isequal(Array(w.ninv), s.fields.ninv) &&
        isequal(_chg_host_fields(extras), s.gyrotropic.fields) || throw(
        ArgumentError("CUDA hybrid CGL pressures, stress, divergence or reciprocal do not replay"),
    )
    _ch_launch!(
        st,
        "CGL endpoint Ohm/current replay",
        _ch_same_ohm_fields!,
        count,
        w.E,
        w.J,
        fields.E,
        fields.J,
    )
    saved = s.gyrotropic.latest
    saved === nothing && return extras, nothing, 0.0, s.policy
    history = _CHCGLOpening(
        map(_ch_device_vector, saved.B),
        _ch_device_vector(saved.density),
        map(_ch_device_vector, saved.velocity),
    )
    _chg_replay_stages!(st, history, fields, s.last_dt, s.policy)
    return extras, history, saved.opening_time, s.policy
end

function _chg_host_diagnostics(s)
    Q = _CH._exact_rational
    cfg, saved = s.configuration.cgl, s.gyrotropic.fields
    perp_coeff, par_coeff = Q(cfg.perpendicular), Q(cfg.parallel)
    perpendicular_error = parallel_error = zero(perp_coeff)
    perp, par = s.fields.pe, saved.parallel
    for i in eachindex(perp)
        n, b = Q(s.fields.n[i]), Q(saved.magnitude[i])
        perpendicular_error = max(perpendicular_error, abs(Q(perp[i]) / (n * b) - perp_coeff))
        parallel_error = max(parallel_error, abs(Q(par[i]) * b^2 / n^3 - par_coeff))
    end
    internal =
        prod(Q, s.configuration.dx) * (_CH._exact_float_sum(perp) + _CH._exact_float_sum(par) / 2)
    return (
        represented_electron_internal = _CH._from_exact(eltype(perp), internal),
        represented_electron_internal_exact = internal,
        cgl_invariants = (
            perpendicular = cfg.perpendicular,
            parallel = cfg.parallel,
            perpendicular_max_defect_exact = perpendicular_error,
            parallel_max_defect_exact = parallel_error,
        ),
        cgl_divergence_max = map(a -> maximum(abs, a), get(saved, :divergence, s.fields.gradp)),
    )
end
