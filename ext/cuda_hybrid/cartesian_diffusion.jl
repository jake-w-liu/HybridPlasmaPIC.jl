# The odd derivatives in the two curls remove an even Nyquist along
# their own axis. The intervening Laplacian still sees the full wave
# number along every axis. In D > 1 a mode can carry both symbols.
const _CXBound = @NamedTuple{speed::Float64, field::Float64, inverse_density::Float64}
_cx_diffusive(c) = haskey(c, :dissipation)
_cx_hyper(c) = _cx_diffusive(c) && !_ch_zero(c.etaH)

_cx_mixture(c) = haskey(c, :charge_ratios)
_cx_prescribed_recoil(c) = _cx_diffusive(c) && !_cx_transport(c) && !_cx_mixture(c)
_cx_separate_force(c) = _cx_diffusive(c) && !_cx_mixture(c)
_cx_recoil_configuration(st, c, legacy = st.legacy_recoil) =
    _cx_prescribed_recoil(c) && !legacy ? (; c..., recoil = :direct_ideal) : c

function _cx_diffusion(T, model, metadata, rows, h, NB, species_drag)
    mixed = length(rows) > 1 && !iszero(model.η)
    if mixed
        species_drag === :charge_weighted || throw(
            ArgumentError("Cartesian CUDA Ohmic mixtures require species_drag = :charge_weighted"),
        )
    elseif species_drag !== nothing
        throw(ArgumentError("species_drag requires a resistive ion mixture"))
    end
    iszero(model.η) && iszero(model.ηH) && return (;), nothing
    eta = iszero(model.η) ? zero(T) : _cx_normal(T(model.η), "resistivity")
    etaH = iszero(model.ηH) ? zero(T) : _cx_normal(T(model.ηH), "hyperresistivity")
    config = if mixed
        largest = maximum(ps -> ps.q, rows)
        charge_ratios = Tuple(_cx_normal(ps.q / largest, "ratio of ion charges") for ps in rows)
        (; eta, etaH, dissipation = _CH_FRICTION_POLICY, charge_ratios)
    else
        (; eta, etaH, dissipation = _CH_DISSIPATION_POLICY)
    end
    Q = _CH._exact_rational
    k = map(a -> Q(maximum(abs, a)), metadata.kvec)
    full = map(a -> Q(maximum(abs, a)), metadata.kfull)
    decay = sum(abs2, k) * (Q(eta) + Q(etaH) * sum(abs2, full))
    _ch_dissipation_interval(decay, h, NB)
    laplace_gain = if iszero(etaH)
        zero(T)
    else
        all(a -> all(_ch_supported, a), metadata.kfull) ||
            throw(ArgumentError("CUDA hybrid invalid full wavenumber"))
        _cx_normal(T(_CH.SpectralOperators._laplacian_gain(metadata.kfull)), "Laplacian gain")
    end
    return config, (; decay, odd = sum(k), laplace_gain)
end

function _cx_bound(st, h, r)
    r isa _CXBound &&
        _ch_supported(r.speed) &&
        r.speed >= 0 &&
        _ch_supported(r.field) &&
        r.field >= 0 &&
        _ch_supported(r.inverse_density) &&
        r.inverse_density > 0 ||
        throw(ArgumentError("Cartesian CUDA hybrid invalid frozen magnetic rates"))
    Q = _CH._exact_rational
    d = st.g.diffusion
    a = _ch_dissipation_interval(d.decay, h, st.NB)
    # |k⋅u| <= ||k||₁ ||u||∞ and |k| |k⋅B| <= ||k||₁² ||B||∞.
    b = Q(h / st.NB) * (d.odd * Q(r.speed) + d.odd^2 * Q(r.field) * Q(r.inverse_density))
    _ch_rk4_stability(a, b)
    return r
end

function _cx_frozen_rates(st, B, h, velocity = st.work.frozen_ui)
    _cx_diffusive(st.configuration) || return nothing
    peak(v) = Float64(maximum(a -> maximum(abs, a), v))
    r = (speed = peak(velocity), field = peak(B), inverse_density = Float64(maximum(st.work.ninv)))
    return _cx_bound(st, h, r)
end

function _cx_check_rates(st, step, h, rates)
    if !_cx_diffusive(st.configuration) || iszero(step)
        rates === nothing || throw(ArgumentError("unexpected Cartesian CUDA diffusion receipt"))
    else
        _cx_bound(st, h, rates)
    end
    return nothing
end

function _cx_laplace_modes!(status, out, inputs, full, component, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            I = CartesianIndices(size(out))[i]
            v = inputs[component][i]
            re = im = zero(real(v))
            for d = 1:length(full)
                k = full[d][I[d]]
                re = CUDA.add_rn(re, _ch_laplacian_component(status, real(v), k, i, component))
                im = CUDA.add_rn(im, _ch_laplacian_component(status, imag(v), k, i, component))
            end
            _ch_supported(re) && _ch_supported(im) || _ch_flag!(status, 8, i, component)
            out[i] = complex(re, im)
        end
    end
    return nothing
end

function _cx_current_laplacian!(st, J)
    lap = st.work.lap
    lap === nothing || _cx_spectral!(st, lap, J, Val(:laplacian))
    return lap
end

# The endpoint E includes the electric field due to electron drag.
# Remove that part only from the field interpolated to ions. The
# reaction is equal for all ions when only hyperresistivity is active.
function _cx_ion_field!(st, f, s; opening = false)
    c = st.configuration
    _cx_diffusive(c) || return f.E
    drag = f.friction
    out = st.work.trial
    if drag === nothing && !st.legacy_recoil
        # A fresh endpoint just produced both fields in the same kernel.
        !opening && return f.Eforce
        s > 1 && return out
        # Reconstruct the force directly. Subtracting eta*J from the
        # rounded total electric field can erase the entire ideal force.
        z = zero(st.dt)
        _ch_launch!(
            st,
            "ideal ion force",
            _ch_ohm!,
            length(f.n),
            st.work.E,
            f.ui,
            f.B,
            f.J,
            f.gradp,
            f.ninv,
            z,
            z,
            nothing,
            nothing,
            out,
            Val(true),
        )
        _ch_launch!(st, "ideal force replay", _cye_replay_fields!, length(f.n), out, f.Eforce)
        return out
    end
    s > 1 && drag === nothing && return out
    # Regenerate the opening Laplacian once, even for an empty first species.
    # A previous rejected trial may have overwritten that workspace.
    lap = opening && s == 1 ? _cx_current_laplacian!(st, f.J) : st.work.lap
    _ch_launch!(
        st,
        "ion recoil",
        _ch_remove_resistance!,
        length(f.n),
        out,
        f.E,
        f.J,
        c.eta,
        c.etaH,
        lap,
        drag === nothing ? nothing : drag.parts[s],
        drag === nothing ? nothing : drag.slips[s],
    )
    return out
end
