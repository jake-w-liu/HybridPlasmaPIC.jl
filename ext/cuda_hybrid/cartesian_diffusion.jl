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

# The velocity, B and reciprocal density are live together just before
# RK4. The four FFT arrays are idle, so two pairs of complex planes can
# alternate partial maxima. Only the final small vector crosses to host.
function _cx_maxima!(out, decision, source, velocity, field, count)
    T = eltype(decision)
    lane = Int(CUDA.threadIdx().x)
    i = _ch_index()
    tile = CUDA.CuStaticSharedArray(T, (_CH_EXTENT_TILE, 3))
    @inbounds begin
        v = b = q = zero(T)
        if i <= count
            if velocity === nothing
                pair = source[1][i]
                v, b, q = real(pair), imag(pair), real(source[2][i])
            else
                for j = 1:3
                    v = max(v, abs(velocity[j][i]))
                    b = max(b, abs(field[j][i]))
                end
                q = source[i]
                # Make an invalid sample dominate the reduction, including
                # when the other blocks are finite and positive.
                if !(isfinite(v) && isfinite(b) && isfinite(q) && q > 0)
                    q = T(Inf)
                end
            end
        end
        tile[lane, 1], tile[lane, 2], tile[lane, 3] = v, b, q
        width = _CH_EXTENT_TILE ÷ 2
        while width > 0
            CUDA.sync_threads()
            if lane <= width
                for j = 1:3
                    tile[lane, j] = max(tile[lane, j], tile[lane+width, j])
                end
            end
            width ÷= 2
        end
        if lane == 1
            if count <= _CH_EXTENT_TILE
                decision[1], decision[2], decision[3], decision[4] =
                    tile[1, 1], tile[1, 2], tile[1, 3], zero(T)
            else
                block = Int(CUDA.blockIdx().x)
                out[1][block] = complex(tile[1, 1], tile[1, 2])
                out[2][block] = complex(tile[1, 3])
            end
        end
    end
    return nothing
end

function _cx_maxima(fft, velocity, field, ninv)
    n = length(ninv)
    a = (fft.inputs[1], fft.inputs[2])
    b = (fft.inputs[3], fft.accumulator)
    blocks = cld(n, _CH_EXTENT_TILE)
    CUDA.@cuda fastmath = false threads = _CH_EXTENT_TILE blocks = blocks _cx_maxima!(
        a,
        fft.decision,
        ninv,
        velocity,
        field,
        n,
    )
    while blocks > 1
        n = blocks
        blocks = cld(n, _CH_EXTENT_TILE)
        CUDA.@cuda fastmath = false threads = _CH_EXTENT_TILE blocks = blocks _cx_maxima!(
            b,
            fft.decision,
            a,
            nothing,
            nothing,
            n,
        )
        a, b = b, a
    end
    values = Array(fft.decision)
    return (
        speed = Float64(values[1]),
        field = Float64(values[2]),
        inverse_density = Float64(values[3]),
    )
end

function _cx_frozen_rates(st, B, h, velocity = st.work.frozen_ui)
    _cx_diffusive(st.configuration) || return nothing
    r = _cx_maxima(st.fourier, velocity, B, st.work.ninv)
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
