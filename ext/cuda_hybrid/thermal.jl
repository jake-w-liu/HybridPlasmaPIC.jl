_cht_phase(n) = _CHThermalPhase(
    _ch_vector3(n),
    _ch_float(n),
    _ch_float(n),
    _ch_vector3(n),
    _ch_float(n),
    _ch_float(n),
)

_cht_storage(n, spectral) = _CHThermal(
    spectral,
    _cht_phase(n),
    _cht_phase(n),
    _CHThermalWork(
        _ch_float(n),
        _ch_float(n),
        _ch_float(n),
        _ch_float(n),
        _ch_float(n),
        ntuple(_ -> _ch_float(n), 4),
        ntuple(_ -> _ch_float(n), 4),
        ntuple(_ -> _ch_float(n), 4),
    ),
    0.0,
)

@inline _cht_add_ok(a, b, result) = _ch_supported(result) && (!iszero(result) || a == -b)
@inline function _cht_product(a, b)
    value = CUDA.mul_rn(a, b)
    return value, _ch_supported(value) && !_CH._deposition_product_lost(a, b, value)
end

function _cht_pressure_values!(status, pressure, count)
    i = _ch_index()
    if i <= count
        p = @inbounds pressure[i]
        _ch_supported(p) && p >= 0 || _ch_flag!(status, 10, i, 1)
    end
    return nothing
end

function _cht_density_inverse!(status, ninv, density, pressure, nfloor, count)
    i = _ch_index()
    if i <= count
        n, p = @inbounds density[i], pressure[i]
        if !(_ch_supported(n) && n >= nfloor && _ch_supported(p) && p >= 0)
            _ch_flag!(status, 10, i, 2)
            return nothing
        end
        inverse = _CH._hybrid_density_inverse(n, Float64, _CUDARNOps())
        _ch_supported(inverse) && inverse > 0 || _ch_flag!(status, 10, i, 3)
        @inbounds ninv[i] = inverse
    end
    return nothing
end

function _cht_pressure_prepare!(st, pressure, gradp, ninv, density)
    _ch_launch!(
        st,
        "live pressure and density",
        _cht_density_inverse!,
        st.g.n[1],
        ninv,
        density,
        pressure,
        st.model.nfloor,
    )
    _ch_gradient!(st, gradp[1], pressure)
    return nothing
end

@inline function _cht_tensor_coefficient(b, parallel, perpendicular)
    parallel == perpendicular && return parallel, true
    magnitude = max(abs(b[1]), abs(b[2]), abs(b[3]))
    _ch_supported(magnitude) && magnitude > 0 || return 0.0, false
    x, y, z = map(v -> CUDA.div_rn(v, magnitude), b)
    xx, okx = _cht_product(x, x)
    yy, oky = _cht_product(y, y)
    zz, okz = _cht_product(z, z)
    transverse = CUDA.add_rn(yy, zz)
    norm2 = CUDA.add_rn(xx, transverse)
    f, g = CUDA.div_rn(xx, norm2), CUDA.div_rn(transverse, norm2)
    a, oka = _cht_product(parallel, f)
    c, okc = _cht_product(perpendicular, g)
    k = CUDA.add_rn(a, c)
    valid =
        (iszero(b[1]) || !iszero(f)) &&
        (iszero(b[2]) || !iszero(y)) &&
        (iszero(b[3]) || !iszero(z)) &&
        okx &&
        oky &&
        okz &&
        (iszero(transverse) || !iszero(g)) &&
        oka &&
        okc &&
        _cht_add_ok(a, c, k)
    # The contraction is a convex average. Bound only its floating-point
    # materialization to the closed range of the supplied coefficients.
    return clamp(k, min(parallel, perpendicular), max(parallel, perpendicular)), valid
end

function _cht_direction!(status, conductivity, B, parallel, perpendicular, count)
    i = _ch_index()
    if i <= count
        b = @inbounds (B[1][i], B[2][i], B[3][i])
        k, valid = _cht_tensor_coefficient(b, parallel, perpendicular)
        valid || _ch_flag!(status, 10, i, 4)
        @inbounds conductivity[i] = k
    end
    return nothing
end

function _cht_check_direction!(st, B)
    closure = st.model.closure
    closure.κ_parallel == closure.κ_perpendicular && return nothing
    _ch_launch!(
        st,
        "anisotropic field direction",
        _cht_direction!,
        st.g.n[1],
        st.thermal.work.conductivity,
        B,
        closure.κ_parallel,
        closure.κ_perpendicular,
    )
    return nothing
end

function _cht_temperature!(status, temperature, pressure, density, count)
    i = _ch_index()
    if i <= count
        p, n = @inbounds pressure[i], density[i]
        t = CUDA.div_rn(p, n)
        _ch_supported(t) && t >= 0 && (iszero(p) || t > 0) || _ch_flag!(status, 10, i, 5)
        @inbounds temperature[i] = t
    end
    return nothing
end

function _cht_faces!(status, exchange, conductivity, temperature, factor, count)
    i = _ch_index()
    if i <= count
        j = i == count ? 1 : i + 1
        @inbounds begin
            lo, hi = minmax(conductivity[i], conductivity[j])
            # The half-difference can be subnormal even for normal endpoints.
            # Monotonicity and the endpoint clamp bound the represented face.
            average = min(hi, CUDA.add_rn(lo, CUDA.mul_rn(0.5, CUDA.sub_rn(hi, lo))))
            d = CUDA.sub_rn(temperature[j], temperature[i])
            a, oka = _cht_product(factor, average)
            value, ok = _cht_product(a, d)
            _cht_add_ok(temperature[j], -temperature[i], d) && oka && ok ||
                _ch_flag!(status, 10, i, 6)
            exchange[i] = value
        end
    end
    return nothing
end

# D is the skew derivative, N the even Nyquist projector times |k|.
# Re[(D+iN) K (D+iN) T] = D K D T - N K N T. Both channels
# use the same local tensor projection and neither loses the even mode.
function _cht_symbol!(status, out, input, ik, nyquist, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            k = iseven(count) && i == count ÷ 2 + 1 ? nyquist : imag(ik[i])
            value = input[i] * complex(0.0, k)
            isfinite(value) || _ch_flag!(status, 10, i, 10)
            out[i] = value
        end
    end
    return nothing
end

function _cht_flux!(status, input, gradient, conductivity, normalization, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            slope = gradient[i] * normalization
            # The imaginary channel is pure transform noise on odd grids.
            realflux, ok1 = _cht_product(real(slope), conductivity[i])
            imagflux, ok2 = _cht_product(iseven(count) ? imag(slope) : 0.0, conductivity[i])
            ok1 && ok2 || _ch_flag!(status, 10, i, 11)
            input[i] = complex(realflux, imagflux)
        end
    end
    return nothing
end

function _cht_source!(status, heat, mean, factor, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            difference = CUDA.sub_rn(heat[i], mean)
            value, valid = _cht_product(factor, difference)
            valid && _cht_add_ok(heat[i], -mean, difference) || _ch_flag!(status, 10, i, 12)
            heat[i] = value
        end
    end
    return nothing
end

function _cht_spectral_heat!(st, work, factor)
    n, fft = st.g.n[1], st.fourier
    kmax = maximum(abs, st.g.metadata.kfull[1])
    # Remove the constant mode before the first transform.
    temperature = work.temperature
    reference = minimum(temperature)
    temperature .-= reference
    scale = _ch_fft_scale(st, (temperature,), kmax)
    _ch_forward!(st, temperature, scale)
    _ch_launch!(
        st,
        "temperature symbol",
        _cht_symbol!,
        n,
        fft.accumulator,
        fft.input,
        st.g.ik,
        kmax,
    )
    LinearAlgebra.mul!(fft.accumulator, fft.inverse, fft.accumulator)
    _ch_launch!(
        st,
        "conductive flux",
        _cht_flux!,
        n,
        fft.input,
        fft.accumulator,
        work.conductivity,
        1.0 / n,
    )
    LinearAlgebra.mul!(fft.input, fft.forward, fft.input)
    _ch_launch!(st, "heat symbol", _cht_symbol!, n, fft.accumulator, fft.input, st.g.ik, kmax)
    heat = work.face_exchange
    _ch_inverse_store!(st, heat, scale)
    _ch_launch!(st, "conservative heat", _cht_source!, n, heat, sum(heat) / n, factor)
    return nothing
end

function _cht_rates!(
    status,
    total,
    adiabatic,
    conduction,
    pressure,
    dp,
    ux,
    divu,
    face_exchange,
    gamma,
    active,
    spectral,
    count,
)
    i = _ch_index()
    if i <= count
        j = i == 1 ? count : i - 1
        @inbounds begin
            advect, oka = _cht_product(-ux[i], dp[i])
            strain, okb = _cht_product(-gamma, divu[i])
            compress, okc = _cht_product(strain, pressure[i])
            a = CUDA.add_rn(advect, compress)
            right, left =
                active ? (face_exchange[i], spectral ? 0.0 : face_exchange[j]) : (0.0, 0.0)
            c = CUDA.sub_rn(right, left)
            value = CUDA.add_rn(a, c)
            oka &&
                okb &&
                okc &&
                _cht_add_ok(advect, compress, a) &&
                _cht_add_ok(right, -left, c) &&
                _cht_add_ok(a, c, value) || _ch_flag!(status, 10, i, 7)
            adiabatic[i], conduction[i], total[i] = a, c, value
        end
    end
    return nothing
end

function _cht_trial_pressure!(status, trial, pressure, rate, op, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            r = _CH._rk4_affine_native(op, pressure[i], rate[i], _CUDARNOps())
            r.resolved && _ch_supported(r.value) && r.value >= 0 || _ch_flag!(status, 10, i, 8)
            trial[i] = r.value
        end
    end
    return nothing
end

@inline function _cht_rk_finish(op, initial, rates, i)
    @inbounds return _CH._rk4_affine_native(
        op,
        initial,
        rates[1][i],
        rates[2][i],
        rates[3][i],
        rates[4][i],
        _CUDARNOps(),
    )
end

function _cht_finish!(status, pressure, adiabatic, conduction, rp, ra, rc, op, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            p = _cht_rk_finish(op, pressure[i], rp, i)
            a = _cht_rk_finish(op, adiabatic[i], ra, i)
            c = _cht_rk_finish(op, conduction[i], rc, i)
            p.resolved &&
                a.resolved &&
                c.resolved &&
                p.value >= 0 &&
                _ch_supported(p.value) &&
                _ch_supported(a.value) &&
                _ch_supported(c.value) || _ch_flag!(status, 10, i, 9)
            pressure[i], adiabatic[i], conduction[i] = p.value, a.value, c.value
        end
    end
    return nothing
end

function _cht_factor(st, density, h)
    closure, Q = st.model.closure, _CH._exact_rational
    kmax = max(closure.κ_parallel, closure.κ_perpendicular)
    iszero(kmax) && return 0.0
    nmin = minimum(density)
    _ch_supported(nmin) && nmin >= st.model.nfloor ||
        throw(ArgumentError("CUDA hybrid conduction requires admitted frozen density"))
    if st.thermal.spectral
        wave = maximum(abs, st.g.metadata.kfull[1])
        factor = _ch_positive("electron spectral pressure factor", closure.γ - 1)
        Q(h) * Q(factor) * Q(kmax) * Q(wave)^2 < (557 // 200) * Q(nmin) ||
            throw(ArgumentError("CUDA hybrid spectral heat exceeds the strict RK4 diffusion bound"))
        return factor
    end
    exact = (Q(closure.γ) - 1) / Q(st.g.dx[1])^2
    factor = _ch_positive("electron face pressure factor", _CH._from_exact(Float64, exact))
    2 * Q(h) * Q(factor) * Q(kmax) <= Q(nmin) ||
        throw(ArgumentError("CUDA hybrid conduction exceeds the explicit periodic face heat bound"))
    return factor
end

function _cht_rhs!(st, B, p, dB, phase, stage, factor)
    w, thermal = st.work, st.thermal.work
    n, u = phase.frozen_density, phase.frozen_velocity
    count = st.g.n[1]
    _ch_gradient!(st, w.gradp[1], p)
    _ch_constitutive!(st, w.E, w.J, B, u, w.gradp, w.ninv)
    _ch_curl!(st, dB, w.E)
    _ch_launch!(st, "thermal Faraday sign", _ch_negate!, count, dB)
    active = !iszero(factor)
    closure = st.model.closure
    if active
        _ch_launch!(
            st,
            "anisotropic conductivity",
            _cht_direction!,
            count,
            thermal.conductivity,
            B,
            closure.κ_parallel,
            closure.κ_perpendicular,
        )
        _ch_launch!(st, "thermal quotient", _cht_temperature!, count, thermal.temperature, p, n)
        if st.thermal.spectral
            _cht_spectral_heat!(st, thermal, factor)
        else
            _ch_launch!(
                st,
                "paired thermal face exchange",
                _cht_faces!,
                count,
                thermal.face_exchange,
                thermal.conductivity,
                thermal.temperature,
                factor,
            )
        end
    end
    _ch_launch!(
        st,
        "electron pressure rates",
        _cht_rates!,
        count,
        thermal.total[stage],
        thermal.adiabatic[stage],
        thermal.conduction[stage],
        p,
        w.gradp[1],
        u[1],
        thermal.divu,
        thermal.face_exchange,
        closure.γ,
        active,
        st.thermal.spectral,
    )
    return nothing
end

function _cht_evolve!(st, B, pressure, phase, h)
    w, thermal = st.work, st.thermal.work
    hb = h / st.NB
    factor = _cht_factor(st, phase.frozen_density, hb)
    half, whole, finish = _CH._RK4Affine(hb, 2), _CH._RK4Affine(hb, 1), _CH._RK4Affine(hb, 6)
    count = st.g.n[1]
    fill!(phase.adiabatic, 0.0)
    fill!(phase.conduction, 0.0)
    _ch_launch!(
        st,
        "thermal frozen density and opening pressure",
        _cht_density_inverse!,
        count,
        w.ninv,
        phase.frozen_density,
        pressure,
        st.model.nfloor,
    )
    _ch_gradient!(st, thermal.divu, phase.frozen_velocity[1])
    for _ = 1:st.NB
        for stage = 1:4
            b = stage == 1 ? B : w.trial
            p = stage == 1 ? pressure : thermal.trial
            _cht_rhs!(st, b, p, w.rates[stage], phase, stage, factor)
            if stage < 4
                op = stage == 3 ? whole : half
                _ch_launch!(
                    st,
                    "thermal RK4 magnetic stage",
                    _ch_affine!,
                    count,
                    w.trial,
                    B,
                    (w.rates[stage],),
                    op,
                )
                _ch_launch!(
                    st,
                    "thermal RK4 pressure stage",
                    _cht_trial_pressure!,
                    count,
                    thermal.trial,
                    pressure,
                    thermal.total[stage],
                    op,
                )
            end
        end
        _ch_launch!(st, "thermal RK4 magnetic finish", _ch_affine!, count, B, B, w.rates, finish)
        _ch_launch!(
            st,
            "thermal RK4 pressure/work finish",
            _cht_finish!,
            count,
            pressure,
            phase.adiabatic,
            phase.conduction,
            thermal.total,
            thermal.adiabatic,
            thermal.conduction,
            finish,
        )
    end
    return nothing
end

function _cht_advance!(st, f, h)
    phase = st.thermal.candidate
    foreach(copyto!, phase.opening_B, f.B)
    copyto!(phase.opening_pressure, f.pe)
    copyto!(phase.frozen_density, st.work.frozen_n)
    foreach(copyto!, phase.frozen_velocity, st.work.frozen_ui)
    _cht_evolve!(st, f.B, f.pe, phase, h)
    return phase, st.time
end
