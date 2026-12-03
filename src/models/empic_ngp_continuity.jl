function _empic1d_ngp_macro_range(ik, charge, impulse)
    residual = scale = zero(_EMPIC1DNGPQ)
    for i in eachindex(ik, charge, impulse)
        iszero(ik[i]) && continue
        divergence = _spectral_exact_complex(ik[i]) * impulse[i]
        residual = max(residual, _empic1d_jump_magnitude(charge[i] + divergence))
        scale = max(scale, _empic1d_jump_magnitude(charge[i]), _empic1d_jump_magnitude(divergence))
    end
    return (residual = residual / length(ik), scale = scale / length(ik))
end

function _empic1d_ngp_macro_fft_closure(g, accepted, charge, impulse, meter)
    ik = only(g.ik)
    sum_charge = fill(zero(Complex{_EMPIC1DNGPQ}), length(ik))
    sum_impulse = copy(sum_charge)
    Q = _exact_rational
    for row in accepted
        jump = row.result.jump
        jump === nothing && continue
        charge_j = _empic1d_jump_spectrum(jump.charge_delta, g, meter)
        impulse_j = _empic1d_jump_spectrum(map(Q, jump.impulse), g, meter)
        observed = _empic1d_ngp_macro_range(ik, charge_j, impulse_j)
        observed.residual == jump.continuity.residual && observed.scale == jump.continuity.scale ||
            throw(ArgumentError("one-sided NGP jump spectrum differs from its accepted receipt"))
        for i in eachindex(ik)
            sum_charge[i] += charge_j[i]
            sum_impulse[i] += impulse_j[i]
        end
    end
    charge_error = divergence_error = zero(_EMPIC1DNGPQ)
    for i in eachindex(ik)
        iszero(ik[i]) && continue
        charge_error = max(charge_error, _empic1d_jump_magnitude(charge[i] - sum_charge[i]))
        difference = _spectral_exact_complex(ik[i]) * (impulse[i] - sum_impulse[i])
        divergence_error = max(divergence_error, _empic1d_jump_magnitude(difference))
    end
    n = length(ik)
    return (charge = charge_error / n, divergence = divergence_error / n)
end

function _empic1d_ngp_macro_continuity(
    g::FourierGrid{1,T},
    rho0::Vector{T},
    rho1::Vector{T},
    accepted,
    meter,
) where {T}
    Q = _exact_rational
    n = only(g.n)
    ik = only(g.ik)
    iszero(first(ik)) ||
        throw(ArgumentError("one-sided NGP macro requires a derivative with zero DC"))
    _ec_charge!(meter, :report_cells, Base.checked_mul(2, n))
    z = zero(_EMPIC1DNGPQ)
    delta = map((a, b) -> a == b ? z : Q(b) - Q(a), rho0, rho1)
    impulse = fill(z, n)
    smooth_elapsed = smooth_dc = component_scale = range_bound = dc_bound = null_bound = z
    carried = rho0
    for row in accepted
        result = row.result
        smooth, jump = result.smooth, result.jump
        if smooth !== nothing
            fields = smooth.high.fields
            Jx = first(fields.Jx)
            isequal(smooth.origin.fields.rho_n, carried) &&
                isequal(smooth.origin.fields.rho_np1, carried) &&
                isequal(fields.rho_n, carried) &&
                isequal(fields.rho_np1, carried) &&
                all(j -> isequal(j, Jx), fields.Jx) ||
                throw(ArgumentError("one-sided NGP smooth macro charge or current differs"))
            h = Q(smooth.dt)
            smooth_elapsed += h
            smooth_dc += h * Q(Jx)
        end
        if jump !== nothing
            isequal(jump.charge_before, carried) ||
                throw(ArgumentError("one-sided NGP macro jump has a different opening charge"))
            for i in eachindex(delta)
                a, b = jump.charge_before[i], jump.charge_after[i]
                transferred = a == b ? z : Q(b) - Q(a)
                transferred == jump.charge_delta[i] ||
                    throw(ArgumentError("one-sided NGP macro jump charge delta differs"))
                current = jump.impulse[i]
                iszero(current) || (impulse[i] += Q(current))
            end
            carried = jump.charge_after
            component_scale += jump.continuity.scale
            range_bound += jump.continuity.bound
            dc_bound += jump.dc_charge.admission.bound
            null_bound += jump.excluded.impulse.bound
        end
        isequal(result.phase.charge, carried) ||
            throw(ArgumentError("one-sided NGP macro row has a different closing charge"))
    end
    # Neighboring receipts share exact endpoint charge. The checked jumps
    # therefore telescope to the difference of the two macro endpoints.
    isequal(carried, rho1) ||
        throw(ArgumentError("one-sided NGP macro endpoint charge does not telescope"))

    charge_hat = _empic1d_jump_spectrum(delta, g, meter)
    impulse_hat = _empic1d_jump_spectrum(impulse, g, meter)
    observed = _empic1d_ngp_macro_range(ik, charge_hat, impulse_hat)
    # The range norm is subadditive. Exact endpoint operands can take a
    # different rounded FFT path from the separately observed jump operands.
    closure = if observed.residual > range_bound
        _empic1d_ngp_macro_fft_closure(g, accepted, charge_hat, impulse_hat, meter)
    else
        nothing
    end
    bound = range_bound + (closure === nothing ? z : closure.charge + closure.divergence)
    observed.residual <= bound ||
        throw(ArgumentError("one-sided NGP macro range continuity exceeds its component bounds"))

    dc_charge = real(charge_hat[1]) / n
    dc_leak = real(impulse_hat[1]) / n
    abs(dc_charge) <= dc_bound && abs(dc_leak) <= null_bound ||
        throw(ArgumentError("one-sided NGP macro DC charge or jump leakage exceeds its bounds"))
    nyquist = if iseven(n) && iszero(ik[n÷2+1])
        k = n ÷ 2 + 1
        leak = real(impulse_hat[k]) / n
        abs(leak) <= null_bound ||
            throw(ArgumentError("one-sided NGP macro Nyquist impulse exceeds its bound"))
        (charge_delta = real(charge_hat[k]) / n, impulse = leak, impulse_bound = null_bound)
    else
        nothing
    end
    impulse .+= smooth_dc
    scale = max(component_scale, observed.scale)
    return (;
        relative = observed.residual / (iszero(scale) ? one(scale) : scale),
        absolute = observed.residual,
        scale,
        observed_scale = observed.scale,
        bound,
        component_bound = range_bound,
        fft_closure = closure,
        elapsed = smooth_elapsed,
        charge_delta = delta,
        impulse,
        dc = (
            charge_delta = dc_charge,
            charge_bound = dc_bound,
            smooth_impulse = smooth_dc,
            jump_leak = dc_leak,
            jump_bound = null_bound,
            impulse = smooth_dc + dc_leak,
        ),
        nyquist,
    )
end
