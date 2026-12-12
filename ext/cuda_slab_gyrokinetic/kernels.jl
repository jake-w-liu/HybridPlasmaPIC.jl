@inline _cgk_index(i, j, k, n) = i + n[1] * ((j - 1) + n[2] * (k - 1))

@inline function _cgk_ring_point(x, radius, cosphase, sinphase)
    return (CUDA.fma_rn(radius, cosphase, x[1]), CUDA.fma_rn(radius, sinphase, x[2]), x[3])
end

@inline function _cgk_chart(x, L, dx, n)
    xchart = _ch_tsc_chart(x[1], L[1], dx[1], n[1])
    ychart = _ch_tsc_chart(x[2], L[2], dx[2], n[2])
    zchart = _ch_tsc_chart(x[3], L[3], dx[3], n[3])
    charts = (xchart, ychart, zchart)
    base = ntuple(d -> charts[d][2], 3)
    index = ntuple(d -> ntuple(j -> _CH._wrapped_cell(base[d] + j - 2, n[d]), 3), 3)
    weights = ntuple(d -> _CH._tsc_weights(charts[d][1], base[d], _CUDARNOps()), 3)
    delta = ntuple(d -> CUDA.sub_rn(charts[d][1], Float64(base[d])), 3)
    valid = xchart[3] && ychart[3] && zchart[3]
    return index, weights, delta, valid
end

@inline function _cgk_deposit_point!(bins, qdensity, point, grid)
    all(_ch_supported, point) || return false
    rows, wf, _, valid = _cgk_chart(point, grid.L, grid.dx, grid.n)
    valid || return false
    for k = 1:3, j = 1:3, i = 1:3
        a, oka = _cye_product(qdensity, wf[1][i])
        b, okb = _cye_product(a, wf[2][j])
        c, okc = _cye_product(b, wf[3][k])
        oka && okb && okc || return false
        slot = _cgk_index(rows[1][i], rows[2][j], rows[3][k], grid.n)
        _cyp_bin_add!(bins, grid.size, slot, c)
    end
    return true
end

function _cgk_deposit!(status, bins, phase, X, vpar, mu, weight, radius, q, grid, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            x = (X[1][p], X[2][p], X[3][p])
            v, moment, w, r = vpar[p], mu[p], weight[p], radius[p]
        end
        valid =
            all(_ch_supported, (x..., v, moment, w, r)) &&
            moment >= 0 &&
            w >= 0 &&
            r >= 0 &&
            0 <= x[1] < grid.L[1] &&
            0 <= x[2] < grid.L[2] &&
            0 <= x[3] < grid.L[3]
        if !valid
            _ch_flag!(status, 1, p, 1)
            return nothing
        end
        charge, resolved = _cye_product(q, w)
        samples = iszero(r) ? 1 : length(phase[1])
        divisor = iszero(r) ? grid.cell_volume : grid.ring_volume
        density = CUDA.div_rn(charge, divisor)
        if !(resolved && _ch_supported(density) && (iszero(charge) || !iszero(density)))
            _ch_flag!(status, 2, p, 1)
            return nothing
        end
        for t = 1:samples
            @inbounds point = _cgk_ring_point(x, r, phase[1][t], phase[2][t])
            if !_cgk_deposit_point!(bins, density, point, grid)
                _ch_flag!(status, 2, p, 2)
                return nothing
            end
        end
    end
    return nothing
end

@inline function _cgk_gradient_component(phi, indices, weights, delta, grid, ::Val{D}) where {D}
    a, b = mod1(D + 1, 3), mod1(D + 2, 3)
    l = CUDA.sub_rn(delta[D], 0.5)
    r = CUDA.add_rn(delta[D], 0.5)
    total = 0.0
    @inbounds for j = 1:3, i = 1:3
        base = Base.setindex(Base.setindex((1, 1, 1), indices[a][i], a), indices[b][j], b)
        left = Base.setindex(base, indices[D][1], D)
        center = Base.setindex(base, indices[D][2], D)
        right = Base.setindex(base, indices[D][3], D)
        mid = phi[_cgk_index(center..., grid.n)]
        dl = CUDA.sub_rn(phi[_cgk_index(left..., grid.n)], mid)
        dr = CUDA.sub_rn(phi[_cgk_index(right..., grid.n)], mid)
        line = CUDA.fma_rn(l, dl, CUDA.mul_rn(r, dr))
        w = CUDA.mul_rn(weights[a][i], weights[b][j])
        total = CUDA.fma_rn(w, line, total)
    end
    return CUDA.div_rn(total, grid.dx[D])
end

@inline function _cgk_gradient(phi, point, grid)
    indices, weights, delta, valid = _cgk_chart(point, grid.L, grid.dx, grid.n)
    return (
        _cgk_gradient_component(phi, indices, weights, delta, grid, Val(1)),
        _cgk_gradient_component(phi, indices, weights, delta, grid, Val(2)),
        _cgk_gradient_component(phi, indices, weights, delta, grid, Val(3)),
    ),
    valid
end

@inline function _cgk_divide(x, divisor)
    y = CUDA.div_rn(x, divisor)
    return y, _ch_supported(y) && (iszero(x) || !iszero(y))
end

function _cgk_rates!(status, out, X, vpar, radius, phase, phi, grid, B, qm, count)
    p = _ch_index()
    if p <= count
        @inbounds x, v, r = (X[1][p], X[2][p], X[3][p]), vpar[p], radius[p]
        samples = iszero(r) ? 1 : length(phase[1])
        gx = gy = gz = 0.0
        for t = 1:samples
            @inbounds point = _cgk_ring_point(x, r, phase[1][t], phase[2][t])
            all(_ch_supported, point) || (_ch_flag!(status, 3, p, 1); return nothing)
            grad, valid = _cgk_gradient(phi, point, grid)
            valid && all(_ch_supported, grad) || (_ch_flag!(status, 3, p, 2); return nothing)
            gx = CUDA.add_rn(gx, grad[1])
            gy = CUDA.add_rn(gy, grad[2])
            gz = CUDA.add_rn(gz, grad[3])
        end
        samples64 = Float64(samples)
        mean_x, okx = _cgk_divide(gx, samples64)
        mean_y, oky = _cgk_divide(gy, samples64)
        mean_z, okz = _cgk_divide(gz, samples64)
        xdot, okvx = _cgk_divide(-mean_y, B)
        ydot, okvy = _cgk_divide(mean_x, B)
        accel, ok = _cye_product(-qm, mean_z)
        okx && oky && okz && okvx && okvy && ok || _ch_flag!(status, 3, p, 3)
        @inbounds out[1][p], out[2][p], out[3][p], out[4][p] = xdot, ydot, v, accel
    end
    return nothing
end

function _cgk_rk_stage!(status, trial, total, opening, rates, length_box, tau, stage, count)
    p = _ch_index()
    if p <= count
        @inbounds for d = 1:4
            k = rates[d][p]
            if stage == 1
                total[d][p] = k
            elseif stage != 4
                value = CUDA.fma_rn(2.0, k, total[d][p])
                _ch_supported(value) || _ch_flag!(status, 3, p, 4)
                total[d][p] = value
            else
                k = CUDA.add_rn(total[d][p], k)
            end
            shift, resolved = _cye_product(tau, k)
            endpoint = CUDA.add_rn(opening[d][p], shift)
            if !(resolved && _ch_supported(endpoint))
                _ch_flag!(status, 3, p, 4)
                return nothing
            end
            if d <= 3
                L = length_box[d]
                endpoint = _CH._periodic_coordinate(endpoint, 0.0, L, L)
                _ch_supported(endpoint) && 0 <= endpoint < L || _ch_flag!(status, 3, p, 5)
            end
            trial[d][p] = endpoint
        end
    end
    return nothing
end

function _cgk_mode_solve!(status, out, source, lambda, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            value = source[i]
            isfinite(value) || _ch_flag!(status, 4, i, 1)
            if i == 1
                out[i] = zero(ComplexF64)
            else
                re = CUDA.div_rn(real(value), lambda[i])
                im = CUDA.div_rn(imag(value), lambda[i])
                isfinite(re) &&
                    isfinite(im) &&
                    (iszero(real(value)) || !iszero(re)) &&
                    (iszero(imag(value)) || !iszero(im)) || _ch_flag!(status, 4, i, 2)
                out[i] = ComplexF64(re, im)
            end
        end
    end
    return nothing
end

@inline _cgk_coefficient(x, scale, invN) = CUDA.mul_rn(CUDA.mul_rn(x, invN), scale)

function _cgk_field_metrics!(
    status,
    measures,
    energies,
    dc,
    source,
    phi,
    lambda,
    energy_scale,
    rho_scale,
    phi_scale,
    invN,
    ::Val{WithEnergy},
    count,
) where {WithEnergy}
    i = _ch_index()
    if i <= count
        @inbounds begin
            s, u = source[i], phi[i]
            sr = _cgk_coefficient(real(s), rho_scale, invN)
            si = _cgk_coefficient(imag(s), rho_scale, invN)
            pr = _cgk_coefficient(real(u), phi_scale, invN)
            pi = _cgk_coefficient(imag(u), phi_scale, invN)
            if i == 1
                dc[1], dc[2], dc[3] = sr, si, max(abs(pr), abs(pi))
                measures[1][i], measures[2][i] = 0.0, 0.0
            else
                rr = CUDA.fma_rn(lambda[i], pr, -sr)
                ri = CUDA.fma_rn(lambda[i], pi, -si)
                measures[1][i], measures[2][i] = max(abs(rr), abs(ri)), max(abs(sr), abs(si))
            end
            measures[3][i] = max(abs(pr), abs(pi))
            if WithEnergy
                for d = 1:2
                    x, okx = _cye_product(energy_scale[d][i], pr)
                    y, oky = _cye_product(energy_scale[d][i], pi)
                    xx, okxx = _cye_product(x, x)
                    yy, okyy = _cye_product(y, y)
                    amount = CUDA.add_rn(xx, yy)
                    okx && oky && okxx && okyy && _ch_supported(amount) ||
                        _ch_flag!(status, 4, i, 3)
                    energies[d][i] = amount
                end
            end
            all(isfinite, (sr, si, pr, pi, measures[1][i], measures[2][i])) ||
                _ch_flag!(status, 4, i, 4)
            (iszero(real(s)) || !iszero(sr)) &&
                (iszero(imag(s)) || !iszero(si)) &&
                (iszero(real(u)) || !iszero(pr)) &&
                (iszero(imag(u)) || !iszero(pi)) || _ch_flag!(status, 4, i, 6)
        end
    end
    return nothing
end

function _cgk_particle_metrics!(status, bins, vpar, mu, weight, mass, B, count)
    p = _ch_index()
    if p <= count
        @inbounds v, moment, w = vpar[p], mu[p], weight[p]
        mw, a = _cye_product(w, mass)
        momentum, b = _cye_product(mw, v)
        halfv, c = _cye_product(0.5, v)
        parallel, d = _cye_product(momentum, halfv)
        per_particle, e = _cye_product(moment, B)
        perpendicular, f = _cye_product(w, per_particle)
        if a && b && c && d && e && f
            _cyp_bin_add!(bins, 3, 1, parallel)
            _cyp_bin_add!(bins, 3, 2, perpendicular)
            _cyp_bin_add!(bins, 3, 3, momentum)
        else
            _ch_flag!(status, 4, p, 5)
        end
    end
    return nothing
end
