_chg_fields(n) = _CHCGLFields(_ch_float(n), _ch_float(n), _ch_vector3(n), _ch_vector3(n))
_chg_opening(n) = _CHCGLOpening(_ch_vector3(n), _ch_float(n), _ch_vector3(n))
_chg_storage(n) = _CHCGL(
    _chg_fields(n),
    _chg_fields(n),
    _chg_fields(n),
    _chg_opening(n),
    _chg_opening(n),
    0.0,
    _CH_CGL_FORCE_POLICY,
)

@inline function _chg_perp(coefficient, n, ne, b, be)
    iszero(coefficient) && return 0.0
    c, ce = _ch_pressure_fraction(coefficient)
    m = CUDA.mul_rn(CUDA.mul_rn(c, n), b)
    return ldexp(m, ce + ne + be)
end

@inline function _chg_parallel(coefficient, n, ne, b, be)
    iszero(coefficient) && return 0.0
    c, ce = _ch_pressure_fraction(coefficient)
    nn = CUDA.mul_rn(n, n)
    numerator = CUDA.mul_rn(CUDA.mul_rn(c, n), nn)
    m = CUDA.div_rn(numerator, CUDA.mul_rn(b, b))
    return ldexp(m, ce + Int32(3) * ne - Int32(2) * be)
end

@inline function _chg_stress_component(delta, bx, bi)
    (iszero(delta) || iszero(bx) || iszero(bi)) && return 0.0, true
    prefix, first = _cht_product(delta, bx)
    value, valid = _cht_product(prefix, bi)
    return value, first && valid
end

function _chg_tensor!(
    status,
    pperp,
    ppar,
    magnitude,
    stress,
    density,
    B,
    Cperp,
    Cpar,
    minimum_B,
    correction,
    count,
)
    i = _ch_index()
    if i <= count
        bx, by, bz, n = @inbounds B[1][i], B[2][i], B[3][i], density[i]
        bm = hypot(hypot(bx, by), bz)
        if !(_ch_supported(bm) && bm >= minimum_B && bm >= max(abs(bx), abs(by), abs(bz)))
            _ch_flag!(status, 11, i, 1)
            return nothing
        end
        nf, ne = _ch_pressure_fraction(n)
        bf, be = _ch_pressure_fraction(bm)
        pp = _chg_perp(Cperp, nf, ne, bf, be)
        pa = _chg_parallel(Cpar, nf, ne, bf, be)
        if !(
            _ch_supported(pp) &&
            _ch_supported(pa) &&
            (iszero(Cperp) || pp > 0) &&
            (iszero(Cpar) || pa > 0)
        )
            _ch_flag!(status, 11, i, 2)
            return nothing
        end
        delta = CUDA.sub_rn(pa, pp)
        ux, uy, uz = CUDA.div_rn(bx, bm), CUDA.div_rn(by, bm), CUDA.div_rn(bz, bm)
        xx, okx = _chg_stress_component(delta, ux, ux)
        xy, oky = _chg_stress_component(delta, ux, uy)
        xz, okz = _chg_stress_component(delta, ux, uz)
        valid = _cht_add_ok(pa, -pp, delta) && okx && oky && okz
        if correction !== nothing
            yy, oky = _chg_stress_component(-delta, uy, uy)
            zz, okz = _chg_stress_component(-delta, uz, uz)
            if oky && okz
                value = CUDA.add_rn(yy, zz)
                valid &= _cht_add_ok(yy, zz, value)
            else
                # One squared tilt can underflow even when their sum is normal.
                # Retry only failed products so accepted policy 2 records replay exactly.
                radius = hypot(uy, uz)
                value, resolved = _chg_stress_component(-delta, radius, radius)
                valid &= resolved && _ch_supported(radius) && !iszero(radius)
            end
            @inbounds correction[i] = value
        end
        if !iszero(delta) && !iszero(bx)
            valid &=
                _ch_supported(ux) &&
                !iszero(ux) &&
                _ch_supported(uy) &&
                (iszero(by) || !iszero(uy)) &&
                _ch_supported(uz) &&
                (iszero(bz) || !iszero(uz))
        end
        valid || _ch_flag!(status, 11, i, 3)
        @inbounds begin
            pperp[i], ppar[i], magnitude[i] = pp, pa, bm
            stress[1][i], stress[2][i], stress[3][i] = xx, xy, xz
        end
    end
    return nothing
end

function _chg_density_inverse!(status, ninv, density, floor, count)
    i = _ch_index()
    if i <= count
        n = @inbounds density[i]
        if !(_ch_supported(n) && n >= floor)
            _ch_flag!(status, 11, i, 4)
            return nothing
        end
        inverse = _CH._hybrid_density_inverse(n, Float64, _CUDARNOps())
        _ch_supported(inverse) && inverse > 0 || _ch_flag!(status, 11, i, 5)
        @inbounds ninv[i] = inverse
    end
    return nothing
end

function _chg_longitudinal!(status, divergence, perpendicular_gradient, count)
    i = _ch_index()
    if i <= count
        a, b = @inbounds divergence[i], perpendicular_gradient[i]
        value = CUDA.add_rn(a, b)
        _cht_add_ok(a, b, value) || _ch_flag!(status, 11, i, 6)
        @inbounds divergence[i] = value
    end
    return nothing
end

function _chg_density_inverse!(st, ninv, n)
    _ch_launch!(st, "CGL density", _chg_density_inverse!, st.g.n[1], ninv, n, st.model.nfloor)
    return nothing
end

# A single expansion across the grid keeps the FFT inputs smooth.
# With an axial guide field, differentiating p_perp and the anisotropic
# stress separately can erase all of D p_parallel. For a small tilt use
# Pxx = p_parallel - delta (by^2 + bz^2) with two independent derivatives.
@inline function _chg_alignment(x, y, z)
    tilt = max(abs(y), abs(z))
    return iszero(tilt) ? Int32(2) : Int32(abs(x) / 2 > tilt)
end

function _chg_stage!(
    st,
    f,
    perpendicular,
    gradient,
    E,
    J,
    B,
    n,
    u,
    ninv,
    policy = _CH_CGL_FORCE_POLICY,
)
    closure, count = st.model.closure, st.g.n[1]
    alignment = policy == _CH_POLICY ? 0 : mapreduce(_chg_alignment, min, B...; init = Int32(2))
    # J is scratch until the curl in the constitutive law.
    correction = alignment == 1 ? J[1] : nothing
    _ch_launch!(
        st,
        "CGL principal pressures and axial stress",
        _chg_tensor!,
        count,
        perpendicular,
        f.parallel,
        f.magnitude,
        f.stress,
        n,
        B,
        closure.Cperp,
        closure.Cpar,
        _CH_CGL_MINIMUM_B,
        correction,
    )
    _ch_gradient!(st, gradient, perpendicular)
    if alignment == 2
        _ch_gradient!(st, f.divergence[1], f.parallel)
        fill!(f.divergence[2], 0.0)
        fill!(f.divergence[3], 0.0)
    else
        if alignment == 1
            _ch_gradient!(st, f.divergence[1], f.parallel)
            _ch_gradient!(st, J[2], correction)
        else
            _ch_gradient!(st, f.divergence[1], f.stress[1])
        end
        for d = 2:3
            _ch_gradient!(st, f.divergence[d], f.stress[d])
        end
        _ch_launch!(
            st,
            "CGL full tensor divergence",
            _chg_longitudinal!,
            count,
            f.divergence[1],
            alignment == 1 ? J[2] : gradient,
        )
    end
    _ch_constitutive!(st, E, J, B, u, f.divergence, ninv)
    return nothing
end

function _chg_prepare_fields!(st, f, g)
    _chg_density_inverse!(st, f.ninv, f.n)
    _chg_stage!(st, g, f.pe, f.gradp[1], f.E, f.J, f.B, f.n, f.ui, f.ninv)
    return nothing
end

function _chg_advance!(st, B, h)
    cgl, w = st.cgl, st.work
    opening = cgl.pending
    foreach(copyto!, opening.B, B)
    copyto!(opening.density, w.frozen_n)
    foreach(copyto!, opening.velocity, w.frozen_ui)
    _chg_density_inverse!(st, w.ninv, w.frozen_n)
    _ch_advance_B!(st, B, h)
    return cgl.candidate, opening, st.time, _CH_CGL_FORCE_POLICY
end
