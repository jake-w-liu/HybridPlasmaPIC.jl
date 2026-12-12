_aoh_guide(config) = get(config, :guide, nothing)
function _aoh_guide_bx(config)
    g = _aoh_guide(config)
    return g === nothing ? 0.0 : g.Bx
end

function _aoh_guide_policy(bx, traces)
    bx isa Real && isfinite(bx) ||
        throw(ArgumentError("CUDA axial guide field must be a finite real scalar"))
    represented = Float64(bx)
    _ch_supported(represented) && (iszero(bx) || !iszero(represented)) ||
        throw(ArgumentError("CUDA axial guide field must be zero or normal Float64"))
    traces isa NTuple{2,NTuple{2,Float64}} && all(_ch_supported, Iterators.flatten(traces)) ||
        throw(
            ArgumentError(
                "CUDA axial guide field needs two finite tangential Hall electric traces",
            ),
        )
    if iszero(represented)
        all(iszero, Iterators.flatten(traces)) || throw(
            ArgumentError("prescribed axial Hall electric traces require a nonzero guide field"),
        )
        return nothing
    end
    return (
        Bx = represented,
        traces = traces,
        policy = :axial_guide_weak_sbp_hall_electric_trace_v1,
    )
end

function _aoh_guide_alpha!(status, alpha, ninv, bx, n)
    i = _ch_index()
    if i <= n
        @inbounds alpha[i] = _aoh_product(status, bx, ninv[i], i, 1)
    end
    return nothing
end

@inline function _aoh_guide_tangent(status, bx, by, bz, ux, uy, uz, jy, jz, alpha, i)
    iy = CUDA.sub_rn(_aoh_product(status, ux, bz, i, 2), _aoh_product(status, uz, bx, i, 2))
    iz = CUDA.sub_rn(_aoh_product(status, uy, bx, i, 3), _aoh_product(status, ux, by, i, 3))
    hy = _aoh_product(status, alpha, jz, i, 2)
    hz = _aoh_product(status, alpha, -jy, i, 3)
    _ch_supported(iy) && _ch_supported(iz) || _ch_flag!(status, 6, i, 2)
    return iy, iz, hy, hz
end

function _aoh_guide_stage_electric!(status, ideal, hall, B, J, ui, alpha, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            ey, ez, hy, hz = _aoh_guide_tangent(
                status,
                B[1][i],
                B[2][i],
                B[3][i],
                ui[1][i],
                ui[2][i],
                ui[3][i],
                J[2][i],
                J[3][i],
                alpha[i],
                i,
            )
            ideal[1][i], ideal[2][i] = ey, ez
            hall[1][i], hall[2][i] = hy, hz
        end
    end
    return nothing
end

function _aoh_guide_completed_electric!(status, E, B, J, ui, gradp, ninv, alpha, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            bx, by, bz = B[1][i], B[2][i], B[3][i]
            ux, uy, uz = ui[1][i], ui[2][i], ui[3][i]
            jy, jz = J[2][i], J[3][i]
            axial = _CH._ohm_scalar_native(
                uy,
                uz,
                by,
                bz,
                jy,
                jz,
                ninv[i],
                0.0,
                0.0,
                0.0,
                0.0,
                gradp[1][i],
                _CUDARNOps(),
            )
            iy, iz, hy, hz = _aoh_guide_tangent(status, bx, by, bz, ux, uy, uz, jy, jz, alpha[i], i)
            ey, ez = CUDA.add_rn(iy, hy), CUDA.add_rn(iz, hz)
            !axial.needs_completion &&
                _ch_supported(axial.value) &&
                _ch_supported(ey) &&
                _ch_supported(ez) || _ch_flag!(status, 6, i, 1)
            E[1][i], E[2][i], E[3][i] = axial.value, ey, ez
        end
    end
    return nothing
end

@inline function _aoh_guide_dot(status, a, b, c, d, i, channel)
    return CUDA.add_rn(
        _aoh_product(status, a, c, i, channel),
        _aoh_product(status, b, d, i, channel),
    )
end

@inline function _aoh_guide_poynting(status, normal, Ey, Ez, by, bz, i)
    return normal *
           CUDA.sub_rn(_aoh_product(status, Ey, bz, i, 5), _aoh_product(status, Ez, by, i, 6))
end

# At a physical endpoint this is -D†E+H⁻¹Sg using the diagonal SBP norm.
# The two edge differences avoid constructing 2g and cancel a constant trace.
@inline function _aoh_guide_weak(status, field, target, i, neighbor, normal, dx)
    @inbounds difference =
        CUDA.add_rn(CUDA.sub_rn(target, field[i]), CUDA.sub_rn(target, field[neighbor]))
    weak = CUDA.div_rn(normal * difference, dx)
    _ch_supported(difference) && _ch_supported(weak) && (iszero(difference) || !iszero(weak)) ||
        _ch_flag!(status, 6, i, 3)
    return weak
end

function _aoh_guide_rate_work!(status, rate, values, ideal, hall, B, J, u, targets, traces, dx, n)
    i = _ch_index()
    if i <= n
        @inbounds begin
            by, bz = B[2][i], B[3][i]
            jy, jz = J[2][i], J[3][i]
            iy, iz = _aoh_derivative(status, ideal[2], i, n, dx),
            -_aoh_derivative(status, ideal[1], i, n, dx)
            hy, hz = _aoh_derivative(status, hall[2], i, n, dx),
            -_aoh_derivative(status, hall[1], i, n, dx)
            hall_raw = _aoh_guide_dot(status, by, bz, hy, hz, i, 1)
            hall_current = _aoh_guide_dot(status, jy, jz, hall[1][i], hall[2][i], i, 2)
            raw = CUDA.add_rn(_aoh_guide_dot(status, by, bz, iy, iz, i, 1), hall_raw)
            current = CUDA.add_rn(
                _aoh_guide_dot(status, jy, jz, ideal[1][i], ideal[2][i], i, 2),
                hall_current,
            )
            volume = _aoh_volume(i, n, dx)

            sy = sz = hall_boundary = left = right = hall_left = hall_right = 0.0
            if i == 1 || i == n
                side = i == 1 ? 1 : 2
                normal = side == 1 ? -1.0 : 1.0
                neighbor = side == 1 ? 2 : n - 1
                gy, gz = traces[side]
                wy = _aoh_guide_weak(status, hall[2], gz, i, neighbor, normal, dx)
                wz = -_aoh_guide_weak(status, hall[1], gy, i, neighbor, normal, dx)
                hall_boundary =
                    _aoh_guide_dot(status, by, bz, CUDA.sub_rn(wy, hy), CUDA.sub_rn(wz, hz), i, 3)
                hy, hz = wy, wz
                sy, sz =
                    _aoh_advective_sat(status, by, bz, u[1][i], normal, targets[side], volume, i)
                hall_face = _aoh_guide_poynting(status, normal, gy, gz, by, bz, i)
                face = CUDA.add_rn(
                    _aoh_guide_poynting(status, normal, ideal[1][i], ideal[2][i], by, bz, i),
                    hall_face,
                )
                left, right = side == 1 ? (face, 0.0) : (0.0, face)
                hall_left, hall_right = side == 1 ? (hall_face, 0.0) : (0.0, hall_face)
            end

            ry, rz = CUDA.add_rn(CUDA.add_rn(iy, hy), sy), CUDA.add_rn(CUDA.add_rn(iz, hz), sz)
            advective = _aoh_guide_dot(status, by, bz, sy, sz, i, 3)
            applied = _aoh_guide_dot(status, by, bz, ry, rz, i, 4)
            assembly = CUDA.sub_rn(CUDA.sub_rn(CUDA.sub_rn(applied, raw), hall_boundary), advective)
            _ch_supported(ry) &&
                _ch_supported(rz) &&
                all(_ch_supported, (left, right, hall_left, hall_right)) ||
                _ch_flag!(status, 9, i, 4)
            rate[1][i], rate[2][i], rate[3][i] = 0.0, ry, rz
            values[1][i] = _aoh_product(status, volume, raw, i, 1)
            values[2][i] = _aoh_product(status, volume, current, i, 2)
            values[3][i] = _aoh_product(status, volume, advective, i, 3)
            values[4][i] = _aoh_product(status, volume, assembly, i, 4)
            values[5][i], values[6][i] = left, right
            values[7][i] = _aoh_product(status, volume, hall_raw, i, 1)
            values[8][i] = _aoh_product(status, volume, hall_boundary, i, 3)
            values[9][i] = _aoh_product(status, volume, hall_current, i, 2)
            values[10][i], values[11][i] = hall_left, hall_right
        end
    end
    return nothing
end
