@inline function _cam_row(ptr, col, values, x, i)
    total = 0.0
    @inbounds for k = Int(ptr[i]):(Int(ptr[i+1])-1)
        total = CUDA.fma_rn(values[k], x[Int(col[k])], total)
    end
    return total
end

function _cam_matvec_kernel!(status, out, ptr, col, values, x, count)
    i = _ch_index()
    if i <= count
        total = _cam_row(ptr, col, values, x, i)
        _ch_supported(total) || _ch_flag!(status, 2, i, 1)
        @inbounds out[i] = total
    end
    return nothing
end

function _cam_band_dual!(status, out, ptr, col, values, x, ids, count)
    i = _ch_index()
    if i <= count
        total = _cam_row(ptr, col, values, x, i)
        _ch_supported(total) || _ch_flag!(status, 2, i, 2)
        @inbounds out[Int(ids[i])] = total
    end
    return nothing
end

function _cam_kick_kernel!(status, out, ptr, col, values, x, ids, h, count)
    i = _ch_index()
    if i <= count
        total = _cam_row(ptr, col, values, x, i)
        @inbounds begin
            edge = Int(ids[i])
            update = CUDA.fma_rn(h, total, out[edge])
            _ch_supported(total) && _ch_supported(update) || _ch_flag!(status, 2, edge, 3)
            out[edge] = update
        end
    end
    return nothing
end

function _cam_drift_kernel!(status, b, ptr, col, values, e, free, tau, count)
    i = _ch_index()
    if i <= count && @inbounds(free[i] != 0)
        total = _cam_row(ptr, col, values, e, i)
        @inbounds begin
            update = CUDA.fma_rn(-tau, total, b[i])
            _ch_supported(total) && _ch_supported(update) || _ch_flag!(status, 2, i, 4)
            b[i] = update
        end
    end
    return nothing
end

function _cam_validate_field!(status, values, free, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            v = values[i]
            _ch_supported(v) && (free[i] != 0 || _ch_zero(v)) ||
                _ch_flag!(status, 2, i, 5)
        end
    end
    return nothing
end

function _cam_mask!(status, out, x, free, count)
    i = _ch_index()
    if i <= count
        @inbounds out[i] = free[i] == 0 ? 0.0 : x[i]
    end
    return nothing
end

@inline _cam_scale_at(value::Float64, i) = value
@inline _cam_scale_at(values, i) = @inbounds values[i]

function _cam_diagonal!(status, e, rhs, inverse, count)
    i = _ch_index()
    if i <= count
        @inbounds result = CUDA.mul_rn(rhs[i], _cam_scale_at(inverse, i))
        _ch_supported(result) || _ch_flag!(status, 3, i, 1)
        @inbounds e[i] = result
    end
    return nothing
end

function _cam_normalize!(status, out, x, scale, count)
    i = _ch_index()
    if i <= count
        @inbounds y = CUDA.div_rn(x[i], scale)
        isfinite(y) || _ch_flag!(status, 3, i, 2)
        @inbounds out[i] = y
    end
    return nothing
end

function _cam_residual!(status, r, rhs, image, free, count)
    i = _ch_index()
    if i <= count
        @inbounds y = free[i] == 0 ? 0.0 : CUDA.sub_rn(rhs[i], image[i])
        isfinite(y) || _ch_flag!(status, 3, i, 3)
        @inbounds r[i] = y
    end
    return nothing
end

function _cam_pcg_update!(status, e, r, direction, image, free, alpha, count)
    i = _ch_index()
    if i <= count && @inbounds(free[i] != 0)
        @inbounds begin
            x = CUDA.fma_rn(alpha, direction[i], e[i])
            y = CUDA.fma_rn(-alpha, image[i], r[i])
            isfinite(x) && isfinite(y) || _ch_flag!(status, 3, i, 4)
            e[i] = x
            r[i] = y
        end
    end
    return nothing
end

function _cam_pcg_direction!(status, out, preconditioned, beta, count)
    i = _ch_index()
    if i <= count
        @inbounds y = CUDA.fma_rn(beta, out[i], preconditioned[i])
        isfinite(y) || _ch_flag!(status, 3, i, 5)
        @inbounds out[i] = y
    end
    return nothing
end

function _cam_constraint_diff!(status, out, close, old, free, count)
    i = _ch_index()
    if i <= count
        @inbounds y = (free === nothing || free[i] != 0) ? abs(CUDA.sub_rn(close[i], old[i])) : 0.0
        isfinite(y) || _ch_flag!(status, 4, i, 1)
        @inbounds out[i] = y
    end
    return nothing
end

@inline _cam_arrays(m::_CAMMatrix) = (m.ptr, m.col, m.value)

function _cam_launch!(st, kernel::F, n::Int, args...) where {F}
    if n > 0
        CUDA.@cuda fastmath = false threads = 256 blocks = cld(n, 256) kernel(st.status, args..., n)
    end
    return nothing
end

function _cam_matvec!(st, out, matrix, input)
    return _cam_launch!(st, _cam_matvec_kernel!, length(out), out, _cam_arrays(matrix)..., input)
end
