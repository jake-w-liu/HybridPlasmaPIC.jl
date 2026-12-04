struct _MetalHybridFFT
    reverse::_MEST
    cosine::_MESF
    sine::_MESF
    modes::_MESF
    full::_MESF
    forward::NTuple{2,_MESF}
    inverse::NTuple{2,_MESF}
end

function _mhy_fft(n, modes, full)
    shift = 32 - trailing_zeros(n)
    reverse = [(bitreverse(UInt32(j)) >> shift) + UInt32(1) for j = 0:(n-1)]
    cosine = Float32[cospi(2 * j / n) for j = 0:(n÷2-1)]
    sine = Float32[sinpi(2 * j / n) for j = 0:(n÷2-1)]
    return _MetalHybridFFT(
        _mes_upload(reverse),
        _mes_upload(cosine),
        _mes_upload(sine),
        _mes_upload(modes),
        _mes_upload(full),
        _mvm_pair(n),
        _mvm_pair(n),
    )
end

function _mhy_load_fft!(flag, count, transformed, remap, real_field, imaginary_field)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        @inbounds begin
            source = Int(remap[i])
            transformed[1][i] = real_field[source]
            transformed[2][i] = imaginary_field === nothing ? 0.0f0 : imaginary_field[source]
        end
    end
    return nothing
end

# A stage partitions the in-place array into disjoint butterfly pairs.
# The next kernel is ordered behind it on the same Metal command queue.
function _mhy_fft_stage!(flag, count, values, cosine, sine, half, twiddle_stride, sign)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        j = (i - 1) % half
        a = 2 * half * ((i - 1) ÷ half) + j + 1
        b = a + half
        w = j * twiddle_stride + 1
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            re, im = values[1], values[2]
            c, s = cosine[w], sign * sine[w]
            xr, xi, yr, yi = re[a], im[a], re[b], im[b]
            tr = _MES._scalar_sub(ops, _MES._scalar_mul(ops, c, yr), _MES._scalar_mul(ops, s, yi))
            ti = _MES._scalar_add(ops, _MES._scalar_mul(ops, c, yi), _MES._scalar_mul(ops, s, yr))
            re[a], im[a] = _MES._scalar_add(ops, xr, tr), _MES._scalar_add(ops, xi, ti)
            re[b], im[b] = _MES._scalar_sub(ops, xr, tr), _MES._scalar_sub(ops, xi, ti)
        end
    end
    return nothing
end

function _mhy_derivative_modes!(flag, count, output, input, remap, modes)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            source = Int(remap[i])
            k = modes[source]
            output[1][i] = _MES._scalar_mul(ops, -k, input[2][source])
            output[2][i] = _MES._scalar_mul(ops, k, input[1][source])
        end
    end
    return nothing
end

# The Laplacian symbol -k² is real and even, so it acts on the real and
# imaginary parts independently: no swap is needed, unlike the derivative.
# The full table keeps the Nyquist wavenumber; output is bit-reversed for the
# in-place inverse butterflies, as in the derivative mode kernel.
function _mhy_laplacian_modes!(flag, count, output, input, remap, full)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        @inbounds begin
            source = Int(remap[i])
            k = full[source]
            for c = 1:2
                scaled = _MES._scalar_mul(ops, input[c][source], k)
                output[c][i] = -_MES._scalar_mul(ops, scaled, k)
            end
        end
    end
    return nothing
end

function _mhy_store_fft!(flag, count, real_out, imaginary_out, values, signs)
    i = _mes_index()
    if i <= count && !_mes_failed(flag)
        ops = _MetalYeeBorisOps(flag)
        divisor = Float32(count)
        @inbounds real_out[i] = signs[1] * _MES._scalar_div(ops, values[1][i], divisor)
        if imaginary_out !== nothing
            @inbounds imaginary_out[i] = signs[2] * _MES._scalar_div(ops, values[2][i], divisor)
        end
    end
    return nothing
end

function _mhy_transform!(st, values, sign)
    fft = st.fft
    n = only(st.configuration.n)
    half = 1
    while half < n
        _mes_launch!(
            st,
            _mhy_fft_stage!,
            n ÷ 2,
            values,
            fft.cosine,
            fft.sine,
            half,
            n ÷ (2 * half),
            sign,
        )
        half *= 2
    end
    return nothing
end

function _mhy_derivative!(st, out, other_out, field, other_field, signs)
    n, fft = only(st.configuration.n), st.fft
    _mes_launch!(st, _mhy_load_fft!, n, fft.forward, fft.reverse, field, other_field)
    _mhy_transform!(st, fft.forward, -1.0f0)
    _mes_launch!(st, _mhy_derivative_modes!, n, fft.inverse, fft.forward, fft.reverse, fft.modes)
    _mhy_transform!(st, fft.inverse, 1.0f0)
    _mes_launch!(st, _mhy_store_fft!, n, out, other_out, fft.inverse, signs)
    return nothing
end

# Writes ∇²a to `out_real` and ∇²b to `out_imaginary` through one packed
# complex transform of a + i b.
function _mhy_laplacian!(st, out_real, out_imaginary, field_real, field_imaginary)
    n, fft = only(st.configuration.n), st.fft
    _mes_launch!(st, _mhy_load_fft!, n, fft.forward, fft.reverse, field_real, field_imaginary)
    _mhy_transform!(st, fft.forward, -1.0f0)
    _mes_launch!(st, _mhy_laplacian_modes!, n, fft.inverse, fft.forward, fft.reverse, fft.full)
    _mhy_transform!(st, fft.inverse, 1.0f0)
    _mes_launch!(st, _mhy_store_fft!, n, out_real, out_imaginary, fft.inverse, (1.0f0, 1.0f0))
    return nothing
end

function _mhy_curl!(st, out, field, sign)
    # D1 curl is (0, -Dx Az, Dx Ay). The derivative is real linear, so one
    # complex transform can carry the two transverse components independently.
    fill!(out[1], 0.0f0)
    _mhy_derivative!(st, out[2], out[3], field[3], field[2], (-sign, sign))
    return nothing
end
