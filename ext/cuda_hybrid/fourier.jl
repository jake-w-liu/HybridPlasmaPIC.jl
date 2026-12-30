import LinearAlgebra
include("fourier_projection.jl")

function _ch_fourier(n)
    input = CUDA.CuArray{ComplexF64,1,CUDA.DeviceMemory}(undef, n)
    accumulator = CUDA.CuArray{ComplexF64,1,CUDA.DeviceMemory}(undef, n)
    forward = CUDA.cuFFT.plan_fft!(input, (1,))
    inverse = CUDA.cuFFT.plan_bfft!(accumulator, (1,))
    return _CUDAHybridFourier(input, accumulator, forward, inverse)
end

function _ch_fourier(n, components)
    fft = _ch_fourier(n)
    return (;
        fft.input,
        fft.accumulator,
        fft.forward,
        fft.inverse,
        decision = _ch_float(1 + components),
        legacy = Ref(false),
    )
end

function _ch_fft_scale(st, fields, gain = st.g.gain)
    magnitude = 0.0
    for field in fields
        value = maximum(abs, field) # One bounded scalar control transfer per component.
        isfinite(value) || throw(ArgumentError("CUDA hybrid Fourier input must be finite"))
        magnitude = max(magnitude, value)
    end
    safe = _CH.SpectralOperators._fft_safe_magnitude(Float64, st.g.n[1], gain)
    return _CH.SpectralOperators._fft_input_scale(magnitude, safe)
end

function _ch_forward!(st, field, scale, launch! = _ch_launch!)
    launch!(st, "Fourier input", _ch_fft_copy!, st.g.n[1], st.fourier.input, field, scale)
    LinearAlgebra.mul!(st.fourier.input, st.fourier.forward, st.fourier.input)
    return nothing
end

function _ch_inverse_store!(st, out, scale, launch! = _ch_launch!)
    LinearAlgebra.mul!(st.fourier.accumulator, st.fourier.inverse, st.fourier.accumulator)
    launch!(
        st,
        "Fourier inverse/store",
        scale isa Real ? _ch_fft_store! : _ch_centered_store!,
        st.g.n[1],
        out,
        st.fourier.accumulator,
        1.0 / st.g.n[1],
        scale,
    )
    return nothing
end

# The Fourier pipeline reads and writes fixed-size scratch, even on a
# nonfinite intermediate. The first error stays latched across the native
# transforms until the complete derivative has been checked. All calls
# consuming a derivative still see the error before using its result.
function _ch_gradient!(st, out, field)
    safe = _CH.SpectralOperators._fft_safe_magnitude(Float64, length(field), st.g.gain)
    fill!(st.status, Int64(0))
    scale = _ch_fft_decision!(st, st.fourier.input, (field,), safe, Val(:gradient))
    _ch_centered_forward!(st, st.fourier.input, field, Val(:gradient), 1)
    _ch_enqueue!(
        st,
        "Fourier gradient mode",
        _ch_fft_mode!,
        st.g.n[1],
        st.fourier.accumulator,
        st.fourier.input,
        st.g.ik,
        1.0,
        false,
    )
    _ch_inverse_store!(st, out, scale, _ch_enqueue!)
    _ch_status!(st.status, st.stream, "Fourier gradient")
    return nothing
end

function _ch_laplacian!(st, out, field, full::_CHF)
    safe = _CH.SpectralOperators._fft_safe_magnitude(Float64, length(field), st.g.laplace_gain)
    fill!(st.status, Int64(0))
    scale = _ch_fft_decision!(st, st.fourier.input, (field,), safe, Val(:laplacian))
    _ch_centered_forward!(st, st.fourier.input, field, Val(:laplacian), 1)
    _ch_enqueue!(
        st,
        "Fourier current Laplacian mode",
        _ch_fft_laplacian_modes!,
        st.g.n[1],
        st.fourier.accumulator,
        st.fourier.input,
        full,
    )
    _ch_inverse_store!(st, out, scale, _ch_enqueue!)
    _ch_status!(st.status, st.stream, "Fourier laplacian")
    return nothing
end

function _ch_curl!(st, out, field, source = nothing)
    # Keep all three components in the common reduction.
    safe = _CH.SpectralOperators._fft_safe_magnitude(Float64, st.g.n[1], st.g.gain)
    fill!(st.status, Int64(0))
    scale = _ch_fft_decision!(st, st.fourier.input, field, safe, Val(:curl))
    terms = _CH.SpectralOperators._d1_curl_terms()
    for c = 1:3
        if isempty(terms[c])
            fill!(out[c], 0.0)
        else
            fill!(st.fourier.accumulator, zero(ComplexF64))
            for term in terms[c]
                term.axis == 1 ||
                    throw(ArgumentError("CUDA hybrid requires canonical D1 curl geometry"))
                _ch_centered_forward!(
                    st,
                    st.fourier.input,
                    field[term.input],
                    Val(:curl),
                    term.input,
                    source,
                )
                _ch_enqueue!(
                    st,
                    "Fourier curl mode",
                    _ch_fft_mode!,
                    st.g.n[1],
                    st.fourier.accumulator,
                    st.fourier.input,
                    st.g.ik,
                    Float64(term.sign),
                    true,
                )
            end
            _ch_inverse_store!(st, out[c], scale, _ch_enqueue!)
        end
    end
    _ch_status!(st.status, st.stream, "Fourier curl")
    return nothing
end
