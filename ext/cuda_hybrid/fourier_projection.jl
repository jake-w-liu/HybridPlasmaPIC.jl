# Checkpoints predating derivative-line subtraction require the original
# FFT inputs for exact force, stage and predictor replay. The policy is
# owned by the locked stepper and persists only after publication.
# The electrostatic solver shares the device reduction but has no
# hybrid stage history or selectable Fourier order.
_ch_legacy_fourier(st) = false
_ch_legacy_fourier(st::_CH.CUDAHybridStepper) = st.fourier.legacy[]
_ch_fft_configuration(st, legacy = _ch_legacy_fourier(st)) =
    legacy ? st.configuration : (; st.configuration..., fourier = :derivative_null_v1)

function _ch_saved_fourier(s)
    s isa NamedTuple && haskey(s, :configuration) && s.configuration isa NamedTuple ||
        throw(ArgumentError("CUDA hybrid checkpoint configuration is missing"))
    return !haskey(s.configuration, :fourier)
end

function _ch_fourier_scope(f, st, legacy)
    saved = _ch_legacy_fourier(st)
    st.fourier.legacy[] = legacy
    try
        return _ch_scope(f, st)
    finally
        st.fourier.legacy[] = saved
    end
end

# Odd derivatives erase DC and even-axis Nyquist modes. For a curl,
# component j is differentiated only across j, for a divergence only
# along j. A single component can therefore have an arbitrary profile
# on the axes not differentiated. A full Laplacian erases only DC.
@inline function _ch_null_reference(field, I::CartesianIndex{D}, op, j) where {D}
    n = size(field)
    start = ntuple(Val(D)) do d
        if op isa Val{:laplacian}
            1
        elseif (op isa Val{:curl} && d == j) || (op isa Val{:divergence} && d != j)
            I[d]
        else
            iseven(n[d]) ? 1 + ((I[d] - 1) & 1) : 1
        end
    end
    return @inbounds field[start...]
end

@inline function _ch_projection_threshold(peak::T, spread::T) where {T}
    return !iszero(peak) && spread <= sqrt(eps(T)) * peak ? 2spread : -one(T)
end

# Alternate two FFT buffers for the partial maxima before any forward
# transform. Retain a common scale and one threshold per component.
const _CH_EXTENT_TILE = 256
function _ch_extent_tile!(
    status,
    partial,
    decision,
    values,
    safe::T,
    op,
    j,
    count,
    legacy,
) where {T}
    i = _ch_index()
    lane = Int(CUDA.threadIdx().x)
    block = Int(CUDA.blockIdx().x)
    tile = CUDA.CuStaticSharedArray(T, (_CH_EXTENT_TILE, 2))
    @inbounds begin
        a, b = zero(T), zero(T)
        if i <= count
            v = values[i]
            if eltype(values) <: Real
                if isfinite(v)
                    ref = _ch_null_reference(values, CartesianIndices(values)[i], op, j)
                    a, b = abs(v), abs(CUDA.sub_rn(v, ref))
                else
                    _ch_flag!(status, 8, i, j)
                end
            else
                a, b = real(v), imag(v)
            end
        end
        tile[lane, 1], tile[lane, 2] = a, b
        width = _CH_EXTENT_TILE ÷ 2
        while width > 0
            CUDA.sync_threads()
            if lane <= width
                tile[lane, 1] = max(tile[lane, 1], tile[lane+width, 1])
                tile[lane, 2] = max(tile[lane, 2], tile[lane+width, 2])
            end
            width ÷= 2
        end
        if lane == 1
            peak, spread = tile[1, 1], tile[1, 2]
            if count <= _CH_EXTENT_TILE
                threshold = legacy ? -one(T) : _ch_projection_threshold(peak, spread)
                magnitude = threshold >= 0 ? 4spread : peak
                scale = _CH.SpectralOperators._fft_input_scale(magnitude, safe)
                decision[1] = j == 1 ? scale : max(decision[1], scale)
                decision[1+j] = threshold
            else
                partial[block] = complex(peak, spread)
            end
        end
    end
    return nothing
end

function _ch_fft_decision!(st, input, fields, safe, op)
    fft = st.fourier
    for (j, field) in enumerate(fields)
        count = length(field)
        partial, other = fft.accumulator, input
        values = field
        while true
            blocks = cld(count, _CH_EXTENT_TILE)
            CUDA.@cuda fastmath = false threads = _CH_EXTENT_TILE blocks = blocks _ch_extent_tile!(
                st.status,
                partial,
                fft.decision,
                values,
                safe,
                op,
                j,
                count,
                _ch_legacy_fourier(st),
            )
            blocks == 1 && break
            count = blocks
            values = partial
            partial, other = other, partial
        end
    end
    return fft.decision
end

# Each subtraction is exact by Sterbenz. For any class left unchanged
# the magnitude is at most three times the maximum departure.
function _ch_centered_copy!(status, out, field, decision, op, j, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            scale, threshold = decision[1], decision[1+j]
            value = field[i]
            if threshold >= 0
                ref = _ch_null_reference(field, CartesianIndices(field)[i], op, j)
                abs(ref) > threshold && (value = CUDA.sub_rn(value, ref))
            end
            scaled = isone(scale) ? value : CUDA.div_rn(value, scale)
            if !isfinite(value) || _CH.SpectralOperators._fft_input_loses_nonzero(value, scaled)
                _ch_flag!(status, 8, i, j)
            end
            out[i] = complex(scaled)
        end
    end
    return nothing
end

function _ch_centered_store!(status, out, transformed, normalization, decision, count)
    scale = @inbounds decision[1]
    return _ch_fft_store!(status, out, transformed, normalization, scale, count)
end

function _ch_centered_forward!(st, buf, field, op, j, source = nothing)
    if source === nothing
        _ch_enqueue!(
            st,
            "Fourier input",
            _ch_centered_copy!,
            length(field),
            buf,
            field,
            st.fourier.decision,
            op,
            j,
        )
    else
        _ch_enqueue!(
            st,
            "transport curl",
            _cx_curl_input!,
            length(field),
            buf,
            field,
            st.fourier.decision,
            j,
            source,
        )
    end
    LinearAlgebra.mul!(buf, st.fourier.forward, buf)
    return nothing
end
