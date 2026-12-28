# Split forward and backward differences into their mean and half
# difference. The mean is a vector, the half differences see only the
# local diagonal of K. Apply the negative transpose of the same split.
# This retains the diagonal response at Nyquist and a positive quadratic
# form even for a rotating, rank-one tensor.
_cx_paired(c) = c.policy === :isotropic_paired_faces || c.policy === :field_aligned_paired_faces

@inline function _cx_face_indices(i, a, d)
    stride = 1
    for k = 1:(d-1)
        stride *= size(a, k)
    end
    width = size(a, d)
    j = (i - 1) ÷ stride % width
    l = j == 0 ? i + (width - 1) * stride : i - stride
    r = j == width - 1 ? i - (width - 1) * stride : i + stride
    return l, r
end

@inline function _cx_face_slope(status, i, p, n, a, b, dx, legacy)
    @inbounds v, ok =
        _cx_deviation(Float64(p[b]), Float64(n[b]), Float64(p[a]), Float64(n[a]), legacy)
    g = CUDA.div_rn(v, Float64(dx))
    ok && _ch_supported(g) && (iszero(v) || !iszero(g)) || _ch_flag!(status, 10, i, 8)
    return g
end

@inline function _cx_face_sum(status, i, x, y)
    s = CUDA.add_rn(x, y)
    _cht_add_ok(x, y, s) || _ch_flag!(status, 10, i, 9)
    return s
end

@inline function _cx_face_mean(status, i, x, y)
    # Half of the sum avoids individually rounding away the operands
    # near floatmin. If the sum overflows the halves are both safe.
    s = CUDA.add_rn(x, y)
    z = isfinite(s) ? CUDA.mul_rn(s, 0.5) : CUDA.add_rn(0.5x, 0.5y)
    _ch_supported(z) && (!iszero(z) || x == -y) || _ch_flag!(status, 10, i, 9)
    return z
end

@inline function _cx_face_store(status, i, ::Type{T}, x) where {T}
    v = T(x)
    _ch_supported(v) && (iszero(x) || !iszero(v)) || _ch_flag!(status, 10, i, 10)
    return v
end

# Reuse the complex transform inputs. Each element holds the positive-
# and negative-side contributions of one cell in the +d orientation.
function _cx_face_fluxes!(
    status,
    flux,
    p,
    n,
    B,
    dx::NTuple{D},
    k1,
    k2,
    tensor,
    legacy,
    projection_policy,
    count,
) where {D}
    i = _ch_index()
    if i <= count
        @inbounds begin
            slopes = ntuple(Val(D)) do d
                l, r = _cx_face_indices(i, p, d)
                x = _cx_face_slope(status, i, p, n, i, r, dx[d], legacy)
                y = _cx_face_slope(status, i, p, n, l, i, dx[d], legacy)
                tensor isa Val{true} ?
                complex(_cx_face_mean(status, i, x, y), _cx_face_mean(status, i, x, -y)) :
                complex(x, y)
            end
            T = eltype(p)
            for d = 1:D
                if tensor isa Val{true}
                    b = map(a -> a[i], B)
                    proj = _cx_heat_projection(status, i, b, slopes, d, k1, k2, projection_policy)
                    plus = _cx_face_sum(status, i, real(proj), imag(proj))
                    minus = _cx_face_sum(status, i, real(proj), -imag(proj))
                else
                    plus, a = _cht_product(k1, real(slopes[d]))
                    minus, bvalid = _cht_product(k1, imag(slopes[d]))
                    a && bvalid || _ch_flag!(status, 10, i, 9)
                end
                flux[d][i] =
                    complex(_cx_face_store(status, i, T, plus), _cx_face_store(status, i, T, minus))
            end
        end
    end
    return nothing
end

@inline function _cx_face_flux(status, i, a, l, r)
    @inbounds return _cx_face_mean(status, i, Float64(real(a[l])), Float64(imag(a[r])))
end

function _cx_face_divergence!(status, rate, flux, dx, factor, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            total = 0.0
            for d in eachindex(flux)
                l, r = _cx_face_indices(i, rate, d)
                right = _cx_face_flux(status, i, flux[d], i, r)
                left = _cx_face_flux(status, i, flux[d], l, i)
                change = _cx_face_sum(status, i, right, -left)
                term = CUDA.div_rn(change, Float64(dx[d]))
                _ch_supported(term) && (iszero(change) || !iszero(term)) ||
                    _ch_flag!(status, 10, i, 10)
                total = _cx_face_sum(status, i, total, term)
            end
            value, ok = _cht_product(factor, total)
            ok || _ch_flag!(status, 10, i, 10)
            rate[i] = _cx_face_store(status, i, eltype(rate), value)
        end
    end
    return nothing
end

function _cx_paired_heat!(st, rate, p, n, B, c, legacy, projection_policy)
    count = length(p)
    buffers = ntuple(i -> st.fourier.inputs[i], ndims(p))
    fill!(st.status, Int64(0))
    _ch_enqueue!(
        st,
        "paired face flux",
        _cx_face_fluxes!,
        count,
        buffers,
        p,
        n,
        B,
        st.g.dx,
        Float64(c.parallel),
        Float64(c.perpendicular),
        Val(st.g.heat.tensor),
        legacy,
        projection_policy,
    )
    _ch_enqueue!(
        st,
        "paired face divergence",
        _cx_face_divergence!,
        count,
        rate,
        buffers,
        st.g.dx,
        Float64(c.gamma - 1),
    )
    _ch_status!(st.status, st.stream, "Cartesian paired heat")
    return true
end
