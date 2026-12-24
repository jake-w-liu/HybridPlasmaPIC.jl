# Frozen vacuum inverse in the packed, normalized Yee field coordinates.
# No preconditioner state is used by the original nonlinear residual.
struct _PyeeMaxwellInverse{S,W,T}
    state::S
    work::W
    gain::T
end

_pyee_maxwell_components(::YeeGrid{1}) = (2, 3, 5, 6)
_pyee_maxwell_components(::YeeGrid) = (1, 2, 3, 4, 5, 6)

function _pyee_maxwell_work(g::YeeGrid{D,T}) where {D,T}
    modes = Array{_PyeeMaxwellMode{T},D}(undef, g.n)
    buffer = zeros(Complex{T}, g.n)
    components = _pyee_maxwell_components(g)
    empty_shape = ntuple(_ -> 0, Val(D))
    spectra = ntuple(Val(6)) do c
        zeros(Complex{T}, c in components ? g.n : empty_shape)
    end
    forward = plan_fft!(buffer; flags = FFTW.ESTIMATE, num_threads = 1)
    inverse = plan_ifft!(buffer; flags = FFTW.ESTIMATE, num_threads = 1)
    return _PyeeMaxwellWork(modes, buffer, spectra, forward, inverse)
end

_pyee_maxwell_arrays(::Nothing) = ()
_pyee_maxwell_arrays(w::_PyeeMaxwellWork) = (w.modes, w.buffer, w.spectra...)
_pyee_maxwell_storage(::Nothing, g) = nothing
function _pyee_maxwell_storage(w::_PyeeMaxwellWork, g::YeeGrid{D}) where {D}
    size(w.modes) == size(w.buffer) == g.n ||
        throw(DimensionMismatch("compatible Yee vacuum inverse grid dimensions differ"))
    components = _pyee_maxwell_components(g)
    empty_shape = ntuple(_ -> 0, Val(D))
    all(c -> size(w.spectra[c]) == (c in components ? g.n : empty_shape), 1:6) ||
        throw(DimensionMismatch("compatible Yee vacuum inverse field layout differs"))
    return nothing
end

# The actual forward row is (next-current)/dx. Build its h*c/2-scaled
# Fourier symbol as -2 sin²(θ/2) + i sin(θ). The paired backward symbol
# is minus its conjugate, including at the self-conjugate Nyquist bin.
function _pyee_maxwell_axis(n, factor)
    Q = _exact_rational
    symbol = zeros(Complex{_PyeeRational}, n)
    for mode = 1:fld(n - 1, 2)
        sine, cosine = sincospi(Float64(mode) / Float64(n))
        s, c = Q(sine), Q(cosine)
        value = factor * complex(-2s^2, 2s * c)
        symbol[mode+1] = value
        symbol[n-mode+1] = conj(value)
    end
    iseven(n) && (symbol[n÷2+1] = complex(-2factor, zero(factor)))
    return symbol
end

@inline _pyee_maxwell_transverse_axes(p) = (mod1(p + 1, 3), mod1(p + 2, 3))

@inline _pyee_maxwell_cross(a, b) =
    (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

function _pyee_maxwell_mode(::Type{T}, q, p, ratio) where {T}
    rounded(z) = Complex{T}(_from_exact(T, real(z)), _from_exact(T, imag(z)))
    if p == 0
        z = zero(Complex{T})
        columns = ((z, z, z), (z, z, z))
        return _PyeeMaxwellMode(p, one(T), (z, z), columns, columns)
    end
    # The successive-axis prefix constraint removes divergence through the
    # first nonzero axis p. Its projection P_e annihilates the backward
    # divergence, and P_b annihilates the forward divergence. Curl maps
    # already land in these respective ranges.
    axes = _pyee_maxwell_transverse_axes(p)
    q2 = sum(abs2, q)
    diagonal = inv(1 + q2)
    loss = q2 * diagonal
    p2 = abs2(q[p])
    slope = map(j -> q[j] * conj(q[p]) / p2, axes)
    projection = map(a -> rounded(loss * conj(a)), slope)
    # H = [q×] P_e. The pivot column vanishes; the other two columns
    # suffice for both couplings (-δ H/ratio and -δ*ratio conj(H)).
    curl = ntuple(Val(2)) do k
        j = axes[k]
        column = ntuple(Val(3)) do d
            d == j ? one(q[p]) : d == p ? -conj(slope[k]) : zero(q[p])
        end
        return _pyee_maxwell_cross(q, column)
    end
    from_magnetic = map(column -> map(z -> rounded(-diagonal * ratio * conj(z)), column), curl)
    from_electric = map(column -> map(z -> rounded(-diagonal * z / ratio), column), curl)
    return _PyeeMaxwellMode(p, _from_exact(T, diagonal), projection, from_magnetic, from_electric)
end

function _pyee_conjugate_maxwell_mode(mode)
    return _PyeeMaxwellMode(
        mode.pivot,
        mode.diagonal,
        map(conj, mode.projection),
        map(column -> map(conj, column), mode.from_magnetic),
        map(column -> map(conj, column), mode.from_electric),
    )
end

function _pyee_maxwell_inverse(st::ImplicitYeeEMPICStepper{T,S,K,M,D}, work) where {T,S,K,M,D}
    w, g = st.work, st.g
    Q = _exact_rational
    speed = Q(st.c)
    ratio = speed * Q(w.magnetic_scale) / Q(w.electric_scale)
    step = Q(w.h) * speed / 2
    data = ntuple(d -> _pyee_maxwell_axis(g.n[d], step / Q(g.dx[d])), Val(D))
    offsets = LinearIndices(work.modes)
    z = zero(Complex{_PyeeRational})
    gain = one(T)
    for i in CartesianIndices(work.modes)
        partner = CartesianIndex(ntuple(d -> i[d] == 1 ? 1 : g.n[d] - i[d] + 2, Val(D)))
        offsets[partner] < offsets[i] && continue
        pivot = something(findfirst(!=(1), Tuple(i)), 0)
        q = ntuple(d -> d <= D ? data[d][i[d]] : z, Val(3))
        mode = _pyee_maxwell_mode(T, q, pivot, ratio)
        work.modes[i] = mode
        work.modes[partner] = _pyee_conjugate_maxwell_mode(mode)
        for coefficient in (
            mode.projection...,
            mode.from_magnetic[1]...,
            mode.from_magnetic[2]...,
            mode.from_electric[1]...,
            mode.from_electric[2]...,
        )
            isfinite(coefficient) || throw(_pyee_failure(st, :vacuum_maxwell_symbol))
            gain = max(gain, abs(real(coefficient)), abs(imag(coefficient)))
        end
    end
    return _PyeeMaxwellInverse(st, work, gain)
end

function _implicit_pic_right_preconditioner(st::ImplicitYeeEMPICStepper, previous = I)
    work = st.work.maxwell
    return work === nothing ? I : _pyee_maxwell_inverse(st, work)
end

function _pyee_maxwell_views(vector, st, components)
    n = length(st.charge_n)
    base = 3length(st.work.Ep[1])
    one_dimension = st.g isa YeeGrid{1}
    return map(components) do c
        block = one_dimension && c >= 5 ? c - 1 : c
        return reshape(view(vector, (base+(block-1)*n+1):(base+block*n)), st.g.n)
    end
end

function _pyee_maxwell_mix!(work::_PyeeMaxwellWork{D,T}) where {D,T}
    hats = work.spectra
    z = zero(Complex{T})
    @inbounds for i in eachindex(work.modes)
        mode = work.modes[i]
        p = mode.pivot
        p == 0 && continue
        d1, d2 = _pyee_maxwell_transverse_axes(p)
        E = (D == 1 ? z : hats[1][i], hats[2][i], hats[3][i])
        B = (D == 1 ? z : hats[4][i], hats[5][i], hats[6][i])
        p1, p2 = mode.projection
        eb, be = mode.from_magnetic, mode.from_electric
        for c = (D == 1 ? 2 : 1):3
            electric = c == p ? E[c] + p1 * E[d1] + p2 * E[d2] : mode.diagonal * E[c]
            magnetic = c == p ? B[c] + conj(p1) * B[d1] + conj(p2) * B[d2] : mode.diagonal * B[c]
            hats[c][i] = electric + eb[1][c] * B[d1] + eb[2][c] * B[d2]
            hats[c+3][i] = magnetic + be[1][c] * E[d1] + be[2][c] * E[d2]
        end
    end
    return nothing
end

function LinearAlgebra.mul!(out::Vector{T}, inverse::_PyeeMaxwellInverse, src::Vector{T}) where {T}
    st, work = inverse.state, inverse.work
    length(out) == length(src) == length(st.work.z) ||
        throw(DimensionMismatch("compatible Yee vacuum inverse vector dimensions differ"))
    copyto!(out, src)
    components = _pyee_maxwell_components(st.g)
    input = _pyee_maxwell_views(src, st, components)
    maximum_value = maximum(a -> maximum(abs, a), input)
    isfinite(maximum_value) || throw(_pyee_failure(st, :vacuum_maxwell_input))
    all(a -> all(==(first(a)), a), input) && return out

    # A row has up to five complex products. Add headroom to the existing
    # FFT range envelope, which also accounts for the unnormalized inverse.
    safe = SpectralOperators._fft_safe_magnitude(T, length(work.buffer), inverse.gain) / T(4)
    scale = SpectralOperators._fft_input_scale(maximum_value, safe)
    for (c, field) in zip(components, input)
        if !isone(scale) && any(x -> !iszero(x) && iszero(x / scale), field)
            throw(_pyee_failure(st, :vacuum_maxwell_input))
        end
        SpectralOperators._copy_fft_input!(work.buffer, field, scale)
        work.forward * work.buffer
        all(isfinite, work.buffer) || throw(_pyee_failure(st, :vacuum_maxwell_fft))
        copyto!(work.spectra[c], work.buffer)
    end
    _pyee_maxwell_mix!(work)
    for (c, field) in zip(components, _pyee_maxwell_views(out, st, components))
        copyto!(work.buffer, work.spectra[c])
        work.inverse * work.buffer
        all(isfinite, work.buffer) || throw(_pyee_failure(st, :vacuum_maxwell_fft))
        SpectralOperators._store_fft_output!(field, work.buffer, scale)
        all(isfinite, field) || throw(_pyee_failure(st, :vacuum_maxwell_range))
    end
    return out
end
