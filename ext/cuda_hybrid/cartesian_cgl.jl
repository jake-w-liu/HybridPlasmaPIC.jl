# Algebraic double-adiabatic closure. Both invariants are uniform. The
# density and velocity are frozen through RK4, but the field is not.
_cx_cgl(c) = haskey(c, :cgl)

function _cx_closure(T, closure::_CH.CGLElectrons{<:_CXReal})
    perpendicular, parallel = T(closure.Cperp), T(closure.Cpar)
    iszero(closure.Cperp) || _cx_normal(perpendicular, "perpendicular CGL invariant")
    iszero(closure.Cpar) || _cx_normal(parallel, "parallel CGL invariant")
    return (
        cgl = (;
            policy = :cartesian_ideal_cgl_v1,
            perpendicular,
            parallel,
            minimum_B = _CH_CGL_MINIMUM_B,
        ),
    )
end

_cx_cgl_pressures(T, n) = (parallel = _cx_array(T, n), magnitude = _cx_array(T, n))

function _cx_cgl_fields(T, n, config)
    _cx_cgl(config) || return nothing
    opening = (B = _cx_vectors(T, n), n = _cx_array(T, n), ui = _cx_vectors(T, n))
    return (fields = _cx_cgl_pressures(T, n), opening = opening)
end

function _cx_cgl_work(T, n, config)
    _cx_cgl(config) || return nothing
    # xx, xy, xz, yy, yz, zz. Only the first D columns enter the divergence.
    stress = ntuple(_ -> _cx_array(T, n), (3, 5, 6)[length(n)])
    return (
        fields = _cx_cgl_pressures(T, n),
        stress = stress,
        div = _cx_array(T, n),
        B = _cx_vectors(T, n),
    )
end

_cx_cgl_pair(a) = a === nothing ? () : (a.fields.parallel, a.fields.magnitude)
_cx_cgl_history(r) = (r.B..., r.n, r.ui...)
_cx_cgl_arrays(a) = a === nothing ? () : (_cx_cgl_pair(a)..., _cx_cgl_history(a.opening)...)
_cx_cgl_scratch(w) = w === nothing ? () : (_cx_cgl_pair(w)..., w.stress..., w.div, w.B...)

function _cx_cgl_open!(opening, B, n, ui)
    foreach(copyto!, _cx_cgl_history(opening), (B..., n, ui...))
    return nothing
end

const _CX_CGL_COMPONENTS = ((1, 2, 3), (2, 4, 5), (3, 5, 6))

function _cx_cgl_tensor!(
    status,
    perp,
    parallel,
    magnitude,
    ninv,
    stress,
    density,
    B,
    floor,
    law,
    count,
)
    i = _ch_index()
    if i <= count
        T = eltype(density)
        n = @inbounds density[i]
        if !(_ch_supported(n) && n >= floor)
            _ch_flag!(status, 11, i, 4)
            return nothing
        end
        inverse = _CH._hybrid_density_inverse(n, T, _CUDARNOps())
        _ch_supported(inverse) && inverse > 0 || _ch_flag!(status, 11, i, 5)
        b = ntuple(d -> @inbounds(Float64(B[d][i])), Val(3))
        bm = T(hypot(hypot(b[1], b[2]), b[3]))
        if !(_ch_supported(bm) && bm >= law.minimum_B && bm >= max(abs(b[1]), abs(b[2]), abs(b[3])))
            _ch_flag!(status, 11, i, 1)
            return nothing
        end
        # Split powers before multiplying. Use the represented magnitude
        # and pressures for the force as well as the saved invariants.
        nf, ne = _ch_pressure_fraction(Float64(n))
        bf, be = _ch_pressure_fraction(Float64(bm))
        pp = T(_chg_perp(Float64(law.perpendicular), nf, ne, bf, be))
        pa = T(_chg_parallel(Float64(law.parallel), nf, ne, bf, be))
        if !(
            _ch_supported(pp) &&
            _ch_supported(pa) &&
            (iszero(law.perpendicular) || pp > 0) &&
            (iszero(law.parallel) || pa > 0)
        )
            _ch_flag!(status, 11, i, 2)
            return nothing
        end
        delta = CUDA.sub_rn(Float64(pa), Float64(pp))
        unit = map(x -> CUDA.div_rn(x, Float64(bm)), b)
        valid = _cht_add_ok(Float64(pa), -Float64(pp), delta)
        for d = 1:3
            valid &= iszero(delta) || iszero(b[d]) || (_ch_supported(unit[d]) && !iszero(unit[d]))
        end
        for col = 1:ndims(density), row = col:3
            k = _CX_CGL_COMPONENTS[row][col]
            value, ok = _chg_stress_component(delta, unit[col], unit[row])
            represented = T(value)
            valid &= ok && _ch_supported(represented) && (iszero(value) || !iszero(represented))
            @inbounds stress[k][i] = represented
        end
        valid || _ch_flag!(status, 11, i, 3)
        @inbounds begin
            perp[i] = pp
            parallel[i] = pa
            magnitude[i] = bm
            ninv[i] = inverse
        end
    end
    return nothing
end

# A single active magnetic component makes the pressure tensor diagonal.
# Detect this case in the existing pressure-bound reduction. Combining
# the anisotropic stress with p_perp after differentiation can otherwise
# erase the complete derivative of a much smaller parallel pressure.
@inline function _cx_cgl_extrema(pp, pa, x, y, z)
    mask = Int32(!iszero(x)) | (Int32(!iszero(y)) << 1) | (Int32(!iszero(z)) << 2)
    a, b, c = abs(x), abs(y), abs(z)
    dominant =
        Int32(a / 2 > max(b, c)) | (Int32(b / 2 > max(a, c)) << 1) | (Int32(c / 2 > max(a, b)) << 2)
    return max(pp, pa), mask, dominant
end
@inline _cx_cgl_merge(a, b) = (max(a[1], b[1]), a[2] | b[2], a[3] & b[3])

# With an inclined field a large perpendicular pressure can still cancel
# its entire stress derivative. On the dominant axis write the diagonal
# as p_parallel + (p_perp - p_parallel) * |B_transverse|² / |B|².
# Differentiate the two terms separately, as for the other diagonals.
function _cx_cgl_transverse!(status, diagonal, perp, parallel, magnitude, b, c, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            delta = CUDA.sub_rn(Float64(perp[i]), Float64(parallel[i]))
            transverse = hypot(Float64(b[i]), Float64(c[i]))
            ratio = CUDA.div_rn(transverse, Float64(magnitude[i]))
            value, ok = _chg_stress_component(delta, ratio, ratio)
            saved = eltype(perp)(value)
            ok &&
                (iszero(delta) || iszero(transverse) || (_ch_supported(ratio) && ratio > 0)) &&
                _ch_supported(saved) &&
                (iszero(value) || !iszero(saved)) || _ch_flag!(status, 11, i, 3)
            diagonal[i] = saved
        end
    end
    return nothing
end

# Each independent transform uses decision slot 1. Its differentiated
# axes depend on the tensor component, irrespective of that slot.
@inline _ch_null_reference(field, I::CartesianIndex, op::Tuple{Val,Int}, j) =
    _ch_null_reference(field, I, op[1], op[2])

function _cx_cgl_forward!(st, buf, p, op, safe = floatmax(eltype(p)))
    scale = _ch_fft_decision!(st, buf, (p,), safe, op)
    _ch_centered_forward!(st, buf, p, op, 1)
    return scale
end

function _cx_cgl_principal!(st, f, axis, safe, B)
    D = ndims(f.pe)
    buf = first(st.fourier.inputs)
    fill!(st.status, Int64(0))
    if B !== nothing
        _ch_enqueue!(
            st,
            "Cartesian CGL diagonal",
            _cx_cgl_transverse!,
            length(f.pe),
            st.work.gyrotropic.stress[_CX_CGL_COMPONENTS[axis][axis]],
            f.pe,
            _cx_cgl_pair(f.gyrotropic)...,
            B[mod1(axis + 1, 3)],
            B[mod1(axis + 2, 3)],
        )
    end
    for (parallel, p) in ((false, f.pe), (true, f.gyrotropic.fields.parallel))
        !parallel && D == 1 && continue
        # The parallel pressure is differentiated only along the
        # principal axis and the perpendicular pressure only across it.
        op = parallel ? (Val(:divergence), axis) : (Val(:curl), axis)
        scale = _cx_cgl_forward!(st, buf, p, op, safe)
        for d = 1:D
            (d == axis) == parallel || continue
            _cx_derivatives!(st, f.gradp, (buf,), scale, Val(:first), d:d)
        end
    end
    if B === nothing
        for d = (D+1):3
            fill!(f.gradp[d], zero(eltype(f.pe)))
        end
    end
    return _ch_status!(st.status, st.stream, "Cartesian principal CGL derivatives")
end

function _cx_cgl_force!(st, f, n, B, policy = _cx_policy(st))
    w = st.work.gyrotropic
    law = st.configuration.cgl
    _ch_launch!(
        st,
        "Cartesian CGL stress",
        _cx_cgl_tensor!,
        length(n),
        f.pe,
        _cx_cgl_pair(f.gyrotropic)...,
        f.ninv,
        w.stress,
        n,
        B,
        st.configuration.nfloor,
        (; law.perpendicular, law.parallel, law.minimum_B),
    )
    # Differentiate p_perp separately so an isotropic pressure much larger
    # than the anisotropic term cannot round away the latter before the FFT.
    D = ndims(n)
    # Each component of the unit vector is bounded by one. Nonnegative
    # principal pressures therefore bound all entries of (pa-pp) b b.
    # For large inputs keep the separate scales for every Fourier call
    # so small transverse entries do not vanish under a common scaling.
    bound, mask, dominant = mapreduce(
        _cx_cgl_extrema,
        _cx_cgl_merge,
        f.pe,
        f.gyrotropic.fields.parallel,
        B...;
        init = (zero(eltype(n)), Int32(0), Int32(7)),
    )
    safe = _CH.SpectralOperators._fft_safe_magnitude(eltype(n), length(n), st.g.gain)
    if policy >= 2 && ispow2(mask) && mask < (1 << D)
        return _cx_cgl_principal!(st, f, trailing_zeros(mask) + 1, safe, nothing)
    end
    inclined = policy >= 3 && 0 < dominant < (1 << D)
    if inclined
        _cx_cgl_principal!(st, f, trailing_zeros(dominant) + 1, safe, B)
    end
    if bound <= safe
        return _cx_cgl_derivatives!(st, f, w, inclined)
    end
    inclined || _cx_spectral!(st, ntuple(d -> f.gradp[d], D), (f.pe,))
    for row = 1:3
        components = ntuple(col -> w.stress[_CX_CGL_COMPONENTS[row][col]], D)
        dest = row <= D ? w.div : f.gradp[row]
        _cx_spectral!(st, (dest,), components, Val(:divergence))
        if row <= D
            _ch_launch!(
                st,
                "Cartesian CGL divergence",
                _chg_longitudinal!,
                length(n),
                f.gradp[row],
                dest,
            )
        end
    end
    return nothing
end

# Keep the derivative sums in coordinate order. Swapping the three
# existing spectral buffers reuses xy from row 1 and yz from row 2.
# In 3D we transform xz twice to avoid a fourth complex array.
function _cx_cgl_derivatives!(st, f, w, inclined)
    D, n = ndims(f.pe), length(f.pe)
    scale = one(eltype(f.pe))
    a, b, c = st.fourier.inputs
    fill!(st.status, Int64(0))
    if !inclined
        _cx_cgl_forward!(st, a, f.pe, Val(:gradient))
        _cx_derivatives!(st, ntuple(d -> f.gradp[d], D), (a,), scale, Val(:first))
    end
    for row = 1:3
        slots = row == 1 ? (a, b, c) : row == 2 ? (b, a, c) : (a, c, b)
        inputs = ntuple(d -> slots[d], D)
        for col = 1:D
            row == 2 && col == 1 && D >= 2 && continue
            row == 3 && col == 2 && D == 3 && continue
            index = _CX_CGL_COMPONENTS[row][col]
            # A reused transform must preserve both differentiated
            # axes. The third axis (6 - row - col) is unconstrained.
            shared = row < D && col == row + 1
            op = shared ? (Val(:curl), 6 - row - col) : (Val(:divergence), col)
            _cx_cgl_forward!(st, inputs[col], w.stress[index], op)
        end
        dest = row <= D ? w.div : f.gradp[row]
        _cx_derivatives!(st, (dest,), inputs, scale, Val(:divergence))
        if row <= D
            _ch_enqueue!(st, "Cartesian CGL divergence", _chg_longitudinal!, n, f.gradp[row], dest)
        end
    end
    _ch_status!(st.status, st.stream, "Cartesian CGL derivatives")
end

function _cx_cgl_replay!(st, f, h, policy)
    r = f.gyrotropic.opening
    w = st.work
    _ch_launch!(st, "CGL opening", _ch_vector_values!, length(f.n), _cx_cgl_history(r))
    _cx_magnetic(st, r.B)
    if iszero(h)
        _ch_launch!(
            st,
            "initial CGL moments",
            _cye_replay_fields!,
            length(f.n),
            _cx_cgl_history(r),
            (f.B..., f.n, f.ui...),
        )
    else
        B = w.gyrotropic.B
        foreach(copyto!, B, r.B)
        copyto!(w.frozen_n, r.n)
        foreach(copyto!, w.frozen_ui, r.ui)
        rhs!(s, out, b) = _ch_rhs!(s, out, b, policy)
        _ch_advance_B!(st, B, h, rhs!)
        _ch_launch!(st, "CGL magnetic stages", _cye_replay_fields!, length(f.n), B, f.B)
    end
    return nothing
end

function _cx_cgl_host(st)
    g = st.fields.gyrotropic
    r = g.opening
    fields = (parallel = Array(g.fields.parallel), magnitude = Array(g.fields.magnitude))
    opening = (B = map(Array, r.B), n = Array(r.n), ui = map(Array, r.ui))
    if st.dt isa Float32
        offsets = map(m -> map(Array, m.offsets.accepted), st.motion)
        return (; fields, opening, offsets)
    end
    return (; fields, opening)
end

function _cx_cgl_validate!(arrays, s, c, T, D)
    g = s.gyrotropic
    if T === Float32
        _ch_keys(g, (:fields, :opening, :offsets))
        _cx_cgl_host_offsets!(arrays, s, Val(D))
    else
        _ch_keys(g, (:fields, :opening))
    end
    _ch_keys(g.fields, (:parallel, :magnitude))
    r = g.opening
    _ch_keys(r, (:B, :n, :ui))
    r.B isa NTuple{3,Array{T,D}} && r.ui isa NTuple{3,Array{T,D}} ||
        throw(ArgumentError("invalid Cartesian CGL opening field or velocity"))
    leaves = _cx_cgl_arrays(g)
    all(a -> a isa Array{T,D} && size(a) == c.n, leaves) ||
        throw(ArgumentError("invalid Cartesian CGL checkpoint arrays"))
    _ch_host_supported(leaves)
    minimum(r.n) >= c.nfloor &&
        minimum(g.fields.magnitude) >= c.cgl.minimum_B &&
        minimum(g.fields.parallel) >= 0 ||
        throw(ArgumentError("invalid Cartesian CGL history, magnitude or pressure"))
    append!(arrays, leaves)
    return nothing
end

# For Float32, discarding the rounding error of each drift adds a
# spurious compressive perturbation to an otherwise transverse wave.
# Gather and scatter still see the represented marker, including at a
# seam. Only the next drift needs the low part of the position.
function _cx_motion_offsets(::Val{D}, T, k, config) where {D}
    if _cx_compensated(config)
        parts = _cx_offset_buffers(Val(D), k)
        return (; parts..., middle = map(similar, parts.accepted))
    end
    T === Float32 && _cx_cgl(config) || return nothing
    return _cx_offset_buffers(Val(D), k)
end

function _cx_offset_buffers(::Val{D}, k) where {D}
    accepted = ntuple(_ -> fill!(_cx_array(Float64, (k,)), 0.0), Val(D))
    return (; accepted, proposed = map(similar, accepted))
end

_cx_recycle_offsets(r) =
    r === nothing ? nothing : (; r..., accepted = r.proposed, proposed = r.accepted)

@inline function _cx_offset_valid(x, tail, L, primed)
    _ch_supported(tail) && (primed || iszero(tail)) || return false
    return _CH._espic_drift_inside(x, tail, L)
end

@inline function _cx_compensated_drift(x, tail, v, h, L)
    increment = CUDA.mul_rn(Float64(v), Float64(h))
    width = Float64(L)
    # A Float32 product is exact in Float64. A short flight can still
    # round onto the seam when the exact periodic displacement is a
    # normal Float32. Recenter there and preserve the existing low
    # parts of ordinary steps for exact proper-velocity replay.
    position = CUDA.add_rn(Float64(x), CUDA.add_rn(tail, increment))
    if abs(increment) >= width || abs(position) == width || (iszero(position) && !iszero(tail))
        position = _ch_long_drift(Float64(x), increment, tail, width)
    end
    z, δ = if position < 0 && Float32(CUDA.add_rn(width, position)) == L
        0.0f0, position
    else
        precise = mod(position, width)
        rounded = Float32(precise)
        ifelse(rounded == L, 0.0f0, rounded), CUDA.sub_rn(precise, Float64(rounded))
    end
    # A lost low word can decide a Float32 tie or erase the entire
    # remainder. Replay those cases with the two addition errors.
    # Retain ordinary offsets for bitwise trajectory restart.
    gap, _ = _CH._espic_drift_cell(z, δ, L)
    stalled = z == x && δ == tail && !iszero(increment)
    if stalled || 2abs(δ) >= gap || (iszero(δ) && (!iszero(tail) || !iszero(increment)))
        return _CH._espic_compensated_drift(x, tail, v, h, L)
    end
    return z, δ
end

function _cx_cgl_host_offsets!(arrays, s, ::Val{D}) where {D}
    return _cx_host_offsets!(
        arrays,
        s.gyrotropic.offsets,
        s.species,
        s.configuration.L,
        s.primed,
        Val(D),
    )
end

function _cx_host_offsets!(arrays, parts, species, L, primed, ::Val{D}) where {D}
    parts isa Vector && axes(parts) == axes(species) ||
        throw(ArgumentError("invalid Cartesian displacement population count"))
    for (offsets, row) in zip(parts, species)
        offsets isa NTuple{D,Vector{Float64}} ||
            throw(ArgumentError("invalid Cartesian displacement components"))
        for d = 1:D
            x, tail = row.x[d], offsets[d]
            _ch_host_vector(tail, Float64, length(x))
            all(i -> _cx_offset_valid(x[i], tail[i], L[d], primed), eachindex(x)) ||
                throw(ArgumentError("Cartesian displacement is outside its rounding interval"))
        end
        append!(arrays, offsets)
    end
    return nothing
end
