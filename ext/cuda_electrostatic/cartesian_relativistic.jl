# Fixed-interval, synchronized relativistic electrostatic Verlet. The
# authoritative proper velocities are in grid precision. Keep the previous
# opening for exact replay, including the low coordinate parts in Float32.
_cexr(c) = haskey(c, :relativistic_c)

function _cexr_motion(w, T, k)
    u = _cx_vectors(T, (k,))
    previous = (;
        x = map(similar, w.x),
        u = map(similar, u),
        tail = w.offsets === nothing ? nothing : map(similar, w.offsets.accepted),
    )
    return merge(w, (; u, next = map(similar, u), previous))
end
function _cexr_arrays(w)
    old = w.previous
    tail = old.tail === nothing ? () : old.tail
    return (w.u..., w.next..., old.x..., old.u..., tail...)
end

# Conversion to public velocity can round a subluminal vector onto the
# light sphere, especially for a Float32 population. Check it again there.
@inline function _cexr_physical(u, c::T) where {T}
    v, valid = _cesr_velocity(map(Float64, u), Float64(c))
    stored = map(T, v)
    ok =
        valid &&
        all(_ch_supported, u) &&
        all(_ch_supported, stored) &&
        all(i -> _ch_zero(v[i]) || !_ch_zero(stored[i]), 1:3) &&
        _cesr_subluminal(map(Float64, stored), Float64(c))
    return stored, ok
end

function _cexr_seed!(status, proper, physical, input, c::T, count) where {T}
    p = _ch_index()
    if p <= count
        @inbounds v = (Float64(input[1][p]), Float64(input[2][p]), Float64(input[3][p]))
        if !_cesr_subluminal(v, Float64(c))
            _ch_flag!(status, 4, p, 1)
            return nothing
        end
        light, gap, valid = _cesr_gap(v, Float64(c))
        if !valid
            _ch_flag!(status, 4, p, 2)
            return nothing
        end
        gamma = max(1.0, CUDA.div_rn(light, sqrt(gap)))
        u = map(x -> T(CUDA.mul_rn(x, gamma)), v)
        physical_v, resolved = _cexr_physical(u, c)
        resolved || _ch_flag!(status, 4, p, 3)
        @inbounds for d = 1:3
            proper[d][p], physical[d][p] = u[d], physical_v[d]
        end
    end
    return nothing
end

function _cexr_check!(status, physical, proper, c, count)
    p = _ch_index()
    if p <= count
        @inbounds u = (proper[1][p], proper[2][p], proper[3][p])
        v, valid = _cexr_physical(u, c)
        valid || _ch_flag!(status, 4, p, 1)
        if physical !== nothing
            @inbounds for d = 1:3
                isequal(v[d], physical[d][p]) || _ch_flag!(status, 4, p, d)
            end
        end
    end
    return nothing
end

# The half-step physical velocity is needed only by the drift. Keep
# this conversion separate from the field stencil for the longer clouds.
function _cexr_drift!(status, out, x, u, c, offsets, L, h, count)
    p = _ch_index()
    if p <= count
        @inbounds v, valid = _cexr_physical((u[1][p], u[2][p], u[3][p]), c)
        if valid
            _cex_drift_at!(status, out, x, v, offsets, L, h, p)
        else
            _ch_flag!(status, 4, p, 1)
        end
    end
    return nothing
end

function _cexr_store!(status, velocity, u, c, count)
    p = _ch_index()
    if p <= count
        @inbounds v, valid = _cexr_physical((u[1][p], u[2][p], u[3][p]), c)
        valid || _ch_flag!(status, 4, p, 1)
        @inbounds for d = 1:3
            velocity[d][p] = v[d]
        end
    end
    return nothing
end

function _cexr_initialize!(st::_CartesianES{T,P}, rows, work) where {T,P}
    D = length(st.g.n)
    seeded = Vector{P}(undef, length(rows))
    for (i, (ps, w)) in enumerate(zip(rows, work))
        seeded[i] = _CH.ParticleSet{D,T}(ps.x, w.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
        work[i] = merge(w, (; v = ps.v))
    end
    return seeded
end

# Normal execution reads the accepted phase. Replay reconstructs the
# opening field from the saved opening positions and the current weights.
# No history buffer changes until the complete proposed step has passed.
function _cexr_advance!(st, rows, work; replay = false)
    c = st.configuration
    g = st.g
    f = st.candidate
    if replay
        _cex_scatter!(st, f, rows, map(w -> w.previous.x, work))
        _cex_poisson_solve!(st, f)
    end
    field = replay ? f : st.fields
    label = "relativistic Cartesian kick and drift"
    fill!(st.status, Int64(0))
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        x, u = replay ? (w.previous.x, w.previous.u) : (ps.x, w.u)
        offsets =
            replay && w.offsets !== nothing ? merge(w.offsets, (; accepted = w.previous.tail)) :
            w.offsets
        replay && _ch_enqueue!(st, label, _cexr_check!, k, nothing, u, c.relativistic_c)
        _ch_enqueue!(
            st,
            label,
            _cex_velocity!,
            k,
            w.next,
            u,
            x,
            field.E,
            g.dx,
            g.n,
            _cx_kernel_shape(st),
            c.half_kick[i],
        )
        _ch_enqueue!(
            st,
            label,
            _cexr_drift!,
            k,
            w.x,
            x,
            w.next,
            c.relativistic_c,
            offsets,
            g.L,
            st.dt,
        )
    end
    _ch_status!(st.status, st.stream, label)
    _cex_scatter!(st, f, rows, map(w -> w.x, work))
    _cex_poisson_solve!(st, f; finish = false)
    label = "relativistic Cartesian scatter, Poisson and final kick"
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        _ch_enqueue!(
            st,
            label,
            _cex_velocity!,
            k,
            w.next,
            w.next,
            w.x,
            f.E,
            g.dx,
            g.n,
            _cx_kernel_shape(st),
            c.half_kick[i],
        )
        _ch_enqueue!(st, label, _cexr_store!, k, w.v, w.next, c.relativistic_c)
    end
    _ch_status!(st.status, st.stream, label)
    return nothing
end

function _cexr_prepare!(st::_CartesianES{T,P}, time, step) where {T,P}
    _cexr_advance!(st, st.species, st.motion)
    D = length(st.g.n)
    rows = Vector{P}(undef, length(st.species))
    recycled = similar(st.motion)
    for (i, (ps, w)) in enumerate(zip(st.species, st.motion))
        rows[i] = _CH.ParticleSet{D,T}(w.x, w.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
        previous =
            (; x = ps.x, u = w.u, tail = w.offsets === nothing ? nothing : w.offsets.accepted)
        offsets =
            w.offsets === nothing ? nothing :
            (accepted = w.offsets.proposed, proposed = w.previous.tail)
        recycled[i] = merge(
            w,
            (; x = w.previous.x, v = ps.v, u = w.next, next = w.previous.u, previous, offsets),
        )
    end
    return _cex_prepare(st, rows, recycled, time, step, nothing)
end
