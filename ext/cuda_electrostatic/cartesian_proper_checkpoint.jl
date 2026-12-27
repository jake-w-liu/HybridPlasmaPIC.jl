# Carry the last opening separately from the accepted state. Float32
# openings include the low part of x, which enters the next drift.
function _cexr_snapshot(st)
    proper = map(w -> map(Array, w.u), st.motion)
    previous = if !iszero(st.step)
        map(st.motion) do w
            old = w.previous
            (;
                x = map(Array, old.x),
                u = map(Array, old.u),
                tail = old.tail === nothing ? nothing : map(Array, old.tail),
            )
        end
    end
    return (; proper, previous)
end

function _cexr_group!(arrays, a, ::Type{T}, k, ::Val{N}) where {T,N}
    a isa NTuple{N,Vector{T}} || throw(ArgumentError("invalid Cartesian relativistic components"))
    foreach(v -> _ch_host_vector(v, T, k), a)
    _ch_host_supported(a)
    append!(arrays, a)
    return nothing
end

function _cexr_host!(arrays, s, c, T, ::Val{D}) where {D}
    s.proper isa Vector && axes(s.proper) == axes(s.species) ||
        throw(ArgumentError("invalid Cartesian proper velocity population count"))
    if iszero(s.step)
        s.previous === nothing ||
            throw(ArgumentError("unexpected relativistic electrostatic opening"))
    else
        s.previous isa Vector && axes(s.previous) == axes(s.species) ||
            throw(ArgumentError("missing relativistic electrostatic opening"))
    end
    for (i, ps) in enumerate(s.species)
        k = length(ps.weight)
        _cexr_group!(arrays, s.proper[i], T, k, Val(3))
        iszero(s.step) && continue
        old = s.previous[i]
        _ch_keys(old, (:x, :u, :tail))
        _cexr_group!(arrays, old.x, T, k, Val(D))
        _cexr_group!(arrays, old.u, T, k, Val(3))
        for d = 1:D
            all(x -> 0 <= x < c.L[d], old.x[d]) ||
                throw(ArgumentError("invalid opening position for relativistic electrostatics"))
        end
        T === Float32 ||
            old.tail === nothing ||
            throw(ArgumentError("unexpected opening displacement"))
    end
    if T === Float32 && !iszero(s.step)
        _cx_host_offsets!(arrays, map(r -> r.tail, s.previous), s.previous, c.L, s.step > 1, Val(D))
    end
    return nothing
end

function _cexr_restore!(motion, s)
    for (i, w) in enumerate(motion)
        foreach(copyto!, w.u, s.proper[i])
        iszero(s.step) && continue
        old = s.previous[i]
        foreach(copyto!, w.previous.x, old.x)
        foreach(copyto!, w.previous.u, old.u)
        old.tail === nothing || foreach(copyto!, w.previous.tail, old.tail)
    end
    return nothing
end

function _cexr_replay!(st, rows, motion, s)
    _cexr_advance!(st, rows, motion; replay = true)
    label = "Cartesian relativistic orbit replay"
    fill!(st.status, Int64(0))
    for (ps, w) in zip(rows, motion)
        k = length(ps.weight)
        _ch_enqueue!(
            st,
            label,
            _cye_replay_fields!,
            k,
            (w.x..., w.v..., w.next...),
            (ps.x..., ps.v..., w.u...),
        )
        if w.offsets !== nothing
            _ch_enqueue!(st, label, _cye_replay_fields!, k, w.offsets.proposed, w.offsets.accepted)
        end
    end
    _ch_status!(st.status, st.stream, label)
    f = st.candidate
    isequal(Array(f.rho), s.fields.rho) && isequal(map(Array, f.E), s.fields.E) ||
        throw(ArgumentError("relativistic electrostatic closing fields differ on replay"))
    return nothing
end

# Round each positive bound outward to a dyadic before accumulation.
# Otherwise the product of distinct shell denominators grows with N.
function _cexr_dyadic(q, T, rounding)
    iszero(q) && return q
    n, d = numerator(q), denominator(q)
    shift = 2precision(T) + ndigits(d; base = 2) - ndigits(n; base = 2)
    shift >= 0 && return rounding(n << shift, d) // (BigInt(1) << shift)
    return (rounding(n, d << (-shift)) << (-shift)) // BigInt(1)
end

function _cexr_diagnostics(s)
    Q = _CH._exact_rational
    c = s.configuration.relativistic_c
    T = typeof(c)
    light2 = Q(c)^2
    low = high = zero(light2)
    momentum = ntuple(_ -> zero(light2), 3)
    for (ps, proper) in zip(s.species, s.proper), p in eachindex(ps.weight)
        mass = Q(ps.weight[p]) * Q(ps.m)
        iszero(mass) && continue
        u = map(a -> Q(a[p]), proper)
        u2 = sum(abs2, u)
        lo, hi = _CH._pyee_gamma_bounds(u2, light2, T)
        low += _cexr_dyadic(mass * u2 / (1 + hi), T, fld)
        high += _cexr_dyadic(mass * u2 / (1 + lo), T, cld)
        momentum = ntuple(d -> momentum[d] + mass * u[d], 3)
    end
    return (;
        kinetic_energy = (low + high) / 2,
        kinetic_energy_bounds = (low, high),
        particle_momentum = momentum,
    )
end
