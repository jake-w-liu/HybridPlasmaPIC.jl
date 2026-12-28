# The integer sort key names the physical closing cell followed by
# the original row. A compensated Float32 drift tail participates in
# the next drift only, as in the Cartesian electrostatic field solve.
function _cex_coulomb_keys!(status, keys, x::NTuple{D}, dx, n, count) where {D}
    p = _ch_index()
    if p <= count
        cell, stride = 1, 1
        @inbounds for d = 1:D
            s = _cx_cell_coordinate(x[d], p, dx[d], n[d])
            if !(isfinite(s) && 0 <= s <= n[d])
                _ch_flag!(status, 6, p, d)
                return nothing
            end
            # A valid final coordinate can divide up to the upper face.
            cell += min(n[d] - 1, unsafe_trunc(Int, floor(s))) * stride
            stride *= n[d]
        end
        @inbounds keys[p] = (UInt64(cell) << 32) | UInt64(p)
    end
    return nothing
end

# A bath stores velocities only for active rows. In reverse order its
# opening is the collision endpoint, including during checkpoint replay.
_cex_bathed(w) = w.bath !== nothing && !isempty(w.bath.spare[1])
_ces_coulomb_opening(w::NamedTuple, ps, c) =
    _cex_bathed(w) && !_cex_collision_first(c) ? w.bath.spare : w.v
_ces_coulomb_closing(w::NamedTuple, ps, c) =
    _cex_bathed(w) && _cex_collision_first(c) ? w.bath.before : ps.v
_ces_coulomb_positions(w::NamedTuple, ps, replay) = replay ? ps.x : w.x

function _cex_coulomb_motion(T, k, cfg, i)
    _ces_coulomb_active(_ces_coulomb(cfg), i) || return nothing
    return (;
        before = _cx_vectors(T, (k,)),
        after = _cx_vectors(T, (k,)),
        transfer = _CESBathBuffer(undef, k),
        keys = _CHI(undef, k),
        offsets = _CHStatus(undef, prod(cfg.n) + 1),
        receipt = _CHStatus(undef, 2),
    )
end

function _cex_coulomb_storage!(arrays, st, w, ps, i, rebind)
    active = _ces_coulomb_active(_ces_coulomb(st.configuration), i)
    active == (w !== nothing) ||
        throw(ArgumentError("CUDA Cartesian Coulomb workspace differs from its configuration"))
    active || return nothing
    k = rebind ? length(w.keys) : length(ps.weight)
    for a in (w.before..., w.after..., w.transfer, w.keys)
        _ch_vector_binding(a, k, st.context, st.device)
        push!(arrays, a)
    end
    _ch_vector_binding(w.offsets, prod(st.g.n) + 1, st.context, st.device)
    _ch_vector_binding(w.receipt, 2, st.context, st.device)
    push!(arrays, w.offsets, w.receipt)
    return nothing
end

# Swap roles only when every species, the combined ledger and the
# candidate fields have succeeded. A failed proposal or writer can
# reuse after, keys, offsets, receipt and transfer without losing before.
function _cex_coulomb_recycle(m, accepted, bath_active, collision_first)
    w = m.coulomb
    if collision_first && bath_active
        # The closing field kick, scattered velocities and bath output
        # occupy m.v, w.after and m.bath.spare respectively.
        coulomb = merge(w, (; before = m.v, after = w.before))
        bath = merge(m.bath, (; before = w.after, spare = m.bath.before))
        return merge(m, (; v = accepted, bath, coulomb))
    end
    # Keep both openings by rotating buffer roles. The two old witnesses
    # become scratch only when the whole proposal is published.
    before = bath_active ? m.bath.spare : m.v
    next = merge(w, (; before, after = w.before))
    return merge(_cex_bath_recycle(m, accepted, bath_active), (; coulomb = next))
end

function _cex_coulomb_host!(arrays, s, ::Type{T}) where {T}
    source = s.coulomb_source
    _ch_keys(source, (:phase, :before))
    source.before isa Vector && length(source.before) == length(s.species) ||
        throw(ArgumentError("Cartesian Coulomb checkpoint population count differs"))
    cfg = s.configuration.coulomb
    _ces_validate_coulomb(cfg, source.phase, s.step, s.species, prod(s.configuration.n))
    for (i, (ps, v)) in enumerate(zip(s.species, source.before))
        (v !== nothing) == _ces_coulomb_active(cfg, i) ||
            throw(ArgumentError("Cartesian Coulomb checkpoint active populations differ"))
        v === nothing && continue
        v isa NTuple{3,Vector{T}} ||
            throw(ArgumentError("Cartesian Coulomb checkpoint opening layout differs"))
        foreach(a -> _ch_host_vector(a, T, length(ps.weight)), v)
        _ch_host_supported(v)
        all(>(0), ps.weight) && (
            _ces_stochastic_weights(cfg) ||
            isempty(ps.weight) ||
            all(==(first(ps.weight)), ps.weight)
        ) || throw(ArgumentError("Cartesian Coulomb checkpoint weights violate the policy"))
        iszero(s.step) &&
            !isequal(v, ps.v) &&
            throw(ArgumentError("Cartesian Coulomb initial velocities differ"))
        append!(arrays, v)
    end
    cross = _ces_cross_channel(cfg)
    if cross !== nothing && !_ces_stochastic_weights(cfg)
        a, b = map(i -> s.species[i].weight, cross.species)
        (isempty(a) || isempty(b) || first(a) == first(b)) ||
            throw(ArgumentError("Cartesian Coulomb cross weights differ"))
    end
    return nothing
end
