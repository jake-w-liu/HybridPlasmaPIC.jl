# Keep the pre-bath velocities of the last accepted step for exact
# device replay. The just-kicked vectors become the new witness, and
# the old witness becomes scratch, only after all species succeed.
_cex_bath_active(settings, s) =
    settings !== nothing && !_ces_bath_identity(settings.coefficients[s])

function _cex_source_epochs(bath, coulomb)
    if bath !== nothing && coulomb !== nothing
        bath.epoch === coulomb.transfer.epoch ||
            throw(ArgumentError("Cartesian electrostatic source epochs differ"))
    end
    return nothing
end

function _cex_bath_motion(T, count, settings, s)
    settings === nothing && return nothing
    n = _cex_bath_active(settings, s) ? count : 0
    return (;
        before = _cx_vectors(T, (n,)),
        spare = _cx_vectors(T, (n,)),
        transfer = _CESBathBuffer(undef, n),
    )
end

function _cex_bath_kick!(
    status,
    out,
    before,
    expected,
    transfer,
    weight,
    mass,
    coefficient,
    key,
    channel,
    step,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            T = eltype(weight)
            old = ntuple(d -> before[d][p], 3)
            values = old
            delta = (0.0, 0.0, 0.0, 0.0)
            if !_ch_zero(weight[p])
                stream = _CH._CounterCellStream(key, channel, p % UInt32, step)
                cursor = _CH._counter_cursor()
                for d = 1:3
                    sample, valid, cursor = _ces_bath_axis(
                        Float64(old[d]),
                        stream,
                        cursor,
                        coefficient.attenuation,
                        coefficient.noise,
                    )
                    rounded = T(sample)
                    if !valid ||
                       cursor.exhausted ||
                       !_ch_supported(rounded) ||
                       (_ch_zero(rounded) && !_ch_zero(sample))
                        _ch_flag!(status, 4, p, d)
                        return nothing
                    end
                    values = Base.setindex(values, rounded, d)
                end
                # Charge the ledger for the endpoint the particle actually
                # carries, including the final rounding to Float32.
                delta = _ces_bath_particle_transfer(
                    map(Float64, old),
                    map(Float64, values),
                    Float64(mass),
                    Float64(weight[p]),
                )
                all(isfinite, delta) || _ch_flag!(status, 4, p, 4)
            end
            for d = 1:3
                if expected === nothing
                    out[d][p] = values[d]
                elseif !isequal(values[d], expected[d][p])
                    _ch_flag!(status, 4, p, d)
                end
            end
            transfer[p] = delta
        end
    end
    return nothing
end

function _cex_bath_transfer!(st, rows, motion, epoch, step; replay = false)
    settings = _ces_bath(st.configuration)
    collision_first = _cex_collision_first(st.configuration)
    key = _CH._counter_cell_key(settings.seed, _CES_BATH_FAMILY, epoch)
    receipt = Vector{_CESBathTransfer}(undef, 1)
    total = (0.0, 0.0, 0.0, 0.0)
    for (s, (ps, w)) in enumerate(zip(rows, motion))
        _cex_bath_active(settings, s) || continue
        k = length(ps.weight)
        iszero(k) && continue
        channel = (UInt32(s) << 16) | UInt32(s)
        scattered = collision_first && w.coulomb !== nothing
        opening = replay ? w.bath.before : scattered ? w.coulomb.after : w.v
        closing =
            !replay ? nothing : collision_first || w.coulomb === nothing ? ps.v : w.coulomb.before
        _ch_launch!(
            st,
            "Cartesian electrostatic velocity bath",
            _cex_bath_kick!,
            k,
            w.bath.spare,
            opening,
            closing,
            w.bath.transfer,
            ps.weight,
            ps.m,
            settings.coefficients[s],
            key,
            channel,
            step,
        )
        total = map(+, total, _ces_bath_sum!(st, w.bath.transfer, receipt))
    end
    return total
end

function _cex_bath_recycle(m, accepted_velocity, active)
    active || return merge(m, (; v = accepted_velocity))
    bath = merge(m.bath, (; before = m.v, spare = m.bath.before))
    return merge(m, (; v = accepted_velocity, bath))
end

function _cex_bath_host!(arrays, st, s, settings, ::Type{T}) where {T}
    _ces_bath_phase(st, s.bath_source, s.step)
    if iszero(s.step)
        s.bath_opening === nothing ||
            throw(ArgumentError("unexpected Cartesian electrostatic bath opening"))
        return nothing
    end
    opening = s.bath_opening
    opening isa Vector && length(opening) == length(s.species) ||
        throw(ArgumentError("invalid Cartesian electrostatic bath population count"))
    has_weight = false
    for (i, (u, ps)) in enumerate(zip(opening, s.species))
        u isa NTuple{3,Vector{T}} ||
            throw(ArgumentError("invalid Cartesian electrostatic bath velocity"))
        active = _cex_bath_active(settings, i)
        k = active ? length(ps.weight) : 0
        foreach(a -> _ch_host_vector(a, T, k), u)
        _ch_host_supported(u)
        append!(arrays, u)
        has_weight |= active && any(>(0), ps.weight)
    end
    if !has_weight
        isequal(s.bath_source, _ces_zero_bath(s.bath_source.epoch)) || throw(
            ArgumentError("Cartesian electrostatic bath without active weight has a transfer"),
        )
    end
    return nothing
end
