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

# The live kick and the birth check must agree on the row counter,
# draw sequence and final rounding to particle precision.
@inline function _cex_bath_values(old::NTuple{3,T}, coefficient, key, channel, p, step) where {T}
    values = old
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
            return values, d
        end
        values = Base.setindex(values, rounded, d)
    end
    return values, 0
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
    eligible,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            old = ntuple(d -> before[d][p], 3)
            values = old
            delta = (0.0, 0.0, 0.0, 0.0)
            # A source applied after the bath keeps its original tail.
            if p <= eligible && !_ch_zero(weight[p])
                values, failed = _cex_bath_values(old, coefficient, key, channel, p, step)
                if failed != 0
                    _ch_flag!(status, 4, p, failed)
                    return nothing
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

function _cex_bath_transfer!(st, rows, motion, epoch, step; replay = false, newborn = 0)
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
        # When the population grows, both kicks write directly into
        # the prefix of the newly allocated particle vectors.
        opening = replay ? w.bath.before : newborn > 0 ? ps.v : scattered ? w.coulomb.after : w.v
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
            _cex_birth_first(st.configuration) ? k : k - newborn,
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

function _cex_bath_phase(st, phase, step)
    _ces_bath_phase(st, phase, step)
    phase === nothing ||
        _ces_growth_config(st.configuration) === nothing ||
        iszero(phase.epoch) ||
        throw(ArgumentError("a finite Cartesian source cannot reset the bath epoch"))
    return nothing
end

# Determine if a prior transfer was possible. With birth first, the
# latest opening already counts all previously exposed pairs. Otherwise
# only a birth at least two closings ago can have participated earlier.
function _cex_earlier_birth(s)
    s.step > 1 || return false
    c = s.configuration
    if _cex_birth_first(c)
        growth = _cex_saved_growth(s)
        return growth.born > growth.last_born
    end
    t = _CH._fixed_step_replayed_time(c.dt, s.step - 2)
    haskey(s, :pair_source) && return _ces_pair_due(c.pair_supply, t) > 0
    records = s.photo_source.lifetimes
    Q = _CH._exact_rational
    return !isempty(records) && Q(first(records)[1]) <= Q(c.photoionization.hazard) * Q(t)
end

function _cex_bath_initial_weight(settings, species, growth)
    settings === nothing && return false
    return any(eachindex(species)) do i
        _cex_bath_active(settings, i) || return false
        weight = species[i].weight
        n = growth === nothing ? length(weight) : growth.initial_counts[i]
        return n > 0 && any(>(0), n == length(weight) ? weight : view(weight, 1:n))
    end
end

# A finite source keeps its initial weights and only appends positive ones.
# Once a transfer is possible it remains possible. Advance this flag with
# the accepted phase so validating a live step needs no device readback.
_cex_exposed_pairs(c, g) = _cex_birth_first(c) ? g.born : g.born - g.last_born

function _cex_bath_next_prior(st)
    g = st.pair_supply
    return st.bath_prior_weight ||
           (st.bath !== nothing && g !== nothing && _cex_exposed_pairs(st.configuration, g) > 0)
end

function _cex_bath_history(c, b, growth, prior_weight)
    prior_weight && return nothing
    if growth === nothing || iszero(_cex_exposed_pairs(c, growth))
        isequal(b, _ces_zero_bath(b.epoch)) || throw(
            ArgumentError("Cartesian electrostatic bath without active weight has a transfer"),
        )
    else
        isequal(b.previous_work, 0.0) && isequal(b.previous_momentum, (0.0, 0.0, 0.0)) ||
            throw(ArgumentError("Cartesian bath history predates its first active weight"))
    end
    return nothing
end

function _cex_bath_host!(arrays, st, s, settings, ::Type{T}) where {T}
    _cex_bath_phase(st, s.bath_source, s.step)
    growth = _cex_saved_growth(s)
    if iszero(s.step)
        s.bath_opening === nothing ||
            throw(ArgumentError("unexpected Cartesian electrostatic bath opening"))
        return growth !== nothing && _cex_bath_initial_weight(settings, s.species, growth)
    end
    opening = s.bath_opening
    opening isa Vector && length(opening) == length(s.species) ||
        throw(ArgumentError("invalid Cartesian electrostatic bath population count"))
    for (i, (u, ps)) in enumerate(zip(opening, s.species))
        u isa NTuple{3,Vector{T}} ||
            throw(ArgumentError("invalid Cartesian electrostatic bath velocity"))
        active = _cex_bath_active(settings, i)
        k = active ? length(ps.weight) : 0
        foreach(a -> _ch_host_vector(a, T, k), u)
        _ch_host_supported(u)
        append!(arrays, u)
    end
    prior_weight =
        _cex_bath_initial_weight(settings, s.species, growth) ||
        (growth !== nothing && _cex_earlier_birth(s))
    _cex_bath_history(s.configuration, s.bath_source, growth, prior_weight)
    return growth !== nothing && prior_weight
end
