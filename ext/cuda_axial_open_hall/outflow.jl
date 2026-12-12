_aoh_has_outflow(config) = haskey(config, :ion_outflow)
_aoh_flux_workspaces(::Nothing) = nothing
_aoh_flux_workspaces(flux::_AOHFluxState) = flux.work

function _aoh_outflow_policy(boundary, counts)
    boundary isa NTuple{2,Symbol} && all(b -> b in (:specular, :absorbing), boundary) || throw(
        ArgumentError("CUDA axial ion_boundary must contain :specular or :absorbing at both faces"),
    )
    all(==(:specular), boundary) && return nothing
    length(counts) <= Int(_CH._PARTICLE_ID_MAX_SPECIES) + 1 ||
        throw(ArgumentError("CUDA axial absorbing ions exceed the available species ID namespaces"))
    return (absorbing = map(==(:absorbing), boundary), policy = :paired_face_exit_boris_v1)
end

_aoh_metadata(ps) = (weight = ps.weight, id = ps.id, tag = ps.tag)
_aoh_open_metadata(::Nothing, ps) = _aoh_metadata(ps)
_aoh_open_metadata(meta::_AOHMetadata, ps) = meta
_aoh_empty_open_metadata(n) = Union{Nothing,_AOHMetadata}[nothing for _ = 1:n]

_aoh_new_flux(config) =
    _aoh_has_outflow(config) ?
    _AOHFluxState(
        [_aoh_flux_work(n) for n in config.counts],
        _aoh_empty_open_metadata(length(config.counts)),
        nothing,
    ) : nothing

function _aoh_owned_counts(st, ::Nothing)
    return _aoh_population_counts(st.config, st.step),
    _aoh_population_counts(st.config, max(0, st.step - 1))
end

function _aoh_owned_counts(st, flux::_AOHFluxState)
    st.step == 0 && return st.config.counts, st.config.counts
    latest = flux.ledger.latest
    return map(x -> x.count, latest.after), map(x -> x.count, latest.before)
end

function _aoh_zero_exchange()
    z = zero(_AOHQ)
    return _AOHExchange((0, z, z, z, (z, z, z), z))
end

_aoh_zero_kick() = ntuple(_ -> zero(_AOHQ), 3)
_aoh_zero_exits(n) = fill((_aoh_zero_exchange(), _aoh_zero_exchange()), n)
_aoh_zero_flux_history(n) =
    (exits = _aoh_zero_exits(n), kicked = _aoh_zero_kick(), balance = _aoh_zero_exchange())

function _aoh_flux_retained!(work, n)
    iszero(n) && return 0
    kept = Int(sum(work.mask))
    0 <= kept <= n || throw(ArgumentError("CUDA axial outflow retention count differs"))
    if 0 < kept < n
        accumulate!(+, work.prefix, work.mask)
    end
    return kept
end

function _aoh_keep_ions!(
    status,
    x,
    v,
    w,
    id,
    tag,
    oldx,
    oldv,
    oldw,
    oldid,
    oldtag,
    side,
    prefix,
    retained,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            iszero(side[p]) || return nothing
            j = prefix[p]
            if !(1 <= j <= retained)
                _ch_flag!(status, 4, p, 5)
                return nothing
            end
            x[j] = oldx[p]
            for d = 1:3
                v[d][j] = oldv[d][p]
            end
            w[j], id[j], tag[j] = oldw[p], oldid[p], oldtag[p]
        end
    end
    return nothing
end

function _aoh_flux_inventory_kernel!(status, out, mask, weights, v, sides, selected, m, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            keep = sides === nothing || sides[p] == selected
            mask[p] = Int32(keep)
            if !keep || iszero(weights[p])
                for d = 1:5
                    out[d][p] = 0.0
                end
                return nothing
            end
            w = weights[p]
            mass = _aoh_product(status, m, w, p, 1)
            out[1][p] = w
            energy = 0.0
            for d = 1:3
                velocity = v[d][p]
                momentum = _aoh_product(status, mass, velocity, p, d + 1)
                out[d+1][p] = momentum
                energy = CUDA.add_rn(energy, _aoh_product(status, momentum, velocity, p, 5))
            end
            energy /= 2
            _ch_supported(energy) || _ch_flag!(status, 9, p, 5)
            out[5][p] = energy
        end
    end
    return nothing
end

function _aoh_flux_inventory!(st, work, ps, v, sides = nothing, selected = Int32(0))
    n = length(ps.weight)
    iszero(n) && return _aoh_zero_exchange()
    _ch_launch!(
        st,
        "axial ion inventory",
        _aoh_flux_inventory_kernel!,
        n,
        work.moments,
        work.mask,
        ps.weight,
        v,
        sides,
        selected,
        ps.m,
    )
    count = sides === nothing ? n : Int(sum(work.mask))
    0 <= count <= n || throw(ArgumentError("CUDA axial outflow event count differs"))
    number, p1, p2, p3, kinetic = map(_aoh_reduced, work.moments)
    Q = _CH._exact_rational
    return _AOHExchange((count, number, Q(ps.m) * number, Q(ps.q) * number, (p1, p2, p3), kinetic))
end

function _aoh_flux_populations!(st, work, species)
    return _AOHExchange[_aoh_flux_inventory!(st, w, ps, ps.v) for (w, ps) in zip(work, species)]
end

function _aoh_flux_init!(st, flux, species)
    initial = _aoh_flux_populations!(st, flux.work, species)
    return _AOHFluxState(
        flux.work,
        flux.metadata,
        _AOHFluxLedger((initial, nothing, _aoh_zero_flux_history(length(species)))),
    )
end

function _aoh_flux_births(config, step)
    r = _aoh_reservoirs(config)
    r === nothing && return _aoh_zero_exchange()
    total = _aoh_zero_exchange()
    for (pair, factors) in zip(r.faces, config.scalars), face in pair
        face === nothing && continue
        count = _aoh_delivered(face, step)
        event = _aoh_reservoir_work(face, count, factors...)
        weight = count * _CH._exact_rational(face.weight)
        transfer =
            _AOHExchange((count, weight, event.mass, event.charge, event.momentum, event.kinetic))
        total = _aoh_add(total, transfer)
    end
    return total
end

function _aoh_flux_balance(before, after, births, exits, kicked, ions)
    delta = _aoh_add(after, _aoh_negative(before))
    delta = _aoh_add(_aoh_add(delta, exits), _aoh_negative(births))
    recoil = (sum(ions.wall_impulse), zero(_AOHQ), zero(_AOHQ))
    momentum = map((measured, kick, wall) -> measured - kick + wall, delta.momentum, kicked, recoil)
    return _AOHExchange((
        delta.count,
        delta.weight,
        delta.mass,
        delta.charge,
        momentum,
        delta.kinetic - ions.kinetic_change,
    ))
end

_aoh_negative(x::_AOHExchange) = _AOHExchange(map(_aoh_negate, values(x)))
_aoh_negate(x) = -x
_aoh_negate(x::Tuple) = map(-, x)

_aoh_flux_total(rows) = foldl(_aoh_add, rows; init = _aoh_zero_exchange())
_aoh_flux_exit_total(rows) = _aoh_flux_total(Iterators.flatten(rows))

function _aoh_flux_receipt!(
    st,
    work,
    after_work,
    species,
    old_motion,
    endpoint,
    retained,
    before,
    report,
    step,
)
    after = _aoh_flux_populations!(st, after_work, endpoint)
    exits = NTuple{2,_AOHExchange}[]
    absorbing = st.config.ion_outflow.absorbing
    for (w, ps, moved, n) in zip(work, species, old_motion, retained)
        pair = ntuple(2) do side
            if n == length(ps.weight) || !absorbing[side]
                return _aoh_zero_exchange()
            end
            return _aoh_flux_inventory!(st, w, ps, moved.v, w.side, Int32(side))
        end
        n + sum(x -> x.count, pair) == length(ps.weight) || throw(
            ArgumentError(
                "CUDA axial retained and absorbed markers do not partition the opening rows",
            ),
        )
        push!(exits, pair)
    end
    kicked = foldl((a, w) -> map(+, a, map(_aoh_reduced, w.kick)), work; init = _aoh_zero_kick())
    births = _aoh_add(
        _aoh_flux_births(st.config, step),
        _aoh_negative(_aoh_flux_births(st.config, step - 1)),
    )
    balance = _aoh_flux_balance(
        _aoh_flux_total(before),
        _aoh_flux_total(after),
        births,
        _aoh_flux_exit_total(exits),
        kicked,
        report,
    )
    iszero(balance.count) || throw(ArgumentError("CUDA axial ion count balance differs"))
    return _AOHFluxLatest((before, after, (exits = exits, kicked = kicked, balance = balance)))
end

function _aoh_flux_next_work(flux, endpoint)
    return map(flux.work, endpoint) do w, ps
        n = length(ps.weight)
        return length(w.side) == n ? w : _aoh_flux_work(n)
    end
end

function _aoh_flux_next(st, flux, work, endpoint, latest)
    metadata = Union{Nothing,_AOHMetadata}[
        new.weight === old.weight ? nothing : _aoh_metadata(old) for
        (old, new) in zip(st.species, endpoint)
    ]
    previous = flux.ledger.cumulative
    loss = latest.loss
    cumulative = (
        exits = map((a, b) -> map(_aoh_add, a, b), previous.exits, loss.exits),
        kicked = map(+, previous.kicked, loss.kicked),
        balance = _aoh_add(previous.balance, loss.balance),
    )
    return _AOHFluxState(work, metadata, _AOHFluxLedger((flux.ledger.initial, latest, cumulative)))
end

_aoh_flux_open_inventory(st, flux) = st.step == 0 ? flux.ledger.initial : flux.ledger.latest.after
