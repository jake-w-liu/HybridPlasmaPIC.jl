_aoh_reservoirs(config) = get(config, :reservoirs, nothing)
_aoh_stock(::Nothing) = 0
_aoh_stock(face) = face.stock

function _aoh_reservoir_face(entry, inward, L, dt, baseline)
    entry === nothing && return nothing
    entry isa NamedTuple &&
        length(entry) == 2 &&
        haskey(entry, :source) &&
        haskey(entry, :stock) &&
        entry.source isa _CH.OpenHallReservoir{Float64} || throw(
        ArgumentError(
            "CUDA axial reservoir faces require nothing or (source=OpenHallReservoir, stock=...)",
        ),
    )
    source = entry.source
    all(_ch_supported, (source.density, source.drift, source.tangent_drift..., source.weight)) &&
        source.density > 0 &&
        source.drift > 0 &&
        source.weight > 0 &&
        iszero(source.spread) &&
        all(iszero, source.tangent_spread) || throw(
        ArgumentError(
            "CUDA axial reservoir requires positive density, inward drift and weight, with zero thermal spreads",
        ),
    )
    stock = _CH._require_positive_intlike("CUDA axial face marker stock", entry.stock)
    stock <= _CH_INDEX_LIMIT - baseline ||
        throw(ArgumentError("CUDA axial reservoir stock exceeds the population index range"))
    Q = _CH._exact_rational
    Q(source.drift) * Q(dt) < Q(L) / 2 ||
        throw(ArgumentError("CUDA axial reservoir full-interval flight must be shorter than L/2"))
    rate = Q(source.density) * Q(source.drift) / Q(source.weight)
    return (
        stock = stock,
        base = baseline,
        increment = rate * Q(dt),
        spacing = Q(source.drift) / rate,
        velocity = (inward * source.drift, source.tangent_drift...),
        weight = source.weight,
        tag = source.tag,
    )
end

function _aoh_reservoir_config(sources, counts, L, dt, max_births, max_particles)
    if sources === nothing
        max_births === nothing && max_particles === nothing ||
            throw(ArgumentError("CUDA axial reservoir budgets require a source configuration"))
        return nothing
    end
    sources isa AbstractVector &&
        axes(sources, 1) == Base.OneTo(length(counts)) &&
        length(sources) <= Int(_CH._PARTICLE_ID_MAX_SPECIES) + 1 ||
        throw(ArgumentError("CUDA axial reservoir needs an ordered source pair per population"))
    faces = ntuple(length(counts)) do s
        pair = sources[s]
        pair isa Tuple && length(pair) == 2 ||
            throw(ArgumentError("CUDA axial reservoir inputs must be (left,right) face pairs"))
        left = _aoh_reservoir_face(pair[1], 1, L, dt, counts[s])
        right = _aoh_reservoir_face(pair[2], -1, L, dt, counts[s] + _aoh_stock(left))
        return (left, right)
    end
    stock = sum(pair -> sum(_aoh_stock, pair), faces)
    stock > 0 || throw(
        ArgumentError("CUDA axial reservoir configuration requires at least one finite source"),
    )
    initial = sum(counts)
    births =
        max_births === nothing ? stock :
        _CH._require_positive_intlike("CUDA axial max_births", max_births)
    particles =
        max_particles === nothing ? initial + stock :
        _CH._require_positive_intlike("CUDA axial max_particles", max_particles)
    initial <= particles ||
        throw(ArgumentError("CUDA axial opening inventory exceeds max_particles"))
    return (;
        faces,
        max_births = births,
        max_particles = particles,
        policy = :finite_cold_ordinal_emission_v1,
    )
end

_aoh_delivered(::Nothing, step) = 0
_aoh_delivered(face, step) = Int(min(face.stock, floor(BigInt, step * face.increment)))

function _aoh_delivered_counts(r, step)
    return map(pair -> map(face -> _aoh_delivered(face, step), pair), r.faces)
end

function _aoh_population_counts(config, step)
    r = _aoh_reservoirs(config)
    r === nothing && return config.counts
    return map((n, delivered) -> n + sum(delivered), config.counts, _aoh_delivered_counts(r, step))
end

function _aoh_launch_distance(q)
    distance = _CH._from_exact(Float64, q)
    _ch_supported(distance) && (iszero(q) || distance > 0) ||
        throw(ArgumentError("CUDA axial reservoir distance exceeds its native represented range"))
    return distance
end

_aoh_reservoir_plan(::Nothing, first, last, step) = nothing

function _aoh_reservoir_plan(face, first, last, step)
    count = last - first
    iszero(count) && return nothing
    lag = (step * face.increment - last) * face.spacing
    last_distance = _aoh_launch_distance(lag)
    stride = count == 1 ? 0.0 : _aoh_launch_distance(face.spacing)
    return (
        count = count,
        first = UInt64(face.base + first + 1),
        last_distance = last_distance,
        stride = stride,
        velocity = face.velocity,
        weight = face.weight,
        tag = face.tag,
    )
end

function _aoh_birth_plan(config, step)
    r = _aoh_reservoirs(config)
    r === nothing && return nothing
    opening = _aoh_delivered_counts(r, step - 1)
    closing = _aoh_delivered_counts(r, step)
    sum(sum, closing) - sum(sum, opening) <= r.max_births ||
        throw(ArgumentError("CUDA axial reservoir birth batch exceeds max_births"))
    if !_aoh_has_outflow(config)
        sum(config.counts) + sum(sum, closing) <= r.max_particles ||
            throw(ArgumentError("CUDA axial reservoir closing inventory exceeds max_particles"))
    end
    return map(r.faces, opening, closing) do pair, before, after
        map(
            (face, first, last) -> _aoh_reservoir_plan(face, first, last, step),
            pair,
            before,
            after,
        )
    end
end

function _aoh_no_reservoir_work()
    z = zero(_AOHQ)
    return (count = 0, mass = z, charge = z, momentum = (z, z, z), kinetic = z)
end

_aoh_reservoir_work(::Nothing, count, q, m) = _aoh_no_reservoir_work()

function _aoh_reservoir_work(face, count, q, m)
    iszero(count) && return _aoh_no_reservoir_work()
    Q = _CH._exact_rational
    mass = count * Q(face.weight) * Q(m)
    charge = count * Q(face.weight) * Q(q)
    velocity = map(Q, face.velocity)
    return (
        count = count,
        mass = mass,
        charge = charge,
        momentum = map(v -> mass * v, velocity),
        kinetic = mass * sum(abs2, velocity) / 2,
    )
end

function _aoh_reservoir_ledger(config, step)
    r = _aoh_reservoirs(config)
    after = _aoh_delivered_counts(r, step)
    before = _aoh_delivered_counts(r, max(0, step - 1))
    latest = if step == 0
        nothing
    else
        map(r.faces, config.scalars, before, after) do faces, factors, a, b
            map((face, i, j) -> _aoh_reservoir_work(face, j - i, factors...), faces, a, b)
        end
    end
    cumulative = map(r.faces, config.scalars, after) do faces, factors, counts
        map((face, n) -> _aoh_reservoir_work(face, n, factors...), faces, counts)
    end
    remaining = map(r.faces, after) do faces, counts
        map((face, n) -> _aoh_stock(face) - n, faces, counts)
    end
    return (; latest, cumulative, remaining)
end

function _aoh_seed_id!(status, ids, namespace, count)
    p = _ch_index()
    if p <= count
        @inbounds ids[p] == _CH._global_particle_id(UInt64(p), namespace) ||
                  _ch_flag!(status, 1, p, 6)
    end
    return nothing
end

@inline _aoh_batch_count(::Nothing) = 0
@inline _aoh_batch_count(batch) = batch.count

function _aoh_emit!(status, x, v, weight, id, tag, offset, L, face, namespace, batch, count)
    p = _ch_index()
    if p <= count
        distance = CUDA.fma_rn(batch.stride, Float64(count - p), batch.last_distance)
        position = face == 1 ? distance : CUDA.sub_rn(L, distance)
        if !(
            _ch_supported(distance) &&
            0 <= distance <= L / 2 &&
            _ch_supported(position) &&
            0 <= position <= L
        )
            _ch_flag!(status, 4, p, 4)
            return nothing
        end
        i = offset + p
        @inbounds begin
            x[i] = position
            for c = 1:3
                v[c][i] = batch.velocity[c]
            end
            weight[i] = batch.weight
            id[i] = _CH._global_particle_id(batch.first + UInt64(p - 1), namespace)
            tag[i] = batch.tag
        end
    end
    return nothing
end

function _aoh_candidate_population(st, s, ps, motion, pair, kept, flux)
    opening = length(motion.x)
    growth = pair === nothing ? 0 : sum(_aoh_batch_count, pair)
    if iszero(growth) && kept == opening
        return _CH.ParticleSet{1,Float64}(
            (motion.x,),
            motion.v,
            ps.weight,
            ps.id,
            ps.tag,
            ps.q,
            ps.m,
        )
    end
    count = kept + growth
    x, v = _ch_float(count), _ch_vector3(count)
    weight, id, tag = _ch_float(count), _CHI(undef, count), _CHT(undef, count)
    if kept > 0
        if kept == opening
            for (to, from) in
                zip((x, v..., weight, id, tag), (motion.x, motion.v..., ps.weight, ps.id, ps.tag))
                copyto!(to, 1, from, 1, kept)
            end
        else
            _ch_launch!(
                st,
                "axial survivor compaction",
                _aoh_keep_ions!,
                opening,
                x,
                v,
                weight,
                id,
                tag,
                motion.x,
                motion.v,
                ps.weight,
                ps.id,
                ps.tag,
                flux.side,
                flux.prefix,
                kept,
            )
        end
    end
    offset = kept
    for (face, batch) in enumerate(pair === nothing ? () : pair)
        batch === nothing && continue
        _ch_launch!(
            st,
            "resident cold reservoir emission",
            _aoh_emit!,
            batch.count,
            x,
            v,
            weight,
            id,
            tag,
            offset,
            st.config.L,
            face,
            UInt64(s - 1),
            batch,
        )
        offset += batch.count
    end
    return _CH.ParticleSet{1,Float64}((x,), v, weight, id, tag, ps.q, ps.m)
end

function _aoh_candidate_populations(st, species, motion, plan, flux = nothing)
    retained = if flux === nothing
        [length(w.x) for w in motion]
    else
        [_aoh_flux_retained!(f, length(w.x)) for (f, w) in zip(flux, motion)]
    end
    sources = _aoh_reservoirs(st.config)
    if flux !== nothing && sources !== nothing
        births = sum(pair -> sum(_aoh_batch_count, pair), plan)
        sum(retained) + births <= sources.max_particles ||
            throw(ArgumentError("CUDA axial survivor-plus-birth inventory exceeds max_particles"))
    end
    endpoint = _CHParticle[
        _aoh_candidate_population(
            st,
            s,
            ps,
            motion[s],
            plan === nothing ? nothing : plan[s],
            retained[s],
            flux === nothing ? nothing : flux[s],
        ) for (s, ps) in enumerate(species)
    ]
    return endpoint, retained
end

function _aoh_equal_birth_metadata!(status, w, ids, tags, saved_w, saved_ids, saved_tags, count)
    p = _ch_index()
    if p <= count
        @inbounds isequal(w[p], saved_w[p]) && ids[p] == saved_ids[p] && tags[p] == saved_tags[p] ||
                  _ch_flag!(status, 6, p, 5)
    end
    return nothing
end

function _aoh_check_reservoir_provenance(config, rows, step)
    r = _aoh_reservoirs(config)
    delivered = _aoh_delivered_counts(r, step)
    # Only accepted emission steps need entries in the historical budget check.
    batch_counts = sum(sum, delivered) > r.max_births ? Dict{Int,Int}() : nothing
    for (s, row) in enumerate(rows)
        seed = config.counts[s]
        faces = r.faces[s]
        cursor = zeros(Int, 2)
        previous = (0, 0)
        for p in eachindex(row.id)
            id = row.id[p]
            prefix = id >> _CH._PARTICLE_ID_INDEX_BITS
            prefix == UInt64(s - 1) ||
                throw(ArgumentError("CUDA axial reservoir particle namespace differs"))
            index = Int(id & _CH._PARTICLE_ID_MAX_INDEX)
            if p <= seed
                index == p || throw(
                    ArgumentError("CUDA axial reservoir initial IDs must follow the seed order"),
                )
                continue
            end
            side = index <= seed + _aoh_stock(faces[1]) ? 1 : 2
            face = faces[side]
            ordinal = face === nothing ? 0 : index - face.base
            face !== nothing &&
                ordinal == cursor[side] + 1 &&
                ordinal <= delivered[s][side] &&
                isequal(row.weight[p], face.weight) &&
                row.tag[p] == face.tag ||
                throw(ArgumentError("CUDA axial reservoir particle weight, tag or ordinal differs"))
            emitted_at = Int(ceil(BigInt, ordinal / face.increment))
            event = (emitted_at, side)
            event >= previous || throw(
                ArgumentError(
                    "CUDA axial reservoir particle rows are outside accepted emission order",
                ),
            )
            if batch_counts !== nothing
                n = get(batch_counts, emitted_at, 0) + 1
                n <= r.max_births || throw(
                    ArgumentError("CUDA axial reservoir checkpoint exceeds a prior birth budget"),
                )
                batch_counts[emitted_at] = n
            end
            cursor[side] = ordinal
            previous = event
        end
        Tuple(cursor) == delivered[s] ||
            throw(ArgumentError("CUDA axial reservoir particle pool is missing emitted ordinals"))
    end
    return nothing
end
