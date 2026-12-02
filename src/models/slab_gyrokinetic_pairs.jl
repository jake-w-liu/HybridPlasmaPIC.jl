struct _SlabPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ
end

struct _SlabPairRelaxation{T}
    rate::T
    rng::Random.Xoshiro
    trial_rng::Random.Xoshiro
    mu::Vector{Vector{T}}
    radius::Vector{Vector{T}}
    cells::Vector{Int}
    order::Vector{Int}
    inverse_cell_length::NTuple{3,_SlabPitchQ}
    report::Base.RefValue{_SlabPairReport}
end

_sg_zero_pair_report() =
    _SlabPairReport((0, 0), zero(_SlabPitchQ), zero(_SlabPitchQ), zero(_SlabPitchQ))
_sg_zero_collision_report(::_SlabPairRelaxation) = _sg_zero_pair_report()

function _sg_pair_setup(::Type{T}, rate, rng, owners, counts, g) where {T}
    isfinite(rate) && _stored_positive(rate) ||
        throw(ArgumentError("gyrocentre pair collision rate must be finite and positive"))
    stored = _require_finite_positive_real("gyrocentre pair collision rate", rate, T)
    rng isa Random.Xoshiro || throw(ArgumentError("active gyrocentre pair relaxation requires an explicit Xoshiro"))
    _validate_collisional_rng(rng)
    for population in owners
        first_positive = findfirst(_stored_positive, population.weight)
        first_positive === nothing && continue
        weight = population.weight[first_positive]
        all(w -> iszero(w) || w == weight, population.weight) ||
            throw(ArgumentError("gyrocentre pair relaxation requires equal positive weights within each population"))
    end
    count = maximum(counts)
    inverse_cell_length = map((n, length) -> n / _exact_rational(length), g.n, g.L)
    return _SlabPairRelaxation(
        stored,
        deepcopy(rng),
        deepcopy(rng),
        [zeros(T, n) for n in counts],
        [zeros(T, n) for n in counts],
        Vector{Int}(undef, count),
        Vector{Int}(undef, count),
        inverse_cell_length,
        Ref(_sg_zero_pair_report()),
    )
end

function _sg_collision_law(::Type{T}, work::_SlabPairRelaxation, h) where {T}
    depth = _from_exact(T, _exact_rational(work.rate) * _exact_rational(h) / 2)
    probability = -expm1(-depth)
    0 < probability <= 1 || throw(ArgumentError("gyrocentre pair relaxation probability is not representable"))
    return probability
end

# Conditioning dv₁ dv₂ dμ₁ dμ₂ on the two pair invariants leaves a
# projected parallel coordinate with density proportional to 1-x².
function _sg_pair_sample(rng, ::Type{T}) where {T}
    Q = _exact_rational
    while true
        x = 2Q(rand(rng, T)) - 1
        Q(rand(rng, T)) < 1 - x^2 && return x, Q(rand(rng, T))
    end
end

function _sg_pair_parallel(::Type{T}, mean, offset, internal) where {T}
    Q = _exact_rational
    a, b = _from_exact(T, mean + offset), _from_exact(T, mean - offset)
    isfinite(a) && isfinite(b) ||
        throw(ArgumentError("relaxed gyrocentre pair velocity is not representable"))
    if ((Q(a) - Q(b)) / 2)^2 > internal
        # Both nearest stores are at most one representable step outwards.
        # Adjacent stores have no distinct inward pair. Use the rounded mean.
        lo, hi = nextfloat(min(a, b)), prevfloat(max(a, b))
        if lo > hi
            a = b = _from_exact(T, mean)
        elseif a >= b
            a, b = hi, lo
        else
            a, b = lo, hi
        end
    end
    return a, b
end

function _sg_pair_row(::Type{T}, va, vb, B, mass, internal, rng) where {T}
    Q = _exact_rational
    x, split = _sg_pair_sample(rng, T)
    mean = (Q(va) + Q(vb)) / 2
    offset = x * _scaled_positive_rational_root(T, internal, RoundDown)
    a, b = _sg_pair_parallel(T, mean, offset, internal)
    leftover = mass * (internal - ((Q(a) - Q(b)) / 2)^2) / B
    leftover >= 0 || throw(ArgumentError("gyrocentre pair exceeds its original relative kinetic energy"))
    ma, mb = _from_exact(T, split * leftover), _from_exact(T, (1 - split) * leftover)
    isfinite(ma) && isfinite(mb) ||
        throw(ArgumentError("relaxed gyrocentre pair moment is not representable"))
    return a, b, ma, mb
end

function _sg_pair_cell!(work, positions, weights, n)
    Q = _exact_rational
    linear = LinearIndices(n)
    used = 0
    for p in eachindex(weights)
        iszero(weights[p]) && continue
        node = ntuple(d -> floor(Int, Q(positions[d][p]) * work.inverse_cell_length[d]) + 1, 3)
        work.cells[p] = linear[node...]
        used += 1
        work.order[used] = p
    end
    active = view(work.order, 1:used)
    sort!(active; by = p -> (work.cells[p], p))
    return active
end

function _sg_stage_collision!(st, stage, work::_SlabPairRelaxation{T}, probability) where {T}
    Q = _exact_rational
    B = Q(st.B0)
    count = 0
    radius_changed = false
    energy = impulse = zero(_SlabPitchQ)
    rng = work.trial_rng
    for (k, population) in enumerate(st.owners)
        row, mu, radius = stage[k], work.mu[k], work.radius[k]
        order = _sg_pair_cell!(work, row.X, population.weight, st.g.n)
        mass = Q(population.m)
        lo = firstindex(order)
        while lo <= lastindex(order)
            hi = lo
            cell = work.cells[order[lo]]
            while hi < lastindex(order) && work.cells[order[hi + 1]] == cell
                hi += 1
            end
            hi > lo && Random.shuffle!(rng, view(order, lo:hi))
            for i in lo:2:(hi-1)
                a, b = order[i], order[i + 1]
                va, vb, mua, mub = row.vpar[a], row.vpar[b], mu[a], mu[b]
                va == vb && iszero(mua) && iszero(mub) && continue
                rand(rng, T) < probability || continue
                internal = ((Q(va) - Q(vb)) / 2)^2 + B * (Q(mua) + Q(mub)) / mass
                na, nb, ma, mb = _sg_pair_row(T, va, vb, B, mass, internal, rng)
                ra = _sg_radius(T, population.q, population.m, st.B0, ma)
                rb = _sg_radius(T, population.q, population.m, st.B0, mb)
                radius_changed |= !isequal(ra, radius[a]) || !isequal(rb, radius[b])
                weight = Q(population.weight[a])
                energy += weight * (mass * (Q(na)^2 + Q(nb)^2 - Q(va)^2 - Q(vb)^2) / 2 +
                                     B * (Q(ma) + Q(mb) - Q(mua) - Q(mub)))
                impulse += weight * mass * (Q(na) + Q(nb) - Q(va) - Q(vb))
                row.vpar[a], row.vpar[b], mu[a], mu[b], radius[a], radius[b] = na, nb, ma, mb, ra, rb
                count = Base.checked_add(count, 1)
            end
            lo = hi + 1
        end
    end
    return (; count, energy, impulse, radius_changed)
end

_sg_collision_receipt(::_SlabPairRelaxation, first, second, field_change) = _SlabPairReport(
    (first.count, second.count), first.energy + second.energy, field_change, first.impulse + second.impulse,
)
