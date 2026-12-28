# Shared resident cell policy, included in each device extension.

# Replay can reconstruct only the last interval. Its events cannot also
# account for a nonzero opening transfer or a triplet in a prior interval.
function _des_coulomb_transfer_valid(k, phase)
    if iszero(phase.pair_events)
        isequal(k.last_work, 0.0) && isequal(k.last_momentum, (0.0, 0.0, 0.0)) || return false
    end
    if phase.pair_events == phase.total_pair_events
        isequal(k.previous_work, 0.0) && isequal(k.previous_momentum, (0.0, 0.0, 0.0)) ||
            return false
    end
    return all(isfinite, (k.previous_work, k.last_work, k.total_work)) &&
           all(isfinite, (k.previous_momentum..., k.last_momentum..., k.total_momentum...)) &&
           isequal(k.previous_work + k.last_work, k.total_work) &&
           isequal(map(+, k.previous_momentum, k.last_momentum), k.total_momentum)
end

function _des_coulomb_counts_valid(phase)
    (; pair_events, triplets, total_pair_events, total_triplets) = phase
    return 0 <= pair_events <= total_pair_events &&
           0 <= triplets <= total_triplets &&
           triplets <= div(pair_events, 3) &&
           total_triplets - triplets <= div(total_pair_events - pair_events, 3)
end

# A self pair never borrows an unpaired marker from another species or
# another interval. For n rows in C cells, t triplets leave n-3t rows
# for ordinary pairs and singletons. A triplet uses one cell and can
# share it with ordinary pairs. If all cells carry triplets, there is
# nowhere to put a leftover singleton.
function _des_self_events_fit(phase, counts, cells, step)
    triplet_limit = odd_starts = doublets = pair_limit = Int128(0)
    required = reductions = bonuses = Int128(0)
    for n in counts
        t = min(cells, div(n, 3))
        t == cells && isodd(n - 3t) && (t -= 1)
        triplet_limit += t
        # The upper bound floor((n-3t)/2) loses one pair on the first
        # triplet of an odd population. Subsequent costs alternate 2,1.
        first = isodd(n) && t > 0
        odd_starts += first
        doublets += div(t - first, 2)
        pair_limit += div(n, 2)
        # Without a triplet, at least one cell must hold ordinary pairs
        # when n>C. Each triplet frees one such pair until the bound
        # reaches zero, plus one on the first triplet for even excess.
        excess = n - cells
        if excess > 0
            required += cld(excess + 1, 2)
            reductions += min(t, cld(excess, 2))
            bonuses += iseven(excess) && t > 0
        end
    end
    bounds = (; triplet_limit, odd_starts, doublets, pair_limit, required, reductions, bonuses)
    _des_intervals_fit(bounds, phase.pair_events, phase.triplets, !iszero(step)) || return false
    return _des_intervals_fit(
        bounds,
        phase.total_pair_events - phase.pair_events,
        phase.total_triplets - phase.triplets,
        max(step - 1, 0),
    )
end

function _des_intervals_fit(bounds, events, triplets, intervals)
    (; triplet_limit, odd_starts, doublets, pair_limit, required, reductions, bonuses) = bounds
    triplets <= intervals * triplet_limit || return false
    ordinary = Int128(events) - 3 * Int128(triplets)
    lower =
        intervals * required - min(triplets, intervals * reductions) -
        min(triplets, intervals * bonuses)
    first = min(triplets, intervals * odd_starts)
    rest = triplets - first
    # Two consecutive triplets cost three pairs. Use these before
    # any isolated triplet costing two.
    upper = intervals * pair_limit - first - 2rest + min(div(rest, 2), intervals * doublets)
    return lower <= ordinary <= upper
end

function _des_cross_events_fit(bounds, pairs, events, triplets, intervals)
    (; a, b, cells, self_a, self_b, reuse, capacity) = bounds
    k = Int128(intervals)
    pairs <= k * capacity || return false
    if reuse && cells == 2 && pairs > 0
        # With a single common cell, one population lies entirely in
        # that cell. With two common cells, every row participates.
        # Each nonempty interval therefore uses at least min(a,b) events.
        pairs >= Int128(cld(pairs, capacity)) * min(a, b) || return false
    end
    self_a || self_b || return true

    # Count rows beyond the first in each occupied cell of a self-active
    # population. Non-singleton cells use 2P - 3T rows, and at least T
    # cells (one if P > 0). Other active species can only loosen this bound.
    extra = 2 * Int128(events) - 3 * Int128(triplets) - max(triplets, !iszero(events))
    # Each common cell contributes an event. Without a self channel a
    # nonempty population guarantees only one occupied cell per interval.
    occupied = (self_a ? a : min(a, 1)) + (self_b ? b : min(b, 1))
    pairs >= k * (occupied - cells) - extra || return false
    if reuse
        for (n, m, active) in ((a, b, self_a), (b, a, self_b))
            active || continue
            # When n fills every cell, every row of m must participate.
            # Extra uses of an m row require extra n rows in that cell.
            full = k * (n - cells + 1) - extra
            full * m <= pairs <= k * m + extra || return false
        end
    end
    return true
end

# Population sizes are constant over a collision epoch. Use only array lengths
# so that accepted, candidate and restored ledgers obey the same bounds.
function _des_coulomb_inventory(active, owner, phase, step, species, cells, cross)
    counts = (length(ps.weight) for (i, ps) in enumerate(species) if active(i))
    _des_self_events_fit(phase, counts, cells, step) ||
        throw(ArgumentError("$owner self Coulomb counts exceed the population bound"))
    if cross !== nothing
        a, b = map(i -> length(species[i].weight), cross.species)
        self_a, self_b = map(active, cross.species)
        reuse, capacity = _des_cross_reuse(cross), _des_cross_cap(cross, a, b)
        bounds = (; a, b, cells, self_a, self_b, reuse, capacity)
        (; pair_events, triplets, total_pair_events, total_triplets) = phase
        last = phase.cross.pair_events
        earlier = phase.cross.total_pair_events - last
        _des_cross_events_fit(bounds, last, pair_events, triplets, !iszero(step)) &&
            _des_cross_events_fit(
                bounds,
                earlier,
                total_pair_events - pair_events,
                total_triplets - triplets,
                max(step - 1, 0),
            ) || throw(ArgumentError("$owner cross Coulomb counts exceed the population bound"))
    end
    return nothing
end

_des_cross_reuse(::Nothing) = false
_des_cross_reuse(cross) = get(cross, :pairing, :matched) === :reuse

function _des_cross_pairing(settings, owner)
    required = (:species, :gcoeff)
    settings isa NamedTuple &&
        all(k -> haskey(settings, k), required) &&
        all(k -> k in (required..., :pairing), keys(settings)) ||
        throw(ArgumentError("$owner cross Coulomb requires species and gcoeff and accepts pairing"))
    pairing = get(settings, :pairing, :matched)
    (pairing === :matched || pairing === :reuse) ||
        throw(ArgumentError("$owner cross Coulomb pairing must be :matched or :reuse"))
    return pairing
end

function _des_cross_cap(cross, a, b)
    smaller = min(a, b)
    iszero(smaller) && return 0
    # One interacting cell can use at most max(a,b) events. With two
    # or more cells, each contributes its larger population and leaves
    # at least one row from its smaller population out of the count.
    return _des_cross_reuse(cross) ? max(a, b, a + b - 2) : smaller
end

# The normalized product survives even if gcoeff*dt by itself falls outside
# the native range. Occupancy and the represented marker weight enter later.
function _des_cross_scaled_interval(coefficient::T, dt::T) where {T}
    a, ea = frexp(coefficient)
    b, eb = frexp(dt)
    Q = HybridPlasmaPIC._exact_rational
    return HybridPlasmaPIC._from_exact(T, Q(a) * Q(b)), Int32(ea + eb)
end

@inline _des_cross_repeats(slot, smaller, larger) = div(larger - 1 - slot, smaller) + 1
