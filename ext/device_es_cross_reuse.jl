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
function _des_self_bounds(counts, cells)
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
    return (; triplet_limit, odd_starts, doublets, pair_limit, required, reductions, bonuses)
end

function _des_self_events_fit(phase, counts, cells, step)
    bounds = _des_self_bounds(counts, cells)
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

    # A cell holding r >= 2 rows contributes floor(r/2) units of
    # P - 2T and one triplet if r is odd. At most floor(n/2) units
    # fit in any one cell of a population of size n. Subtract at least
    # that many occupied cells from the 2U + T participating rows.
    # The resulting bound is nondecreasing in both U and T, so adding
    # unrelated species to the observed totals can only loosen it.
    units = Int128(events) - 2 * Int128(triplets)
    per_cell = div(max(self_a ? a : 0, self_b ? b : 0), 2)
    extra = iszero(per_cell) ? Int128(0) : 2units + triplets - max(triplets, cld(units, per_cell))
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
        if self_a && self_b && !iszero(capacity)
            # Extra visits beyond k*m require surplus n rows in shared
            # cells. Conversely, an interval with n in every cell uses
            # at least m visits. Each missing full interval requires a
            # hole, raising the surplus above k*(n - cells).
            surplus(n, m) = max(0, pairs - k * m, k * (n - cells) + max(0, k - div(pairs, m)))
            x, y = surplus(a, b), surplus(b, a)
            # A cell containing r rows supplies floor(r/2) units of
            # events - 2*triplets. Its surplus is r-1, at most twice
            # those units. A positive even demand needs an extra unit
            # unless that species has a triplet. The two species cannot
            # claim the same unit or triplet, even over many intervals.
            needs = (x > 0 && iseven(x)) + (y > 0 && iseven(y))
            required = cld(x, 2) + cld(y, 2) + max(0, needs - triplets)
            required <= Int128(events) - 2 * Int128(triplets) || return false
        end
    end
    return true
end

# Each cross count selects whole cells of the smaller species for
# matching or the larger species for reuse. Each selected cell contains
# ordinary pairs, a triplet or a singleton. Extra species can only
# supply more groups.
function _des_cross_groups_fit(bounds, rows, visits, events, triplets, intervals)
    iszero(visits) && return true
    (; a, b, reuse) = bounds
    k = Int128(intervals)
    ordinary = Int128(events) - 3 * Int128(triplets)
    singles = k * rows - 2ordinary - 3 * Int128(triplets)
    if reuse
        # Each common cell also uses two rows on the smaller side
        # unless it spends a singleton. A selected singleton must face
        # another singleton.
        shared = cld(visits, max(a, b))
        2 * Int128(shared) <= k * (a + b) - visits + singles || return false
        singles = div(singles, 2)
    end
    used = min(triplets, div(visits, 3))
    iszero(singles) && isodd(visits - used) && (used -= 1)
    return used >= 0 && visits - 3used <= 2ordinary + singles
end

# A bit at x records reachability of x matched or cyclic visits. Count
# floor(r/2) units and one triplet for each odd r >= 3. A cell with
# these counts contributes units + 2triplets self events. Appending one
# cell shifts every attainable visit count by its contribution.
# Eight rows per side allow at most 14 visits in one interval (UInt16)
# and 56 visits in four intervals (UInt64).
const _DES_SMALL_ROWS = 8
const _DES_SMALL_STEPS = 4

function _des_visit_table(reuse, both)
    n = _DES_SMALL_ROWS
    width = both ? 2 : 1
    masks = zeros(UInt16, width * div(n, 2) + 1, width * div(n, 3) + 1, n + 1, n + 1, 2n + 1)
    masks[1, 1, 1, 1, 1] = 1
    for c = 1:2n, b = 0:n, a = 0:n, j = 0:b, i = 0:a
        # With a single active self channel the active population is first.
        m = both ? j : 0
        units = div(i, 2) + div(m, 2)
        trips = (i >= 3 && isodd(i)) + (m >= 3 && isodd(m))
        visits = i > 0 && j > 0 ? (reuse ? max(i, j) : min(i, j)) : 0
        left, right = a - i, both ? b - j : 0
        for t = 0:(div(left, 3)+div(right, 3)), u = t:(div(left, 2)+div(right, 2))
            prior = masks[u+1, t+1, a-i+1, b-j+1, c]
            masks[u+units+1, t+trips+1, a+1, b+1, c+1] |= prior << visits
        end
    end
    return masks
end

# A population occupies at most one cell per row. Extra empty cells
# cannot change the result. These read-only tables cover every grid size.
const _DES_VISITS =
    [_des_visit_table(reuse, both) for reuse in (false, true), both in (false, true)]

function _des_visit_mask(grid, k, units, trips, target = zero(UInt64))
    (; masks, a, b, cells, rows, pair_limit, triplet_limit) = grid
    k == 1 && return UInt64(masks[units+1, trips+1, a+1, b+1, cells+1])
    # Split a short history in half. For each allocation of both self
    # counts, add the two sets of visits by shifting a mask once per bit.
    left = div(k, 2)
    right = k - left
    mask = zero(UInt64)
    for i = max(0, units - right * pair_limit):min(units, left * pair_limit)
        j = units - i
        lo = max(0, trips - min(j, right * triplet_limit, right * rows - 2j))
        hi = min(trips, i, left * triplet_limit, left * rows - 2i)
        for t = lo:hi
            x = _des_visit_mask(grid, left, i, t)
            iszero(x) && continue
            y = _des_visit_mask(grid, right, j, trips - t)
            while !iszero(x)
                mask |= y << trailing_zeros(x)
                x &= x - one(x)
            end
            iszero(mask & target) || return mask
        end
    end
    return mask
end

function _des_visit_grid(bounds)
    (; a, b, cells, self_a, self_b, reuse) = bounds
    self_a || ((a, b) = (b, a))
    both = self_a && self_b
    masks = _DES_VISITS[1+reuse, 1+both]
    m = both ? b : 0
    cells = min(cells, a + b)
    rows = a + m
    pair_limit = div(a, 2) + div(m, 2)
    triplet_limit = div(a, 3) + div(m, 3)
    return (; masks, a, b, cells, rows, pair_limit, triplet_limit, reuse, both)
end

# For an arbitrary number of intervals, subtract the least possible
# visit count from each interval. This leaves a set containing 0 and d.
# Among d strictly interior terms, two prefix sums coincide modulo d.
# Replace that block by zeros and d's with unchanged length and sum.
# Thus at most d - 1 terms need explicit sums. The remaining terms
# simply supply multiples of d up to their total capacity.
function _des_repeated_visits_fit(mask, visits, k)
    iszero(mask) && return false
    low = trailing_zeros(mask)
    visits -= k * low
    mask >>= low
    d = 63 - leading_zeros(mask)
    0 <= visits <= k * d || return false
    iszero(d) && return true
    r = min(d - 1, k)
    # At most 13 terms remain. Split the sum into two halves with
    # at most seven terms each, hence at most 98 visits per half.
    left = right = one(UInt128)
    for _ = 1:r
        bits = mask
        sums = zero(UInt128)
        while !iszero(bits)
            sums |= left << trailing_zeros(bits)
            bits &= bits - one(bits)
        end
        left, right = right, sums
    end
    reverse = bitreverse(right)
    for v = max(rem(visits, d), visits - (k - r) * d):d:min(visits, r * d)
        iszero(left & (reverse >> (127 - v))) || return true
    end
    return false
end

# Bound each interval by its share of the observed self totals. Every
# interval must use one of the resulting visit counts. The converse need
# not hold if different self counts can occur in different intervals.
function _des_long_visit_history_fit(grid, other, visits, units, trips, k)
    first = Int(max(0, units - (k - 1) * grid.pair_limit - k * other.pair_limit))
    start = Int(max(0, trips - (k - 1) * grid.triplet_limit - k * other.triplet_limit))
    singles = iszero(other.pair_limit) ? k * grid.rows - 2units - trips : grid.rows
    mask = zero(UInt64)
    for u = first:min(units, grid.pair_limit)
        lo = max(start, u - (units - trips), grid.rows - 2u - singles)
        for t = lo:min(trips, u, grid.triplet_limit, grid.rows - 2u)
            mask |= _des_visit_mask(grid, 1, u, t)
        end
    end
    return _des_repeated_visits_fit(mask, visits, k)
end

function _des_visit_history_fit(grid, other, visits, events, trips, k)
    iszero(k) && return true
    k > _DES_SMALL_STEPS &&
        return _des_long_visit_history_fit(grid, other, visits, events - 2trips, trips, k)
    # The other active species have independent cell assignments. Test
    # every split of the self totals within their ordinary and triplet bounds.
    units = events - 2trips
    first = Int(max(0, units - k * other.pair_limit))
    start = Int(max(0, trips - k * other.triplet_limit))
    # A visit above k*b needs one extra row of a in a common cell.
    # At most a-1 such rows can occur per cell. A required cell with
    # u units supplies 2u-1 extra rows, or 2u with a triplet.
    # This also bounds splits when many other self rows are available.
    x = grid.reuse ? max(0, visits - k * grid.b) : 0
    y = grid.reuse && grid.both ? max(0, visits - k * grid.a) : 0
    cells = cld(x, max(1, grid.a - 1)) + cld(y, max(1, grid.b - 1))
    first = max(first, cld(x + y, 2))
    for u = first:min(units, k * grid.pair_limit)
        lo = max(start, x + y + cells - 2u)
        for t = lo:min(trips, u, k * grid.triplet_limit, k * grid.rows - 2u)
            _des_intervals_fit(other, events - u - 2t, trips - t, k) || continue
            mask = _des_visit_mask(grid, k, u, t, one(UInt64) << visits)
            isodd(mask >> visits) && return true
        end
    end
    return false
end

# Four bits describe the possible parities of (events, triplets).
_des_event_bit(events, triplets) = 1 << (isodd(events) + 2isodd(triplets))

function _des_self_parities(n, cells)
    mask = 0
    # Reducing t >= 3 triplets by two frees six rows and two cells.
    # Two ordinary pairs in a remaining triplet cell and two singletons
    # preserve both parities. It suffices to try zero, one or two triplets.
    for t = 0:2, p = 0:1
        left = n - 3t - 2p
        left < 0 && continue
        # Put as many additional pairs as possible in groups of two.
        # Without triplets, reserve one cell for all ordinary pairs.
        singles = mod(left, 4)
        singles + max(t, p == 1 || left >= 4) <= cells || continue
        mask |= _des_event_bit(3t + p, t)
    end
    return mask
end

function _des_add_parities(a, b)
    mask = 0
    for i = 0:3, j = 0:3
        iszero((a >> i) & (b >> j) & 1) || (mask |= 1 << (i ⊻ j))
    end
    return mask
end

function _des_parity_fits(mask, events, triplets, intervals)
    if intervals > 1 && mask != 1
        # In a group of four parities the sums of two draws form a
        # subgroup: a singleton, a pair, or all four. Further pairs of
        # intervals therefore leave the set unchanged.
        even = _des_add_parities(mask, mask)
        mask = iseven(intervals) ? even : _des_add_parities(even, mask)
    end
    return !iszero(mask & _des_event_bit(events, triplets))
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
        prior_events = total_pair_events - pair_events
        prior_triplets = total_triplets - triplets
        prior_steps = max(step - 1, 0)
        _des_cross_events_fit(bounds, last, pair_events, triplets, !iszero(step)) &&
            _des_cross_events_fit(bounds, earlier, prior_events, prior_triplets, prior_steps) ||
            throw(ArgumentError("$owner cross Coulomb counts exceed the population bound"))
        if self_a && self_b
            # A single marker outside the cross channel never supplies
            # a self event or a cross visit.
            rows = sum(n -> n > 1 ? Int128(n) : Int128(0), counts) + isone(a) + isone(b)
            _des_cross_groups_fit(bounds, rows, last, pair_events, triplets, !iszero(step)) &&
                _des_cross_groups_fit(
                    bounds,
                    rows,
                    earlier,
                    prior_events,
                    prior_triplets,
                    prior_steps,
                ) || throw(ArgumentError("$owner cross Coulomb counts contradict self groups"))
        end
        if (self_a || self_b) && 0 < min(a, b) && max(a, b) <= _DES_SMALL_ROWS
            others = (
                length(ps.weight) for
                (i, ps) in enumerate(species) if !(i in cross.species) && active(i)
            )
            other = _des_self_bounds(others, cells)
            if !reuse && self_a && self_b && cells == a == b == 2 && iszero(other.pair_limit)
                # Splitting one population between the two cells gives
                # exactly one match if and only if the other stays
                # together. Thus prior self and matched totals have the
                # same parity, even across arbitrarily many intervals.
                isodd(earlier) == isodd(prior_events) ||
                    throw(ArgumentError("$owner cross Coulomb counts contradict self parity"))
            end
            grid = _des_visit_grid(bounds)
            _des_visit_history_fit(grid, other, last, pair_events, triplets, Int(step > 0)) &&
                _des_visit_history_fit(
                    grid,
                    other,
                    earlier,
                    prior_events,
                    prior_triplets,
                    prior_steps,
                ) || throw(ArgumentError("$owner cross Coulomb counts have no cell assignment"))
        end
        full_last = step > 0 && last == a
        full_prior = prior_steps > 0 && earlier == Int128(prior_steps) * a
        if !reuse && self_a && self_b && a == b && (full_last || full_prior)
            # Matching every row forces equal occupancies in each cell
            # of every interval. The two self stages then contribute
            # identical counts, leaving only the other species' parities.
            mask = _des_event_bit(0, 0)
            for i in eachindex(species)
                (i in cross.species || !active(i)) && continue
                mask = _des_add_parities(mask, _des_self_parities(length(species[i].weight), cells))
            end
            (!full_last || _des_parity_fits(mask, pair_events, triplets, 1)) && (
                !full_prior || _des_parity_fits(mask, prior_events, prior_triplets, prior_steps)
            ) || throw(ArgumentError("$owner cross Coulomb counts contradict self events"))
        end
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
