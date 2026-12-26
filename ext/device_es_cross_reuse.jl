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

# The population sizes are fixed throughout the saved epoch. Separate
# the latest interval from the earlier ones. Each ordinary self pair owns
# two rows, and three events in a triplet share three rows. Cross stages
# have their own per-interval event cap, including for cyclic reuse.
function _des_coulomb_events_fit(phase, capacity, step)
    last = Int128(phase.pair_events)
    earlier = Int128(phase.total_pair_events) - last
    if haskey(phase, :triplets)
        last = 2 * last - 3 * Int128(phase.triplets)
        earlier = 2 * earlier - 3 * Int128(phase.total_triplets - phase.triplets)
    end
    return last <= capacity && earlier <= Int128(capacity) * max(step - 1, 0)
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
    # The larger side can differ between cells. Each interacting cell
    # consumes at least one row from each population.
    return _des_cross_reuse(cross) ? a + b - 1 : smaller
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
