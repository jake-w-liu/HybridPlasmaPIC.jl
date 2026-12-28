# The latest batch is checked separately against the two saved clocks.
# Earlier batches use the same rounded step history as the live solver.
function _des_source_runs(dt::T, step) where {T}
    runs = Tuple{T,T,Int}[]
    HybridPlasmaPIC._fixed_step_replayed_time(dt, step - 1, zero(T); runs)
    return runs
end

function _des_check_pair_history(policy, phase, dt, step)
    limit = policy.birth_limit
    phase.born - phase.last_born <= limit && return nothing
    Q = HybridPlasmaPIC._exact_rational
    rate = Q(policy.rate)
    for (opening, closing, n) in _des_source_runs(dt, step)
        start = rate * Q(opening)
        start >= policy.capacity && break
        delta = rate * (Q(closing) - Q(opening)) / n
        # Each uncapped increment is floor(delta) or ceil(delta). If
        # delta > limit, all are at least the limit, so an excess in any
        # one of them shows up in the sum. Check the partial batch that
        # exhausts the reservoir separately, as it can mask an excess.
        delta <= limit && continue
        full = min(BigInt(n), floor(BigInt, (policy.capacity - start) / delta))
        issued = floor(BigInt, start + full * delta)
        issued - floor(BigInt, start) <= full * limit &&
            (full == n || policy.capacity - issued <= limit) ||
            throw(ArgumentError("an earlier pair batch exceeds the per-step birth limit"))
    end
    return nothing
end

# Records are sorted by optical depth. Assign each earlier expiration to
# its first eligible clock exactly, including ties. Work scales with the
# number of records and clock runs, even for a long dormant reservoir.
function _des_photo_steps(policy, records, depth, dt, step)
    Q = HybridPlasmaPIC._exact_rational
    hazard = Q(policy.hazard)
    steps = Int64[]
    offset = 0
    for (opening, closing, n) in _des_source_runs(dt, step)
        length(steps) == length(records) && break
        lo, hi = hazard * Q(opening), hazard * Q(closing)
        while length(steps) < length(records)
            d = Q(depth(records[length(steps)+1]))
            d <= hi || break
            push!(steps, offset + ceil(Int, (d - lo) * n / (hi - lo)))
        end
        offset += n
    end
    return steps
end

function _des_check_photo_batches(steps, limit)
    length(steps) <= limit && return nothing
    for i = (limit+1):length(steps)
        steps[i] != steps[i-limit] || throw(
            ArgumentError("an earlier photoionization batch exceeds the per-step birth limit"),
        )
    end
    return nothing
end

function _des_check_photo_history(policy, phase, records, depth, dt, step)
    phase.born - phase.last_born <= policy.birth_limit && return nothing
    steps = _des_photo_steps(policy, records, depth, dt, step)
    return _des_check_photo_batches(steps, policy.birth_limit)
end
