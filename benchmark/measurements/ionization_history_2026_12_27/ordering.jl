using HybridPlasmaPIC
@show VERSION Threads.nthreads()
# Independent forward enumeration. For a fixed removal sequence, try every
# legal prefix now and every possible new population after those removals.
function feasible(events, stop, n, births, steps, deleted = 0, born = 0)
    iszero(steps) && return deleted == stop && born == births
    for ending = deleted:stop
        if ending > deleted
            a, b = events[ending].ids
            max(a, b) <= 2n + 2born || break
            if ending > deleted + 1
                prev = events[ending-1].ids[1]
                prev > 2n && a < prev && break
            end
        end
        for count = 0:min(n + born - ending, births - born)
            feasible(events, stop, n, births, steps - 1, ending, born + count) && return true
        end
    end
    false
end
function lists(n, births, m, side)
    pool = UInt64[2idx - 2 + side for idx = 1:(n+births)]
    [collect(a) for a in Iterators.product(ntuple(i -> pool, m)...) if allunique(a)]
end
function verify()
    yes = no = 0
    for n = 1:2, births = 0:3, m = 1:min(3, n + births), steps = 1:4
        n * (2^steps - 1) >= births || continue
        phase = (
            step = steps + 1,
            initial_nextid = UInt64(2n + 1),
            initial_counts = (n, n),
            total = (events = births,),
            last = (events = 0,),
        )
        for es in lists(n, births, m, 1), ions in lists(n, births, m, 2), latest = 0:m
            events = [(ids = (es[j], ions[j]),) for j = 1:m]
            stop = m - latest
            ok =
                all(j -> es[j] <= 2n || es[j+1] > es[j], stop+1:m-1) &&
                feasible(events, stop, n, births, steps)
            got = try
                HybridPlasmaPIC._ionizing_es_removal_batches(phase, events, latest)
                true
            catch err
                err isa ArgumentError || rethrow()
                false
            end
            ok == got ||
                error("phase=$phase events=$events latest=$latest expected=$ok observed=$got")
            ok ? (yes += 1) : (no += 1)
        end
    end
    @show yes no yes + no
end
verify()
