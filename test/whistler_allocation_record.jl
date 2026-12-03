using Profile

# @allocated charges the usable size of malloc chunks, not the requested size.
# For exceptional CN multipliers this slack accumulates over thousands of GMP
# limb allocations. Compare the multiset of Julia heap requests and, separately,
# the unprofiled allocation count (which includes counted mallocs and reallocs).
function allocation_record(f)
    f()
    records = Dict{Tuple{String,Int},Int}()
    Profile.Allocs.clear()
    try
        Profile.Allocs.@profile sample_rate = 1 f()
        for a in Profile.Allocs.fetch().allocs
            key = (string(a.type), a.size)
            records[key] = get(records, key, 0) + 1
        end
    finally
        Profile.Allocs.clear()
    end
    return (; records, count = @allocations f())
end
