# Compare the saved outputs of friction-cost.jl in two process directories.
using HybridPlasmaPIC, Serialization
include(joinpath(pwd(), "test/support/TestSupport.jl"))
using Main.TestSupport

function padding_indices(raw, runs)
    # The Float32 and Int fields occupy bytes 1:4 and 9:16 of each record
    # on this host. Locate the record by its two values and their spacing.
    @assert length(runs) == 1
    T = eltype(runs)
    @assert fieldnames(T) == (:dt, :count)
    @assert fieldtypes(T) == (Float32, Int)
    record = only(runs)
    dt = reinterpret(UInt8, [record.dt])
    count = reinterpret(UInt8, [record.count])
    gap = Int(fieldoffset(T, 2))
    offsets = filter(0:(length(raw)-sizeof(T))) do i
        view(raw, (i+1):(i+length(dt))) == dt && view(raw, (i+gap+1):(i+gap+length(count))) == count
    end
    offset = only(offsets)
    return (offset+sizeof(Float32)+1):(offset+gap)
end

function compare(kind, directories)
    raw = map(dir -> read(joinpath(dir, "$kind.bin")), directories)
    states = map(bytes -> deserialize(IOBuffer(bytes)), raw)
    before, after = map(contents, states)
    changes = differences(before, after)
    @assert isempty(changes)
    @assert length(first(raw)) == length(last(raw))
    changed_bytes = findall(first(raw) .!= last(raw))
    padding = map((data, state) -> padding_indices(data, state.source_runs), raw, states)
    @assert first(padding) == last(padding)
    @assert all(i -> i in first(padding), changed_bytes)
    println((; kind, entries = length(before), changes, padding = first(padding), changed_bytes))
end

length(ARGS) == 2 || error("provide both output directories")
foreach(kind -> compare(kind, ARGS), (:constant, :coulomb, :isothermal))
