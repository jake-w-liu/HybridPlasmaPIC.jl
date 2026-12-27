# Compare complete saved panels. Retain every profile and every failure.
using Statistics

function read_panel(file)
    lines = readlines(joinpath(@__DIR__, file))
    data = Dict{String,NamedTuple}()
    for row in lines[2:end]
        name = only(match(r"name = \"([^\"]+)\"", row).captures)
        bytes = parse(Int, only(match(r"bytes = (\d+)", row).captures))
        times = parse.(Float64, split(only(match(r"times = \[([^\]]+)\]", row).captures), ','))
        checksum = only(match(r"(count = .*), peak", row).captures)
        @assert length(times) == 9 && all(>(0), times) && !haskey(data, name)
        data[name] = (; bytes, times, checksum)
    end
    @assert length(data) == 10
    return data
end

function compare(files)
    @assert iseven(length(files))
    panels = read_panel.(files)
    opening, closing = panels[1:2:end], panels[2:2:end]
    ok = true
    for profile in sort(collect(keys(first(panels))))
        distribution(group) = reduce(vcat, [p[profile].times for p in group])
        before, after = median(distribution(opening)), median(distribution(closing))
        bytes = maximum(p[profile].bytes for p in closing)
        ratio = after / before
        pass =
            ratio <= 1.5 &&
            (!startswith(profile, "wall1") || bytes == 0) &&
            all(p -> p[profile].checksum == first(panels)[profile].checksum, panels)
        println((; profile, before, after, ratio, bytes, pass))
        ok &= pass
    end
    return ok
end

exit(compare(isempty(ARGS) ? ["cost_before.txt", "cost_after.txt"] : ARGS) ? 0 : 1)
