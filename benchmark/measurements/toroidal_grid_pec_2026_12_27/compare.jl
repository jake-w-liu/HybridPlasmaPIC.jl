# Compare complete benchmark logs without discarding slow trials.
using Test

function samples(lines, operation)
    data = [split(line, '\t') for line in lines if startswith(line, operation * "\t")]
    @test [parse(Int, row[2]) for row in data] == 1:5
    times = [parse(Float64, row[3]) for row in data]
    bytes = [parse(Int, row[4]) for row in data]
    @test all(t -> isfinite(t) && t > 0, times) && all(>(0), bytes)
    return sort(times)[3], sort(bytes)[3]
end

function current_orders(lines)
    values = Float64[]
    for n in (4, 8, 16)
        line = only(filter(s -> startswith(s, "n=$n manufactured "), lines))
        push!(values, parse(Float64, match(r"current = ([^,]+)", line).captures[1]))
    end
    return log2.(values[1:2] ./ values[2:3])
end

@testset "All-cell current, complete calls and process peak" begin
    files = isempty(ARGS) ? joinpath.(@__DIR__, ("parent.txt", "final.txt")) : ARGS
    @test length(files) == 2
    parent, final = readlines.(files)
    old_orders, new_orders = current_orders(parent), current_orders(final)
    println("current orders ", old_orders, " → ", new_orders)
    @test all(p -> 0.25 < p < 0.6, old_orders)
    @test all(p -> isfinite(p) && p > 1.6, new_orders)
    for op in (
        "setup",
        "step",
        "diagnostics",
        "raw_save",
        "raw_restore",
        "archive_save",
        "archive_restore",
    )
        t1, b1 = samples(parent, op)
        t2, b2 = samples(final, op)
        println(op, " ms ", (1000t1, 1000t2), " bytes ", (b1, b2))
        @test t2 <= 1.5t1
        @test b2 <= 1.01b1
    end
    for lines in (parent, final)
        line = only(filter(s -> startswith(s, "process peak bytes after refinement "), lines))
        peak = parse(Int, last(split(line)))
        println(line)
        @test 0 < peak < 4 * 2^30
    end
end
