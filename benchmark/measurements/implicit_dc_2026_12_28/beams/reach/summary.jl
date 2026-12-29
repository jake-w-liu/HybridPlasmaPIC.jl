# Run with the output directory used for campaign.jl.
function summary(directory)
    readrows(name) = split.(readlines(joinpath(directory, name * ".csv")), ',')
    number(row, i) = parse(Float64, row[i])
    accepted(row) = row[2] == "ok"
    wide = readrows("wide")
    history = readrows("history")
    openings = readrows("openings")
    later = readrows("continuations")
    @assert length(history) == 480 && length(openings) == 2700
    @assert length(wide) == 2count(accepted, openings)
    for (name, rows) in
        (("Openings", openings), ("Continuations", wide), ("Short histories", history))
        kept = filter(accepted, rows)
        failed = [number(r, 3) for r in rows if !accepted(r) && number(r, 3) > 0]
        println(name, " accepted ", length(kept), " of ", length(rows))
        println("  Nonzero field error floors among refusals ", length(failed))
        isempty(failed) || println("  Relative field floor range ", extrema(failed))
        println(
            "  Relative kinetic floors over 0.5, 1 and 2 ",
            map(t -> count(r -> number(r, 4) > t, kept), (0.5, 1, 2)),
        )
        println(
            "  Zero and reversed kinetic signs ",
            (
                count(r -> iszero(number(r, 7)), kept),
                count(r -> number(r, 7) * number(r, 6) < 0, kept),
            ),
        )
    end
    weak = filter(r -> accepted(r) && number(r, 9) > 2, openings)
    @assert length(later) == 2length(weak)
    println("Weak openings ", length(weak))
    println("  Fully stationary ", count(r -> parse(Bool, r[14]), weak))
    println("  Reversed particle work ", count(r -> number(r, 8) * number(r, 6) < 0, weak))
    @assert all(r -> parse(Bool, r[2]) && max(number(r, 3), number(r, 4)) <= 1, later)
    println(
        "  Largest linear ratios ",
        (maximum(r -> number(r, 3), later), maximum(r -> number(r, 4), later)),
    )
    println(
        "  Nearest reversed kinetic and work signs ",
        (
            count(r -> number(r, 5) * number(r, 7) < 0, later) ÷ 2,
            count(r -> number(r, 6) * number(r, 7) < 0, later) ÷ 2,
        ),
    )
    okids = Set(r[1] for r in wide if accepted(r))
    println("Every first field within the original Ampere bound")
    for r in later
        number(r, 10) > 0 || continue
        println(
            "  ",
            r[1],
            " prior success ",
            r[1] in okids,
            " minimum relative field error ",
            r[10],
        )
    end
end

summary(abspath(only(ARGS)))
