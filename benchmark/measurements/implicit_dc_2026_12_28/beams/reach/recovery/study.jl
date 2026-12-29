# From the package root, supply one output directory followed by
# base, new or review. Run base with the original package. Run new
# and review with the solver being tested. All phases use the same
# data directory and never modify a package method.
const outdir = mkpath(abspath(ARGS[1]))
const phase = ARGS[2]
const groups = (:main, :one, :two, :three)
include("cases.jl")

function compare(name)
    data(tag) = Dict(
        (parse(Int, z[1]), parse(Int, z[2])) => z for
        z in split.(readlines(joinpath(outdir, string(name, "-", tag, ".csv"))), ',')
    )
    old, new = data("base"), data("new")
    lost = [k for (k, z) in old if z[3] == "ok" && (!haskey(new, k) || new[k][3] != "ok")]
    changed =
        [k for (k, z) in old if z[3] == "ok" && haskey(new, k) && new[k][3] == "ok" && z != new[k]]
    won = [k for (k, z) in new if z[3] == "ok" && (!haskey(old, k) || old[k][3] != "ok")]
    @show name length(lost) length(changed) length(won)
    @assert isempty(lost) && isempty(changed)
    open(joinpath(outdir, string(name, "-gains.csv")), "w") do f
        for (i, j) in sort(won)
            st, ps, h, t = available_case(name, i)
            if j == 2
                @assert replay!(st, ps, h) == :ok
                h = t
            end
            ref = independent(st, ps, h)
            @assert replay!(st, ps, h) == :ok
            @assert stamp(st, ps) == new[(i, j)][4]
            d = cmpref(ref, st, ps)
            println(f, join((i, j, d...), ","))
        end
    end
    flush(stdout)
end

if phase in ("base", "new")
    for group in groups
        @time measured(group, phase)
    end
elseif phase == "review"
    include("bounds.jl")
    include("checks.jl")
    for group in groups
        @time compare(group)
    end
    setprecision(BigFloat, 256) do
        @time energy_audit(groups)
    end
    include("signs.jl")
else
    error("Expected base, new or review")
end
