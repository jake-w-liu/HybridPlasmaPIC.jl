using Statistics
include("prime.jl")
function observations(path)
    found = Dict{Int,Vector{ComplexF64}}()
    for row in eachline(path)
        startswith(row, "(name = :unequal, step = 0.25,") || continue
        seed = parse(Int, match(r"seed = (\d+)", row)[1])
        @assert !haskey(found, seed)
        found[seed] = parse.(ComplexF64, split(match(r"ComplexF64\[(.+)\]", row)[1], ", "))
        @assert length(found[seed]) == 8
    end
    @assert sort!(collect(keys(found))) == collect(593:608)
    return stack([found[seed] for seed = 593:608])
end
function ustat(x)
    z = x .- ref
    n = size(z, 2)
    return sqrt((sum(abs2, sum(z; dims = 2)) - sum(abs2, z)) / (n * (n - 1) * sum(abs2, ref)))
end
function contrast(x, y)
    difference = ustat(x) - ustat(y)
    d = [ustat(x[:, setdiff(1:16, [k])]) - ustat(y[:, setdiff(1:16, [k])]) for k = 1:16]
    return difference, sqrt(15 * var(d; corrected = false))
end
function main()
    root = joinpath("benchmark", "measurements", "pencil_hybrid_order_2026_12_27")
    expected = history(0.25, true, true, false)
    simpler = history(0.25, false, false, false)
    predicted = (norm(expected - ref) - norm(simpler - ref)) / norm(ref)
    results = map((4, 8)) do ranks
        joined, direct = map(("joined", "direct")) do method
            observations(joinpath(root, "$method-$ranks-8192-ywide.txt"))
        end
        delta, se = contrast(joined, direct)
        println((;
            ranks,
            joined = ustat(joined),
            direct = ustat(direct),
            delta,
            se,
            predicted,
            contrast_z = (delta - predicted) / se,
        ))
        return joined, direct
    end
    println((; maxlayout = maximum(maximum(abs.(x - y)) for (x, y) in zip(results...))))
end
main()
