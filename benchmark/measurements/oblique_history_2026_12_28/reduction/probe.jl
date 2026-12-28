# Use the same opening and crossing arithmetic on both CPU targets.
# No PIC steps or model revisions enter this arithmetic comparison.
include(
    joinpath(
        @__DIR__,
        "..",
        "..",
        "..",
        "..",
        "validation",
        "42_preisser2020_oblique_shock",
        "reductions.jl",
    ),
)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1

function selected(B)
    x = 0.0:0.5:(length(B)-1)/2
    half = (1 + maximum(B[x.>5])) / 2
    i = findlast(>=(half), B)
    front = x[i] + (B[i] - half) / (B[i] - B[i+1]) * (x[i+1] - x[i])
    return B[5 .< x .< front - 8]
end

function probe(path)
    fields = Dict{Int,Vector{Float64}}()
    for line in eachline(path)
        row = split(line)
        step = parse(Int, row[1])
        step >= 2000 || continue
        push!(get!(fields, step, Float64[]), parse(Float64, row[4]))
    end
    @assert sort(collect(keys(fields))) == collect(2000:25:4000)
    println("CPU ", Sys.CPU_NAME, " request ", unsafe_string(Base.JLOptions().cpu_target))
    for i = 2000:25:4000
        values = selected(fields[i])
        old = sum(values) / length(values)
        exact = _oblique_scalar_mean(values)
        @assert exact == _oblique_scalar_mean(reverse(values))
        println((; file = basename(path), i, count = length(values), old, exact))
    end
end
foreach(probe, ARGS)
