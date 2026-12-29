# Compare the Case 50 dense reference with and without reuse of one-dimensional spline weights.
using LinearAlgebra, Serialization, Statistics, Random
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
const folder = abspath(ENV["HPIC_ORDER_OUTPUT"])
module Old
include(abspath(ENV["HPIC_REFERENCE_BASE"]))
end
module Candidate
include(joinpath(pwd(), "validation", "50_coupled_error_control", "reference.jl"))
end
module Seeds
const file = joinpath(
    pwd(),
    "benchmark",
    "measurements",
    "coupled_empic_history_2026_12_28",
    "orders",
    "oracle.jl",
)
Base.include_string(@__MODULE__, first(split(read(file, String), "# With owners held fixed")), file)
end
cic(t) = max(0.0, 1 - t)
tsc(t) = t <= 1 / 2 ? 3 / 4 - t^2 : max(0.0, 3 / 2 - t)^2 / 2
pcs(t) = t <= 1 ? 2 / 3 - t^2 + t^3 / 2 : max(0.0, 2 - t)^3 / 6
function setup(n, L, spline, m)
    species =
        [(; q, m = mass, weight = fill(prod(L) / m, m)) for (q, mass) in ((-2.0, 1.0), (2.0, 4.0))]
    Old._periodic_plasma(species, n, L, spline; relativistic = length(n) > 1)
end
module Fix
const file = abspath(ENV["HPIC_REFERENCE_BASE"])
const original = read(file, String)
const old = "rem(x[i, d] / spacing[d], n[d])"
@assert length(findall(old, original)) == 1
fixed = replace(
    original,
    old => "rem(x[i, d], L[d]) / spacing[d]",
    "nodes, n, spacing, spline" => "nodes, n, L, spacing, spline",
)
Base.include_string(@__MODULE__, fixed, file)
end
function winding()
    species = [(; q = 1.0, m = 1.0, weight = [0.0])]
    errors = 0
    for (spline, target) in
        ((cic, [1.0, 0.0, 0.0]), (tsc, [3 / 4, 1 / 8, 1 / 8]), (pcs, [2 / 3, 1 / 6, 1 / 6]))
        g = Old._periodic_plasma(species, (3,), (1.0,), spline; relativistic = false)
        for x in (2.0^53 + 2, -(2.0^53 + 2), floatmax(Float64), -floatmax(Float64))
            before = vec(Old._shares(g, [x;;], nothing))
            after = vec(Fix._shares(g, [x;;], nothing))
            together = vec(Candidate._shares(g, [x;;], nothing))
            errors += (before != target)
            @assert after == together == vec(Old._shares(g, [0.0;;], nothing))
            @assert maximum(abs, after - target) < 2eps()
            E = [zeros(3) [1.0, -1.0, -1.0] zeros(3)]
            y = ([x;;], zeros(1, 3), E, zeros(3, 3))
            a = Candidate._rates(g, y, nothing)[2][1, 2]
            @assert abs(a - dot(E[:, 2], target)) < 2e-15
            println((; spline, x, before, after, a))
        end
    end
    @assert errors == 12
    println((; winding_failures_before = errors, winding_failures_after = 0))
    flush(stdout)
end
function stress()
    rng = Xoshiro(1337)
    total = count = 0
    maxerror = 0.0
    for D = 1:3, n in Iterators.product(ntuple(_ -> 1:4, D)...), spline in (cic, tsc, pcs)
        L = n ./ 4
        g = setup(n, L, spline, 32)
        x = rand(rng, 64, D) .* collect(L)'
        x[1:9, :] .= [
            0.0,
            1 / 8,
            1 / 4,
            3 / 8,
            1.0,
            -0.5,
            ldexp(nextfloat(1.5), 60) / 4,
            prevfloat(0.25),
            nextfloat(0.25),
        ]
        for z in (x, x .- 8.0, x .+ 1e8, zeros(0, D))
            a = Old._shares(g, z, nothing)
            b = Candidate._shares(g, z, nothing)
            @assert isequal(a, b)
            maxerror = max(maxerror, maximum(abs, sum(b, dims = 2) .- 1.0; init = 0.0))
            count += 1
            total += length(a)
        end
    end
    @assert maxerror < 2e-15
    println((; count, total, maxerror))
end
function problem(name)
    (; grid, y, own) = Seeds.seed(name)
    opening = if startswith(name, "plane") || name == "line_ngp"
        deserialize(joinpath(folder, "$(name)-0.0625.bin")).opening
    else
        Seeds.physical(grid, y, own)
    end
    spline =
        endswith(name, "ngp") ? nothing :
        endswith(name, "cic") ? cic : endswith(name, "tsc") ? tsc : pcs
    return setup(grid.n, grid.L, spline, size(opening[1], 1) ÷ 2), opening
end
