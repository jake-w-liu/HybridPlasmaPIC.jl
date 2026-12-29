# Run the original eleven-pair tests with a consumed donor in each cell.
@assert length(ARGS) == 3 && ARGS[3] in ("wide", "ordinary")
const wide = pop!(ARGS) == "wide"
const root = normpath(joinpath(@__DIR__, "../../probability/survivors/forced/ordered/stock"))
const driver = joinpath(root, "paired.jl")
const test = first(split(read(driver, String), "module StressFixtures"))
Base.include_string(Main, test, driver)

module StressFixtures
using HybridPlasmaPIC, LinearAlgebra, Statistics, FFTW, Serialization, Random, Test
const H = HybridPlasmaPIC
src = read(joinpath(Main.root, "probe.jl"), String)
src = replace(src, "p.v[2][n+1:end] .= 1 / 4" => "p.v[2][n+1:end] .= 1")
if Main.wide
    src = replace(
        src,
        "p.weight[1:n] .= donor" => "p.weight[1:n] .= donor\np.weight[1] = T(2)^precision(T)",
    )
end
Base.include_string(
    @__MODULE__,
    "function built" * first(split(last(split(src, "function built")), "function damaged")),
)
end

function consumed(policy, n)
    name = Symbol(wide ? "wide_" : policy === true ? "mixed_" : "local_", n)
    st, ps = StressFixtures.accepted(wide ? Float32 : Float64, policy; n, stress = true)
    rec = deepcopy(H._checkpoint_state(st, ps))
    @assert length(rec.product_uses) == n && length(rec.events) == n
    if wide
        @assert rec.events[1].debit == 2^24
    end
    @assert same(execute(old, st, rec), execute(new, st, rec))
    measured(old, 1, st, rec)
    measured(old, 2, st, rec)
    measured(new, 1, st, rec)
    ok = check(name, :same, old, 1, st, rec)
    ok &= check(name, :double, old, 2, st, rec)
    ok &= check(name, :changed, new, 1, st, rec)
    @assert same(rec, H._checkpoint_state(st, ps))
    return ok
end
cases =
    wide ? [(:cell_local, 16), (:cell_local, 64)] :
    [(p, n) for p in (true, :cell_local) for n in (32, 128)]
out = map(pair -> consumed(pair...), cases)
@show out Sys.maxrss()
module Lifecycle
if !Main.wide
    include(joinpath(Main.root, "lifecycle.jl"))
end
end
@assert all(out)
