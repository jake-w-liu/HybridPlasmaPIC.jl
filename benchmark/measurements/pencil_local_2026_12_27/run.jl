# Compare the preceding experiment on its original grid and on a larger pencil.
# The only changes to the particle load are the dimensions and field period.
fixture = read(joinpath(@__DIR__, "..", "pencil_owned_2026_12_27", "run.jl"), String)
if length(ARGS) == 3 && ARGS[3] == "large"
    for (needle, replacement) in (
        "const N = (8, 24, 8)" => "const N = (16, 32, 16)",
        "sinpi((I[2] - 1) / 12)" => "sinpi((I[2] - 1) / 16)",
        "(shape isa CIC ? 64 : 192)" => "(shape isa CIC ? 256 : 768)",
    )
        count(needle, fixture) == 1 || error("The input fixture changed at $needle")
        global fixture = replace(fixture, needle => replacement)
    end
end
# Sample the two particle stages separately. End the instrumentation-free
# measurements before the original driver installs its request observer.
function stages(shape, scatter)
    m = model(shape; scatter)
    f = m.fields
    context = "local stencil comparison"
    pair = (f.E, f.B)
    gather() = EXT._pencil_gather(pair, m, m.owners, context)
    deposit() = EXT._pencil_hybrid_moments!(m, m.owners, context)
    function cost(op)
        op()
        op()
        GC.gc()
        return map(1:21) do _
            MPI.Barrier(COMM)
            t = @timed op()
            (t.time * 1000, t.bytes)
        end
    end
    logit((shape = shape, scatter = scatter, gather = cost(gather), deposit = cost(deposit)))
end
site = "wave[] = false\ninstrumentation()"
fixture = replace(fixture, "\r\n" => "\n")
count(site, fixture) == 1 || error("The instrumentation boundary changed")
fixture = replace(
    fixture,
    site => "wave[] = false\nstages(CIC(), false)\nstages(PCS(), true)\ninstrumentation()",
)
Base.include_string(Main, fixture, "pencil-owned-run.jl")
