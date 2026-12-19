# Time of one implicit Yee step with and without the vacuum Maxwell preconditioner.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/implicit_yee_preconditioner.jl
#
# Both policies solve the same step to the same absolute residual. The campaign requires
# the preconditioned solve to converge and, where both converge, equal fields. Times are
# observations without a gate.
module ImplicitYeePreconditioner
using HybridPlasmaPIC, LinearAlgebra

const H = HybridPlasmaPIC
const GRIDS = ((64,), (8, 8), (4, 4, 4))
# Cells that light crosses in one step. The plasma frequency is 1/8, so it is
# resolved by the longest step.
const CROSSINGS = (1 / 2, 2.0, 8.0)
const DENSITY = 1 / 64
const TOLERANCE = 1e-10
const SAMPLES = 3
const POLICIES = (:identity, :vacuum_maxwell)

# One resting electron per cell. Clouds of half-width one cell add up to a uniform
# density, so the background cancels the charge at every node.
function build(cells::NTuple{D,Int}, preconditioner) where {D}
    electrons = ParticleSet{D,Float64}(prod(cells); q = -1.0, m = 1.0)
    for (p, i) in enumerate(CartesianIndices(cells)), d = 1:D
        electrons.x[d][p] = i[d] - 3 / 4
    end
    fill!(electrons.weight, DENSITY)
    foreach(v -> fill!(v, 0.0), electrons.v)
    species = [electrons]
    st = ImplicitYeeEMPICStepper(
        YeeGrid(cells, Float64.(cells); boundaries = ntuple(_ -> :periodic, D)),
        species;
        shape = YeeTriangularCloud(1.0),
        background_charge = DENSITY,
        nonlinear_atol = TOLERANCE,
        nonlinear_rtol = 0.0,
        max_linear = 2000,
        preconditioner,
    )
    # The curl of a potential that excites every mode has no backward divergence.
    potential = ntuple(c -> [sin(i^2 + c) / 256 for i in LinearIndices(cells)], 3)
    function slope(a, d)
        d <= D || return zero(a)
        return a .- circshift(a, ntuple(k -> Int(k == d), D))
    end
    for c = 1:3
        a, b = mod1(c + 1, 3), mod1(c + 2, 3)
        st.fields.E[c] .= slope(potential[b], a) .- slope(potential[a], b)
    end
    init!(st, species)
    return st, species
end

# A failed solve leaves the state unchanged and reports its reason.
function attempt!(st, species, h)
    try
        step!(st, species, h)
        return :converged
    catch err
        err isa H.ImplicitEMConvergenceError || rethrow()
        return err.reason
    end
end

function observe(cells, preconditioner, h)
    st, species = build(cells, preconditioner)
    GC.gc()
    sample = @timed attempt!(st, species, h)
    return (; sample.value, sample.time, sample.bytes, sample.compile_time, st)
end

# Time of building the inverse, once per step, and of applying it, once per iteration.
function inverse_costs(cells, h)
    st, species = build(cells, :vacuum_maxwell)
    H._pyee_stage!(st, species, h)
    H._pyee_residual!(st.work.residual, st, st.work.z)
    inverse = H._implicit_pic_right_preconditioner(st)
    source = [sin(i^2 + 0.5) for i in eachindex(st.work.z)]
    image = similar(source)
    mul!(image, inverse, source)
    setup = minimum(_ -> @elapsed(H._implicit_pic_right_preconditioner(st)), 1:5)
    apply = minimum(_ -> @elapsed(mul!(image, inverse, source)), 1:5)
    return (; setup, apply)
end

function compare(cells, h)
    rows = Dict(policy => [] for policy in POLICIES)
    for round = 0:SAMPLES
        for policy in (isodd(round) ? POLICIES : reverse(POLICIES))
            row = observe(cells, policy, h)
            # The first round compiles.
            round == 0 && continue
            iszero(row.compile_time) || error("Compilation in a timed step")
            push!(rows[policy], row)
        end
    end
    for policy in POLICIES
        row = first(rows[policy])
        times = getproperty.(rows[policy], :time)
        println((; cells, h, policy, outcome = row.value, times, row.bytes))
        row.value === :converged || continue
        r = row.st.last_report
        maximum(r.residuals) <= r.tolerance == TOLERANCE || error("Unequal acceptance")
        println((;
            cells,
            h,
            policy,
            r.newton_iterations,
            r.linear_iterations,
            r.residual_evaluations,
            r.residuals,
        ))
    end
    plain, fast = (first(rows[policy]) for policy in POLICIES)
    fast.value === :converged || error("The preconditioned solve failed: $(fast.value)")
    best(policy) = minimum(row -> row.time, rows[policy])
    println((; cells, h, inverse_costs(cells, h)..., step = best(:vacuum_maxwell)))
    if plain.value === :converged
        arrays(row) = (row.st.fields.E..., row.st.fields.B...)
        difference =
            maximum(((a, b),) -> maximum(abs, a .- b), zip(arrays(plain), arrays(fast)))
        speedup = best(:identity) / best(:vacuum_maxwell)
        println((; cells, h, speedup, difference))
        difference <= 1e-7 || error("The two policies give different fields")
    end
    flush(stdout)
    return nothing
end

println((; julia = VERSION, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
for cells in GRIDS, h in CROSSINGS
    compare(cells, h)
end
end
