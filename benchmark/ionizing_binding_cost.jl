# Cost of the per-step identity and history check in IonizingElectrostaticPIC.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/ionizing_binding_cost.jl
#
# A vanishing cross section admits no births, so a complete step contains only
# the push, field solve, reaction scan and checks. The check is then timed alone
# on the same accepted state. Samples alternate in one process. This records a
# share of the step for deciding whether to change the check. It sets no gate.
module IonizingBindingCost
using HybridPlasmaPIC, Random, Statistics

const H = HybridPlasmaPIC
const SAMPLES = 7

function fixture(count)
    g = FourierGrid((64,), (1.0,))
    electrons = ParticleSet{1,Float64}(count; q = -1, m = 1)
    ions = ParticleSet{1,Float64}(count; q = 1, m = 4)
    for p = 1:count
        electrons.x[1][p] = ions.x[1][p] = (p - 1) / count
        electrons.id[p], ions.id[p] = UInt64(p), UInt64(count + p)
    end
    electrons.weight .= ions.weight .= 1.0
    fill!(electrons.v[1], 1 / 4)
    species = [electrons, ions]
    model = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 4count,
        cross_section = 0,
        E_iz = 1 / 8,
        rng = Xoshiro(702),
    )
    init!(model, species)
    return model, species
end

function measure(count)
    model, species = fixture(count)
    check() = H._ionizing_es_validate_binding(model, species)
    advance() = step!(model, species, 1 / 64)
    check()
    advance()
    steps, checks = NamedTuple[], NamedTuple[]
    for _ = 1:SAMPLES
        for (rows, call) in ((steps, advance), (checks, check))
            t = @timed call()
            iszero(t.compile_time + t.recompile_time) || error("Compilation in a sample")
            push!(rows, (; seconds = t.time, t.bytes))
        end
    end
    births = electrostatic_diagnostics(model, species).last_ionization.events
    iszero(births) || error("Unexpected birth in the check benchmark")
    step, only_check = (median(r.seconds for r in rows) for rows in (steps, checks))
    share = only_check / step
    println((; count, step, check = only_check, share))
    println((; count, steps, checks))
    return nothing
end

println((julia = VERSION, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
foreach(measure, (10_000, 100_000, 1_000_000))
end
