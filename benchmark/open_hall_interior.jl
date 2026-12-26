# Early steps of the open Hall shocks in Cases 41, 42 and 46, including boundary events.
#
# Run this same file with each project, using the same Julia version, CPU and FFTW.
#   julia --threads=1 --project=path/to/old benchmark/open_hall_interior.jl > before.csv
#   julia --threads=1 --project=. benchmark/open_hall_interior.jl before.csv > after.csv
#
# The optional comparison checks every final checkpoint, including particles, wall accounts,
# sources and RNG, outside the timed steps. Timings and allocations are observations.
using HybridPlasmaPIC, FFTW, LinearAlgebra, Serialization, SHA, Statistics

const ROOT = pkgdir(HybridPlasmaPIC)
include(joinpath(ROOT, "validation", "41_open_hall_shock", "shock.jl"))
include(joinpath(ROOT, "validation", "42_preisser2020_oblique_shock", "shock.jl"))
include(joinpath(ROOT, "test", "support", "TestSupport.jl"))

function measure(name, st, species, dt, samples)
    for _ = 1:5
        step!(st, species, dt)
    end
    GC.gc()
    seconds, bytes = Float64[], Int[]
    for _ = 1:samples
        step = @timed step!(st, species, dt)
        push!(seconds, step.time)
        push!(bytes, step.bytes)
        all(B -> all(isfinite, B), st.fields.B) || error("Nonfinite field in $name")
    end
    markers = sum(nparticles, species)
    leaves = TestSupport.contents(HybridPlasmaPIC._checkpoint_state(st, species))
    buffer = IOBuffer()
    serialize(buffer, leaves)
    digest = bytes2hex(sha256(take!(buffer)))
    row = (name, dt, samples, markers, median(seconds), median(bytes), length(leaves), digest)
    println(join(row, ','))
    flush(stdout)
    return (name, digest)
end

function run_shocks()
    FFTW.set_num_threads(1)
    BLAS.set_num_threads(1)
    checks = Tuple{String,String}[]
    println("case,dt,samples,ions,median_seconds,median_bytes,leaves,checkpoint_sha256")
    settings = _open_shock_refinements(_OPEN_SHOCK_SETTINGS.resistive)
    for label in (:base, :mesh)
        p = getproperty(settings, label)
        st, ps = _open_shock_model(:resistive, p, 1)
        push!(checks, measure("41_$label", st, [ps], 1 / p.steps, 15))
    end
    fine = (; _OBLIQUE_BASE..., cell = 0.25, protons = 20, helium = 5)
    for (name, p) in (("42_base", _OBLIQUE_BASE), ("46_mesh", fine))
        st, species = _oblique_shock_model(p, 1)
        push!(checks, measure(name, st, species, 1 / p.steps, 6))
    end
    return checks
end

length(ARGS) <= 1 || error("Usage: open_hall_interior.jl [before.csv]")
checks = run_shocks()
if !isempty(ARGS)
    baseline = map(readlines(only(ARGS))[2:end]) do line
        columns = split(line, ',')
        (first(columns), last(columns))
    end
    checks == baseline || error("The final checkpoints differ from $(only(ARGS))")
end
