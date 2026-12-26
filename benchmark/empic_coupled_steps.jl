# Time and memory of a step of EMPIC with coupled error control.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/empic_coupled_steps.jl
#
# Two warm populations with 16 particles per cell start from a transverse wave. The tolerances are
# loose, so each call of the coupled model takes one interval. The model with leapfrog steps makes
# the same steps for comparison. Each row gives the median time and the least allocation of five
# calls after a first one, also divided by the number of particles, and the cells of the report.
#
# The arguments `profile NAME` show instead where the coupled steps spend their time. Times are
# observations without a gate.
# With shared_environment.jl each baseline checkout runs this script with the same packages.
# Every recorded endpoint, including the charge and current arrays, must agree bit for bit.
using HybridPlasmaPIC, FFTW, Printf, Profile, Random, Serialization

Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

const PER_CELL, SAMPLES = 16, 5
# At unit wave speed and unit period this bounds the phase of an axial grid
# mode by π/8 per step. Keep the original 1/256 for the plane and the box.
interval(n) = min(1 / 256, 1 / (8 * maximum(n)))
const CASES = (
    line = (n = (1024,), shape = CIC()),
    plane = (n = (32, 32), shape = CIC()),
    plane_tsc = (n = (32, 32), shape = TSC()),
    plane_pcs = (n = (32, 32), shape = PCS()),
    box = (n = (10, 10, 10), shape = CIC()),
)

function population(n, q, m, seed)
    D, count, rng = length(n), prod(n) * PER_CELL, Xoshiro(seed)
    ps = ParticleSet{D,Float64}(count; q, m)
    foreach(x -> rand!(rng, x), ps.x)
    for v in ps.v
        randn!(rng, v)
        v ./= 8
    end
    fill!(ps.weight, 1 / count)
    return ps
end

function model((; n, shape), coupled)
    D, h = length(n), interval(n)
    species = [population(n, -1, 1, 1), population(n, 1, 4, 2)]
    grid = FourierGrid(n, ntuple(Returns(1.0), D))
    control = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
        atol = (x = 1.0, v = 1.0, E = 1.0, B = 1.0, clock = 1e-12),
        rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
        h_min = h / 16,
        h_max = h,
        max_trials = 1024,
        max_force_evals = 10^9,
        max_deposits = 10^9,
        max_fft_calls = 10^6,
        max_report_cells = 10^9,
    )
    options = (species_dt = [h, h], event_budget = 1024, error_control = control)
    st = EMPIC(grid, species; c = 1.0, shape, (coupled ? options : (;))...)
    phase = [2π * (I[1] - 1) / n[1] for I in CartesianIndices(n)]
    st.E[2] .= sin.(phase) ./ 16
    st.B[3] .= sin.(phase) ./ 16
    init_empic!(st, species)
    step_empic!(st, species, h)
    return st, species, h
end

function endpoint(st, species)
    particles = map(ps -> (ps.x, ps.v, ps.weight, ps.id, ps.tag), species)
    return (st.time[], st.step[], HybridPlasmaPIC._empic_event_fields(st), particles)
end

function measure(name, coupled, directory)
    st, species, h = model(CASES[name], coupled)
    samples = map(1:SAMPLES) do i
        sample = @timed step_empic!(st, species, h)
        serialize(joinpath(directory, "$(name)_$(coupled)_$i"), endpoint(st, species))
        (time = sample.time, bytes = sample.bytes)
    end
    println((; name, coupled, h, samples, peak_bytes = Sys.maxrss()))
    flush(stdout)
    seconds = sort!([sample.time for sample in samples])[(end+1)÷2]
    bytes = minimum(sample.bytes for sample in samples)
    count = sum(nparticles, species)
    cells = 0
    if coupled
        report = electromagnetic_diagnostics(st, species).last_error_control_report
        length(report.intervals) == 1 || error("$name took $(length(report.intervals)) intervals")
        cells = report.costs.report_cells
    end
    label = string(name, coupled ? " coupled" : " leapfrog")
    row = (label, 1e3 * seconds, 1e6 * seconds / count, bytes / 1e6, bytes / count, cells / count)
    form = Printf.format"%-20s %9.1f ms %7.2f µs each %9.2f MB %7.0f B each %6.1f cells each"
    println(Printf.format(form, row...))
    return nothing
end

function profile(name; steps = 20)
    st, species, h = model(CASES[name], true)
    Profile.init(; n = 10^7, delay = 0.001)
    Profile.@profile foreach(_ -> step_empic!(st, species, h), 1:steps)
    Profile.print(; format = :flat, sortedby = :count, mincount = 50, noisefloor = 2)
    return nothing
end

function compare(names)
    root = realpath(joinpath(@__DIR__, ".."))
    baselines = filter(file -> occursin(r"^baseline\d*$", file), readdir(root))
    mktempdir() do directory
        for folder in ["."; baselines]
            project = joinpath(root, folder)
            output = mkdir(joinpath(directory, folder == "." ? "current" : folder))
            revision = readchomp(`git -C $project rev-parse HEAD`)
            println((; revision, julia = VERSION, cpu = Sys.CPU_NAME))
            flush(stdout)
            script = `$(Base.julia_cmd()) --startup-file=no --project=$project $(@__FILE__)`
            run(`$script measure $output $names`)
            folder == "." && continue
            current = joinpath(directory, "current")
            for name in names, coupled in (false, true), i = 1:SAMPLES
                file = "$(name)_$(coupled)_$i"
                a, b = deserialize(joinpath(current, file)), deserialize(joinpath(output, file))
                isequal(a, b) || error("Different endpoints for $file at $revision")
            end
            println("All particle, field and clock values agree with ", revision)
        end
    end
end

known(name) = Symbol(name) in keys(CASES)
if length(ARGS) == 2 && ARGS[1] == "profile" && known(ARGS[2])
    profile(Symbol(ARGS[2]))
elseif length(ARGS) >= 3 && ARGS[1] == "measure" && all(known, ARGS[3:end])
    for name in ARGS[3:end], coupled in (false, true)
        measure(Symbol(name), coupled, ARGS[2])
    end
elseif all(known, ARGS)
    compare(isempty(ARGS) ? string.(collect(keys(CASES))) : ARGS)
else
    error("Usage: empic_coupled_steps.jl [NAME...] or profile NAME, with names $(keys(CASES))")
end
