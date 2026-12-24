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
using HybridPlasmaPIC, Printf, Profile, Random

const PER_CELL, STEP, SAMPLES = 16, 1 / 256, 5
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
    foreach(v -> v .= randn.(rng) ./ 8, ps.v)
    fill!(ps.weight, 1 / count)
    return ps
end

function model((; n, shape), coupled)
    D = length(n)
    species = [population(n, -1, 1, 1), population(n, 1, 4, 2)]
    grid = FourierGrid(n, ntuple(Returns(1.0), D))
    control = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
        atol = (x = 1.0, v = 1.0, E = 1.0, B = 1.0, clock = 1e-12),
        rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
        h_min = STEP / 16,
        h_max = STEP,
        max_trials = 1024,
        max_force_evals = 10^9,
        max_deposits = 10^9,
        max_fft_calls = 10^6,
        max_report_cells = 10^9,
    )
    options = (species_dt = [STEP, STEP], event_budget = 1024, error_control = control)
    st = EMPIC(grid, species; c = 1.0, shape, (coupled ? options : (;))...)
    phase = [2π * (I[1] - 1) / n[1] for I in CartesianIndices(n)]
    st.E[2] .= sin.(phase) ./ 16
    st.B[3] .= sin.(phase) ./ 16
    init_empic!(st, species)
    step_empic!(st, species, STEP)
    return st, species
end

function measure(name, coupled)
    st, species = model(CASES[name], coupled)
    samples = [@timed step_empic!(st, species, STEP) for _ = 1:SAMPLES]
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
    st, species = model(CASES[name], true)
    Profile.init(; n = 10^7, delay = 0.001)
    Profile.@profile foreach(_ -> step_empic!(st, species, STEP), 1:steps)
    Profile.print(; format = :flat, sortedby = :count, mincount = 50, noisefloor = 2)
    return nothing
end

if isempty(ARGS)
    foreach(name -> foreach(coupled -> measure(name, coupled), (false, true)), keys(CASES))
elseif length(ARGS) == 2 && ARGS[1] == "profile"
    profile(Symbol(ARGS[2]))
else
    error("Usage: empic_coupled_steps.jl [profile NAME]")
end
