# Time of a step of the implicit hybrid model with each preconditioner of its field.
#
#   JULIA_NUM_THREADS=1 julia --project=. benchmark/implicit_hybrid_steps.jl [ARGUMENTS]
#
# Ions with noise carry waves on 24 by 24 cells, or they cross fronts where the density and the
# field rise to three times their value. The table gives the milliseconds of a step, the products
# with the matrix of the linearized equations, all evaluations of the equations and the allocated
# megabytes.
#
# The argument `profile CASE PRECONDITIONER STEP` shows where the steps spend their time. The
# directory of another checkout compares the steps with those of that revision. Both must reach the
# same fields within the tolerance of the solver. shared_environment.jl gives the other checkout
# the same packages.
using HybridPlasmaPIC, FFTW, Printf, Profile, Random, Statistics

Threads.nthreads() == 1 || error("Run with JULIA_NUM_THREADS=1")
FFTW.set_num_threads(1)

const RTOL = 1e-8
const CASES = (
    waves = (cells = (24, 24), spacing = (1 / 2, 1 / 2), steps = (0.1, 0.4)),
    fronts = (cells = (96, 4), spacing = (1 / 4, 1 / 2), steps = (0.05, 0.2)),
)
const PRECONDITIONERS = (:hall, :hall_advection)

# A factor between 1 and 3 with two fronts, each about two lengths wide.
fronts(x, L) = 1 + tanh(x - L / 4) - tanh(x - 3L / 4)

function build(name, preconditioner)
    (; cells, spacing) = CASES[name]
    lengths = cells .* spacing
    g, rng = FourierGrid(cells, lengths), Xoshiro(1)
    ions = ParticleSet{2,Float64}(32 * prod(cells); q = 1, m = 1)
    foreach((x, L) -> x .= L .* rand!(rng, x), ions.x, lengths)
    foreach((v, u) -> v .= u .+ sqrt(0.25) .* randn!(rng, v), ions.v, (1 / 2, 1 / 4, 1 / 8))
    set_density_weight!(ions, 1.0, g)
    waves = name === :waves
    waves || (ions.weight .*= fronts.(ions.x[1], lengths[1]))
    species = [ions]
    options = (; nonlinear_rtol = RTOL, max_newton = 40, preconditioner)
    st = ImplicitHybridStepper(g, HybridModel(IsothermalElectrons(0.5)), CIC(), species; options...)
    for I in CartesianIndices(cells)
        x, y = 2pi .* (Tuple(I) .- 1) ./ cells
        amplitude = waves ? 0.2 : 0.02
        st.fields.B[1][I] = 1 / 2 + amplitude * cos(y)
        st.fields.B[2][I] = 1 / 4 + amplitude * sin(x)
        height = waves ? 1.0 : fronts((I[1] - 1) * spacing[1], lengths[1])
        st.fields.B[3][I] = height + amplitude * cos(x - 2y)
    end
    return init!(st, species), species
end

# The medians of five steps, and the fields after the first one, which both revisions start from
# the same state.
function observe(name, preconditioner, h)
    st, species = build(name, preconditioner)
    step!(st, species, h)
    first_fields = stack(vec, st.fields.B)
    rows = map(1:5) do _
        sample = @timed step!(st, species, h)
        (; linear_iterations, residual_evaluations) = st.last_report
        (1e3 * sample.time, linear_iterations, residual_evaluations, sample.bytes / 1e6)
    end
    return ntuple(i -> median(getindex.(rows, i)), 4), first_fields
end
cases() = [(name, p, h) for name in keys(CASES) for h in CASES[name].steps for p in PRECONDITIONERS]

function show_row(case, values)
    numbers = join(map(x -> @sprintf("%11.1f", x), values))
    @printf("%-8s%-16s%6.2f%s\n", case..., numbers)
end
const COLUMNS = ("ms", "products", "evaluations", "MB")
const LABELS = rpad("case", 8) * rpad("preconditioner", 16) * lpad("step", 6)

function compare(checkout)
    script = `$(Base.julia_cmd()) --startup-file=no $(@__FILE__) observe`
    read_rows(root) =
        map(readlines(addenv(script, "JULIA_PROJECT" => root))) do line
            parse.(Float64, split(line))
        end
    before, after = read_rows(checkout), read_rows(joinpath(@__DIR__, ".."))
    for (label, rows) in (("before", before), ("after", after))
        println(LABELS, map(x -> lpad(x, 11), COLUMNS)..., "  ", label)
        foreach((case, row) -> show_row(case, row[1:4]), cases(), rows)
    end
    differences = map((old, new) -> maximum(abs, old[5:end] - new[5:end]), before, after)
    @printf("The largest difference of a field after one step is %.1e\n", maximum(differences))
    maximum(differences) <= 100RTOL || error("The revisions reach different fields")
end

if isempty(ARGS)
    println(LABELS, map(x -> lpad(x, 11), COLUMNS)...)
    foreach(case -> show_row(case, observe(case...)[1]), cases())
elseif length(ARGS) == 4 && ARGS[1] == "profile"
    h = parse(Float64, ARGS[4])
    st, species = build(Symbol(ARGS[2]), Symbol(ARGS[3]))
    step!(st, species, h)
    Profile.init(; n = 10^7, delay = 0.002)
    finish = time() + 20
    Profile.@profile while time() < finish
        step!(st, species, h)
    end
    Profile.print(; format = :flat, sortedby = :count, mincount = 100, noisefloor = 2)
elseif ARGS == ["observe"]
    for case in cases()
        values, fields = observe(case...)
        println(join((values..., fields...), " "))
    end
elseif length(ARGS) == 1 && isdir(only(ARGS))
    compare(realpath(only(ARGS)))
else
    error("Usage: implicit_hybrid_steps.jl [profile CASE PRECONDITIONER STEP | CHECKOUT]")
end
