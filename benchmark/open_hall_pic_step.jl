# Time of the open Hall ion work on two revisions: exact gather, exact particle
# totals, exact moments and whole steps with births and wall exits.
# Each observation is a fresh single-threaded process, and the revisions alternate. Both
# checkouts need the same instantiated Project.toml and Manifest.toml, which
# shared_environment.jl copies to the baseline.
#
#   julia --threads=1 --project=. benchmark/open_hall_pic_step.jl BASELINE
#
# Times are observations without a gate. Both revisions must reach the same bits.
# A further process prints a sampled profile of the current revision's Float64 steps.
using Serialization

const CURRENT = realpath(joinpath(@__DIR__, ".."))
const CASES = [(n, T) for n in ((33, 16), (17, 8, 8)) for T in ("Float64", "Float32")]
const PER_CELL = 16
const ROUNDS = 3
const STEPS = 3
# A profile of this many seconds shows every source line above one percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 5.0, 1e-3
const CHILD = !isempty(ARGS) && ARGS[1] in ("--child", "--profile")

# The parent stays free of the package. Only children load it.
if CHILD
    using HybridPlasmaPIC, Profile
    using Random: Xoshiro
end

# A loaded and initialized model.
function load(n::NTuple{D,Int}, ::Type{T}) where {D,T}
    # Unit cells with unit density, loaded as a lattice with thermal velocities.
    op = MixedShockOperators(n, ntuple(d -> T(d == 1 ? n[d] - 1 : n[d]), D))
    cells = ntuple(d -> d == 1 ? n[d] - 1 : n[d], D)
    ps = ParticleSet{D,T}(prod(cells) * PER_CELL)
    rng = Xoshiro(1)
    for (p, (k, I)) in enumerate(Iterators.product(1:PER_CELL, CartesianIndices(cells)))
        ps.x[1][p] = I[1] - 1 + (k - T(0.5)) / PER_CELL
        for d = 2:D
            ps.x[d][p] = I[d] - 1 + T(0.5)
        end
        ps.weight[p] = one(T) / PER_CELL
        foreach(c -> ps.v[c][p] = T(0.3) * randn(rng, T), 1:3)
    end
    source = OpenHallReservoir(one(T), zero(T), T(0.3); weight = one(T) / PER_CELL)
    species = [ps]
    # The model keeps the normal field Bx at zero.
    magnetic = ntuple(c -> fill(c == 2 ? one(T) : zero(T), n), 3)
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(T(0.1))),
        species,
        [(source, source)];
        rng = Xoshiro(2),
        max_levels = 8,
        max_births = 10_000,
        max_particles = 100_000,
        max_draws = 1_000_000,
        B = magnetic,
    )
    init!(st, species)
    return st, species
end

# Source lines by inclusive sample count, with their own samples in the second column.
function profile_steps(n, T)
    st, species = load(n, T)
    advance() = step!(st, species, T(1) / 64)
    advance()
    Profile.init(; n = 10^7, delay = PROFILE_INTERVAL)
    start = time()
    Profile.@profile while time() - start < PROFILE_SECONDS
        advance()
    end
    println("profile of open Hall steps on ", n)
    Profile.print(
        IOContext(stdout, :displaysize => (1000, 200));
        C = true,
        format = :flat,
        sortedby = :count,
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 100),
    )
    return nothing
end

function child(n, ::Type{T}, path) where {T}
    st, species = load(n, T)
    ps = only(species)
    gather() = @elapsed HybridPlasmaPIC._open_hall_gather!(st, ps, st.fields)
    totals() = @elapsed HybridPlasmaPIC._open_hall_particle_totals(species)
    moments() = @elapsed HybridPlasmaPIC._open_hall_moments!(st, st.fields, species)
    advance() = @timed step!(st, species, T(1) / 64)
    # Measure before any step, because the gather buffers have the size of the initial load.
    foreach(f -> f(), (gather, totals, moments))
    count = length(ps.weight)
    gather_time = minimum(_ -> gather(), 1:STEPS)
    totals_time = minimum(_ -> totals(), 1:STEPS)
    moments_time = minimum(_ -> moments(), 1:STEPS)
    advance()
    steps = [advance() for _ = 1:STEPS]
    report = st.last_report
    serialize(path, (ps.x, ps.v, ps.weight, st.fields.B, st.fields.E, report.births, report.exits))
    times =
        1e6 .* (gather_time, totals_time, moments_time, minimum(step -> step.time, steps)) ./ count
    bytes = minimum(step -> step.bytes, steps) / count
    println("IONS ", join((times..., bytes, report.level, report.rhs_evaluations), ' '))
    return nothing
end

function observe(root, (n, T))
    return mktempdir() do directory
        path = joinpath(directory, "state.bin")
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
        output = read(`$command $(@__FILE__) --child $(join(n, ',')) $T $path`, String)
        fields = split(only(filter(startswith("IONS "), split(output, '\n'))))
        gather_us, totals_us, moments_us, step_us, step_bytes = parse.(Float64, fields[2:6])
        level, stages = parse.(Int, fields[7:8])
        times = (; gather_us, totals_us, moments_us, step_us, step_bytes)
        return (; times..., level, stages, state = deserialize(path))
    end
end

middle(values) = sort(values)[(end+1)÷2]

function compare(case, baseline)
    before, after = NamedTuple[], NamedTuple[]
    for round = 1:ROUNDS
        order = ((baseline, before), (CURRENT, after))
        for (root, rows) in (isodd(round) ? order : reverse(order))
            push!(rows, observe(root, case))
        end
    end
    for (revision, rows) in (("baseline", before), ("current", after))
        gather_us = middle([row.gather_us for row in rows])
        totals_us = middle([row.totals_us for row in rows])
        moments_us = middle([row.moments_us for row in rows])
        step_us = middle([row.step_us for row in rows])
        step_bytes = middle([row.step_bytes for row in rows])
        # The states agree, and so do the accepted level and the stage count of the last step.
        (; level, stages) = first(rows)
        result = (; gather_us, totals_us, moments_us, step_us, step_bytes, level, stages)
        println((; nodes = case[1], type = case[2], revision, result...))
    end
    flush(stdout)
    isequal(first(before).state, first(after).state) ||
        error("The revisions reach different states for $case")
    return nothing
end

if CHILD
    profiled = ARGS[1] == "--profile"
    length(ARGS) == (profiled ? 2 : 4) ||
        error("Usage: open_hall_pic_step.jl --child NODES TYPE STATE or --profile NODES")
    nodes = Tuple(parse.(Int, split(ARGS[2], ',')))
    profiled ? profile_steps(nodes, Float64) :
    child(nodes, Dict("Float64" => Float64, "Float32" => Float32)[ARGS[3]], ARGS[4])
else
    length(ARGS) == 1 || error("Usage: open_hall_pic_step.jl BASELINE")
    println("Times are microseconds per particle")
    foreach(case -> compare(case, realpath(ARGS[1])), CASES)
    for n in unique(map(first, CASES))
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$CURRENT`
        run(`$command $(@__FILE__) --profile $(join(n, ','))`)
    end
end
