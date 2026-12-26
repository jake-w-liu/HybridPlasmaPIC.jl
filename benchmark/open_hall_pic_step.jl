# Time of the open Hall ion work on two revisions: exact gather, exact particle
# totals, exact moments and whole steps with births and wall exits.
# Each observation is a fresh single-threaded process, and the revisions alternate. Both
# checkouts need the same instantiated Project.toml and Manifest.toml, which
# shared_environment.jl copies to the baseline.
#
#   julia --threads=1 --project=. benchmark/open_hall_pic_step.jl BASELINE
#   julia --threads=1 --project=. benchmark/open_hall_pic_step.jl --allocations BASELINE [BASELINE2 ...]
#
# The second command prints bytes for every measured step of each D2 workload, then traces all
# Julia allocations in one further step of the same trajectory on each revision.
#
# The baseline of the recorded results is 438544a3, which sums the ions with rational numbers.
# Times are observations without a gate. Both revisions must reach the same bits.
# Further processes print sampled profiles of the current revision's Float64 steps and time
# one field advance with each model of the electron pressure.
using Profile, Serialization

const CURRENT = realpath(joinpath(@__DIR__, ".."))
const CASES = [(n, T) for n in ((33, 16), (17, 8, 8)) for T in ("Float64", "Float32")]
const PER_CELL = 16
const ROUNDS = 3
const STEPS = 3
# A profile of this many seconds shows every source line above one percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 5.0, 1e-3
const CHILD = !isempty(ARGS) && ARGS[1] in ("--child", "--trace", "--profile", "--pressure")

# The parent stays free of the package. Only children load it.
if CHILD
    using HybridPlasmaPIC
    using Random: Xoshiro
end

# A loaded and initialized model.
function load(
    n::NTuple{D,Int},
    ::Type{T},
    electrons = IsothermalElectrons(T(0.1));
    options...,
) where {D,T}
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
        HybridModel(electrons),
        species,
        [(source, source)];
        rng = Xoshiro(2),
        max_levels = 8,
        max_births = 10_000,
        max_particles = 100_000,
        max_draws = 1_000_000,
        B = magnetic,
        options...,
    )
    init!(st, species)
    return st, species
end

# Source lines by inclusive sample count, with their own samples in the second column.
function show_profile(name, advance)
    Profile.init(; n = 10^7, delay = PROFILE_INTERVAL)
    Profile.clear()
    start = time()
    Profile.@profile while time() - start < PROFILE_SECONDS
        advance()
    end
    println("profile of ", name)
    Profile.print(
        IOContext(stdout, :displaysize => (1000, 200));
        C = true,
        format = :flat,
        sortedby = :count,
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 100),
    )
    show_callers()
    return nothing
end

# Frames that a flat profile shows without their source, by caller: dynamic dispatch,
# checks of the floating-point mode and new big integers.
function show_callers()
    # Without arguments, `Profile.callers` looks up the buffer's metadata as instruction
    # pointers and fails, so it gets the buffer without them.
    data = Profile.fetch(; include_meta = false)
    lines = Profile.getdict(data)
    for name in ("ijl_apply_generic", "_boris_accuracy_mode", "init2!")
        println("callers of ", name)
        for (count, frame) in first(Profile.callers(name, data, lines), 12)
            println("    ", count, " ", frame.file, ":", frame.line, " ", frame.func)
        end
    end
    return nothing
end

function profile_steps(n, T)
    st, species = load(n, T)
    advance() = step!(st, species, T(1) / 64)
    advance()
    show_profile("open Hall steps on $n", advance)
    show_allocations("open Hall steps on $n", advance)
    return nothing
end

# Sampled allocation bytes per step by the innermost package frame that made them.
function show_allocations(name, advance; steps = 4, rate = 0.05)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = rate for _ = 1:steps
        advance()
    end
    function package(frame)
        file = string(frame.file)
        return occursin("HybridPlasmaPIC", file) && !occursin("benchmark", file)
    end
    label(frame) = string(basename(string(frame.file)), ":", frame.line, " ", frame.func)
    # Bytes by the innermost package frame, and by that frame's package caller.
    sites, callers = Dict{String,Int}(), Dict{String,Dict{String,Int}}()
    for allocation in Profile.Allocs.fetch().allocs
        trace = allocation.stacktrace
        index = findfirst(package, trace)
        key, caller = if index === nothing
            "outside the package", "none"
        else
            above = findnext(package, trace, index + 1)
            label(trace[index]), above === nothing ? "none" : label(trace[above])
        end
        sites[key] = get(sites, key, 0) + allocation.size
        named = get!(Dict{String,Int}, callers, key)
        named[caller] = get(named, caller, 0) + allocation.size
    end
    per_step(bytes) = round(Int, bytes / rate / steps)
    println("sampled allocation bytes per step of ", name)
    ranked = first(sort!(collect(sites); by = last, rev = true), 20)
    for (key, bytes) in ranked
        println("    ", per_step(bytes), " ", key)
    end
    println("package callers of the five largest sites")
    for (key, _) in first(ranked, 5)
        println("    ", key)
        for (caller, bytes) in first(sort!(collect(callers[key]); by = last, rev = true), 4)
            println("        ", per_step(bytes), " ", caller)
        end
    end
    Profile.Allocs.clear()
    return nothing
end

# One controlled advance of field and electron pressure at fixed ion moments.
function measure_pressure(T)
    aligned = (
        parallel = T(0.01),
        perpendicular = T(0.001),
        reference_temperature = T(0.5),
        magnetic_scale = T(0.1),
    )
    bath = (coefficient = T(0.1), temperature = T(0.6))
    planar = (electron_pressure_transport = :planar_donor,)
    donor = (electron_pressure_transport = :multidimensional_donor,)
    heat = (electron_conductivity = T(0.01),)
    limit = (electron_mass = T(0.01), alpha = T(0.1))
    limited = (electron_conductivity = (; scalar = T(0.01), limit...),)
    tensor = (electron_conductivity = aligned,)
    limited_tensor = (electron_conductivity = (; aligned..., limit...),)
    for (name, n, options) in (
        (:centered, (33, 16), (;)),
        (:conduction, (33, 16), heat),
        (:aligned, (33, 16), (electron_conductivity = aligned,)),
        (
            :thermostat,
            (33, 16),
            (electron_temperature_relaxation = (rate = T(1), temperature = T(0.5)),),
        ),
        (:bath, (33, 16), (electron_thermal_bath = (bath, bath),)),
        (:planar_donor, (129, 1), planar),
        (:planar_donor_heat, (129, 1), merge(planar, heat)),
        (:multidimensional_donor, (33, 16), donor),
        (:multidimensional_donor_heat, (33, 16), merge(donor, heat)),
        (:multidimensional_donor_limited, (33, 16), merge(donor, limited)),
        (:multidimensional_donor_tensor, (33, 16), merge(donor, tensor)),
        (:multidimensional_donor_limited_tensor, (33, 16), merge(donor, limited_tensor)),
    )
        # Unequal temperatures, so that heat flows through every face.
        pressure = [T(0.5) + T(0.1) * cospi(T(sum(Tuple(I))) / 8) for I in CartesianIndices(n)]
        st, _ = load(
            n,
            T,
            EvolvingElectrons(T(5) / 3);
            pe = pressure,
            electron_inflow_pressure = (T(0.5), T(0.5)),
            options...,
        )
        advance() = HybridPlasmaPIC._open_hall_field_flow!(st, T(1) / 64)
        level = advance().level
        stages = st.work.rhs_evaluations
        samples = [@timed(advance()) for _ = 1:STEPS]
        seconds = minimum(sample -> sample.time, samples)
        println((;
            pressure = name,
            nodes = n,
            level,
            stages,
            ms = 1e3 * seconds,
            mb = minimum(sample -> sample.bytes, samples) / 1e6,
            us_per_node_stage = 1e6 * seconds / (prod(n) * stages),
        ))
        flush(stdout)
        endswith(String(name), r"donor_(heat|limited|limited_tensor)") &&
            show_profile("$name on $n", advance)
    end
    return nothing
end

function child(n, ::Type{T}, path; trace = false) where {T}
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
    if trace
        println("bytes per complete step ", [sample.bytes for sample in steps])
        println("particles at the start of the traced step ", length(ps.weight))
        show_allocations("$(n) $T", advance; steps = 1, rate = 1.0)
        report = st.last_report
    end
    serialize(path, (ps.x, ps.v, ps.weight, st.fields.B, st.fields.E, report.births, report.exits))
    times =
        1e6 .* (gather_time, totals_time, moments_time, minimum(step -> step.time, steps)) ./ count
    bytes = minimum(step -> step.bytes, steps) / count
    println("IONS ", join((times..., bytes, report.level, report.rhs_evaluations), ' '))
    return nothing
end

function observe(root, (n, T); trace = false)
    return mktempdir() do directory
        path = joinpath(directory, "state.bin")
        command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
        mode = trace ? "--trace" : "--child"
        output = read(`$command $(@__FILE__) $mode $(join(n, ',')) $T $path`, String)
        if trace
            println("Allocation trace for $root")
            print(output)
            flush(stdout)
        end
        fields = split(only(filter(startswith("IONS "), split(output, '\n'))))
        gather_us, totals_us, moments_us, step_us, step_bytes = parse.(Float64, fields[2:6])
        level, stages = parse.(Int, fields[7:8])
        times = (; gather_us, totals_us, moments_us, step_us, step_bytes)
        return (; times..., level, stages, state = deserialize(path))
    end
end

middle(values) = sort(values)[(end+1)÷2]

function check_trajectory(reference, row, case)
    isequal(reference.state, row.state) &&
        reference.level == row.level &&
        reference.stages == row.stages ||
        error("The revisions reach different states or field work for $case")
    return nothing
end

function trace_allocations(baselines)
    isempty(baselines) && error("--allocations needs at least one baseline checkout")
    roots = [realpath.(baselines); CURRENT]
    for case in CASES
        length(first(case)) == 2 || continue
        reference = observe(first(roots), case; trace = true)
        for root in Iterators.drop(roots, 1)
            check_trajectory(reference, observe(root, case; trace = true), case)
        end
    end
    return nothing
end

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
    for row in (before..., after...)
        check_trajectory(first(before), row, case)
    end
    return nothing
end

if CHILD
    mode = ARGS[1]
    length(ARGS) == (mode == "--pressure" ? 1 : mode == "--profile" ? 2 : 4) || error(
        "Usage: open_hall_pic_step.jl --child NODES TYPE STATE, --profile NODES or --pressure",
    )
    if mode == "--pressure"
        measure_pressure(Float64)
    else
        nodes = Tuple(parse.(Int, split(ARGS[2], ',')))
        if mode == "--profile"
            profile_steps(nodes, Float64)
        else
            T = Dict("Float64" => Float64, "Float32" => Float32)[ARGS[3]]
            child(nodes, T, ARGS[4]; trace = mode == "--trace")
        end
    end
elseif !isempty(ARGS) && ARGS[1] == "--allocations"
    trace_allocations(ARGS[2:end])
else
    length(ARGS) == 1 || error("Usage: open_hall_pic_step.jl BASELINE")
    println("Times are microseconds per particle")
    foreach(case -> compare(case, realpath(ARGS[1])), CASES)
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$CURRENT`
    for n in unique(map(first, CASES))
        run(`$command $(@__FILE__) --profile $(join(n, ','))`)
    end
    run(`$command $(@__FILE__) --pressure`)
end
