# P02/M013 process memory of complete collision calls on two revisions.
# Each observation is a fresh single-threaded Julia process on one Linux runner.
# Both checkouts need the same version of every package, which shared_environment.jl arranges.
# Only the baseline may have further dependencies, which the package has dropped since.
#
#   julia --threads=1 --project=. benchmark/collision_peak_memory.jl Float64 BASELINE
#
# The gates below were fixed before the first paired run.
using Random, SHA, TOML

const BASELINE_SHA = "143f28926f9b5af657e14da39eff2a1489f6a4c5"
const CURRENT = realpath(joinpath(@__DIR__, ".."))
const POLICIES = ("scratch", "default")
# With equal distributions, all seven candidate values exceed all seven baseline
# values with probability 1/binomial(14, 7) = 1/3432. Over 18 cases, two metrics
# and two precisions the expected number of false failures is 72/3432 = 0.021.
const ROUNDS = 7
# A second live copy of this workload must be visible to the same comparison.
const CONTROL = "local-production"

# The parent stays free of the package. Only children load the workloads.
if !isempty(ARGS) && ARGS[1] in ("--child", "--profiles")
    include("collisions.jl")
end

# Linux reports these counters in units of 1024 bytes.
function status_bytes(key)
    for line in eachline("/proc/self/status")
        startswith(line, key) || continue
        _, value, unit = split(line)
        unit == "kB" || error("Unexpected unit in $line")
        return 1024 * parse(Int, value)
    end
    error("Missing $key in /proc/self/status")
end

function advance(trials, count)
    for _ = 1:count, trial in trials
        trial.step()
    end
    return nothing
end

function fingerprint(trials)
    context = SHA256_CTX()
    for trial in trials
        for ps in trial.species, v in ps.v
            all(isfinite, v) || error("Non-finite velocity")
            SHA.update!(context, collect(reinterpret(UInt8, v)))
        end
        SHA.update!(context, collect(reinterpret(UInt8, [rand(trial.rng, UInt64)])))
    end
    return bytes2hex(SHA.digest!(context))
end

# Collections since `before`, a value of `Base.gc_num()`.
collections(before) = Base.GC_Diff(Base.gc_num(), before).pause

function child(precision, label, policy, copies, settle)
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 : error(precision)
    policy in POLICIES || error("Unknown workspace policy $policy")
    loaded, rusage = status_bytes("VmHWM:"), Sys.maxrss()
    GC.gc()
    # Package load can exceed a small workload. Restart the high-water mark at
    # the current resident size so the following peaks belong to the workload.
    write("/proc/self/clear_refs", "5")
    base = status_bytes("VmHWM:")
    # A later reading of the mark can be slightly lower than an earlier one, as
    # hosted run 50444539709 showed by 104 KiB. Keep the largest seen so far.
    make = CollisionResourceObservation.workload
    counter = Base.gc_num()
    trials = ntuple(_ -> make(T, label, policy == "scratch"), copies)
    setup = max(base, status_bytes("VmHWM:"))
    setup_collections = collections(counter)
    # `settle` frees the setup garbage first. Only `explain` uses it.
    settle && GC.gc()
    resident = status_bytes("VmRSS:")
    counter = Base.gc_num()
    compile = (@timed advance(trials, 1)).compile_time
    call_collections = collections(counter)
    GC.gc()
    warm = max(setup, status_bytes("VmHWM:"))
    # Match the timing campaign's five timed calls and final allocation call.
    advance(trials, CollisionResourceObservation.REPEATS + 1)
    peak = max(warm, status_bytes("VmHWM:"))
    state = fingerprint(trials)
    # The same calls on a second workload need no compilation, so this growth
    # separates workload storage from first-call compilation. It is not gated.
    GC.gc()
    write("/proc/self/clear_refs", "5")
    floor = status_bytes("VmHWM:")
    again = ntuple(_ -> make(T, label, policy == "scratch"), copies)
    advance(again, 1)
    GC.gc()
    advance(again, CollisionResourceObservation.REPEATS + 1)
    compiled = max(floor, status_bytes("VmHWM:")) - floor
    fingerprint(again) == state || error("Repeated workload reached another state")
    record = (loaded, rusage, base, setup, warm, peak, state, compile, compiled)
    heap = (resident, setup_collections, call_collections)
    println("PEAK ", join((record..., heap...), ' '))
    return nothing
end

function julia(root, args...)
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
    return read(`$command $(@__FILE__) $(collect(args))`, String)
end

function observe(root, precision, label, policy, copies = 1; settle = false)
    output = julia(root, "--child", precision, label, policy, string(copies), string(settle))
    fields = split(only(filter(startswith("PEAK "), split(output, '\n'))))
    loaded, rusage, base, setup, warm, peak = parse.(Int, fields[2:7])
    0 < base <= setup <= warm <= peak || error("Inconsistent memory record: $fields")
    process, growth = max(loaded, peak), peak - base
    state = String(fields[8])
    compile, compiled = parse(Float64, fields[9]), parse(Int, fields[10])
    resident, setup_collections, call_collections = parse.(Int, fields[11:13])
    heap = (; resident, setup_collections, call_collections)
    measured = (; loaded, rusage, base, setup, warm, peak, process, growth)
    return (; measured..., state, compile, compiled, heap...)
end

# Methods compiled by one child, with their compile time in milliseconds.
function compiled_methods(root, precision, label, policy)
    return mktempdir() do dir
        path = joinpath(dir, "compiled.jl")
        options = `--startup-file=no --threads=1 --trace-compile=$path --trace-compile-timing`
        child = `$(@__FILE__) --child $precision $label $policy 1 false`
        read(`$(Base.julia_cmd()) $options --project=$root $child`)
        rows = match.(r"^#=\s*([0-9.]+) ms =#\s*(.*)$", readlines(path))
        any(isnothing, rows) && error("Unexpected compile trace format")
        return Dict(String(row[2]) => parse(Float64, row[1]) for row in rows)
    end
end

# Name the methods that only one revision compiles in a failing case, and the
# shared ones whose compile time changed most.
function explain(precision, label, policy, baseline)
    before = compiled_methods(baseline, precision, label, policy)
    after = compiled_methods(CURRENT, precision, label, policy)
    for (revision, own, other) in (("baseline", before, after), ("candidate", after, before))
        total, methods = sum(values(own); init = 0.0), length(own)
        println((; compiled = revision, label, policy, methods, milliseconds = total))
        only_here = sort!([k => v for (k, v) in own if !haskey(other, k)]; by = last, rev = true)
        for (name, milliseconds) in Iterators.take(only_here, 30)
            println("  ", milliseconds, " ms ", first(name, 260))
        end
    end
    shared = [k => (before[k], after[k]) for k in keys(before) if haskey(after, k)]
    sort!(shared; by = row -> -abs(last(row)[2] - last(row)[1]))
    for (name, times) in Iterators.take(shared, 10)
        println("  shared ", first(times), " -> ", last(times), " ms ", first(name, 260))
    end
    flush(stdout)
    return nothing
end

# Does getrusage in a new process start from its parent's resident size?
function rusage_probe()
    script = "print(Sys.maxrss())"
    command = `$(Base.julia_cmd()) --startup-file=no --threads=1 -e $script`
    before = parse(Int, read(command, String))
    ballast = ones(UInt8, 1 << 30)
    after = GC.@preserve ballast parse(Int, read(command, String))
    println((; rusage_probe = true, ballast = sizeof(ballast), before, after))
    return nothing
end

separated(low, high) = maximum(low) < minimum(high)

# Does a growth regression remain once setup garbage is freed before the first
# call? This explains a failure and never clears it.
function settled_growth(precision, label, policy, baseline)
    before, after = Int[], Int[]
    for round = 1:ROUNDS
        order = ((baseline, before), (CURRENT, after))
        for (root, values) in (isodd(round) ? order : reverse(order))
            push!(values, observe(root, precision, label, policy; settle = true).growth)
        end
    end
    regression = separated(before, after)
    println((; settled = true, precision, label, policy, before, after, regression))
    flush(stdout)
    return nothing
end

function middle(values)
    isodd(length(values)) || error("Expected an odd sample count")
    return sort(values)[(end+1)÷2]
end

function compare(precision, label, policy, baseline)
    before, after = NamedTuple[], NamedTuple[]
    for round = 1:ROUNDS
        order = ((baseline, before), (CURRENT, after))
        for (root, rows) in (isodd(round) ? order : reverse(order))
            push!(rows, observe(root, precision, label, policy))
        end
        println((; precision, label, policy, round, before = before[end], after = after[end]))
    end
    ok = true
    for metric in (:process, :growth)
        a, b = getproperty.(before, metric), getproperty.(after, metric)
        regression = separated(a, b)
        ok &= !regression
        medians, ranges = (middle(a), middle(b)), (extrema(a), extrema(b))
        println((; precision, label, policy, metric, medians, ranges, regression))
    end
    for metric in (:compile, :compiled)
        a, b = getproperty.(before, metric), getproperty.(after, metric)
        println((; precision, label, policy, metric, medians = (middle(a), middle(b))))
    end
    flush(stdout)
    regressed = separated(getproperty.(before, :growth), getproperty.(after, :growth))
    return (; before, after, ok, regressed)
end

function check_sources(baseline)
    Sys.islinux() || error("Process memory counters require Linux")
    baseline != CURRENT || error("Expected separate checkouts")
    readchomp(`git -C $baseline rev-parse HEAD`) == BASELINE_SHA || error("Wrong baseline")
    for root in (baseline, CURRENT)
        isempty(readchomp(`git -C $root status --porcelain -- src ext`)) ||
            error("Dirty source in $root")
    end
    packages(root) = TOML.parsefile(joinpath(root, "Manifest.toml"))["deps"]
    older, newer = packages(baseline), packages(CURRENT)
    for (name, entries) in newer
        # The entry of this package itself lists its dependencies.
        name == "HybridPlasmaPIC" && continue
        get(older, name, nothing) == entries || error("$name differs between checkouts")
    end
    println((; dropped = sort!(collect(setdiff(keys(older), keys(newer))))))
    return nothing
end

function campaign(precision, baseline)
    precision in ("Float32", "Float64") || error("Unknown precision $precision")
    check_sources(baseline)
    head = readchomp(`git -C $CURRENT rev-parse HEAD`)
    println((; julia = VERSION, cpu = Sys.CPU_NAME, kernel = readchomp(`uname -r`)))
    println((; head, baseline = BASELINE_SHA, rounds = ROUNDS, collision_seed = "Xoshiro(12)"))
    rusage_probe()
    listing = split(julia(CURRENT, "--profiles"), '\n')
    labels = split(only(filter(startswith("PROFILES "), listing)))[2:end]
    length(labels) == 9 && allunique(labels) || error("Incomplete collision matrix")
    # Discard one process per checkout so that cache loading is settled.
    for root in (baseline, CURRENT)
        observe(root, precision, first(labels), first(POLICIES))
    end
    failures = String[]
    for label in labels
        states = String[]
        for policy in POLICIES
            result = compare(precision, label, policy, baseline)
            if !result.ok
                push!(failures, "$label $policy memory")
                explain(precision, label, policy, baseline)
                result.regressed && settled_growth(precision, label, policy, baseline)
            end
            append!(states, getproperty.(result.before, :state), getproperty.(result.after, :state))
            label == CONTROL || continue
            doubled = [observe(baseline, precision, label, policy, 2).growth for _ = 1:ROUNDS]
            detected = separated(getproperty.(result.before, :growth), doubled)
            println((; control = "second live copy", precision, label, policy, doubled, detected))
            detected || push!(failures, "$label $policy control")
        end
        allequal(states) || push!(failures, "$label seeded state")
        println((; precision, label, processes = length(states), equal_states = allequal(states)))
        flush(stdout)
    end
    isempty(failures) || error("M013 peak memory failures: $failures")
    return nothing
end

if length(ARGS) == 6 && ARGS[1] == "--child"
    child(ARGS[2], ARGS[3], ARGS[4], parse(Int, ARGS[5]), parse(Bool, ARGS[6]))
elseif ARGS == ["--profiles"]
    names = (CollisionResourceObservation.HOMOGENEOUS..., CollisionResourceObservation.LOCAL...)
    println("PROFILES ", join(names, ' '))
elseif length(ARGS) == 2
    campaign(ARGS[1], realpath(ARGS[2]))
else
    error("usage: collision_peak_memory.jl Float32|Float64 BASELINE")
end
