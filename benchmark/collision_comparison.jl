# M013, one Linux worker, two checkouts in the same instantiated environment.
# julia --startup-file=no --threads=1 --project=. benchmark/collision_comparison.jl BASELINE
using FFTW, Random, Statistics

const BASELINE_SHA = "143f28926f9b5af657e14da39eff2a1489f6a4c5"
length(ARGS) == 1 || error("Expected the baseline checkout path")
const BASELINE = realpath(only(ARGS))
const CURRENT = realpath(joinpath(@__DIR__, ".."))
# Packages that only older revisions load come from the environment that shared_environment.jl
# prepares in the baseline.
push!(LOAD_PATH, BASELINE)
BASELINE != CURRENT || error("Expected separate checkouts")
readchomp(`git -C $BASELINE rev-parse HEAD`) == BASELINE_SHA || error("Wrong collision baseline")
for root in (BASELINE, CURRENT)
    isempty(readchomp(`git -C $root status --porcelain -- src`)) || error("Dirty source in $root")
end
Sys.islinux() && sizeof(Clong) == 8 || error("Thread timing requires 64-bit Linux")
Threads.nthreads() == 1 || error("Run with --threads=1")
FFTW.set_num_threads(1)

module Before
include(joinpath(Main.BASELINE, "src", "HybridPlasmaPIC.jl"))
include("collisions.jl")
end
module After
include(joinpath(Main.CURRENT, "src", "HybridPlasmaPIC.jl"))
include("collisions.jl")
end
using .Before.CollisionResourceObservation: HOMOGENEOUS, LOCAL, SIZES
for tree in (Before, After)
    @assert tree.CollisionResourceObservation.HybridPlasmaPIC === tree.HybridPlasmaPIC
end
@assert Before.HybridPlasmaPIC.collide_coulomb! !== After.HybridPlasmaPIC.collide_coulomb!

const PAIRS = 30
const LIMIT = 1.5
const MIN_CPU_SECONDS = 0.05

# Linux LP64 CLOCK_THREAD_CPUTIME_ID = 3. Use CPU time only for batch sizing.
function thread_seconds()
    t = Ref{NTuple{2,Clong}}()
    status = ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2,Clong}}), 3, t)
    Base.systemerror("clock_gettime", status != 0)
    sec, ns = t[]
    return sec + ns * 1e-9
end

function batch(trials, count)
    for trial in trials, _ = 1:count
        trial.step()
    end
    return nothing
end

function sample(trials, count)
    id = Threads.threadid()
    start = thread_seconds()
    t = @timed batch(trials, count)
    cpu = thread_seconds() - start
    Threads.threadid() == id || error("Thread changed during a sample")
    return (;
        seconds = t.time,
        cpu,
        bytes = t.bytes,
        allocations = Base.gc_alloc_count(t.gcstats),
        gc = t.gctime,
        compile = t.compile_time + t.recompile_time,
    )
end

# Reset only the two mutable parts of a collision trajectory outside the timer.
# Each repetition sees the same random events, including any exact fallbacks.
function replay(trials, initial, count)
    for trial in trials
        for (ps, v) in zip(trial.species, initial.v)
            foreach(copyto!, ps.v, v)
        end
        copy!(trial.rng, initial.rng)
    end
    return sample(trials, count)
end

function calibrate(old, initial)
    count = 1
    while true
        cpu = [replay(old, initial, count).cpu for _ = 1:5]
        println((; calibration = count, cpu))
        minimum(cpu) >= MIN_CPU_SECONDS && return count
        count = Base.checked_mul(count, 2)
    end
end

function same_state(a, b)
    a.rng !== b.rng && a.rng == b.rng || return false
    length(a.species) == length(b.species) || return false
    for (p, q) in zip(a.species, b.species)
        p.v !== q.v && all(isfinite, Iterators.flatten(p.v)) || return false
        for field in (:v, :x, :weight, :id, :tag, :q, :m)
            isequal(getfield(p, field), getfield(q, field)) || return false
        end
    end
    return true
end

function compatible(old, new, a, b)
    return a.seconds > 0 &&
           b.seconds > 0 &&
           iszero(a.compile + b.compile) &&
           b.bytes == length(new) * a.bytes &&
           b.allocations == length(new) * a.allocations &&
           all(trial -> same_state(only(old), trial), new)
end

function compare(phase, profile, old, new)
    state = only(old)
    particles = sum(ps -> length(ps.weight), state.species)
    println((; phase, profile, particles))
    flush(stdout)
    all(t -> same_state(state, t), new) || error("Initial particle or RNG mismatch")
    initial = (; rng = copy(state.rng), v = [map(copy, ps.v) for ps in state.species])
    GC.gc()
    # Preserve the baseline's warmed seventh-call allocation gate. Longer
    # trajectories must also match all allocations on the corresponding path.
    sample(old, 6)
    sample(new, 6)
    a, b = sample(old, 1), sample(new, 1)
    ok = compatible(old, new, a, b) && (!profile.reuse || iszero(a.bytes))
    println((; seventh_call = (a, b), ok))
    count = calibrate(old, initial)
    replay(new, initial, count)
    samples = map(1:PAIRS) do pair
        if isodd(pair)
            before = replay(old, initial, count)
            after = replay(new, initial, count)
        else
            after = replay(new, initial, count)
            before = replay(old, initial, count)
        end
        return (; pair, before, after, match = compatible(old, new, before, after))
    end
    foreach(println, samples)
    baseline_times = [s.before.seconds for s in samples]
    measured_times = [s.after.seconds for s in samples]
    paired = median(measured_times ./ baseline_times)
    ratio = median(measured_times) / median(baseline_times)
    ok &= all(s -> s.match, samples)
    if phase === :doubled
        ok &= min(paired, ratio) > LIMIT
    else
        ok &= max(paired, ratio) <= LIMIT
        phase === :identical && (ok &= min(paired, ratio) >= inv(LIMIT))
    end
    println((; phase, profile, particles, count, paired, ratio, ok))
    flush(stdout)
    return ok
end

function fixture(tree, p)
    return tree.CollisionResourceObservation.workload(p.T, p.label, p.reuse, p.N)
end

function main()
    head = readchomp(`git -C $CURRENT rev-parse HEAD`)
    spectral = Base.pkgversion(After.HybridPlasmaPIC.SpectralOperators)
    println((; julia = VERSION, cpu = Sys.CPU_NAME, spectral, head, baseline = BASELINE_SHA))
    println((; pairs = PAIRS, minimum_cpu = MIN_CPU_SECONDS, limit = LIMIT))
    rows = NamedTuple[]
    for T in (Float32, Float64), reuse in (true, false)
        for N in SIZES, label in HOMOGENEOUS
            push!(rows, (; T, label, reuse, N))
        end
        for label in LOCAL
            push!(rows, (; T, label, reuse, N = nothing))
        end
    end
    # Two precisions and two storage policies for nine homogeneous and six local cases.
    length(rows) == 60 && allunique(rows) || error("Incomplete collision matrix")
    failures = Tuple[]
    doubled = 0
    for phase in (:identical, :doubled, :candidate), p in rows
        # Deliberately do two independent copies of the same seeded work.
        if phase === :doubled
            selected = p.label == "local-balanced" || (p.label == "Coulomb" && p.N == last(SIZES))
            p.reuse && selected || continue
            doubled += 1
        end
        tree = phase === :candidate ? After : Before
        old = (fixture(Before, p),)
        new = ntuple(_ -> fixture(tree, p), phase === :doubled ? 2 : 1)
        compare(phase, p, old, new) || push!(failures, (phase, p))
    end
    doubled == 4 || error("Incomplete doubled-work controls")
    isempty(failures) || error("M013 comparison failures: $failures")
end

main()
