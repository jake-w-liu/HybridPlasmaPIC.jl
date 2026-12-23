# ENERGY-004. Instantiate the current project, then use a separate Git checkout
# of the parent of the complete-budget repair. Run on 64-bit Linux.
# julia --startup-file=no --threads=1 --project=. benchmark/energy_budget.jl BASELINE [MODE]
using FFTW, Profile, Statistics

const BASELINE_SHA = "af1cff8bd34cf3ca29ffbf2006bd0feb864c060c"
1 <= length(ARGS) <= 2 || error("Expected a baseline checkout and an optional profile mode")
const BASELINE = realpath(ARGS[1])
const CURRENT = realpath(joinpath(@__DIR__, ".."))
# Packages that only older revisions load come from the environment that shared_environment.jl
# prepares in the baseline.
push!(LOAD_PATH, BASELINE)
BASELINE != CURRENT || error("Expected a separate baseline checkout")
readchomp(`git -C $BASELINE rev-parse HEAD`) == BASELINE_SHA || error("Wrong baseline commit")
run(`git -C $BASELINE diff --exit-code --quiet HEAD -- src`)
run(`git -C $CURRENT diff --exit-code --quiet HEAD -- src`)
Sys.islinux() && sizeof(Clong) == 8 || error("Thread timing requires 64-bit Linux")
Threads.nthreads() == 1 || error("Run with --threads=1")
FFTW.set_num_threads(1)

# Share the Julia process and dependencies, with separate methods and types.
module Before
include(joinpath(Main.BASELINE, "src", "HybridPlasmaPIC.jl"))
end
module After
include(joinpath(Main.CURRENT, "src", "HybridPlasmaPIC.jl"))
end

# Retain the original small, ordinary, mixed, field and particle inventories.
# Each pair selects the electron closure and squared electron inertial length.
const SMALL = ((:iso, 0), (:polyone, 0), (:polyhalf, 0), (:evolving, 0), (:cgl, 0))
const MIXED = ((:iso, 0.25), (:polyone, 0.25), (:cgl, 0.25))
const ORDINARY = (SMALL..., (:iso, 0.25), (:polyone, 0.25), (:polyhalf, 0.25), (:cgl, 0.25))
const ALL_CASES = (ORDINARY..., (:isozero, 0), (:poly2, 0))
const SIGNED = ((:negative_log, 0), (:negative_power, 0), (:signed_cgl, 0), (:negative_ions, 0))
const DENSITIES = (:unit, :near, :general)
# Dimensions, side lengths, densities, particle counts, weight signs, cases and totals.
const MODES = Dict(
    "small" => ((1,), (4, 8), DENSITIES, (0,), (1,), SMALL, 60),
    "ordinary" => (1:3, (4, 8), DENSITIES, (0,), (1,), ORDINARY, 324),
    "mixed" => (1:3, (8,), DENSITIES, (0,), (1,), MIXED, 54),
    "large-field" => ((3,), (32, 80, 128), (:unit, :general), (0,), (1,), ALL_CASES, 132),
    "large-particle" =>
        ((1,), (8,), (:general,), (1_100_000, 2_100_000), (-1, 1), ALL_CASES, 88),
    "signed-field" => ((3,), (80, 128), (:unit,), (0,), (1,), SIGNED, 16),
)

function electron_closure(h, C, kind)
    kind === :iso && return h.IsothermalElectrons(C(0.75))
    kind in (:isozero, :negative_ions) && return h.IsothermalElectrons(zero(C))
    kind === :polyone && return h.PolytropicElectrons(C(0.75), one(C), one(C))
    # The historical polyhalf label denotes γ - 1 = 1/2.
    kind === :polyhalf && return h.PolytropicElectrons(C(0.75), one(C), C(1.5))
    kind === :poly2 && return h.PolytropicElectrons(C(0.75), one(C), C(2))
    kind === :evolving && return h.EvolvingElectrons(C(2))
    kind === :cgl && return h.CGLElectrons{C}(C(0.75), C(0.25))
    # The signed arithmetic probes intentionally include nonphysical coefficients.
    kind === :negative_log && return h.IsothermalElectrons{C}(-one(C))
    kind === :negative_power && return h.PolytropicElectrons(C(0.75), one(C), C(0.5))
    kind === :signed_cgl && return h.CGLElectrons{C}(-one(C), C(0.25))
    error("Unknown closure $kind")
end

function population(h, D, T, count, weight)
    ps = h.ParticleSet{D,T}(count)
    fill!(ps.weight, T(weight))
    fill!(ps.v[1], T(0.5))
    return ps
end

function state(h, ps, B, n, g, kind, de2, mixed)
    T = eltype(n)
    C = mixed ? (T === Float32 ? Float64 : Float32) : T
    closure = electron_closure(h, C, kind)
    if kind === :negative_ions
        ps = population(h, ndims(n), T, 1, -4length(n))
        ps.v[1][1] = one(T)
    end
    pe = kind === :evolving ? copy(n) : nothing
    return (; budget = h.energy_budget, ps, B, n, closure, g, de2 = T(de2), pe)
end

function fixtures(mode, controls)
    dimensions, sides, densities, counts, weights, cases, expected = MODES[mode]
    side_filter = get(ENV, "ENERGY_SIDE", "all")
    if mode == "large-field" && side_filter != "all"
        selected = parse(Int, side_filter)
        selected in sides || error("Unknown large-field side $selected")
        expected = div(expected, length(sides))
        sides = (selected,)
    end
    rows = Tuple[]
    h, k = Before.HybridPlasmaPIC, After.HybridPlasmaPIC
    for T in (Float32, Float64), D in dimensions, side in sides, density in densities
        g = h.FourierGrid(ntuple(_ -> side, D), ntuple(_ -> T(side), D))
        n = ones(T, g.n)
        B = ntuple(_ -> zeros(T, g.n), 3)
        for i in eachindex(n)
            if density === :near
                n[i] += isodd(i) ? T(1 / 1024) : -T(1 / 1024)
            elseif density === :general
                n[i] = isodd(i) ? T(0.75) : T(1.25)
            end
            B[3][i] = one(T) + T(0.125) * T(cos(2π * (i - 1) / side))
        end
        mode == "signed-field" && fill!(B[3], one(T))
        mixed = mode == "mixed"
        for count in counts, weight in weights
            ps = population(h, D, T, count, weight)
            qs = controls ? ps : population(k, D, T, count, weight)
            for (kind, de2) in cases
                field = kind === :negative_log ? fill(T(2), g.n) : n
                old = state(h, ps, B, field, g, kind, de2, mixed)
                new = controls ? old : state(k, qs, B, field, g, kind, de2, mixed)
                name = (; T, D, side, density, kind, de2, count, weight)
                push!(rows, (name, old, new))
            end
        end
    end
    length(rows) == expected || error("Incomplete $mode matrix")
    return rows
end

# Linux UAPI linux/time.h defines CLOCK_THREAD_CPUTIME_ID as 3 and the LP64
# timespec layout as seconds and nanoseconds, each occupying a signed long.
const THREAD_CLOCK = Cint(3)
const Timespec = NTuple{2,Clong}
function thread_seconds()
    t = Ref{Timespec}()
    status = ccall(:clock_gettime, Cint, (Cint, Ref{Timespec}), THREAD_CLOCK, t)
    Base.systemerror("clock_gettime", status != 0)
    sec, ns = t[]
    return sec + ns * 1e-9
end

@noinline function call_budget(s)
    return s.budget(s.ps, s.B, s.n, s.closure, s.g; de2 = s.de2, pe = s.pe)
end

function batch(s, count)
    for _ = 2:count
        Base.donotdelete(call_budget(s))
    end
    return call_budget(s)
end

function measure(s, count)
    id = Threads.threadid()
    start = thread_seconds()
    t = @timed batch(s, count)
    cpu = thread_seconds() - start
    Threads.threadid() == id || error("Thread changed during a sample")
    return (
        value = t.value,
        seconds = t.time,
        cpu = cpu,
        bytes = t.bytes,
        allocations = Base.gc_alloc_count(t.gcstats),
        gc = t.gctime,
        compile = t.compile_time,
        recompile = t.recompile_time,
    )
end

# Use five warmed 50 ms CPU samples to size the batch. Only wall time enters
# the two latency gates. No measured pairs are dropped, including GC pauses.
const PAIRS = 48
const MIN_CPU_SECONDS = 0.05
const LIMIT = 1.5
function calibrate(old)
    count = 1
    while true
        trials = [measure(old, count) for _ = 1:5]
        cpu = [t.cpu for t in trials]
        wall = [t.seconds for t in trials]
        println((; calibration = count, cpu, wall))
        minimum(cpu) >= MIN_CPU_SECONDS && return count
        count = Base.checked_mul(count, 2)
    end
end

function compatible(a, b, expected)
    same_value = a.value === expected && b.value === expected
    same_cost = a.bytes == b.bytes && a.allocations == b.allocations
    warmed = iszero(a.compile + a.recompile + b.compile + b.recompile)
    return same_value && same_cost && warmed
end

# Catch a new allocation before running the long paired timing controls.
# Retain its exact source frames so a failed run can be diagnosed directly.
function allocation_check(old, new)
    measure(old, 1)
    measure(new, 1)
    a, b = measure(old, 1), measure(new, 1)
    compatible(a, b, a.value) && return true
    println((; before = a, after = b))
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 1.0 Base.donotdelete(call_budget(new))
    for allocation in Iterators.take(Profile.Allocs.fetch().allocs, 12)
        println(allocation)
        for frame in allocation.stacktrace
            occursin("/src/", String(frame.file)) && println("  ", frame)
        end
    end
    return false
end

# The Julia allocation profiler records the requested buffer size. In
# contrast, @timed includes allocator padding in the charged byte count.
# Capture both independently, outside the paired timing measurements.
function requested_sizes(s)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 1.0 Base.donotdelete(call_budget(s))
    return sort!([event.size for event in Profile.Allocs.fetch().allocs])
end

function compare(profile, old, new, phase)
    println((; phase, profile))
    flush(stdout)
    multiplier = phase === :doubled ? 2 : 1
    measure(old, 1)
    measure(new, multiplier)
    baseline = measure(old, 1)
    current = measure(new, multiplier)
    expected = baseline.value
    ok = all(isfinite, expected) && compatible(baseline, current, expected)
    phase === :doubled && (ok &= iszero(baseline.bytes) && iszero(current.bytes))
    count = calibrate(old)
    other = Base.checked_mul(count, multiplier)
    batch(new, other)
    samples = map(1:PAIRS) do pair
        if isodd(pair)
            a = measure(old, count)
            b = measure(new, other)
        else
            b = measure(new, other)
            a = measure(old, count)
        end
        return (a, b)
    end
    for (pair, (a, b)) in enumerate(samples)
        println((; pair, before = a, after = b))
        ok &= compatible(a, b, expected) && min(a.seconds, b.seconds) > 0
    end
    before = [a.seconds for (a, _) in samples]
    after = [b.seconds for (_, b) in samples]
    paired = median(after ./ before)
    ratio = median(after) / median(before)
    if phase === :doubled
        ok &= paired > LIMIT && ratio > LIMIT
    else
        ok &= paired <= LIMIT && ratio <= LIMIT
        if phase === :identical
            ok &= paired >= inv(LIMIT) && ratio >= inv(LIMIT)
        end
    end
    if profile.side >= 32 && profile.de2 > 0
        before_sizes = requested_sizes(old)
        after_sizes = requested_sizes(new)
        println((; profile, before_sizes, after_sizes))
        ok &= before_sizes == after_sizes
    end
    println((; phase, profile, count, other, baseline, current, paired, ratio, ok))
    flush(stdout)
    return ok
end

function run_matrix(mode, controls)
    rows = fixtures(mode, controls)
    phase = controls ? :identical : :candidate
    failures = Tuple[]
    # Retain grids and FFTW plans throughout the matrix. Both sides execute
    # serially, so the shared spectral scratch is never in concurrent use.
    GC.@preserve rows begin
        GC.gc()
        for (profile, old, new) in rows
            compare(profile, old, new, phase) || push!(failures, (phase, profile))
        end
        if controls
            # Unit-density, four-cell iso and evolving fixtures in each precision.
            for index in (1, 4, 31, 34)
                profile, old, new = rows[index]
                compare(profile, old, new, :doubled) || push!(failures, (:doubled, profile))
            end
        end
    end
    isempty(failures) || error("ENERGY-004 $mode failures: $failures")
end

function main()
    mode = get(ARGS, 2, "small")
    haskey(MODES, mode) || error("Unknown mode $mode. Choose from $(keys(MODES))")
    head = readchomp(`git -C $CURRENT rev-parse HEAD`)
    fftw = Base.pkgversion(FFTW)
    spectral = Base.pkgversion(After.HybridPlasmaPIC.SpectralOperators)
    println((; julia = VERSION, fftw, spectral, head, baseline = BASELINE_SHA))
    mmap_threshold = get(ENV, "MALLOC_MMAP_THRESHOLD_", "default")
    println((; mmap_threshold, side = get(ENV, "ENERGY_SIDE", "all")))
    println((; mode, pairs = PAIRS, minimum_cpu = MIN_CPU_SECONDS, limit = LIMIT))
    if mode == "small"
        for (profile, old, new) in fixtures(mode, false)
            allocation_check(old, new) || error("ENERGY-004 value or resource change: $profile")
        end
    end
    run_matrix("small", true)
    run_matrix(mode, false)
end

main()
