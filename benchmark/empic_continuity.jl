# PIC-005. julia --threads=1 --project=. benchmark/empic_continuity.jl BASELINE WIDE
# Compare ordinary complete calls against the parent of the range repair.
# Measure exceptional calls separately against analytical Fourier solutions.
using FFTW

const BASELINE_SHA = "c4421325f3828a4d173ac05ba9c2d1816483f0d7"
const COMPARISON = get(ENV, "EMPIC_COMPARISON", "initial")
const WIDE_SHA = if COMPARISON == "plans"
    "16062804ad9ee9723a54fe8c601a231b6b1a3550"
elseif COMPARISON == "zero-modes"
    "e61cb75af0b2f9dd6c118a4abdf59a1b9d1d41f3"
elseif COMPARISON == "initial"
    "72b341d6575c802039bc73939cdf6c176ce19bb8"
else
    error("Unknown EMPIC comparison $COMPARISON")
end
length(ARGS) == 2 || error("Expected the original and fixed-point baseline checkout paths")
const BASELINE = realpath(ARGS[1])
const WIDE = realpath(ARGS[2])
const CURRENT = realpath(joinpath(@__DIR__, ".."))
# Packages that only older revisions load come from the environment that shared_environment.jl
# prepares in the baseline.
push!(LOAD_PATH, BASELINE)
const Q = Rational{BigInt}
allunique((BASELINE, WIDE, CURRENT)) || error("Expected separate checkouts")
readchomp(`git -C $BASELINE rev-parse HEAD`) == BASELINE_SHA || error("Wrong EMPIC baseline")
readchomp(`git -C $WIDE rev-parse HEAD`) == WIDE_SHA || error("Wrong fixed-point baseline")
for root in (BASELINE, WIDE, CURRENT)
    isempty(readchomp(`git -C $root status --porcelain -- src`)) || error("Dirty source in $root")
end
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

module Before
include(joinpath(Main.BASELINE, "src", "HybridPlasmaPIC.jl"))
end
module FixedPoint
include(joinpath(Main.WIDE, "src", "HybridPlasmaPIC.jl"))
end
module After
include(joinpath(Main.CURRENT, "src", "HybridPlasmaPIC.jl"))
end
const OLD = Before.HybridPlasmaPIC
const PRIOR = FixedPoint.HybridPlasmaPIC
const NEW = After.HybridPlasmaPIC

# Keep every FFTW plan alive until the last sample. The Julia compilation
# counters in @timed cover the entire process, including finalizers.
const GRIDS = Any[]

function observe(f::F, args::Vararg{Any,N}) where {F,N}
    t = @timed f(args...)
    iszero(t.compile_time + t.recompile_time) ||
        error("Compilation in $f: $(t.compile_time) s, recompile $(t.recompile_time) s")
    cost = (bytes = t.bytes, allocations = Base.gc_alloc_count(t.gcstats))
    return t.value, cost, t.time
end

function observe_exceptional(f::F, state, dt) where {F}
    # Use the same two warmups for both revisions. Drain earlier garbage
    # outside the measurement and never retry or discard a measured call.
    for pass = 1:2
        t = @timed f(state, dt)
        println((; operation = string(f), pass, t.compile_time, t.recompile_time))
        GC.gc()
    end
    return observe(f, state, dt)
end

function compare_ordinary(profile, before, after)
    f, a = before
    g, b = after
    f(a...)
    g(b...)
    # Compile the measurement wrappers before comparing the calls.
    observe(f, a...)
    observe(g, b...)
    for sample = 1:3
        if isodd(sample)
            x, old, t = observe(f, a...)
            y, new, u = observe(g, b...)
        else
            y, new, u = observe(g, b...)
            x, old, t = observe(f, a...)
        end
        println((; profile, sample, old, new, before_seconds = t, after_seconds = u))
        isequal(x, y) || error("Ordinary result changed for $profile")
        finite = x isa Number ? isfinite(x) : all(a -> all(isfinite, a), x)
        finite || error("Nonfinite ordinary result for $profile")
        old == new || error("Ordinary allocation changed for $profile")
    end
end

function ordinary_state(h, g, planar, T)
    model = planar ? h.EMPIC1D : h.EMPIC
    s = model(g, 0; n0 = zero(T))
    for i in eachindex(s.rho_n)
        s.rho_n[i] = T(mod(i, 7)) / 8
        s.rho_np1[i] = T(mod(i, 11)) / 16
        if !planar
            for d = 1:3
                s.Jraw[d][i] = T(mod(i + d, 13)) / 16
            end
        end
    end
    return s
end

function ordinary(T, D, planar)
    g = NEW.FourierGrid(ntuple(_ -> 12, D), ntuple(_ -> one(T), D))
    push!(GRIDS, g)
    a = ordinary_state(OLD, g, planar, T)
    b = ordinary_state(NEW, g, planar, T)
    dt = T(1 / 8)
    correction(h, s) =
        planar ? (h._esirkepov_Jx!, (s, zero(T), dt)) : (h._correct_current_continuity!, (s, dt))
    compare_ordinary((; T, D, planar, op = :current), correction(OLD, a), correction(NEW, b))
    compare_ordinary(
        (; T, D, planar, op = :residual),
        (OLD.charge_conservation_residual, (a, dt)),
        (NEW.charge_conservation_residual, (b, dt)),
    )
end

# A quarter-wave on each axis makes sine and cosine exactly representable.
# All active modes have k parallel to (1,1,1). Subtracting the mean of the
# three raw amplitudes is the entire transverse projection. The density
# changes by 2A cos and requires a longitudinal -2A sin/(3k) at dt = 1.
phase(I) = 1 + mod(sum(Tuple(I)) - 3, 4)
cosine(I) = (1, 0, -1, 0)[phase(I)]
sine(I) = (0, 1, 0, -1)[phase(I)]
function exceptional(T, side, kind)
    g = NEW.FourierGrid(ntuple(_ -> side, 3), ntuple(_ -> T(2π) * (side ÷ 4), 3))
    push!(GRIDS, g)
    s = NEW.EMPIC(g, 0; n0 = zero(T))
    dt = one(T)
    k = Q(g.kvec[1][1+side÷4])
    u = kind === :tiny ? 16 * floatmin(T) : floatmax(T) / 16
    A = kind === :density ? T(5 / 8) * floatmax(T) : zero(T)
    v = iszero(A) ? prevfloat(u) : u / 2
    for I in CartesianIndices(s.rho_n)
        s.rho_n[I] = -A * cosine(I)
        s.rho_np1[I] = A * cosine(I)
        s.Jraw[1][I] = nextfloat(u) * cosine(I)
        s.Jraw[2][I] = s.Jraw[3][I] = u * cosine(I)
        s.J[1][I] = u * sine(I)
        s.J[2][I] = -v * sine(I)
        s.J[3][I] = zero(T)
    end
    source = (copy(s.rho_n), copy(s.rho_np1), map(copy, s.Jraw))
    original = map(copy, s.J)
    previous = PRIOR.EMPIC(g, 0; n0 = zero(T))
    copyto!(previous.rho_n, s.rho_n)
    copyto!(previous.rho_np1, s.rho_np1)
    foreach(copyto!, previous.J, s.J)
    foreach(copyto!, previous.Jraw, s.Jraw)
    old_residual = PRIOR.charge_conservation_residual
    old_correct = PRIOR._correct_current_continuity!
    prior_value, prior_rcost, prior_rtime = observe_exceptional(old_residual, previous, dt)
    prior_output, prior_cost, prior_time = observe_exceptional(old_correct, previous, dt)
    residual = NEW.charge_conservation_residual
    correct = NEW._correct_current_continuity!
    observed, rcost, rtime = observe_exceptional(residual, s, dt)
    s.J == original || error("Diagnostic changed the current")
    scale = 2 * Q(A)
    expected = (scale + k * (Q(u) - Q(v))) / (iszero(scale) ? 1 : scale)
    tolerance(norm) = 64 * Q(eps(T)) * norm + Q(nextfloat(zero(T))) / 2
    abs(Q(observed) - expected) <= tolerance(expected) || error("Incorrect divergence residual")
    output, cost, seconds = observe_exceptional(correct, s, dt)
    println((; T, side, kind, prior_rcost, prior_rtime, prior_cost, prior_time))
    isequal(observed, prior_value) && isequal(output, prior_output) ||
        error("Fixed-point output changed")
    for (before, after) in ((prior_rcost, rcost), (prior_cost, cost))
        after.bytes < before.bytes && after.allocations < before.allocations ||
            error("Expected fewer allocated bytes and objects: $before vs $after")
    end
    source == (s.rho_n, s.rho_np1, s.Jraw) || error("Physical input changed")
    transverse = (Q(nextfloat(u)) - Q(u)) / 3
    longitudinal = scale / (3k)
    bound = tolerance(max(2transverse, longitudinal))
    for d = 1:3, I in CartesianIndices(s.rho_n)
        wave = (d == 1 ? 2 : -1) * transverse * cosine(I) - longitudinal * sine(I)
        abs(Q(output[d][I]) - wave) <= bound || error("Incorrect projected current at $d $I")
    end
    println((; T, side, kind, rcost, rtime, observed, cost, seconds, peak_rss = Sys.maxrss()))
    flush(stdout)
end

head = readchomp(`git -C $CURRENT rev-parse HEAD`)
println((; julia = VERSION, head, BASELINE_SHA, WIDE_SHA))
for T in (Float32, Float64)
    ordinary(T, 1, true)
    for D = 1:3
        ordinary(T, D, false)
    end
    for side in (8, 12, 16), kind in (:tiny, :large, :density)
        exceptional(T, side, kind)
    end
end
