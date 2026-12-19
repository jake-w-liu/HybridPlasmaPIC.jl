# Run each operation, precision and scale in a fresh process. Read peak
# RSS before doing the exact comparison so the oracle cannot set that peak.
length(ARGS) == 4 || error("Expected a checkout, precision, operation and amplitude")
const ROOT = realpath(ARGS[1])
const REVISION = readchomp(`git -C $ROOT rev-parse HEAD`)
isempty(readchomp(`git -C $ROOT status --porcelain -- src`)) || error("Dirty source in $ROOT")
Threads.nthreads() == 1 || error("Use one Julia thread")
include(joinpath(ROOT, "src", "HybridPlasmaPIC.jl"))
using .HybridPlasmaPIC: FourierGrid, EMPIC
using .HybridPlasmaPIC: charge_conservation_residual, _correct_current_continuity!
using FFTW
FFTW.set_num_threads(1)

const Q = Rational{BigInt}
cosine(j) = (1, 0, -1, 0)[1+mod(j, 4)]
sine(j) = (0, 1, 0, -1)[1+mod(j, 4)]
phases(i) = (i[1] + i[2] - 2, i[2] - i[3])

function fixture(T, n, a)
    g = FourierGrid(n, (T(2π), T(4π), T(16π)))
    s = EMPIC(g, 0; n0 = zero(T))
    for i in CartesianIndices(n)
        f, h = phases(i)
        # The two quarter waves have different |k|. Their density changes
        # can reinforce beyond floatmax or cancel exactly at a grid point.
        s.rho_np1[i] = a * (cosine(f) + cosine(h))
        s.rho_n[i] = -s.rho_np1[i]
        s.J[1][i], s.J[2][i], s.J[3][i] = -a * sine(f), zero(T), a * sine(h)
        # Each raw component is transverse to its own wave.
        s.Jraw[1][i] = (a / 4) * cosine(h)
        s.Jraw[2][i] = zero(T)
        s.Jraw[3][i] = (a / 4) * cosine(f)
    end
    return s
end

function check_result(s, a::T, residual) where {T}
    n = s.g.n
    x, y, z = ntuple(d -> Q(s.g.kvec[d][1+n[d]÷4]), 3)
    tolerance(norm) = 64 * Q(eps(T)) * norm + Q(nextfloat(zero(T))) / 2
    if residual !== nothing
        # The two cosines can take independent signs. The maximum density
        # change is 4a and div J = -a (kx cos f + kz cos h).
        target = (abs(2 - x) + abs(2 - z)) / 4
        difference = abs(Q(residual) - target)
        @assert difference <= tolerance(target)
        return Float64(difference / target)
    end
    # J = Jraw - 2a sum(k sin(phase) / |k|²), with k₂ = (0,y,-z).
    first_gain = 2 * Q(a) / (x^2 + y^2)
    second_gain = 2 * Q(a) / (y^2 + z^2)
    difference = scale = zero(Q)
    for i in CartesianIndices(n)
        f, h = phases(i)
        u, v = first_gain * sine(f), second_gain * sine(h)
        target = (Q(a) * cosine(h) / 4 - x * u, -y * (u + v), Q(a) * cosine(f) / 4 + z * v)
        for d = 1:3
            scale = max(scale, abs(target[d]))
            difference = max(difference, abs(Q(s.J[d][i]) - target[d]))
        end
    end
    @assert difference <= tolerance(scale)
    return Float64(difference / scale)
end

function measure(operation::F, T, a) where {F}
    n = (8, 12, 16)
    # Warm exactly the measured shape and branch before taking the high-water mark.
    rehearsal = fixture(T, n, a)
    operation(rehearsal, one(T))
    operation(rehearsal, one(T))
    state = fixture(T, n, a)
    source = (copy(state.rho_n), copy(state.rho_np1), map(copy, state.Jraw))
    original = map(copy, state.J)
    GC.gc()
    warm = Sys.maxrss()
    t = GC.@preserve rehearsal @timed operation(state, one(T))
    peak = Sys.maxrss()
    @assert peak >= warm > 0
    @assert iszero(t.compile_time + t.recompile_time)
    @assert source == (state.rho_n, state.rho_np1, state.Jraw)
    residual = if operation === charge_conservation_residual
        @assert original == state.J
        t.value
    else
        nothing
    end
    relative = check_result(state, a, residual)
    allocations = Base.gc_alloc_count(t.gcstats)
    cost = (; warm = Int(warm), peak = Int(peak), t.bytes, allocations, t.time)
    println((; REVISION, T, operation, n, a, cost..., relative))
end

function main(precision, task, amplitude)
    T = precision == "Float64" ? Float64 : precision == "Float32" ? Float32 : error(precision)
    task in ("residual", "correction") || error(task)
    op = task == "residual" ? charge_conservation_residual : _correct_current_continuity!
    amplitude in ("large", "tiny") || error(amplitude)
    a = amplitude == "large" ? T(3 / 8) * floatmax(T) : 16 * floatmin(T)
    measure(op, T, a)
end

main(ARGS[2], ARGS[3], ARGS[4])
