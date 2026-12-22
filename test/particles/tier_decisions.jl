# Which tier decides about a guarded kick for each class of input, which populations the batch
# certificates admit, and what both cost. This file only prints numbers.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const SECOND = isdefined(H, :_boris_accuracy_scalar)
const BATCH = isdefined(H, :_boris_rel_batch_admission)

function decide(v, E, B, factor, dt)
    a, qm = (v..., E..., B...), factor.qm
    out, parts = H._boris_kick_parts(a..., qm, dt)
    if H._boris_kick_in_range(out, parts, v..., qm, dt)
        H._boris_first_order_accurate(v, E, B, factor, dt) && return 1
        if SECOND
            nodes = last(H._boris_kick_parts(a..., qm, dt, Val(true)))
            H._boris_accuracy_scalar(out, parts, nodes, v, E, B, factor, dt) && return 2
        end
        H._boris_kick_dd(out, parts, a..., factor, dt) && return 3
    end
    return 4
end

function decide_fast(v, E, B, factor, dt::T, c) where {T}
    a, qm = (v..., E..., B...), factor.qm
    options = hasmethod(H._boris_rel_parts, NTuple{12,T}) ? () : (Val(true), Val(true))
    out, parts, u, c2, gap, gamma = H._boris_rel_parts(a..., qm, dt, c, options...)
    if H._euler_factor_in_range(factor, T) && H._boris_rel_in_range(out, parts, u, qm, dt, c2, gap)
        H._boris_rel_first_order_accurate(gamma, v, E, B, factor, dt, c) && return 1
        SECOND && H._boris_rel_accuracy_native(out, gamma, v, E, B, factor, dt, c) && return 2
    end
    return last(H._boris_rel_dd_attempt(out, v, E, B, factor, dt, c)) ? 3 : 4
end

# Particles with normal random components. `kick` and `angle` are the sizes of q E dt/2m and
# q B dt/2m, all speeds and kicks are given in `unit`, and a zero in a mask removes a component.
function particles(::Type{T}, N; q = 1.1, m = 1.3, dt = 1.0, speed = 1, kick = 0.05, angle = 0.1,
    unit = 1.0, velocity = (1, 1, 1), electric = (1, 1, 1), magnetic = (1, 1, 1)) where {T}
    rng, h = Xoshiro(1), iszero(q * dt) ? 1.0 : q / m * dt / 2
    draw(size, mask) = NTuple{3,T}[Tuple(T.(size .* mask .* randn(rng, 3))) for _ = 1:N]
    factor = H._BorisSpeciesFactors(T(q), T(m), T(q) / T(m))
    return draw(speed * unit, velocity), draw(kick * unit / h, electric), draw(angle / h, magnetic),
    factor, T(dt)
end

tiny(::Type{T}) where {T} = Float64(floatmin(T))
floor_of(::Type{T}) where {T} = tiny(T) / eps(T)
classes(::Type{T}) where {T} = (
    "ordinary" => (;),
    "ordinary, exact quotient" => (; q = -1.0, m = 1.0),
    "weak fields" => (; kick = 0.001, angle = 0.001),
    "turn by more than 90 degrees" => (; kick = 1, angle = 3),
    "no charge" => (; q = 0.0),
    "no charge, at rest" => (; q = 0.0, speed = 0),
    "no time step" => (; dt = 0.0),
    "no fields" => (; kick = 0, angle = 0),
    "no magnetic field" => (; angle = 0),
    "no electric field" => (; kick = 0),
    "motion and fields of the 1-D model" => (; electric = (1, 1, 0), magnetic = (0, 0, 1)),
    "motion in the plane" => (; velocity = (1, 1, 0), electric = (1, 1, 0), magnetic = (0, 0, 1)),
    "motion along x" => (; velocity = (1, 0, 0), electric = (1, 0, 0), magnetic = (0, 0, 0)),
    "at rest" => (; speed = 0),
    "at rest without an electric field" => (; speed = 0, kick = 0),
    "charge below the limit" => (; q = 1.1 * floor_of(T) / 16, m = 1.0),
    "speeds below the limit" => (; unit = floor_of(T) / 16),
    "speeds above the limit" => (; unit = Float64(floatmax(T)) / 128),
)

function run!(out, kick::F, V, E, B, rest...) where {F}
    for i in eachindex(out, V, E, B)
        out[i] = kick(V[i]..., E[i]..., B[i]..., rest...)
    end
    return out
end
bytes(f::F, a::Vararg{Any,N}) where {F,N} = (f(a...); @allocated f(a...))
nanoseconds(f, N) = (f(); round(minimum(@elapsed(f()) for _ = 1:5) / N * 1e9; digits = 1))
counts(tiers) = join([count(==(k), tiers) for k = 1:4], '/')

@testset "Deciding tiers" begin
    N = 1000
    guarded(a...) = H._kick_eval(Val(true), a...)
    for T in (Float16, Float32, Float64), (name, options) in classes(T)
        V, E, B, factor, dt = particles(T, N; options...)
        out = similar(V)
        time = nanoseconds(() -> run!(out, guarded, V, E, B, factor, dt), N)
        tiers = map((v, e, b) -> decide(v, e, b, factor, dt), V, E, B)
        print("[tier] $T | $name | ", counts(tiers), " | $time ns")
        unit = get(options, :unit, 1.0)
        for (speed, c) in ((0.1, 10), (0.4, 2.5), (0.95, 1))
            C = T(c * unit)
            isfinite(C) || continue
            # Rescale each velocity to the given fraction of the speed of light.
            fast = map(V) do v
                size = sqrt(sum(abs2, Float64.(v) ./ C))
                return iszero(size) ? v : T.(v .* (speed / size))
            end
            time = nanoseconds(() -> run!(out, H._boris_rel, fast, E, B, factor, dt, C), N)
            tiers = map((v, e, b) -> decide_fast(v, e, b, factor, dt, C), fast, E, B)
            print(" | ", speed, "c ", counts(tiers), " $time ns")
        end
        println()
    end
end

@testset "Admitted populations" begin
    rng = Xoshiro(2)
    uniform(::Type{T}, size) where {T} = Tuple(T.(size .* randn(rng, 3)))
    fields = (
        "none" => (0, 0),
        "E" => (0.05, 0),
        "B" => (0, 0.1),
        "E and B" => (0.05, 0.1),
        "weak E and B" => (1e-4, 1e-4),
        "vanishing E and B" => (1e-20, 1e-20),
    )
    motions = (("at rest", 0, 0), ("one velocity", 0, 1), ("thermal", 1, 0))
    for T in (Float32, Float64), N in (1, 10, 1000)
        for (motion, thermal, drift) in motions, (name, (kick, angle)) in fields
            dt, c, factor = T(1), T(10), H._BorisSpeciesFactors(T(-1), T(1), T(-1))
            h, admitted = factor.qm * dt / 2, zeros(Int, 4)
            for _ = 1:200
                E, B, u = uniform(T, 2kick), uniform(T, 2angle), uniform(T, drift)
                v = ntuple(d -> T.(u[d] .+ thermal .* randn(rng, N)), 3)
                scales = H._boris_batch_scales(v, E, B, h, 1:N)
                admitted[1] += first(H._boris_batch_admission(h, factor, dt, scales...))
                half = H._euler_batch_scales(v, E, B, h, 1:N, T)
                admitted[2] += H._euler_batch_certificate(dt / 2, factor, h, half...)
                BATCH || continue
                admitted[3] += H._boris_rel_batch_admission(h, factor, dt, c, scales...)
                fast = H._euler_batch_scales(v, E, B, (dt / 2, factor.qm), 1:N, T)
                admitted[4] += H._rel_prime_batch_certificate(dt / 2, factor, c, fast...)
            end
            println("[batch] $T | $N particles | $motion | $name | ", join(admitted, " | "))
        end
    end
end

@testset "Speeds that the relativistic batch certificate admits" begin
    # All bounds grow with the speeds and the fields, and the tolerance only with the binade of
    # the slowest particle. So a power of two for the slowest one and vanishing fields are the
    # best case.
    cases = (("none", 0, 0), ("E", 1, 0), ("B", 0, 1), ("both", 1, 1))
    for T in (Float32, Float64), (name, e, b) in cases
        factor, small = H._BorisSpeciesFactors(T(-1), T(1), T(-1)), T(1e-30)
        h, dt = T(-1 / 2), T(1)
        scales(ratio) = (T(ratio), e * small, b * small, T(1))
        a, c = (h, factor, dt), T(2)^20
        fast(ratio) = BATCH && H._boris_rel_batch_admission(a..., c, scales(ratio)...)
        plain(ratio) = first(H._boris_batch_admission(a..., scales(ratio)...))
        for (kind, admitted) in (("relativistic", fast), ("not relativistic", plain))
            ratios = filter(admitted, 1:0.001:20)
            println("[ratio] $T | $name | $kind | ", isempty(ratios) ? "never" : maximum(ratios))
        end
        BATCH || continue
        slow(k) = (exp2(T(-k)), T(0), T(0), exp2(T(-k)))
        speeds = filter(k -> H._rel_prime_batch_certificate(-h, factor, dt, slow(k)...), 0:60)
        println("[ratio] $T | largest speed for priming over c: 2^-", minimum(speeds))
    end
end

@testset "Compilation of the entry points" begin
    seconds(f, types...) =
        round(@elapsed(precompile(f, types) || error("no method of $f for $types")); digits = 2)
    for T in (Float64, Float32)
        ps = ParticleSet{1,T}(1; q = 1, m = 1)
        P, A, V, F = typeof(ps), typeof(ps.v), NTuple{3,T}, H._BorisSpeciesFactors{T}
        print("[compile] $T push_uniform! ", seconds(push_uniform!, P, V, V, T))
        print(" push_gathered! ", seconds(push_gathered!, P, A, A, T))
        print(" relativistic push ", seconds(H._push_empic_velocities!, P, A, A, T, Bool, T))
        println(" priming ", seconds(H._prime_leapfrog!, A, A, A, F, T, Int, Bool, T))
    end
end

@testset "Run time of the entry points" begin
    N = 100_000
    for T in (Float64, Float32)
        rng, ps = Xoshiro(3), ParticleSet{1,T}(N; q = -1, m = 1)
        E, B = ntuple(_ -> T.(0.1 .* randn(rng, N)), 3), ntuple(_ -> T.(0.2 .* randn(rng, N)), 3)
        thermal, rest = ntuple(_ -> T.(randn(rng, N)), 3), ntuple(_ -> zeros(T, N), 3)
        beam = map(x -> fill(T(x), N), (4, 1, 0))
        function time(f, start = thermal)
            f()
            seconds = minimum(1:5) do _
                foreach(copyto!, ps.v, start)
                return @elapsed f()
            end
            return round(seconds / N * 1e9; digits = 1)
        end
        push(rel, E = E, B = B) = H._push_empic_velocities!(ps, E, B, T(1), rel, T(20))
        print("[push] $T gathered ", time(() -> push_gathered!(ps, E, B, T(1))))
        println(" EMPIC ", time(() -> push(false)), " relativistic ", time(() -> push(true)))
        factor = H._BorisSpeciesFactors(T(-1), T(1), T(-1))
        prime() = H._prime_leapfrog!(ps.v, E, B, factor, T(1 / 2), N, true, T(20))
        print("[start] $T relativistic push at rest without E ", time(() -> push(true, rest), rest))
        print(" beam in free flight ", time(() -> push(true, rest, rest), beam))
        print(" thermal in free flight ", time(() -> push(true, rest, rest)))
        println(" priming at rest ", time(prime, rest), " thermal ", time(prime))
    end
end

@testset "The check of particles near the speed of light" begin
    N = 1000
    for T in (Float32, Float64), k in (2, 6, 12)
        c, gap = T(1.5), exp2(k - precision(T))
        v, weak = T.(c .* (0.6, -0.48, 0.64) .* (1 - gap)), T.((0.01, 0.02, 0.01))
        dt, V, E = T(0.01), fill(v, N), map(x -> fill(x, N), weak)
        ps = ParticleSet{1,T}(N; q = 1, m = 1)
        foreach(fill!, ps.v, v)
        supported(v) = H._subluminal_velocity_supported(v, c, sum(abs2, v ./ c))
        function kick() # Each kick starts from the same velocities.
            foreach(fill!, ps.v, v)
            return H._push_empic_velocities!(ps, E, E, dt, true, c)
        end
        for (name, f) in (
            "check" => () -> count(supported, V),
            "drag" => () -> apply_radiation_reaction!(ps, weak, weak, dt; K = floatmin(T), c),
            "kick" => kick,
        )
            print("[light] $T 1 - |v|/c = 2^", k - precision(T), " $name ")
            println(nanoseconds(f, N), " ns ", bytes(f) / N, " bytes")
        end
    end
end

@testset "Bytes per call for particles near the speed of light" begin
    for T in (Float32, Float64)
        v, c, ball = T.((0.9, 0.3, 0.1)), one(T), ((1.1, 0.0), 0.0)
        z, factor = T.((0.1, 0.2, 0.3)), H._BorisSpeciesFactors(T(1), T(1), T(1))
        print("[bytes] $T expansion ", bytes(H._eft_sum_dd, Tuple(randn(Xoshiro(4), 8))))
        print(" gap ", bytes(H._lorentz_gap_words, v, c))
        print(" words ", bytes(H._lorentz_factor_words, v, c))
        print(" factor ", bytes(H._conditioned_lorentz_factor, v, c, sum(abs2, v)))
        print(" add ", bytes(H._rel_prime_ball_add, ball, ball))
        print(" mul ", bytes(H._rel_prime_ball_mul, ball, ball))
        print(" div ", bytes(H._rel_prime_ball_div, ball, ball))
        print(" sqrt ", bytes(H._rel_prime_ball_sqrt, ball))
        print(" fast kick ", bytes(H._boris_rel, v..., z..., z..., factor, one(T), c))
        print(" its replay ", bytes(H._boris_rel_dd_attempt, v, v, z, z, factor, one(T), c))
        light = (0x1.3d02c0ac5fea5p-1, 0x1.920e11341ab6dp-1, 0x1.a3129120b830ep-27)
        constants = H._radiation_constants(Float64, 0x1p-105, 1.0, 1.0)
        plan = H._radiation_plan(constants, (0.1, 0.2, 0.3), (0.0, 0.0, 1.0))
        print(" radiation ", bytes(H._radiation_scaled_factor, light, plan.scaled))
        println(" ordinary ", bytes(H._radiation_scaled_factor, (0.5, 0.1, 0.2), plan.scaled))
    end
end
