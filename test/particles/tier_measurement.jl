# Which certificate decides about a kick, and what each one costs. This file prints numbers.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
species(::Type{T}, q, m) where {T} = H._BorisSpeciesFactors(T(q), T(m), T(q) / T(m))

function draw(rng, ::Type{T}, kick, angle, speed = nothing, c = 3) where {T}
    q, m, dt = ntuple(_ -> T(exp2(2rand(rng) - 1)), 3)
    h = q / m * dt / 2
    vector(scale) = ntuple(_ -> T(scale * randn(rng)), 3)
    v = vector(1)
    if speed !== nothing
        v = T.(v .* (speed * c / sqrt(sum(abs2, v))))
    end
    return species(T, q, m), v, vector(kick / h), vector(angle / h), dt
end

function decide(factor, v::NTuple{3,T}, E, B, dt) where {T}
    a = (v..., E..., B...)
    out, parts, nodes = H._boris_kick_parts(a..., factor.qm, dt, Val(true))
    H._boris_kick_in_range(out, parts, v..., factor.qm, dt) || return 5
    H._boris_first_order_accurate(v, E, B, factor, dt) && return 1
    H._boris_accuracy_scalar(out, parts, nodes, v, E, B, factor, dt) && return 2
    H._boris_kick_dd(out, parts, a..., factor, dt) && return 3
    return 4
end

function decide(factor, v::NTuple{3,T}, E, B, dt, c) where {T}
    a = (v..., E..., B...)
    out, parts, u, c2, gap, gamma =
        H._boris_rel_parts(a..., factor.qm, dt, c, Val(true), Val(true))
    H._boris_rel_in_range(out, parts, u, factor.qm, dt, c2, gap) || return 5
    H._boris_rel_first_order_accurate(gamma, v, E, B, factor, dt, c) && return 1
    H._boris_rel_accuracy_native(out, gamma, v, E, B, factor, dt, c) && return 2
    last(H._boris_rel_dd_attempt(out, v, E, B, factor, dt, c)) && return 3
    return 4
end

tally(tiers) = join((count(==(k), tiers) for k = 1:5), " ")
@testset "Tiers" begin
    println("[tiers] columns: first order, enclosure, double-double, exact, out of range")
    for T in (Float32, Float64), angle in (0.01, 0.1, 0.3, 1, 3, 20), kick in (0.01, 1, 30)
        rng = Xoshiro(1)
        plain = [decide(draw(rng, T, kick, angle)...) for _ = 1:4000]
        fast = map(1:4000) do i
            speed = (0.05, 0.5, 0.99, 0.9999)[mod1(i, 4)]
            return decide(draw(rng, T, kick, angle, speed)..., T(3))
        end
        print("[tiers] $T angle $angle kick $kick: ", tally(plain))
        println(" relativistic: ", tally(fast))
    end
    # Thermal particles in uniform fields.
    strengths = ((0, 0), (0, 0.05), (0.01, 0.05), (1e-6, 1e-6))
    for T in (Float32, Float64), N in (1, 10, 1000), (kick, angle) in strengths
        rng, admitted, fast, back = Xoshiro(2), 0, 0, 0
        for _ = 1:200
            v = ntuple(_ -> T(0.01) .* randn(rng, T, N), 3)
            vector(scale) = ntuple(_ -> T(scale * randn(rng)), 3)
            E, B, factor = vector(0.02kick), vector(2angle), species(T, 1, 1)
            h, dt, c = T(1 / 2), one(T), one(T)
            scales = H._boris_batch_scales(v, E, B, h, 1:N)
            admitted += first(H._boris_batch_admission(h, factor, dt, scales...))
            fast += H._boris_rel_batch_admission(h, factor, dt, c, scales...)
            euler = H._euler_batch_scales(v, E, B, (h, one(T)), 1:N, T)
            back += H._rel_prime_batch_certificate(h, factor, c, euler...)
        end
        print("[batch] $T $N particles, kick $kick angle $angle: $admitted of 200,")
        println(" relativistic $fast, priming $back")
    end
end

function seconds(f, types...)
    found = false
    elapsed = @elapsed (found = precompile(f, types))
    return found ? round(elapsed; digits = 2) : error("no method of $f for $types")
end
function loops(::Type{T}, D) where {T}
    ps = ParticleSet{D,T}(1; q = 1, m = 1)
    P, V, F, A = typeof(ps), NTuple{3,T}, typeof(species(T, 1, 1)), typeof(ps.v)
    print("uniform ", seconds(H._uniform_kicks!, P, V, V, F, T, Val{true}))
    print(" gathered ", seconds(H._gathered_push!, P, A, A, F, T, Nothing, Val{true}))
    println(" relativistic ", seconds(H._empic_kicks!, P, A, A, F, T, T, Val{true}, Val{true}))
end
function run_times(label)
    for T in (Float32, Float64)
        N, rng = 100_000, Xoshiro(3)
        ps = ParticleSet{1,T}(N; q = 1, m = 1)
        foreach(v -> randn!(rng, v), ps.v)
        E, B = T.((0.01, 0.02, 0.03)), T.((0.1, 0.05, 0.02))
        factor, dt, h, c = species(T, 1, 1), one(T), T(1 / 2), T(3)
        Ep, Bp = map(x -> fill(x, N), E), map(x -> fill(x, N), B)
        nanoseconds(f) = round(minimum(@elapsed(f()) for _ = 1:20) / N * 1e9; digits = 1)
        kicks(guard) = () -> H._uniform_kicks!(ps, E, B, factor, dt, guard)
        fast(guard) = () -> H._empic_kicks!(ps, Ep, Bp, factor, dt, c, Val(true), guard)
        print("[time] $label $T native ", nanoseconds(kicks(Val(false))))
        print(" ns, guarded ", nanoseconds(kicks(Val(true))))
        foreach(v -> v .*= T(0.01), ps.v)
        print(" ns, relativistic native ", nanoseconds(fast(Val(false))))
        print(" ns, guarded ", nanoseconds(fast(Val(true))))
        scales() = H._boris_batch_scales(ps.v, Ep, Bp, h, 1:N)
        println(" ns, scales ", nanoseconds(scales), " ns")
    end
end

@testset "Compilation of each tier" begin
    for T in (Float32, Float64)
        V, F, nine = NTuple{3,T}, typeof(species(T, 1, 1)), ntuple(_ -> T, 9)
        table = (
            ("radii", H._boris_scalar_radii, (NTuple{48,T}, V, V, V, Float64, Bool)),
            ("first order", H._boris_first_order_accurate, (V, V, V, F, T)),
            ("double-double", H._boris_kick_dd, (V, NTuple{9,T}, nine..., F, T)),
            ("exact", H._boris_kick_repair, (V, nine..., F, T, Bool)),
            ("batch", H._boris_batch_admission, (T, F, T, T, T, T, T)),
            ("fast enclosure", H._boris_rel_accuracy_native, (V, T, V, V, V, F, T, T)),
            ("fast first order", H._boris_rel_first_order_accurate, (T, V, V, V, F, T, T)),
            ("fast double-double", H._boris_rel_dd_attempt, (V, V, V, V, F, T, T)),
            ("fast repair", H._boris_rel_repair, (V, nine..., F, T, T)),
            ("fast batch", H._boris_rel_batch_admission, (T, F, T, T, T, T, T, T)),
        )
        for (name, f, types) in table
            println("[compile] $T $name ", seconds(f, types...))
        end
        print("[compile] $T loops with every tier: ")
        loops(T, 1)
    end
    run_times("with every tier:")
end

@eval H begin
    @inline _boris_accuracy_scalar(
        out,
        parts,
        nodes::NTuple{48,T},
        v,
        E,
        B,
        factor,
        dt::T,
    ) where {T} = false
    @inline _boris_rel_accuracy_native(
        out,
        ginit::T,
        v,
        E,
        B,
        factor,
        dt::T,
        c::T,
    ) where {T} = false
end

@testset "Compilation without the enclosures" begin
    for T in (Float32, Float64)
        print("[compile] $T loops without the enclosures: ")
        loops(T, 1)
    end
    run_times("without the enclosures:")
end
