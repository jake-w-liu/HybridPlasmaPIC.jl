# What the guarded kicks cost to compile and to run. This file prints numbers.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

function seconds(f, types...)
    found = false
    elapsed = @elapsed (found = precompile(f, types))
    return found ? round(elapsed; digits = 2) : error("no method of $f for $types")
end

@testset "Compilation" begin
    for T in (Float64, Float32)
        ps = ParticleSet{1,T}(1; q = 1, m = 1)
        P, A, V, nine = typeof(ps), typeof(ps.v), NTuple{3,T}, ntuple(_ -> T, 9)
        F, on, off = H._BorisSpeciesFactors{T}, Val{true}, Val{false}
        table = (
            ("kick double-double", H._boris_kick_dd, (V, NTuple{9,T}, nine..., F, T)),
            ("kick exact", H._boris_kick_repair, (V, nine..., F, T, Bool)),
            ("kick loop", H._uniform_kicks!, (P, V, V, F, T, on)),
            ("fast kick double-double", H._boris_rel_dd_attempt, (V, V, V, V, F, T, T)),
            ("fast kick replay", H._boris_rel_repair, (V, nine..., F, T, T)),
            ("fast kick enclosure", H._boris_rel_accuracy_native, (V, T, V, V, V, F, T, T)),
            ("fast kick loop", H._empic_kicks!, (P, A, A, F, T, T, on, on)),
            ("fast priming double-double", H._rel_prime_dd_attempt, (V, V, V, V, T, T, T)),
            ("fast priming replay", H._rel_prime_repair, (V, V, V, V, F, T, T, Bool)),
            ("fast priming loop", H._prime_leapfrog_loop!, (A, A, A, F, T, Int, T, on, on)),
            ("priming loop", H._prime_leapfrog_loop!, (A, A, A, F, T, Int, T, off, on)),
            ("radiation loop", H._radiation_reaction_ieee!, (P, V, V, T, T, T)),
        )
        for (name, f, types) in table
            println("[compile] $T $name ", seconds(f, types...))
        end
    end
end

@testset "Run time per particle" begin
    for T in (Float64, Float32), strength in (0.1, 3)
        N, speeds = 10_000, T.((0.3, 0.2, -0.1))
        ps = ParticleSet{1,T}(N; q = 1, m = 1)
        E, B = T.((0.01, 0.02, 0.03)), T.((2strength, strength, strength / 2))
        factor, dt, c = H._BorisSpeciesFactors(one(T), one(T), one(T)), one(T), T(3)
        Ep, Bp = map(x -> fill(x, N), E), map(x -> fill(x, N), B)
        function nanoseconds(f)
            for (v, speed) in zip(ps.v, speeds)
                v .= speed .* (1 .+ (1:N) ./ N)
            end
            return round(minimum(@elapsed(f()) for _ = 1:5) / N * 1e9; digits = 1)
        end
        kick() = H._uniform_kicks!(ps, E, B, factor, dt, Val(true))
        fast() = H._empic_kicks!(ps, Ep, Bp, factor, dt, c, Val(true), Val(true))
        print("[time] $T rotation vector $strength: kick ", nanoseconds(kick))
        println(" ns, fast kick ", nanoseconds(fast), " ns")
    end
end
