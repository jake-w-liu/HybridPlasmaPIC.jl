# Run from this directory under the old and new projects. Keep both logs.
using HybridPlasmaPIC, LinearAlgebra, Random
using HybridPlasmaPIC: _SpeciesFriction, _set_friction_species!, _mix_friction!, _carry_friction!
BLAS.set_num_threads(1)

function costs(T, mode)
    N = 32768
    vector() = ntuple(_ -> zeros(T, N), 3)
    charges = mode === :single ? [1] : mode in (:unequal, :adjacent) ? [1, 2] : [1, 3, 5]
    w = _SpeciesFriction{1,T}((N,); recoil = [vector() for _ in charges], coulomb = true)
    _set_friction_species!(w, [(q = T(q), m = T(q)) for q in charges])
    n = zeros(T, N)
    rng = Xoshiro(1234)
    for i in eachindex(n), s in eachindex(charges)
        d = mode === :sparse && i % 3 + 1 != s ? zero(T) : T(i % 7 + 1) * T(s)
        if mode in (:unequal, :adjacent)
            d = s == 1 ? one(T) : T(1 / 2) + 2eps(T)
        elseif mode === :random
            d = rand(rng, T) + s
        end
        n[i] += d
        w.density[s][i] = d
        for c = 1:3
            u = mode === :coflow ? T(c) / 8 : T(c * (s + i % 9)) / 8
            if mode in (:unequal, :adjacent)
                u = c == 2 ? T(3 / 4) : zero(T)
                mode == :adjacent && s == 2 && c == 2 && (u = nextfloat(u))
            elseif mode === :random
                u = randn(rng, T)
            end
            w.flux[s][c][i] = d * u
        end
    end
    w.resistivity .= T(1 / 8)
    J, common = vector(), vector()
    function run()
        _mix_friction!(w, one(T))
        _carry_friction!(w, common, J, n, zero(T))
    end
    before = Base.summarysize(w)
    run()
    after = Base.summarysize(w)
    field, heat, force = w.field[2][1], w.heat[1], w.recoil[1][2][1]
    error = if mode === :unequal
        maximum(abs, (field, heat, force))
    elseif mode === :adjacent
        d = T(1 / 2) + 2eps(T)
        A = d * nextfloat(T(3 / 4)) - d * T(3 / 4)
        P = 1 + 2d
        expected = (A / P, A^2 * (1 + 2 / d) / P, -(1 + d) * A / (8P))
        maximum(abs, (field, heat, force) ./ expected .- 1)
    else
        zero(T)
    end
    alloc = @allocated run()
    function trial()
        elapsed = @elapsed for _ = 1:12
            run()
        end
        return 1000elapsed / 12
    end
    times = [trial() for _ = 1:9]
    median = sort(times)[5]
    println((; T, mode, median, alloc, before, after, field, heat, force, error, times))
    flush(stdout)
    return alloc == 0 && (mode === :unequal ? iszero(error) : error <= 4eps(T))
end

println((; VERSION, Sys.CPU_NAME, threads = Threads.nthreads()))
modes = (:mixture, :random, :coflow, :sparse, :single, :unequal, :adjacent)
passed = [costs(T, m) for T in (Float64, Float32), m in modes]
println((; peak_bytes = Sys.maxrss(), passed))
@assert all(passed)
