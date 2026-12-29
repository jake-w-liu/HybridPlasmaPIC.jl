# Load the actual earlier search with the same arithmetic implementation.
using HybridPlasmaPIC, Statistics, Test, Random, LinearAlgebra
@assert VERSION >= v"1.13"
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
module Before
import HybridPlasmaPIC: _CompositeQ, _exact_rational, _from_exact
file = joinpath(only(ARGS), "src/models/toroidal_annulus_contacts.jl")
code = read(file, String)
start = first(findfirst("function _tah_contact_eval(", code))
stop = first(findfirst("function _tah_annular_contact(", code))
@assert occursin("value = value * numerator(t)", code[start:stop-1])
Base.include_string(@__MODULE__, code[start:stop-1], file)
end

function products(a, b)
    p = zeros(Q, length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        p[i+j-1] += a[i] * b[j]
    end
    return p
end

function cases(T, seed)
    rng = Xoshiro(seed)
    roots = Q[]
    for j = 1:24
        push!(roots, Q(rand(rng, T) / 2 + T(0.25)))
        push!(roots, Q(rand(rng, 1:496) // 497))
    end
    for x in (Q(nextfloat(zero(T))), Q(floatmin(T)), Q(eps(T)), Q(1 // 4))
        append!(roots, (x, 3x / 2, 2x / 3, x / 7))
    end
    return map(eachindex(roots)) do j
        root = roots[j]
        orientation = isodd(j) ? -1 : 1
        high = j % 3 == 0 ? 2root : root + 5 // 7
        p = Q[-root, 1] .* orientation
        if j % 4 == 1
            p = products(p, Q[0, high, -1])
        elseif j % 4 == 2
            # Two very close complex zeros flank the only real crossing.
            p = products(p, Q[root^2+Q(2)^(-200), -2root, 1])
        elseif j % 4 == 3
            p = products(p, Q[3, 1, 2, 5, 9, 0, 0, 1] .* big(7)^113)
        else
            p = products(p, Q[3//5, 1//3, 7//5, 11//19])
        end
        return (; p, orientation, bracket = (Q(0), high), root)
    end
end

function verify(T, rows)
    scratch = ntuple(_ -> BigInt(0), 3)
    for x in rows
        p = deepcopy(x.p)
        coefficients = H._tah_contact_integers(x.p)
        original = deepcopy(coefficients)
        for t in (x.bracket..., x.root / 2, x.root, 9 * x.root / 8, -x.root, Q(1 // 3))
            direct = sum(c * t^(j - 1) for (j, c) in enumerate(x.p))
            @test H._tah_contact_sign!(scratch, coefficients, t) == cmp(direct, 0)
        end
        @test isequal(original, coefficients)
        reference = Before._tah_contact_machine_bracket(T, x.p, x.orientation, x.bracket)
        current = H._tah_contact_machine_bracket(T, x.p, x.orientation, x.bracket)
        @test isequal(current, reference)
        @test isequal(p, x.p)
        (lo, hi), (a, b) = current
        @test Q(a) <= lo <= x.root <= hi <= Q(b)
        @test a == b ? Q(a) == x.root : nextfloat(a) == b
    end
end

function batch(f::F, T, rows) where {F}
    count = 0
    for x in rows
        exact, times = f(T, x.p, x.orientation, x.bracket)
        count += first(exact) == last(exact)
        count += first(times) == last(times)
    end
    return count
end

function compare(T, rows, label; copies = 1)
    old() = batch(Before._tah_contact_machine_bracket, T, rows)
    new() = batch(H._tah_contact_machine_bracket, T, rows)
    repeatold() = sum(old() for _ = 1:copies)
    after = label === :changed ? new : repeatold
    @test after() == copies * old()
    timed(f) =
        let m = @timed f()
            (; ms = m.time * 1e3, bytes = m.bytes, gc = m.gctime * 1e3, count = m.value)
        end
    timed(old)
    timed(after)
    GC.gc()
    samples = map(1:11) do j
        if isodd(j)
            a = timed(old)
            b = timed(after)
        else
            b = timed(after)
            a = timed(old)
        end
        println((; T, label, j, a, b))
        @test b.count == copies * a.count
        (a.ms, b.ms, a.bytes, b.bytes)
    end
    x, y, a, b = ntuple(i -> getindex.(samples, i), 4)
    medians = median(y) / median(x)
    paired = median(y ./ x)
    bytes = median(b) / median(a)
    println(
        "SUMMARY ",
        (;
            T,
            label,
            medians,
            paired,
            bytes,
            old_ms = median(x),
            new_ms = median(y),
            old_bytes = median(a),
            new_bytes = median(b),
        ),
    )
    flush(stdout)
end
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads()
@testset "Wall roots against the original search and signed exact powers" begin
    for T in (Float32, Float64)
        rows = cases(T, 647)
        verify(T, rows)
        # Keep the extreme subnormal cases in the correctness run.
        # The cost controls use only the 48 ordinary roots.
        regular = rows[1:48]
        compare(T, regular, :same)
        compare(T, regular, :double; copies = 2)
        compare(T, regular, :changed)
    end
end
@show Sys.maxrss()
