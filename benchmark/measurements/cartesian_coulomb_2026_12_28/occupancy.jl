# Exhaustive CPU checks of the shared host receipt bounds, independent
# of CUDA launch and Metal device qualification.
module Occupancy
using Test
module E
import HybridPlasmaPIC
include(joinpath(pwd(), "ext", "device_es_cross_reuse.jl"))
end
function compositions(n, c)
    c == 1 && return [[n]]
    return [vcat(i, v) for i = 0:n for v in compositions(n - i, c - 1)]
end
function selfcount(n)
    n <= 1 && return (0, 0)
    iseven(n) && return (div(n, 2), 0)
    return 3 + div(n - 3, 2), 1
end
function countcontacts(A, B, sa, sb, reuse)
    p = t = x = 0
    for j in eachindex(A, B)
        m, n = A[j], B[j]
        if sa
            r, u = selfcount(m)
            p += r
            t += u
        end
        if sb
            r, u = selfcount(n)
            p += r
            t += u
        end
        if m > 0 && n > 0
            x += reuse ? max(m, n) : min(m, n)
        end
    end
    return p, t, x
end
function enumerate_all()
    checked = 0
    variants = 0
    for cells = 2:4, a = 0:7, b = 0:7
        left = compositions(a, cells)
        right = compositions(b, cells)
        for self_a in (false, true), self_b in (false, true), reuse in (false, true)
            cap = E._des_cross_cap((; pairing = reuse ? :reuse : :matched), a, b)
            bounds = (; a, b, self_a, self_b, reuse, cells, capacity = cap)
            unique = Set{NTuple{3,Int}}()
            for A in left, B in right
                p, t, pairs = countcontacts(A, B, self_a, self_b, reuse)
                E._des_cross_events_fit(bounds, pairs, p, t, 1) ||
                    error((bounds, A, B, pairs, p, t))
                push!(unique, (p, t, pairs))
                checked += 1
            end
            for (p, t, x) in unique, (q, u, y) in unique
                for (extra, t3) in ((0, 0), (1, 0), (3, 1), (5, 1))
                    E._des_cross_events_fit(bounds, x + y, p + q + extra, t + u + t3, 2) ||
                        error((bounds, x + y, p + q + extra, t + u + t3))
                    variants += 1
                end
            end
        end
    end
    return checked, variants
end
@testset "Exhaustive occupancy proof on small Cartesian cells" begin
    checks, variants = enumerate_all()
    @test checks == 996768
    @test variants == 1409404
    println(("valid occupancies", checks, "mixed interval/extra species cases", variants))
    for reuse in (true, false)
        bounds = (;
            a = Int(2^31 - 3),
            b = Int(2^31 - 3),
            cells = Int(2^31 - 3),
            self_a = true,
            self_b = true,
            reuse,
            capacity = Int(2^31 - 3),
        )
        k = Int(typemax(UInt32) - 1)
        x = k * bounds.a
        @test E._des_cross_events_fit(bounds, x, 0, 0, k)
        @test !E._des_cross_events_fit(bounds, x - 1, 0, 0, k)
    end
    for (a, b) in ((1, 4), (4, 1), (4, 4))
        bnd = (;
            a,
            b,
            cells = 4,
            self_a = a == 4,
            self_b = b == 4,
            reuse = true,
            capacity = max(a, b, a + b - 2),
        )
        @test E._des_cross_events_fit(bnd, min(a, b), 0, 0, 1)
        @test !E._des_cross_events_fit(bnd, min(a, b) + 1, 0, 0, 1)
    end
end
@testset "Two-cell reuse at the full range of valid combinations" begin
    for a = 1:8, b = 1:8
        cap = E._des_cross_cap((; pairing = :reuse), a, b)
        bounds = (; a, b, cells = 2, self_a = false, self_b = false, reuse = true, capacity = cap)
        possible = Set{Int}()
        for i = 0:a, j = 0:b
            total = 0
            i > 0 && j > 0 && (total += max(i, j))
            i < a && j < b && (total += max(a - i, b - j))
            push!(possible, total)
        end
        sums = Set([0])
        for k = 1:4
            sums = Set(x + y for x in sums for y in possible)
            inferred = Set(p for p = 0:(k*cap+1) if E._des_cross_events_fit(bounds, p, 0, 0, k))
            @test sums == inferred
        end
    end
end
end
