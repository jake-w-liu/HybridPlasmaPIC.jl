using Test, LinearAlgebra
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@show VERSION
const measure = joinpath(@__DIR__, "..", "..", "..")
module Proper
include(joinpath(Main.measure, "cuda_cartesian_proper_2026_12_27", "planes.jl"))
end
module Sheet
include(joinpath(Main.measure, "cuda_cic_crossings_2026_12_28", "sheets", "sheet.jl"))
end

# A necessary simultaneous condition for the original two gates. If each
# pointwise error is bounded by eta relative to the discrete solution, then
# its error norm relative to the continuum differs from the discrete one
# by at most eta. This gives a one-sided upper bound on the observed order.
function ceiling2(e0, e1, eta0, eta1 = eta0)
    e1 > eta1 || return Inf
    log2((e0 + eta0) / (e1 - eta1))
end
function proper_norms(D, parallel, m, exact)
    U = Proper.direction(Float64, D, parallel)
    direct = Proper.discrete_tsc(D, parallel, m, 128)
    x = v = u = 0.0
    for a = 0:m-1
        j = 1 + mod((2a + D) * (size(exact, 2) ÷ (2m)), size(exact, 2))
        b = a + 1
        ve = Proper.physical(U, exact[end, j], D)
        vd = Proper.physical(U, direct[end, b], D)
        for d = 1:D
            x = max(x, abs(rem(direct[d, b] - exact[d, j], 8, RoundNearest)))
        end
        u = max(u, abs(direct[end, b] - exact[end, j]))
        v = max(v, maximum(abs, ve .- vd))
    end
    return (x, v, u) ./ Proper.A
end
function proper_cases()
    for T in (Float32, Float64)
        eta = T === Float32 ? 6e-5 : 1e-9
        fail = 0
        for D = 1:3, parallel in (false, true)
            exact = Proper.trajectory(Float64, D, parallel, false, 512, 128)[:, 1:2:end]
            a, b = map(m -> proper_norms(D, parallel, m, exact), (8, 16))
            for k = 1:3
                p = log2(a[k] / b[k])
                if p < 1.7
                    bound = ceiling2(a[k], b[k], eta)
                    fail += bound < 1.7
                    println((;
                        test = :proper,
                        D,
                        T,
                        parallel,
                        metric = (:position, :velocity, :proper)[k],
                        p,
                        bound,
                    ))
                end
            end
        end
        @show T fail
        T === Float64 && @test fail == 7
    end
end
function sheet_cases()
    for D = 1:3, shape in (:CIC, :TSC)
        shape === :TSC && D > 1 && continue
        m0 = shape === :CIC ? 16 : 128
        a, b = map((m0, 2m0)) do m
            z = Sheet.particles(D, :classical, m, shape; N = 128)
            Sheet.err(z, Sheet.exact(D, :classical, m))[1:2]
        end
        for k = 1:2
            p = log2(a[k] / b[k])
            bound = ceiling2(a[k], b[k], 1e-9)
            println((; test = :sheet, D, shape, metric = (:position, :velocity)[k], p, bound))
            @test bound < 1.7
        end
    end
end
function face_cases()
    for T in (Float32, Float64), D = 2:3
        b = (1, -2, 3)
        a = (D + 3sum(abs2, b[1:D]) / 14) / 16
        c = (D + 3sum(b[1:D])^2 / 14) / 16
        e(m) =
            abs(
                a * (2sinpi(1 / m) / (4 / m))^2 + (c - a) * (sinpi(2 / m) / (4 / m))^2 -
                c * (pi / 2)^2,
            ) / 4
        eta(m) = 4D * eps(T) / (4 / m)^2
        p = log2(e(8) / e(16))
        bound = ceiling2(e(8), e(16), eta(8), eta(16))
        println((; test = :faces, D, T, p, bound))
        @test bound < 1.8
    end
end
function rk4_cases()
    z = -pi^2 / 64 - im * pi / 2
    R(w) = 1 + w * (1 + w * (1 / 2 + w * (1 / 6 + w / 24)))
    e(m) = maximum(abs, (real(R(z / m)^m - exp(z)), imag(R(z / m)^m - exp(z)))) / 4
    for T in (Float32, Float64)
        p = log2(e(1) / e(2))
        bound = ceiling2(e(1), e(2), 32eps(T))
        println((; test = :rk4, T, p, bound))
        @test bound < 3.7
    end
end
@testset "Order ceilings under original discrete tolerances" begin
    proper_cases()
    sheet_cases()
    face_cases()
    rk4_cases()
end
