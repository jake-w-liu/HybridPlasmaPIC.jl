using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
# Retain all original cases and compare the nearest-root and determinant-
# corrected histories to the new qualification. An analytic determinant is
# checked independently by a full 256-bit matrix with no cancellation removed.
function independent_det(c)
    S, D, P = big.((c.st.S, c.st.D, c.st.P))
    n, b, p = big.((c.Nn, c.Nb, c.Np))
    matrix = [
        b^2+p^2-S (-n*b-im*D) (-n*p)
        (-n*b+im*D) n^2+p^2-S (-b*p)
        (-n*p) (-b*p) n^2+b^2-P
    ]
    keep = axes(c.DD, 1)
    return Float64(abs(det(matrix[keep, keep])) / (n^2 + b^2 + p^2)^2)
end
function compare_cases(model, expanded)
    baseline = Dict{Symbol,Int}()
    nonnull = bad = rescued = 0
    failed = 0
    maximum_absolute = 0.0
    maximum_pol = 0.0
    cases =
        expanded ?
        Iterators.product(
            (0.4, 0.3, 0.5, 0.6, 0.9),
            (3.0, 2.0, 0.5, 0.001),
            (-100.0, -31.5, -200.0, -1000.0),
            (0, -2, 2),
            (-20.0, -30.0, -10.0, -5.0),
        ) :
        Iterators.product(
            (0.4, 0.15, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
            (0.001, 0.1, 0.5, 1.0, 2.0, 3.0, -0.7, -1.5),
            (-31.5, -50.0, -20.0, -40.0, -1.0, -100.0, -10.0, -25.0, -5.0),
            (0,),
            (-10.0,),
        )
    for (s, theta, kr, m, kphi) in cases
        p = cmod_parameters(; model, kphi)
        function attempt()
            try
                launch_ray(p; s, theta, kr, kz = 0.0, m)
            catch e
                e isa Union{DomainError,ArgumentError} || rethrow()
                return nothing
            end
        end
        old = Base.ScopedValues.with(attempt, R._legacy_branch_replay => true)
        new = attempt()
        k(v) = v[3] * cos(theta) - v[4] * sin(theta)
        if old === nothing
            @test new === nothing
            class = :previously_refused
        elseif abs(k(old)) > 1e6
            residual = independent_det(R._disp_core(p, old...))
            @test residual > 1e-3
            class = new === nothing ? :high_k_refused : :high_k_recovered
        elseif k(old) > 1e-6
            class = new === nothing ? :outward_refused : :outward_recovered
        elseif old != new &&
               model == :cld3x3 &&
               expanded &&
               s == 0.4 &&
               theta == 2.0 &&
               kphi == -5.0 &&
               m == -2 &&
               abs(k(old) + 4390.183861936098) < 1e-5
            class = :polished
            @show kr k(old) k(new)
            @test abs(k(new) + 4390.183861936098) < 1e-8
            @test independent_det(R._disp_core(p, new...)) <
                  independent_det(R._disp_core(p, old...))
        else
            class = :unchanged
            @test old == new
        end
        baseline[class] = get(baseline, class, 0) + 1
        if new !== nothing
            c = R._disp_core(p, new...)
            maximum_absolute = max(maximum_absolute, abs(c.U))
            maximum_pol = max(maximum_pol, norm(c.DD * c.pol))
            @test k(new) <= 1e-6
            @test abs(c.U) < 1e-6
            @test norm(c.DD * c.pol) < 1e-6
        end
    end
    @show model expanded length(cases) baseline maximum_absolute maximum_pol
end
@testset "Direction and determinant checks over both launch grids" begin
    for expanded in (false, true), model in (:cld2x2, :cld3x3)
        @time compare_cases(model, expanded)
    end
end
module Case33
using Test
include(joinpath(pwd(), "validation/33_raycon_paper_validation/run.jl"))
@testset "Published Raycon validation" begin
    rows = _case_33_raycon_paper_validation(mkpath(joinpath(@__DIR__, "case33")))
    for row in rows
        @test row.status == "pass"
    end
end
end
