using LinearAlgebra, Test
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
include(joinpath(pwd(), "validation/test/preisser_shock.jl"))
const W = PreisserShockTests
@testset "After correction, same input rejected before read" begin
    readcount = Ref(0)
    runs = (
        base = merge(
            W._OBLIQUE_RUNS.ten_percent,
            (cell = 1.0, width = 2.0, protons = 16, helium = 4, steps = 26),
        ),
        mesh = merge(
            W._OBLIQUE_RUNS.mesh,
            (cell = 1.0, width = 2.0, protons = 16, helium = 4, steps = 26),
        ),
    )
    for policy in (:pressure_gradient, :enthalpy_gradient)
        @test_throws "same He++ fraction" W.case_46_oblique_shock_mesh(
            "after";
            runs,
            pressure_force = policy,
            reference = pct -> begin
                readcount[] += 1
                W._oblique_reference(pct, "cache")
            end,
        )
    end
    @test !isdir("after")
    @test readcount[] == 0
    for pct in (1, 10)
        r = W._oblique_reference(pct, "cache")
        println((; pct, r.speed, r.behind, r.peak))
        ref =
            pct == 1 ? (1.5882386761855396, 2.7621592880419397, 3.7237263266038223) :
            (1.5540499384710809, 2.792283492926768, 3.5467747938268057)
        @test all(isapprox.((r.speed, r.behind, r.peak), ref; rtol = 1e-13))
    end
end
println("peak = ", Sys.maxrss())
