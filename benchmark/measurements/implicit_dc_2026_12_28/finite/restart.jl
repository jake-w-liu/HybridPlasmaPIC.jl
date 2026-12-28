include("setup.jl")
include("reference.jl")
using Test, HybridPlasmaPIC, FFTW, LinearAlgebra, Serialization
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
if isdefined(Main, :streaming)
    @testset "Finite mass checkpoint replay and rollback" begin
        for T in (Float32, Float64)
            make(; kwargs...) = streaming(T, true, 1, 0, 5; max_jv_shrink = 0, kwargs...)
            s, ps = make()
            step!(s, ps, T(6))
            a, b = make()
            mktempdir(@__DIR__) do folder
                f = joinpath(folder, "stream.chk")
                save_checkpoint(f, s, ps)
                load_checkpoint!(a, b, f)
                @test isempty(
                    TestSupport.differences(
                        TestSupport.saved_state(s, ps),
                        TestSupport.saved_state(a, b),
                    ),
                )
                for (q, p) in ((s, ps), (a, b))
                    step!(q, p, T(1 / 64))
                end
                @test isempty(
                    TestSupport.differences(
                        TestSupport.saved_state(s, ps),
                        TestSupport.saved_state(a, b),
                    ),
                )
            end
            weak, p = make(; max_linear = 1)
            old = TestSupport.saved_state(weak, p)
            @test_throws "linear_residual" step!(weak, p, T(6))
            @test !weak.busy &&
                  isempty(TestSupport.differences(TestSupport.saved_state(weak, p), old))
        end
    end
end

@testset "Residual floor and density contrast" begin
    for power in (5, 6, 7, 8), T in (Float32, Float64)
        s, ps = streaming(T, true, 1, 0, power)
        ref = reference(; power)
        err = exacttrial!(s, ps, ref, 1, 0)
        println((; T, power, independent_trial = err ./ eps(T)))
        status = try
            step!(s, ps, T(6))
            :pass
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            e.reason
        end
        if status == :linear_residual
            w = s.work
            A = H._ImplicitHybridJacobian(s)
            A.scale .= 1
            N = H._implicit_pic_right_preconditioner(s)
            v = copy(w.solver.x)
            tmp = similar(v)
            ratios = T[]
            for n = 1:8
                q = mul!(similar(v), A, v) - w.rhs
                push!(ratios, norm(q) / norm(w.rhs))
                q[1:81] .= 0
                v .-= mul!(tmp, N, q)
            end
            println((; T, power, status, ratios))
        else
            println((; T, power, status))
        end
        @test power != 5 || status == :pass
    end
end
