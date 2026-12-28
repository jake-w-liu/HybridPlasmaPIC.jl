include("split.jl")
function chain(T, pow, k, kind, shift, forcing, h, exp)
    st, ps, dt = varying(T, (3,), pow, 1, shift, kind, h, forcing, k)
    status = fill(:skip, 3)
    for i = 1:3
        before = state(st, ps)
        try
            step!(st, ps, i == 1 ? dt : ldexp(dt, -exp))
        catch err
            err isa ImplicitEMConvergenceError || rethrow()
            @test !st.busy
            @test isempty(differences(before, state(st, ps)))
            status[i] = err.reason
            break
        end
        status[i] = :ok
        r = implicit_em_diagnostics(st, ps).last_report
        @test !st.busy && st.step[] == i
        @test r.energy_change == sum(r.defects)
        @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <=
              r.tolerance
        @test maximum((r.continuity, r.gauss, r.magnetic_divergence)) <= 256eps(T)
        @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
        @test r.backtracks <= r.newton_iterations * st.controls.max_backtrack
        @test st.controls.max_jv_shrink == 0
        if r.linear_iterations < st.controls.memory
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
    end
    println(join((T, pow, k, kind, shift, forcing, h, exp, status...), ","))
    return status .== :ok
end
@testset "Split axial sweep" begin
    count = zeros(Int, 3)
    for pow in (12, 14), k in (12, 14), kind in (:slow, :split)
        for shift = 0:2, forcing in (false, true), h in (6, 12), exp in (4, 6, 8, 10, 12)
            count .+= chain(Float32, pow, k, kind, shift, forcing, h, exp)
        end
        for exp in (6, 8)
            count .+= chain(Float64, pow, k, kind, 1, false, 12, exp)
        end
    end
    @show count
end
