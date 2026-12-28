function audit_failure_metrics(fixed)
    serial = NR == 1
    for (kind, shift, p, opts) in (
        (:linear_residual, 0, 7, (; max_linear = 1)),
        (:backtrack_limit, serial ? 1 : 0, 8, (; max_backtrack = 0)),
    )
        st, ps = streaming(Float64, serial, 1, shift, p; opts...)
        err = try
            step!(st, ps, 6.0)
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            e
        end
        @test err.reason == kind
        w = st.work
        before = w.residual_evaluations
        out, z =
            kind == :linear_residual ? (w.probe_residual, w.probe) : (w.trial_residual, w.trial)
        rebuilt = H._implicit_em_residual!(out, st, z, false)
        RANK == 0 && println((;
            fixed,
            kind,
            err.residuals,
            rebuilt,
            err.backtracks,
            err.newton_iterations,
            err.linear_iterations,
        ))
        @test err.residual_evaluations == before
        @test !st.busy && st.step[] == 0 && st.last_report === nothing
        @test all(isfinite, rebuilt)
        @test fixed ? err.residuals == rebuilt : all(isinf, err.residuals)
        if kind == :backtrack_limit
            @test err.backtracks == (fixed ? 0 : 1)
        end
    end
end
@testset "Finite probes and true halvings on rank $RANK" begin
    audit_failure_metrics(true)
end
