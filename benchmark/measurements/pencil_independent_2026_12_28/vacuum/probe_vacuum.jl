function probe_vacuum(grid)
    H = HybridPlasmaPIC
    for c in (1.0, 2.0^57)
        st = build(grid, ParticleSet{3,Float64}[]; c)
        st.work.h = 2.0^(-176)
        N = H._implicit_pic_right_preconditioner(st)
        m = length(parent(st.fields.rho_n))
        rhs = zeros(6m)
        for i in CartesianIndices(parent(st.fields.rho_n))
            j = LinearIndices(parent(st.fields.rho_n))[i]
            rhs[m+j] = (1.0, -0.5, -0.5)[i[1]]
            rhs[4m+j] = (0.0, 1.0, -1.0)[i[1]]
        end
        y = mul!(similar(rhs), N, rhs)
        err = largest(maximum(abs, y - rhs))
        logrow((; case = :vacuum, c, ratio = N.ratio, erre = err, e = y[m+1:m+3], b = y[4m+1:4m+3]))
    end
    for c in (1.0, 2.0^512)
        p = ParticleSet{3,Float64}(Int(rank == 0); q = 1, m = 1)
        fill!(p.weight, 0.0)
        foreach(a -> fill!(a, 0.5), p.x)
        fill!(p.v[1], 1.0)
        st = build(grid, [p]; c, nonlinear_rtol = 0, nonlinear_atol = 1e-10)
        fill!(parent(st.fields.B[3]), 2.0^512)
        init!(st, st.owners)
        try
            step!(st, st.owners, 2.0^(-512))
            r = implicit_em_diagnostics(st)
            logrow((;
                case = :rotation,
                c,
                v = p.v,
                step = st.step[],
                err = r.last_report.velocity_residual,
            ))
        catch e
            logrow((; case = :rotation, c, error = sprint(showerror, e), step = st.step[]))
        end
    end
end
