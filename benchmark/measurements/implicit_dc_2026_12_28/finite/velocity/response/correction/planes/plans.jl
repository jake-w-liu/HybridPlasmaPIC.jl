using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const T = Float32
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() FFTW.get_num_threads()
BLAS.set_num_threads(1)
function grid(n, flags, axes)
    g = FourierGrid(n, T.(n))
    flags === nothing && return g
    plan = plan_fft!(g.cbuf, axes; flags)
    iplan = plan_ifft!(g.cbuf, axes; flags)
    foreach(a -> fill!(a, zero(eltype(a))), (g.cbuf, g.tbuf, g.abuf, g.sbuf))
    return FourierGrid{3,T,typeof(plan),typeof(iplan)}(
        n,
        g.L,
        g.dx,
        g.midx,
        g.kfull,
        g.ik,
        g.kvec,
        plan,
        iplan,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
    )
end
function run(g, n, factor, middle, shift, forcing)
    cells = CartesianIndices(n)
    ps = [ParticleSet{3,T}(length(cells); q, m = factor * 4096^2) for q in (1, -1)]
    for (i, cell) in enumerate(cells)
        plane = mod1(cell[3] + shift, 3)
        for p in ps
            p.weight[i] = plane == 2 ? middle : factor * 4096
            for k = 1:3
                p.x[k][i] = cell[k] - 1
            end
        end
        ps[1].v[3][i] = plane == 3 ? -1 : 1
    end
    opening = copy(ps[1].v[3])
    tol = 128eps(T)
    model = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = tol,
        max_jv_shrink = 0,
        component_forcing = forcing,
    )
    init!(model, ps)
    step!(model, ps, T(6factor))
    r = implicit_em_diagnostics(model).last_report

    @test r.tolerance == tol
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= tol
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @test all(<(zero(T)), model.fields.E[3])
    @test r.residual_evaluations == 2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    return (
        r.newton_iterations,
        r.linear_iterations,
        r.residual_evaluations,
        r.velocity_residual,
        r.electric_residual,
        r.magnetic_residual,
        extrema(ps[1].v[3] .- opening),
        extrema(model.fields.rho_np1),
        all(ps[1].v[3] .< opening) && !all(iszero, model.fields.rho_np1),
    )
end
function check()
    passed = 0
    count = 0
    for flags in
        (nothing, FFTW.ESTIMATE | FFTW.UNALIGNED, FFTW.ESTIMATE, FFTW.MEASURE, FFTW.PATIENT),
        axes in ((1, 2, 3), (3, 2, 1), (2, 3, 1), (3, 1, 2), (2, 1, 3), (1, 3, 2))

        flags === nothing && axes != (1, 2, 3) && continue
        n = (7, 7, 3)
        g = grid(n, flags, axes)
        for (factor, middle, shift, forcing) in ((2, 2, 1, false), (2, 2, 1, true), (2, 1, 1, true))
            result = try
                run(g, n, factor, middle, shift, forcing)
            catch e
                e isa ImplicitEMConvergenceError || rethrow()
                println((; e.reason, e.residuals))
                (e.reason, false)
            end
            println((; flags, axes, factor, middle, shift, forcing, result))
            passed += last(result)
            count += 1
        end
        flush(stdout)
    end
    @show passed count
    @test passed == count == 75
end
@testset "Signed acceleration across Fourier plans" begin
    check()
end
