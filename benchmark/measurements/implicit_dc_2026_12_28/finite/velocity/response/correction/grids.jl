using HybridPlasmaPIC, Test, FFTW, LinearAlgebra
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads()
const T = Float32
const Q = Rational{BigInt}

function primitive(rho, ks)
    n = length(rho)
    twiddle = [cispi(2 * i * j / n) for i = 0:n-1, j = 0:n-1]
    modes = twiddle' * Float64.(rho)
    modes[1] = 0
    for i = 2:n
        modes[i] /= im * Float64(ks[i])
    end
    real.(twiddle * modes) ./ n
end
function case(g, pow, sign0, h, force)
    n = only(g.n)
    W = T(2)^pow
    ps = [ParticleSet{1,T}(n; q, m = 2^27) for q in (1, -1)]
    for i = 1:n
        for p in ps
            p.x[1][i] = i - 1
            p.weight[i] = W
        end
        ps[1].v[1][i] = sign0 * (isodd(i) ? 1 : -1)
    end
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        c = 2,
        mobile = [true, false],
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
        max_jv_shrink = 0,
        reduce_turns = true,
        component_forcing = force,
    )
    init!(st, ps)
    checked = 0
    outcome = :ok
    for dt in T[h, h/2, h/8]
        try
            step!(st, ps, dt)
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            @test checked == st.step[] && !st.busy
            outcome = e.reason
            break
        end
        w = st.work
        r = st.last_report
        j = st.fields.J[1]
        e = st.fields.E[1]
        raw = w.z[3n+1:4n]
        required = Q.(w.old.E[1]) .- Q(dt) .* Q.(j)
        bound = Q(r.scales[2]) * Q(r.tolerance)
        @test maximum(abs, Q.(e) .- required) <= bound
        @test maximum(abs, Q.(raw) .- required) <= bound
        @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
        @test r.energy_change == sum(r.defects)
        @test r.residual_evaluations ==
              2 + 2r.newton_iterations + r.linear_iterations + r.backtracks
        @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
        rho0 = Float64.(w.old.rho_n)
        rho1 = Float64.(st.fields.rho_np1)
        refj = Float64(sum(Q, st.fields.Jraw[1]) / n) .+ primitive(rho0 .- rho1, g.kvec[1]) ./ dt
        refe = Float64(sum(Q, raw) / n) .+ primitive(rho1, g.kvec[1])
        @test maximum(abs, j .- refj) <= 16eps(T) * max(1, maximum(abs, refj))
        @test maximum(abs, e .- refe) <= 16eps(T) * max(1, maximum(abs, refe))
        @test implicit_em_diagnostics(st, ps).last_report.energy_change == r.energy_change
        checked += 1
    end
    return checked, outcome
end
function gridcheck(name)
    open(name, "w") do io
        @testset "Plane waves and stationary charges" begin
            for n in (3, 5, 7, 9, 13, 31)
                g = FourierGrid((n,), (T(n),))
                for pow in (7, 9, 11, 13),
                    s in (-1, 1),
                    h in (0.125f0, 0.375f0),
                    force in (false, true)

                    out = case(g, pow, s, h, force)
                    println(io, join((n, pow, s, h, force, out...), "\t"))
                end
                flush(io)
            end
        end
    end
end
gridcheck(only(ARGS))
