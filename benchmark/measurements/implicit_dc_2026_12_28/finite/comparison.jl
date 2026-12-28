include("setup.jl")
include("reference.jl")
function compare(io, T, serial, dim, shift, power, ref; kwargs...)
    s, ps = streaming(T, serial, dim, shift, power; kwargs...)
    failed = nothing
    h = T(6)
    stats = @timed try
        step!(s, ps, h)
    catch err
        err isa ImplicitEMConvergenceError || rethrow()
        failed = err.reason
    end
    key = (; T, serial, dim, shift, power, kwargs = NamedTuple(kwargs))
    if failed !== nothing
        w = s.work
        @assert s.step[] == 0 && s.last_report === nothing && !s.busy
        A = H._ImplicitHybridJacobian(s)
        ratio =
            failed === :linear_residual ? H._gmres_norm(A, w.action) / H._gmres_norm(A, w.rhs) : NaN
        println(
            io,
            key,
            " FAIL ",
            (;
                failed,
                ratio,
                newton = w.newton_iterations,
                linear = w.linear_iterations,
                last = w.solver.iterations,
                back = w.backtracks,
                evals = w.residual_evaluations,
            ),
        )
        flush(io)
        return false
    end
    d = implicit_em_diagnostics(s)
    r = d.last_report
    @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
            r.tolerance ==
            128eps(T)
    @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @assert r.energy_change == sum(r.defects) == r.delta_field + r.delta_kinetic
    @assert r.linear_iterations <= r.newton_iterations * s.controls.max_linear
    @assert H._implicit_pic_counters_valid(r, s.controls, H._implicit_em_dimension(s.g, 0))
    function relerror(a, ref)
        A = serial ? a : PencilArrays.global_view(a)
        maximum(i -> abs(A[i] - Float64(ref[mod1(i[dim] + shift, 3)])), CartesianIndices(A)) /
        eps(T)
    end
    cells = CartesianIndices(s.g.n)
    vdiff =
        maximum(
            i -> abs(ps[1].v[dim][i] - Float64(ref.V[mod1(cells[ps[1].id[i]][dim] + shift, 3)])),
            eachindex(ps[1].id);
            init = 0.0,
        ) / eps(T)
    f = s.fields
    diffs = (;
        v = vdiff,
        J = relerror(f.J[dim], ref.J),
        Jraw = relerror(f.Jraw[dim], ref.Jraw),
        E = relerror(f.E[dim], ref.E),
        rho = relerror(f.rho_np1, ref.rho),
        work = abs(Float64(r.current_work) / prod(s.g.n) - Float64(ref.W) / 27) / eps(T),
    )
    println(
        io,
        key,
        " PASS ",
        (;
            newton = r.newton_iterations,
            linear = r.linear_iterations,
            evals = r.residual_evaluations,
            back = r.backtracks,
            vel = r.velocity_residual / eps(T),
            ef = r.electric_residual / eps(T),
            bytes = stats.bytes,
            time = stats.time,
            err_eps = diffs,
        ),
    )
    flush(io)
    return true
end
function matrix(io)
    serial = NR == 1
    println(
        io,
        VERSION,
        " ",
        pathof(HybridPlasmaPIC),
        " BLAS=",
        BLAS.get_num_threads(),
        " FFTW=",
        FFTW.get_num_threads(),
        " nr=",
        NR,
    )
    ref = reference()
    for T in (Float64, Float32), d in (1, 2, 3), shift = 0:2
        passed = compare(io, T, serial, d, shift, 5, ref)
        startswith(ARGS[1], "prior") || @assert passed
    end
    for T in (Float64, Float32), forcing in (false, true), n in ((3, 3, 3), (5, 5, 3))
        for layout in (serial ? ((1, 1),) : ((2, 1), (1, 2)))
            compare(
                io,
                T,
                serial,
                3,
                0,
                5,
                ref;
                n,
                layout,
                component_forcing = forcing,
                max_jv_shrink = 0,
            )
        end
    end
    for limit in (1, 4, 5, 6, 8, 12)
        compare(io, Float64, serial, 1, 0, 5, ref; max_linear = limit, max_jv_shrink = 0)
    end
    for power in (2, 3, 4, 6, 7, 8)
        other = reference(; power)
        for T in (Float64, Float32)
            compare(io, T, serial, 1, 0, power, other)
        end
    end
end
open(joinpath(@__DIR__, ARGS[1] * "-$RANK.log"), "w") do io
    matrix(io)
end
