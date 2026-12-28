using HybridPlasmaPIC, FFTW, LinearAlgebra, Test
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
println(
    "Julia ",
    VERSION,
    " BLAS ",
    BLAS.get_num_threads(),
    " FFTW ",
    FFTW.get_num_threads(),
    " source ",
    pathof(H),
)
function build(
    T,
    W,
    ax,
    cyc,
    n;
    mult = 4096,
    h = T(6),
    k = 1,
    reduce = true,
    idx = 1:prod(n),
    grid = nothing,
    options...,
)
    w = T(W)
    m = T(mult) * w
    ps = [ParticleSet{length(n),T}(length(idx); q, m) for q in (+1, -1)]
    for (j, id) in enumerate(idx)
        I = CartesianIndices(n)[id]
        t = mod1(I[ax] + cyc, 3)
        for p in ps
            for d = 1:length(n)
                p.x[d][j] = T(I[d] - 1)
            end
            p.weight[j] = t == 2 ? 1 : w
            p.id[j] = id
        end
        ps[1].v[ax][j] = k * (t == 3 ? -1 : 1)
    end
    opts = (;
        mobile = [true, false],
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        reduce_turns = reduce,
        max_jv_shrink = 0,
        options...,
    )
    st =
        grid === nothing ? ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ps; opts...) :
        distributed_implicit_empic(grid, ps; opts...)
    init!(st, ps)
    return st, ps
end
function reference(W, mult = 4096)
    w = BigFloat[W, 1, W]
    m = BigFloat(W) * mult
    u = BigFloat[1, 1, -1]
    v = copy(u)
    local rho, E, J, raw
    for _ = 1:35
        # fresh positions, v = midpoint velocity; all displacements negative.
        x = 6(v - u)
        @assert all(-1 .< x .<= 0)
        adv = q -> q .* (1 .+ x) .- circshift(q .* x, -1)
        rho = adv(w) - w
        raw = w .* v .* (1 .+ x ./ 2) .- circshift(w .* v .* x ./ 2, -1)
        J =
            sum(raw) / 3 .+
            (circshift(rho, -1) .- circshift(rho, 1)) ./ (6 * sqrt(big(3)) * 2 * big(pi) / 3)
        E = -6J
        v = u .+ (big(3) / (2m)) .* (E .* (1 .+ x ./ 2) .- circshift(E, 1) .* x ./ 2)
    end
    return (; v = 2v - u, rho, E, J, raw)
end
function run(T, W, ax, cyc, n; mult = 4096, h = T(6), k = 1, kwargs...)
    s, ps = build(T, W, ax, cyc, n; mult, h, k, kwargs...)
    pre = deepcopy(ps)
    w = s.work
    err = nothing
    stats = @timed try
        step!(s, ps, h)
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        err = e.reason
    end
    label = (T, W, ax, cyc, n, mult, k)
    if err !== nothing
        @assert !s.busy && s.time[] == 0 && s.step[] == 0 && s.last_report === nothing
        @assert all(p.x == b.x && p.v == b.v && p.weight == b.weight for (p, b) in zip(ps, pre))
        A = H._ImplicitHybridJacobian(s)
        ratio = err == :linear_residual ? H._gmres_norm(A, w.action) / H._gmres_norm(A, w.rhs) : NaN
        println(
            "FAIL ",
            label,
            " ",
            err,
            " ",
            (w.newton_iterations, w.linear_iterations, w.residual_evaluations, w.backtracks),
            " ",
            ratio,
            " vEB/eps ",
            (w.velocity_residual, w.electric_residual, w.magnetic_residual) ./ eps(T),
        )
    else
        r = implicit_em_diagnostics(s).last_report
        @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
                r.tolerance ==
                128eps(T)
        @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
        @assert r.energy_change == sum(r.defects) == r.delta_field + r.delta_kinetic
        @assert H._implicit_pic_counters_valid(r, s.controls, H._implicit_em_dimension(s.g, 0))
        actual = (r.velocity_residual, r.electric_residual, r.magnetic_residual) ./ eps(T)
        diff = ()
        if k == 1 && h == T(6)
            ref = reference(W, mult)
            errfield(a, x) =
                maximum(
                    abs(Float64(a[I]) - Float64(x[mod1(I[ax] + cyc, 3)])) for
                    I in CartesianIndices(a)
                ) / eps(T)
            dv = maximum(
                (
                    abs(
                        Float64(p.v[ax][i]) -
                        Float64(ref.v[mod1(CartesianIndices(n)[p.id[i]][ax] + cyc, 3)]),
                    ) / eps(T) for p in (ps[1],) for i in eachindex(p.id)
                );
                init = 0.0,
            )
            f = s.fields
            diff = (
                dv,
                errfield(f.E[ax], ref.E),
                errfield(f.J[ax], ref.J),
                errfield(f.rho_np1, ref.rho),
            )
        end
        println(
            "PASS ",
            label,
            " ",
            (r.newton_iterations, r.linear_iterations, r.residual_evaluations, r.backtracks),
            " vEB/eps ",
            actual,
            " vEJrho_error/eps ",
            diff,
            " bytes ",
            stats.bytes,
            " time ",
            stats.time,
        )
    end
    flush(stdout)
    return s, ps
end
