using HybridPlasmaPIC, FFTW, LinearAlgebra, Test
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
const N = (3, 7, 3)
const L = N .* 0.5
const cells = CartesianIndices(N)
const counts = (length(cells), 2)
const Q = (-1.0, 2.0)
const M = (1.0, 3.0)
const D = ntuple(
    a -> [
        (i == j ? 0.0 : (-1.0)^(i - j) * pi / L[a] / sinpi((i - j) / N[a])) for i = 1:N[a],
        j = 1:N[a]
    ],
    3,
)
const DV = 0.125
const WORK = (:delta_kinetic, :delta_field, :particle_work, :raw_work, :current_work)
logrow(args...) = (rank == 0 && (println(args...); flush(stdout)); nothing)
line(s) = parse.(Float64, split(s))
loc(s, j, a) = (s - 1) * 21 + 3 * (j - 1) + a
function initialize(grid, row, c, tol, reduce, forcing, maxit = 20)
    ids = 1+rank:ranks:length(cells)
    ps = [ParticleSet{3,Float64}(length(ids); q = Q[s], m = M[s]) for s = 1:2]
    for (s, p) in enumerate(ps), (k, id) in enumerate(ids)
        p.id[k] = id
        p.tag[k] = 1000 * s + id
        p.weight[k] = DV / s
        for a = 1:3
            i = loc(s, cells[id][2], a)
            p.x[a][k] = row[i] + (a == 2 ? 0 : (cells[id][a] - 1) * 0.5)
            p.v[a][k] = row[i+42]
        end
    end
    st = build(
        grid,
        ps;
        c,
        nonlinear_rtol = 0,
        nonlinear_atol = tol,
        reduce_turns = reduce,
        component_forcing = forcing,
        memory = 5,
        max_newton = maxit,
    )
    for (a, f) in enumerate((st.fields.E..., st.fields.B...))
        g = fieldview(f)
        for i in CartesianIndices(g)
            g[i] = row[84+(a-1)*7+i[2]]
        end
    end
    init!(st, ps)
    return st
end
# Replicate the small validation arrays only outside the solver and timings.
function observe(st)
    X = zeros(Float64, 3, counts...)
    V = similar(X)
    fill!(V, 0.0)
    seen = zeros(Int, counts...)
    for (s, p) in enumerate(st.owners), k in eachindex(p.id)
        id = Int(p.id[k])
        @assert 1 <= id <= length(cells) && p.weight[k] == DV / s && p.tag[k] == 1000 * s + id
        seen[id, s] += 1
        for a = 1:3
            X[a, id, s] = p.x[a][k]
            V[a, id, s] = p.v[a][k]
        end
    end
    F = zeros(Float64, N..., 14)
    f = st.fields
    for (a, raw) in enumerate((f.E..., f.B..., f.Jraw..., f.J..., f.rho_n, f.rho_np1))
        v = fieldview(raw)
        for i in CartesianIndices(v)
            F[i, a] = v[i]
        end
    end
    @test all(==(1), total(seen))
    return (X = total(X), V = total(V), F = total(F))
end
function compare(data, row)
    xerr = verr = 0.0
    for s = 1:2, id = 1:length(cells), a = 1:3
        i = loc(s, cells[id][2], a)
        x = row[i] + (a == 2 ? 0.0 : (cells[id][a] - 1) * 0.5)
        xerr = max(xerr, abs(rem(data.X[a, id, s] - x, L[a], RoundNearest)))
        verr = max(verr, abs(data.V[a, id, s] - row[i+42]))
    end
    maxerr(range) = maximum(abs(data.F[i, a] - row[84+7*(a-1)+i[2]]) for a in range for i in cells)
    err = [xerr, verr, maxerr(1:3), maxerr(4:6)]
    length(row) > 126 && append!(err, [maxerr(7:9), maxerr(10:12), maxerr(13:14)])
    return err
end
function deriv(f, i, axis, component)
    return sum(
        D[axis][i[axis], j] * f[CartesianIndex(Base.setindex(Tuple(i), j, axis)), component] for
        j = 1:N[axis]
    )
end
div3(f, i, base) = sum(deriv(f, i, a, base + a) for a = 1:3)
function curl3(f, i, base, a)
    b = mod1(a + 1, 3)
    c = mod1(a + 2, 3)
    return deriv(f, i, b, base + c) - deriv(f, i, c, base + b)
end
function stencil(x)
    u = 2 .* x
    j = floor.(Int, u)
    a = u .- j
    return [
        (
            CartesianIndex(ntuple(k -> mod1(j[k] + b[k], N[k]), 3)),
            prod((b[k] == 1 ? 1 - a[k] : a[k]) for k = 1:3),
        ) for b in CartesianIndices((2, 2, 2))
    ]
end
function independent(old, new, h, c)
    fm = (old.F + new.F) / 2
    gauss = divB = continuity = ampere = faraday = lorentz = 0.0
    rho = zeros(N..., 2)
    raw = zeros(N..., 3)
    pwork = raw_work = corrected_work = delta_u = delta_k = 0.0
    dp = zeros(3)
    for i in cells
        gauss = max(gauss, abs(div3(new.F, i, 0) - new.F[i, 14]))
        divB = max(divB, abs(div3(new.F, i, 3)))
        continuity = max(continuity, abs(new.F[i, 14] - new.F[i, 13] + h * div3(new.F, i, 9)))
        for a = 1:3
            ampere = max(
                ampere,
                abs(new.F[i, a] - old.F[i, a] - h * (c^2 * curl3(fm, i, 3, a) - new.F[i, 9+a])),
            )
            faraday = max(faraday, abs(new.F[i, 3+a] - old.F[i, 3+a] + h * curl3(fm, i, 0, a)))
            raw_work += DV * h * fm[i, a] * new.F[i, 6+a]
            corrected_work += DV * h * fm[i, a] * new.F[i, 9+a]
            delta_u +=
                DV * (
                    (new.F[i, a] - old.F[i, a]) * fm[i, a] +
                    c^2 * (new.F[i, a+3] - old.F[i, a+3]) * fm[i, a+3]
                )
        end
    end
    drift = 0.0
    for s = 1:2, id = 1:length(cells)
        x0, x1 = old.X[:, id, s], new.X[:, id, s]
        v0, v1 = old.V[:, id, s], new.V[:, id, s]
        v = (v0 + v1) / 2
        em = zeros(3)
        bm = zeros(3)
        for a = 1:3
            drift = max(drift, abs(rem(x1[a] - x0[a] - h * v[a], L[a], RoundNearest)))
        end
        for (k, x) in enumerate((x0, x1)), (i, f) in stencil(x)
            rho[i, k] += Q[s] / s * f
        end
        for (i, f) in stencil(x0 + h / 2 * v)
            for a = 1:3
                raw[i, a] += Q[s] / s * f * v[a]
                em[a] += f * fm[i, a]
                bm[a] += f * fm[i, a+3]
            end
        end
        lorentz = max(lorentz, norm(v1 - v0 - h * Q[s] / M[s] * (em + cross(v, bm)), Inf))
        pwork += DV * h * Q[s] / s * dot(v, em)
        delta_k += DV * M[s] / s * dot(v1 - v0, v)
        dp += DV * M[s] / s * (v1 - v0)
    end
    scatter =
        max(maximum(abs, new.F[:, :, :, 13:14] - rho), maximum(abs, new.F[:, :, :, 7:9] - raw))
    return (
        [gauss, divB, continuity, drift, scatter],
        [ampere, faraday, lorentz],
        [delta_k, delta_u, pwork, raw_work, corrected_work, dp...],
    )
end
function experiment(grid, tag, tol; reduce = true, forcing = true, rollback = false)
    filename = joinpath("planes", tag * ".txt")
    l = readlines(filename)
    c, steps = line(l[1])
    row = line(l[2])
    if rollback
        failed = initialize(grid, row, c, tol, reduce, forcing, 0)
        old = observe(failed)
        @test_throws HybridPlasmaPIC.ImplicitEMConvergenceError step!(failed, failed.owners, 1 / 8)
        @test observe(failed) == old && failed.last_report === nothing && failed.step[] == 0
        @test step!(failed, failed.owners, 0) === failed
    end
    st = initialize(grid, row, c, tol, reduce, forcing)
    old = observe(st)
    @test maximum(compare(old, row)) < 1e-13
    errors = zeros(7)
    defects = zeros(5)
    equations = zeros(3)
    we = wf = corr = rawdiff = 0.0
    niter = nlin = 0
    bytes = Int[]
    times = Float64[]
    clock = 0.0
    for t = 1:Int(steps)
        vals = line(l[t+2])
        h = vals[1]
        row = vals[2:end]
        @assert length(row) == 190
        timed = @timed step!(st, st.owners, h)
        push!(bytes, largest(timed.bytes))
        push!(times, largest(timed.time))
        clock += h
        new = observe(st)
        d = implicit_em_diagnostics(st)
        r = d.last_report
        @test r.step == t && r.time == clock && r.dt == h && d.current_time_offset == -h / 2
        @test d.particle_charge == 0 && d.velocity_time_offset == d.magnetic_time_offset == 0
        @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <= tol
        @test maximum((r.gauss, r.continuity, r.magnetic_divergence)) <= 256eps()
        @test r.delta_kinetic + r.delta_field == r.energy_change == sum(r.defects)
        @test length(st.work.z) ==
              6length(parent(st.fields.rho_n)) + 3sum(length(p.id) for p in st.work.old_species)
        @test length(st.work.solver.V) == 5
        @test old.F[:, :, :, 14] == new.F[:, :, :, 13]
        niter += r.newton_iterations
        nlin += r.linear_iterations
        errors = max.(errors, compare(new, row))
        independent_defects, independent_rows, works = independent(old, new, h, c)
        defects = max.(defects, independent_defects)
        equations = max.(equations, independent_rows)
        reported =
            [Float64.([getproperty(r, k) for k in WORK]); Float64.(collect(r.momentum_change))]
        we = max(we, maximum(abs, works - reported))
        wf = max(wf, maximum(abs, reported - row[183:end]))
        corr += Float64(r.defects[3])
        rawdiff = max(rawdiff, maximum(abs, new.F[:, :, :, 7:9] - new.F[:, :, :, 10:12]))
        old = new
    end
    @test step!(st, st.owners, 0) === st && observe(st) == old
    dt_err = startswith(tag, "smooth") ? compare(old, line(l[end])) : nothing
    logrow((;
        ranks,
        tag,
        tol,
        reduce,
        forcing,
        errors,
        defects,
        equations,
        we,
        wf,
        corr,
        rawdiff,
        niter,
        nlin,
        warm_bytes = extrema(bytes[2:end]),
        warm_s = extrema(times[2:end]),
        dt_err,
    ))
    @test maximum(errors) <= max(1e-8, 200tol)
    @test maximum(defects) < 1e-11
    @test maximum(equations) < max(4e-12, 8tol)
    @test we < 1e-11 && wf < max(1e-7, 2000tol)
    if tag == "uniform"
        @test abs(corr) < 1e-9 && rawdiff < 1e-8
    else
        @test abs(corr) > 1e-5 && rawdiff > 1e-4
    end
    return corr, dt_err
end
function exercise(grid)
    logrow((;
        VERSION,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        ranks,
        path = pathof(HybridPlasmaPIC),
    ))
    experiment(grid, "uniform", 1e-11; reduce = false, forcing = false, rollback = true)
    coarse = experiment(grid, "smooth4", 1e-7)
    e = []
    for n in (4, 8, 16)
        corr, err = experiment(grid, "smooth$n", 1e-11)
        if n == 4
            @test abs(corr - coarse[1]) < 1e-7
        end
        if !isempty(e)
            p = log2.(e ./ err)
            logrow((; n, p))
            @test all(a -> 1.75 < a < 2.2, p)
        end
        e = err
    end
    experiment(grid, "fast", 1e-11)
    logrow((; peak = largest(Int(Sys.maxrss()))))
end
