using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show Sys.CPU_NAME BLAS.get_num_threads() FFTW.get_num_threads() pathof(H) VERSION
function mesh(n, flags = nothing, perm = (1, 2, 3))
    g = FourierGrid(n, Float32.(n))
    flags === nothing && return g
    p = plan_fft!(g.cbuf, perm; flags)
    pi = plan_ifft!(g.cbuf, perm; flags)
    return FourierGrid(
        g.n,
        g.L,
        g.dx,
        g.midx,
        g.kfull,
        g.ik,
        g.kvec,
        p,
        pi,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
    )
end
function build(g; factor = 2, middle = 2, shift = 1, forcing = false, axis = 3)
    T = Float32
    cells = CartesianIndices(g.n)
    ps = [ParticleSet{3,T}(length(cells); q, m = factor * 4096^2) for q in (1, -1)]
    for (i, cell) in enumerate(cells)
        plane = mod1(cell[axis] + shift, 3)
        for p in ps
            p.weight[i] = plane == 2 ? middle : factor * 4096
            for k = 1:3
                p.x[k][i] = cell[k] - 1
            end
        end
        ps[1].v[axis][i] = plane == 3 ? -1 : 1
    end
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
        component_forcing = forcing,
    )
    init!(st, ps)
    return st, ps
end
function trial(g; factor = 2, middle = 2, shift = 1, forcing = false, axis = 3, printall = false)
    st, ps = build(g; factor, middle, shift, forcing, axis)
    opening = copy(ps[1].v[axis])
    w = st.work
    e = eps(Float32)
    try
        step!(st, ps, Float32(6factor))
    catch err
        err isa ImplicitEMConvergenceError || rethrow()
        println(
            "REFUSED ",
            (g.n, axis, middle, shift, forcing),
            " ",
            err.reason,
            " ",
            w.linear_iterations,
        )
        return :refused
    end
    r = implicit_em_diagnostics(st).last_report
    passed =
        all(<(0), st.fields.E[axis]) &&
        all(ps[1].v[axis] .< opening) &&
        !all(iszero, st.fields.rho_np1)
    if printall || !passed
        println(
            passed ? "PASS " : "MISSED ",
            (g.n, axis, middle, shift, forcing),
            " ",
            (r.newton_iterations, r.linear_iterations, r.backtracks),
            " velocity ",
            extrema((ps[1].v[axis] .- opening) ./ e),
            " E ",
            extrema(st.fields.E[axis]),
            " ρ ",
            extrema(st.fields.rho_np1),
            " residuals ",
            (
                r.velocity_residual,
                r.electric_residual,
                r.magnetic_residual,
                r.gauss,
                r.continuity,
                r.magnetic_divergence,
            ) ./ e,
        )
    end
    @assert r.residual_evaluations == 2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
            r.tolerance ==
            128e
    @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256e
    return passed ? :pass : :missed
end

function comparecurl(::Type{T}) where {T}
    n = (7, 11, 3)
    g = FourierGrid(n, T.(n))
    vt() = ntuple(_ -> zeros(T, n), 3)
    fields, scratch, old, new = vt(), vt(), vt(), vt()
    scale = T(2)^(precision(T) - 4)
    for I in CartesianIndices(n)
        fields[3][I] = scale * T((1.125, -1.25, 0)[I[3]])
    end
    N = n[1]
    signal(x) = (4pi / N^2) * sum(k -> k * sinpi(2k * (x - 2) / N), 1:(N÷2))
    for perturbed in (false, true)
        perturbed && (fields[3][2, :, :] .+= one(T))
        expected = [perturbed ? signal(I[1]) : 0.0 for I in CartesianIndices(n)]
        curl!(old, fields, g)
        H._implicit_em_curl!(new, fields, g, scratch)
        err(v) = maximum((maximum(abs, v[1]), maximum(abs, v[2] .- expected), maximum(abs, v[3])))
        println("sensor ", (T, perturbed), " errors ", (err(old), err(new)))
        function old!()
            return curl!(old, fields, g)
        end
        function new!()
            return H._implicit_em_curl!(new, fields, g, scratch)
        end
        old!()
        new!()
        allocations(f) = minimum(i -> @allocated(f()), 1:5)
        elapsed(f) = minimum(i -> @elapsed(begin
            for _ = 1:100
                f()
            end
        end), 1:5)
        println(
            "per call old vs new ",
            (allocations(old!), allocations(new!)),
            " bytes, ",
            (elapsed(old!) * 1e4, elapsed(new!) * 1e4),
            " μs",
        )
    end
end
for T in (Float32, Float64)
    comparecurl(T)
end
@testset "The curl of a transverse impulse on axial planes in $T" for T in (Float32, Float64)
    n = (7, 11, 3)
    g = FourierGrid(n, T.(n))
    vector() = ntuple(_ -> zeros(T, n), 3)
    fields, scratch, out = vector(), vector(), vector()
    scale = T(2)^(precision(T) - 4)
    for I in CartesianIndices(n)
        fields[3][I] = scale * T((1.125, -1.25, 0)[I[3]])
    end
    H._implicit_em_curl!(out, fields, g, scratch)
    @test all(a -> all(iszero, a), out)
    # Add a unit impulse at x = 1. Its derivative uses both signs of
    # every nonzero mode on the odd grid, with curl_y = -dE_z/dx.
    fields[3][2, :, :] .+= one(T)
    original = copy(fields[3])
    H._implicit_em_curl!(out, fields, g, scratch)
    @test fields[3] == original
    N = n[1]
    signal(x) = (4pi / N^2) * sum(k -> k * sinpi(2k * (x - 2) / N), 1:(N÷2))
    expected = [signal(I[1]) for I in CartesianIndices(n)]
    @test maximum(abs, out[1]) <= 32eps(T)
    @test maximum(abs, out[2] .- expected) <= 32eps(T)
    @test all(iszero, out[3])
end


flush(stdout)
function variants!()
    totals = Dict(:pass => 0, :missed => 0, :refused => 0)
    for n in (
        (7, 7, 3),
        (3, 7, 7),
        (7, 3, 7),
        (7, 11, 3),
        (13, 7, 3),
        (11, 11, 3),
        (13, 13, 3),
        (17, 17, 3),
        (19, 19, 3),
        (23, 23, 3),
    )
        g = mesh(n)
        ax = findfirst(==(3), n)
        for middle in (2, 1), shift = 0:2, forcing in (true, false)
            result = trial(
                g;
                axis = ax,
                middle,
                shift,
                forcing,
                printall = n == (7, 7, 3) || (n == (7, 11, 3) && shift == 0 && forcing),
            )
            totals[result] += 1
        end
        println("cells ", n, " cumulative ", totals)
        flush(stdout)
    end
    for flag in (
            FFTW.ESTIMATE,
            FFTW.ESTIMATE | FFTW.UNALIGNED,
            FFTW.MEASURE,
            FFTW.PATIENT,
            FFTW.ESTIMATE | FFTW.NO_SIMD,
        ),
        perm in ((1, 2, 3), (2, 1, 3), (3, 2, 1), (3, 1, 2))

        g = mesh((7, 7, 3), flag, perm)
        println("PLAN ", (flag, perm), " ", g.plan)
        for middle in (2, 1), shift = 0:2, forcing in (true, false)
            result = trial(g; middle, shift, forcing, printall = (shift == 1 && !forcing))
            totals[result] += 1
        end
        println("cumulative ", totals)
        flush(stdout)
    end
    @test totals == Dict(:pass => 360, :missed => 0, :refused => 0)
end
@testset "Axis permutations, plans and forcing" begin
    variants!()
end
