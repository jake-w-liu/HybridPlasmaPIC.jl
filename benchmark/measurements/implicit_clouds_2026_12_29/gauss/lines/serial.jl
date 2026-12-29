using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd()) && VERSION >= v"1.13.0"
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
println((VERSION, pathof(H), Threads.nthreads(), BLAS.get_num_threads()))
function check(T, n, d; fixed = false)
    ps = ParticleSet{length(n),T}[]
    g = FourierGrid(n, T.(n))
    s = ImplicitEMPICStepper(g, CIC(), ps)
    init!(s, ps)
    axis = mod1(d + 1, length(n))
    tol = 256eps(T)
    f = s.fields.E[d]
    function tryone(level, step)
        a = nextfloat(T(level), step)
        for I in CartesianIndices(f)
            f[I] = I[axis] == 1 ? (I[d] == 1 ? a : T(level)) : 0
        end
        e = abs(BigFloat(a) - BigFloat(level)) * big(pi) / (n[d] * sinpi(1 / big(n[d])))
        gauss = try
            implicit_em_diagnostics(s).gauss
        catch err
            err isa H._ImplicitEMTrialError || rethrow()
            Inf
        end
        if fixed
            @test isfinite(gauss) == (e <= tol)
            if iszero(step)
                @test iszero(gauss)
            elseif e <= tol
                @test gauss ≈ Float64(e) rtol = 64eps(T)
            end
        end
        if iszero(step) || (isfinite(gauss) != (e <= tol))
            println((; T, n, d, level, step, gauss, tol, ratio = Float64(e / tol)))
            flush(stdout)
            return true
        end
        false
    end
    tryone(4608, 0)
    try
        init!(s, ps)
        println((; T, n, d, init_gauss = implicit_em_diagnostics(s).gauss))
    catch err
        err isa H._ImplicitEMTrialError || rethrow()
        rethrow()
    end
    foreach(a -> fill!(a, zero(T)), s.fields.E)
    init!(s, ps)
    for level = 65:127, sign in (-1, 1), step in (3, 5)
        tryone(level, sign * step) && break
    end
    endpoint = s.work.endpoint
    for (a, k) in ((endpoint.E, 3), (endpoint.B, -5), (endpoint.J, 7))
        for I in CartesianIndices(f)
            a[d][I] = I[axis] == 1 ? (I[d] == 1 ? nextfloat(T(94), k) : T(94)) : -T(4608)
        end
    end
    c, gauss, m = H._implicit_em_field_defects!(s, endpoint, T(1 / 4))
    unit = eps(T(94)) * pi / (n[d] * sinpi(1 / n[d]))
    println((; T, n, d, expected = (1.75, 3, 5), actual = Float64.((c, gauss, m)) ./ unit))
    fixed && @test all(
        isapprox(x, y; rtol = 64eps(T)) for
        (x, y) in zip(Float64.((c, gauss, m)) ./ unit, (1.75, 3, 5))
    )
    work = s.work
    divergences() = H._implicit_em_divergence!(work.divergence[1], endpoint.E, g, work.curlE)
    for _ = 1:3
        divergences()
    end
    q = @timed for repeat = 1:100
        divergences()
    end
    println((; T, n, d, bytes = q.bytes / 100, us = q.time * 1e4))
    flush(stdout)
end
@testset "direct pulse" begin
    for T in (Float32, Float64), n in ((7, 11), (7, 11, 13)), d = 1:length(n)
        check(T, n, d; fixed = !isempty(ARGS))
    end
end
