using HybridPlasmaPIC, Test, LinearAlgebra, Statistics
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
const zinit = ComplexF64[1/4-im/8, -1/16+im/4]
const bx = 2.0
const generator = ComplexF64[0 1; -1 bx*im]
function gyro(n, ppc, h; response = 1.0, atol = 1e-14, rtol = 1e-13)
    p = ParticleSet{1,Float64}(n * ppc; q = -1, m = 1)
    p.x[1] .= repeat(collect(0:n-1); inner = ppc)
    p.weight .= 1 / ppc
    p.v[2] .= real(zinit[2])
    p.v[3] .= imag(zinit[2])
    E = (zeros(n), fill(real(zinit[1]), n), fill(imag(zinit[1]), n))
    B = (fill(bx, n), zeros(n), zeros(n))
    init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            resident(p);
            E = map(device, E),
            B = map(device, B),
            response_frequency = response,
            c = 4,
            dt = h,
            variable_dt = true,
            background_charge = 1.0,
            atol,
            rtol,
        ),
    )
end
function checkgyro(st, z)
    a = snapshot(st)
    p = only(a.species)
    r1 = maximum(abs, a.fields.E[2] + im * a.fields.E[3] .- z[1])
    r2 = maximum(abs, p.v[2] + im * p.v[3] .- z[2])
    @test maximum(abs, a.fields.E[1]) < 1e-12
    @test maximum(abs, a.fields.rho) < 1e-12
    @test maximum(abs, p.v[1]) < 1e-12
    return max(r1, r2)
end
cayley(h) = (I - (h / 2) * generator) \ (I + (h / 2) * generator)
@testset "Uniform magnetized mode, exact matrix reference and tolerance control" begin
    target = exp(generator) * zinit
    # The coarsest pair in the initial control is pre-asymptotic even with exact
    # Cayley rotations. Check the exact finite-step orders independently.
    exact = map((4, 8, 16, 32, 64)) do m
        rotation = cayley(3 / (2m)) * cayley(1 / (2m))
        maximum(abs, rotation^(m ÷ 2) * zinit - target)
    end
    println((; case = :analytic, exact, orders = log2.(exact[1:4] ./ exact[2:5])))
    @test abs(exact[1] - 0.03463016790927227) < 1e-12
    errs = map((8, 16, 32, 64)) do m
        h = 1 / m
        st = gyro(64, 4, h)
        z = copy(zinit)
        for k = 1:m
            dt = isodd(k) ? h / 2 : 3h / 2
            z = cayley(dt) * z
            step!(st; dt)
        end
        @test st.time == 1
        @test checkgyro(st, z) < 1e-11
        checkgyro(st, target)
    end
    rates = log2.(errs[1:3] ./ errs[2:4])
    println((; case = :magnetized, errs, rates))
    @test all(1.9 .< rates .< 2.1)
    h = 1 / 4
    vals = map((1e-6, 1e-9, 1e-12)) do tol
        st = gyro(8, 1, h; response = nothing, atol = tol / 10, rtol = tol)
        step!(st)
        r = cuda_implicit_yee_em_host_diagnostics(st).latest
        err = checkgyro(st, cayley(h) * zinit)
        @test r.velocity_residual <= tol + tol / 10
        @test err < 2tol
        (; tol, err, it = r.iterations, vr = r.velocity_residual)
    end
    @test vals[3].err < vals[2].err < vals[1].err
    @test vals[3].it > vals[2].it > vals[1].it
    println((; case = :tolerances, vals))
    flush(stdout)
end
function cavity(n, steps)
    h = 0.5 / steps
    dx = 8.0 / n
    k = 2sinpi(1 / n) / dx
    phase = 2steps * atan(h * k / 2)
    ex = sinpi.(2 .* (0:n) ./ n)
    by = cospi.((2 .* (0:n-1) .+ 1) ./ n)
    p = resident(ParticleSet{1,Float64}(0; q = -1, m = 1))
    st = cuda_yee_pec_em_stepper(
        (n,),
        (8.0,),
        p;
        dt = h,
        c = 1.0,
        E = (ex, -0.5 .* ex),
        implicit = (atol = 1e-14, rtol = 1e-13, max_iterations = 64),
    )
    for k = 1:steps
        step!(st)
    end
    a = cuda_yee_em_host_snapshot(st)
    y = a.fields.E[2]
    @test maximum(abs, y - cos(phase) .* ex) < 1e-11
    @test maximum(abs, a.fields.E[3] + 0.5cos(phase) .* ex) < 1e-11
    @test maximum(abs, a.fields.B[2] + sin(phase) .* by) < 1e-11
    @test maximum(abs, a.fields.B[1] + 0.5sin(phase) .* by) < 1e-11
    @test abs(a.ledger.field_energy - a.ledger.opening_field_energy) < 1e-11
    @test a.ledger.nonlinear.scaled_residual <= 1
    return abs(y[n÷4+1] - cos(k / 2)), abs(y[n÷4+1] - cos(2steps * atan(h * π / 8)))
end
@testset "Independent conducting standing wave, mesh and time" begin
    et = map(m -> first(cavity(8, m)), (4, 8, 16, 32))
    ex = map(n -> last(cavity(n, 32)), (8, 16, 32, 64))
    for errs in (et, ex)
        orders = log2.(errs[1:3] ./ errs[2:4])
        @test all(1.9 .< orders .< 2.1)
        println((; case = errs === et ? :pec_time : :pec_space, errs, orders))
    end
    flush(stdout)
end
@testset "Repeated synchronized physical control and memory" begin
    for n in (256, 4096)
        h = 1 / 8
        st = gyro(n, 16, h)
        for k = 1:3
            step!(st)
        end
        GC.gc(true)
        CUDA.synchronize()
        before = CUDA.used_memory()
        samples = map(1:31) do _
            r = CUDA.@timed step!(st)
            (; r.time, r.cpu_bytes, r.gpu_bytes)
        end
        GC.gc(true)
        CUDA.synchronize()
        after = CUDA.used_memory()
        norm = checkgyro(st, cayley(h)^34 * zinit)
        @test norm < 1e-10
        @test st.step == 34
        peak = Sys.maxrss()
        println((;
            n,
            markers = n * 16,
            before,
            after,
            host = median(x.cpu_bytes for x in samples),
            device = median(x.gpu_bytes for x in samples),
            seconds = median(x.time for x in samples),
            peak,
            norm,
        ))
    end
end
