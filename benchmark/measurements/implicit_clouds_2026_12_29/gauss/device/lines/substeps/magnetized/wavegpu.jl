include(joinpath(@__DIR__, "..", "divergence", "device.jl"))
include("wavecommon.jl")
function rotate(T, D, shape, sgn, nsub)
    m = mode(T, D, shape, sgn)
    cfg = (; dt = 1 / 4, n_sub = nsub, variable_dt = true, c = m.c, shape)
    s = init!(
        cuda_implicit_empic(
            m.n,
            m.L,
            dps.(populations(m, 1:prod(m.n)));
            cfg...,
            E = map(dev, m.E),
            B = map(dev, m.B),
        ),
    )
    θ = t = 0.0
    maxerr = maxen = maxwork = maxtol = 0.0
    mktempdir() do root
        path = joinpath(root, "state")
        for (step, dt) in enumerate(T[1/4, 3/8, 3/16])
            h = dt / nsub
            θ, θ0 = phase(m, h, nsub, θ)
            step == 3 && save_checkpoint(path, s)
            step!(s; dt)
            a = cuda_implicit_em_host_snapshot(s)
            for j = 1:nsub
                t = T(t + h)
            end
            @test a.step == step && a.time === t
            if step == 3
                load_checkpoint!(s, path)
                step!(s; dt)
                @test isequal(a, cuda_implicit_em_host_snapshot(s))
            end
            d = cuda_implicit_em_host_diagnostics(s)
            @test d.substep_dt === h && sum(d.defects) == d.latest.work[1] + d.latest.work[5]
            f = a.fields
            r = errors(m, f.E, f.B, f.J, f.Jraw, f.rho, a.species, θ, θ0)
            maxerr = max(maxerr, maximum(values(r)[1:7]))
            maxen = max(maxen, abs(r.energy / energy0(m) - 1))
            maxwork = max(maxwork, maximum(abs, Float64.(d.latest.work)))
            maxtol = max(maxtol, maximum(values(d.latest)[2:7]))
        end
    end
    println("GPUWAVE ", (; T, D, shape, sgn, nsub, ω = m.ω, maxerr, maxen, maxwork, maxtol))
    flush(stdout)
    @test maxerr < 1024eps(T)
    @test maxen < 512eps(T)
    @test maxwork < 512eps(T)
    @test maxtol <= 256eps(T)
end
@testset "Magnetized mobile pair, two rotating eigenmodes" begin
    for T in (Float64, Float32),
        D = 1:3,
        (shape, nsub) in ((PCS(), 3), (CIC(), 2), (TSC(), 3)),
        sgn in (-1, 1)

        @testset "T=$T D=$D shape=$shape sign=$sgn" begin
            rotate(T, D, shape, sgn, nsub)
        end
    end
end
@show Sys.maxrss()
