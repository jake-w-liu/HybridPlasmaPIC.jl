include("../cuda_principal_pressure_2026_12_28/setup.jl")
import MPI
@assert !MPI.Initialized()
function make(amp, bias, shape, n)
    ps = ParticleSet{1,Float64}(n ÷ 2; q = 1, m = 0x1p64)
    ps.x[1] .= 0:2:n-2
    ps.weight .= 2amp
    cuda_yee_em_stepper(
        (n,),
        (Float64(n),),
        resident(ps);
        shape,
        dt = 1 / 32,
        boris_certificate = :particle,
        background_charge = -amp,
        mean_electric_x = bias,
    )
end
snapshot(st) = cuda_yee_em_host_snapshot(st)
function measure(amp, bias, shape, n, valid)
    build(b) = make(amp, b, shape, n)
    st = build(bias)
    result = try
        s = snapshot(init!(st))
        mean = sum(BigFloat, s.fields.E[1]) / n
        println((; amp, bias, shape, n, mean, peak = maximum(abs, s.fields.E[1])))
        mean
    catch e
        e isa ArgumentError || rethrow()
        println((; amp, bias, shape, n, message = sprint(showerror, e)))
        nothing
    end
    if valid
        @test result !== nothing && isapprox(result, bias; rtol = sqrt(eps()))
        return
    end
    @test result === nothing
    @test !st.initialized
    clean = init!(build(0.0))
    mktempdir() do d
        for stage = 0:1
            stage == 0 || step!(clean)
            state = snapshot(clean)
            @test state.step == stage
            raw = joinpath(d, "seed")
            save_checkpoint(raw, clean)
            reader = build(0.0)
            @test isequal(snapshot(load_checkpoint!(reader, raw)), state)
            bad = (; state..., configuration = (; state.configuration..., mean_electric_x = bias))
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(build(bias), raw)
            arc = joinpath(d, "arc")
            archive_run(arc, clean; rng_seed = 96)
            save_run(arc, bad, load_run(arc).meta)
            @test_throws ArgumentError load_archive!(build(bias), arc)
        end
    end
    flush(stdout)
end
@testset "Resolve the prescribed longitudinal mean" begin
    for shape in (CIC(), TSC(), PCS()), bias in (-1.0, 1.0)
        measure(0x1p20, bias, shape, 8, true)
        measure(0x1p60, bias, shape, 8, false)
    end
end
