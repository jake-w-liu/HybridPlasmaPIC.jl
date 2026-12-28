include("transverse91.jl")
function friction91(shape, m)
    n = 8
    first = ions91(n; v = (zeros(n), ones(n), zeros(n)))
    second = ions91(n; v = (zeros(n), -ones(n), zeros(n)), weights = fill(0.5, n), q = 2.0, m = 4.0)
    p = [first, second]
    st = init!(
        build91(
            IsothermalElectrons(0.0),
            n;
            shape,
            B = ntuple(_ -> zeros(n), 3),
            dt = 1 / m,
            p,
            coeff = (η = 0.125,),
        ),
    )
    initial = snap91(st)
    @test initial.friction.parts[1][1] ≈ 2 / 3 atol = 0 rtol = 4eps()
    @test initial.friction.parts[2][1] ≈ 4 / 3 atol = 0 rtol = 4eps()
    @test initial.fields.E[2][1] ≈ -2 / 3 / 8 atol = 0 rtol = 4eps()
    @test initial.friction.slips[1][2][1] ≈ 4 / 3 atol = 0 rtol = 4eps()
    @test initial.friction.slips[2][2][1] ≈ -8 / 3 atol = 0 rtol = 4eps()
    prior = 3.0
    delta = 2.0
    for j = 1:m
        s = snap91(step!(st))
        u, v = s.species[1].v[2][1], s.species[2].v[2][1]
        @test abs(u + 2v + 1) < 4e-14
        if j == 1
            @test u ≈ 1 - 1 / (8m) rtol = 4eps() atol = 0
            @test v ≈ -1 + 1 / (16m) rtol = 4eps() atol = 0
        end
        kinetic = u^2 + 2v^2
        @test kinetic < prior
        prior = kinetic
        delta = u - v
    end
    return abs(delta - 2exp(-3 / 16 * (1 - 0.5 / m)))
end
@testset "friction charge shares, ion momentum and decay" begin
    for shape in (CIC(), TSC())
        errs = [friction91(shape, m) for m in (4, 8, 16)]
        rates = log2.(errs[1:2] ./ errs[2:3])
        println("charge drag ", shape, " err ", errs, " orders ", rates)
        @test minimum(rates) > 1.8
    end
end
function cyclic91(shape)
    law = HybridModel(PolytropicElectrons(0.25, 1.0, 2.0))
    n = 8
    B = map(dev91, (ones(n), zeros(n), zeros(n)))
    make() = init_camcl!(
        cuda_camcl_stepper((n,), (8.0,), law, [dev91(ions91(n))]; B, dt = 0.125, shape, NB = 2),
    )
    st = make()
    for (h, nb, why) in ((0.125, 2, :initial), (0.25, 4, :persistent), (0.125, 4, :substep_change))
        s = cuda_camcl_host_snapshot(step_camcl!(st, h; NB = nb))
        @test s.receipt.bootstrap === why
        @test s.receipt.live
        @test s.core.fields.B == map(Array, B)
        @test all(v -> all(iszero, v), s.core.fields.E)
    end
    fill!(st.fields.B[1], 1.25)
    CUDA.synchronize()
    saved = cuda_camcl_host_snapshot(st)
    @test cuda_camcl_host_diagnostics(st).magnetic_edit_pending
    save_checkpoint("pending-cam91.chk", st)
    st2 = load_checkpoint!(make(), "pending-cam91.chk")
    @test isequal(cuda_camcl_host_snapshot(st2), saved)
    for x in (st, st2)
        @test step_camcl!(x, 0.0; NB = 2) === x
        @test isequal(cuda_camcl_host_snapshot(x), saved)
        @test_throws ArgumentError step_camcl!(x, 2.0; NB = 2)
        @test isequal(cuda_camcl_host_snapshot(x), saved)
        step_camcl!(x, 0.125; NB = 4)
        @test cuda_camcl_host_snapshot(x).receipt.bootstrap === :magnetic_edit
    end
    @test isequal(cuda_camcl_host_snapshot(st), cuda_camcl_host_snapshot(st2))
end
@testset "CAM-CL edit, variable substeps and replay" begin
    for shape in (CIC(), TSC())
        cyclic91(shape)
    end
end
flush(stdout)
