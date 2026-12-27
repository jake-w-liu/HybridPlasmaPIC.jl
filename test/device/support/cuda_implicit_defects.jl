# A cancellation after the first subtraction erased the change in the
# uniform transverse field. The midpoint curl and actual impulse cancel.
@testset "Maxwell endpoint cancellation cannot hide a lost uniform field" begin
    for frequency in (nothing, 1.0), (b, ey) in ((0x1p55, 1.0), (0x1p20, 0x1p-33))
        n = 8
        s = (-1.0) .^ (0:(n-1))
        p = ParticleSet{1,Float64}(n; q = 1, m = 0x1p50)
        p.x[1] .= 0:(n-1)
        p.v[2] .= -2 .* s
        p.weight .= 3b
        B = (zeros(n), zeros(n), s .* b)
        E = (zeros(n), fill(ey, n), zeros(n))
        st = init!(
            cuda_implicit_yee_em_stepper(
                (n,),
                (Float64(n),),
                resident(p);
                dt = 1.0,
                response_frequency = frequency,
                B = map(device, B),
                E = map(device, E),
                background_charge = -3b,
            ),
        )
        before = snapshot(st)
        @test (-ey + 2b) - 2b == 0
        @test abs((-BigFloat(ey) + 2b) - 2b) > 1.01e-11
        @test_throws "endpoint Maxwell residual" step!(st)
        @test isequal(snapshot(st), before)
    end
end

@testset "Native product cancellation cannot hide a Lorentz residual" begin
    for frequency in (nothing, 0.0), b in (0x1p54, 0x1p20)
        n = 8
        y, z = 1 + 0x1p-27, b * (1 - 0x1p-27)
        p = ParticleSet{1,Float64}(1; q = 1, m = 1)
        p.x[1][1] = 2
        p.v[2][1], p.v[3][1], p.weight[1] = y, 1.0, 0.0
        st = init!(
            cuda_implicit_yee_em_stepper(
                (n,),
                (Float64(n),),
                resident(p);
                dt = 1.0,
                response_frequency = frequency,
                B = map(device, (zeros(n), fill(b, n), fill(z, n))),
                max_iterations = 2,
            ),
        )
        before = snapshot(st)
        @test y * z == b
        @test abs(BigFloat(y) * z - b) > 1.01e-11
        @test_throws "iteration budget" step!(st)
        @test isequal(snapshot(st), before)
    end
end
