@testset "A rounded PEC fixed point must satisfy each endpoint equation" begin
    function reject(st)
        before = snapshot(st)
        for _ = 1:2
            @test_throws "did not converge" step!(st)
            @test isequal(snapshot(st), before)
        end
    end
    strict = (atol = 1e-13, rtol = 0.0, max_iterations = 2)
    for relativistic in (false, true)
        # These transverse products agree in Float64. Their exact difference
        # gives a normal momentum change of -1/8 in the first trial.
        b = 0x1p54
        y, z = 1.0 + 0x1p-27, b * (1.0 - 0x1p-27)
        @test y * z == b
        @test (BigFloat(y) * z - b) * H == -1 / 8
        p = population(1.0, 1.0, [2.0], (0.0, y, 1.0), 0.0)
        B = (fill(b, 4), fill(z, 4))
        reject(
            cuda_yee_pec_em_stepper(
                (4,),
                (4.0,),
                p;
                dt = H,
                c = C,
                B,
                implicit = strict,
                relativistic,
            ),
        )
        # An impulse smaller than one ulp of the opening momentum can
        # still exceed an absolute tolerance.
        p = population(1.0, 1.0, [2.0], (1.0, 0.0, 0.0), 0.0)
        reject(
            cuda_yee_pec_em_stepper(
                (4,),
                (4.0,),
                p;
                dt = H,
                c = C,
                left_electric = 0x1p-54,
                implicit = (; strict..., atol = 1e-20),
                relativistic,
            ),
        )
    end

    # The exact longitudinal current impulse is 1/8. The large bias
    # rounds Ex - Ix back to Ex. The large mass keeps the force small.
    p = population(1.0, 0x1p100, [1.0], (1.0, 0.0, 0.0), 1.0)
    reject(
        cuda_yee_pec_em_stepper((4,), (4.0,), p; dt = H, left_electric = 0x1p55, implicit = strict),
    )
    for (e, b, c) in ((0x1p55, 0.0, 0x1p-26), (1.0, 0x1p58, 1.0))
        # At the first interior node the Ampere increment is 1/16 in
        # the first case. The second loses a Faraday increment of 1/8.
        p = population(0.0, 1.0, Float64[], (0.0, 0.0, 0.0), 0.0)
        E = ([0.0, e, e, e, 0.0], zeros(5))
        B = (zeros(4), fill(b, 4))
        reject(cuda_yee_pec_em_stepper((4,), (4.0,), p; dt = H, c, E, B, implicit = strict))
    end
end

@testset "A symmetric PEC bounce still checks the incoming leg" begin
    for relativistic in (false, true), b in (0x1p56, 0x1p58)
        # The normal forces before and after the bounce sum to zero.
        # Before impact the exact magnetic force is -4 or -16.
        y, z = 1.0 + 0x1p-27, b * (1.0 - 0x1p-27)
        w = 0x1p-60
        p = population(1.0, 1.0, [4.0 - H / 4], (0.5, y, 1.0), w)
        B = (fill(b, 4), fill(z, 4))
        st = cuda_yee_pec_em_stepper(
            (4,),
            (4.0,),
            p;
            dt = H,
            c = C,
            B,
            left_electric = -w * H / 4,
            implicit = CONTROL,
            relativistic,
        )
        gamma = relativistic ? inv(sqrt(1 - (1.25 + BigFloat(y)^2) / C^2)) : 1.0
        incident = gamma / 2 + H / 2 * (BigFloat(y) * z - b)
        if incident > 0
            a = snapshot(step!(st))
            @test a.ledger.contacts == (0, 1)
            @test a.ledger.wall_impulse[2] ≈ 2w * incident rtol = 4eps()
        else
            opening = snapshot(st)
            @test_throws "incident" step!(st)
            @test isequal(snapshot(st), opening)
        end
    end
end

@testset "An overflowing first PEC residual ratio can converge" begin
    @test isinf(8.0 / floatmin(Float64))
    p = population(1.0, 1.0, [1.0], (0.0, 0.0, 0.0), 0.0)
    solve = (atol = floatmin(Float64), rtol = 0.0, max_iterations = 2)
    st = cuda_yee_pec_em_stepper((4,), (4.0,), p; dt = H, left_electric = 64.0, implicit = solve)
    a = snapshot(step!(st))
    @test a.ledger.nonlinear.iterations == 2
    @test a.ledger.nonlinear.scaled_residual == 0.0
    @test only(a.species[1].x[1]) == 1.5
    @test only(a.species[1].v[1]) == 8.0
end

@testset "PEC crossing fractions are physical even off a rounded plane" begin
    dx = 0.75
    lo, hi = prevfloat(1.5), nextfloat(1.5)
    @test 2dx - lo == hi - 2dx
    @test (2 - lo / dx) / (hi / dx - lo / dx) == 1 / 3
    for (x, y) in ((lo, hi), (hi, lo))
        vx = (y - x) / H
        # Cancel the field in the opening cell. The Boris drift crosses
        # at half time too, so both outer nodes get half a step of CIC.
        p = population(1.0, 1.0, [x], (vx, 0.5, 0.0), 1.0)
        left_electric = x / dx - ceil(x / dx)
        st = cuda_yee_pec_em_stepper((4,), (4dx,), p; dt = H, left_electric)
        b = snapshot(step!(st))
        @test only(b.species[1].x[1]) == y
        @test b.last_impulse[2][2] == (0.5 / dx) * (H / 2) * 0x1p-53
        @test b.last_impulse[2][4] == (0.5 / dx) * (H / 2) * 0x1p-52

        function crossing(atol)
            tracer = population(1.0, 1.0, [x], (vx, 0.0, 0.0), 1.0)
            return cuda_yee_pec_em_stepper(
                (4,),
                (4dx,),
                tracer;
                dt = H,
                left_electric = -1.0,
                implicit = (atol = atol, rtol = 0.0, max_iterations = 1),
            )
        end
        a = snapshot(step!(crossing(0.1)))
        @test only(a.species[1].x[1]) == y
        # The jump is crossed at half time. Integrate the two axial
        # fields over equal spans using their stored endpoint values.
        before, after = a.previous_fields.E[1], a.fields.E[1]
        exact = abs(sum(BigFloat.(before[2:3]) + BigFloat.(after[2:3]))) * H / 4
        @test a.ledger.nonlinear.velocity_residual ≈ exact rtol = 2eps()
        @test_throws "did not converge" step!(crossing(0.05))
    end
end

@testset "A finite gap cannot be an instantaneous PEC contact" begin
    x, vx = floatmin(Float64), -0x1.0p60
    @test x / abs(vx) == 0.0
    for implicit in (nothing, CONTROL)
        p = population(0.0, 1.0, [x], (vx, 0.0, 0.0), 1.0)
        st = cuda_yee_pec_em_stepper((4,), (4.0,), p; dt = 0x1p-62, implicit)
        opening = snapshot(st)
        @test_throws ArgumentError step!(st)
        @test isequal(snapshot(st), opening)
    end
end

@testset "PEC Lorentz admission uses the unrounded scaled tolerance" begin
    for defect in (0.125, 0x1p-37)
        function trial(atol)
            p = population(1.0, 1.0, [2.0], (0.5, 0.0, 0.0), 0.0)
            return cuda_yee_pec_em_stepper(
                (8,),
                (8.0,),
                p;
                dt = 0.125,
                left_electric = -8defect,
                implicit = (; atol, rtol = defect, max_iterations = 1),
            )
        end
        strict = prevfloat(defect / 2)
        @test fma(defect, 0.5, strict) == defect
        @test BigFloat(strict) + defect / 2 < defect
        st = trial(strict)
        before = snapshot(st)
        @test_throws "did not converge" step!(st)
        @test isequal(snapshot(st), before)
        @test snapshot(step!(trial(defect / 2))).ledger.nonlinear.velocity_residual == defect
    end
end
