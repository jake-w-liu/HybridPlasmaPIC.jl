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

# Colocated opposite streams cancel term by term. The remaining unit
# marker has the same represented PCS coefficients in both populations.
function compensated_current(n, weights, split; long = false)
    function stream(q, w, v)
        p = ParticleSet{1,Float64}(length(w); q, m = 0x1p110)
        p.x[1] .= 2.25
        p.weight .= abs.(w)
        p.v[2] .= 0.25 .* v
        p.v[3] .= -0.5 .* v
        return resident(p)
    end
    moving =
        split ? [stream(1, [w], sign(w)) for w in weights] : [stream(1, weights, sign.(weights))]
    rest = stream(-1, weights, 0)
    return init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            [moving..., rest];
            dt = 1 / 8,
            max_crossings = long ? n : 0,
        ),
    )
end

@testset "Opposed streams preserve transverse impulse" begin
    for long in (false, true)
        reference = snapshot(step!(compensated_current(8, [1.0], false; long)))
        @test sum(reference.impulse[2]) ≈ 1 / 32
        @test sum(reference.impulse[3]) ≈ -1 / 16
        for split in (false, true), large in ([0x1p60], [0x1p200, 0x1p140, 0x1p80])
            weights = [large; 1.0; -large]
            st = compensated_current(8, weights, split; long)
            s = snapshot(step!(st))
            @test s.impulse == reference.impulse
            @test s.fields == reference.fields
            # The single residual stream drives nonzero electric work.
            # Its signed contribution used to disappear in the reduction
            # within one species, although the impulse already survived.
            @test !iszero(reference.latest.work[2])
            @test s.latest.work == reference.latest.work
            @test s.latest.ampere_residual <= 1.01e-11
            mktempdir() do dir
                raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
                save_checkpoint(raw, st)
                archive_run(arc, st; rng_seed = 34)
                for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                    dest = compensated_current(8, weights, split; long)
                    restore!(dest, path)
                    @test isequal(snapshot(dest), s)
                end
            end
        end
    end
end

@testset "Magnetic interpolation preserves a small central field" begin
    # At x=2.5 the three face weights are (1, 6, 1)/8. Thus Bz=3/4
    # and the opening velocity cannot be a midpoint solution.
    for limit in (0, 8), strength in (0.0, 0x1p60)
        p = ParticleSet{1,Float64}(1; q = 1, m = 1)
        p.x[1][1], p.v[2][1], p.weight[1] = 2.5, 0.25, 0.0
        bz = zeros(8)
        bz[2:4] .= (strength, 1.0, -strength)
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(p);
                dt = 1.0,
                c = 0x1p-60,
                B = map(device, (zeros(8), zeros(8), bz)),
                max_crossings = limit,
                max_iterations = 1,
            ),
        )
        before = snapshot(st)
        @test (BigFloat(bz[2]) + 6bz[3] + bz[4]) / 8 == 0.75
        @test_throws "iteration budget" step!(st)
        @test isequal(snapshot(st), before)
    end
end

@testset "Coupled Lorentz products retain the gather error" begin
    for limit in (0, 8), offset in (0, 2)
        p = ParticleSet{1,Float64}(1; q = 1, m = 1)
        p.x[1][1] = 2.5
        p.v[2][1], p.v[3][1], p.weight[1] = 0.25, 0.25, 0.0
        by, bz = fill(0.75 * 0x1p20, 8), zeros(8)
        amplitude = 0x1p25
        bz[2:4] .= (amplitude, nextfloat(0x1p20, offset), -amplitude)
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(p);
                dt = 1.0,
                c = 0x1p-50,
                B = map(device, (zeros(8), by, bz)),
                max_crossings = limit,
                max_iterations = 1,
            ),
        )
        # Both weighted sums are individually representable. The ordered
        # Bz sum loses the small offset before subtracting the By product.
        exact = (BigFloat(bz[2]) + 6bz[3] + bz[4]) / 8
        @test Float64(exact) == exact
        @test (bz[2] + 6bz[3] + bz[4]) / 8 == by[3]
        if iszero(offset)
            @test step!(st) === st
        else
            @test abs(exact - by[3]) / 4 > 1.01e-11
            before = snapshot(st)
            @test_throws "iteration budget" step!(st)
            @test isequal(snapshot(st), before)
        end
    end
end

@testset "Lorentz bounds retain the endpoint half-spacing" begin
    # The magnetic midpoint rounds back to the opening field, even
    # though Faraday changed the central face by one spacing. The
    # face weights at x = 5/2 are (1, 6, 1)/8 and h*q/m is one.
    h, b = 0x1p-24, 0x1p30
    @test 4h == eps(b)
    @test (b + nextfloat(b)) / 2 == b
    for kinematics in (:nonrelativistic, :relativistic), limit in (0, 8), amplitude in (0.0, 2.0)
        p = ParticleSet{1,Float64}(1; q = 1 / h, m = 1)
        p.x[1][1], p.v[2][1], p.v[3][1], p.weight[1] = 2.5, 1.0, 1.0, 0.0
        ey = amplitude .* [1, 1, 1, -1, -1, -1, -1, 1]
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(p);
                dt = h,
                c = 3.0,
                E = map(device, (zeros(8), ey, zeros(8))),
                B = map(device, (zeros(8), fill(b, 8), fill(b, 8))),
                max_iterations = 1,
                max_crossings = limit,
                kinematics,
            ),
        )
        if iszero(amplitude)
            @test step!(st) === st
        else
            velocity = kinematics === :relativistic ? inv(sqrt(1 + 2 / BigFloat(9))) : 1.0
            @test velocity * (BigFloat(nextfloat(b)) - b) * 3 / 8 > 1.01e-11
            before = snapshot(st)
            @test_throws "iteration budget" step!(st)
            @test isequal(snapshot(st), before)
        end
    end
end

@testset "A signed drift survives cancellation across empty and moving populations" begin
    for direction in (-1, 1), turns in (0, 1, 2)
        speed = direction * (turns == 0 ? 0.25 : 8.0turns)
        function beam(w)
            function stream(q, weight, v)
                p = ParticleSet{1,Float64}(length(weight); q, m = 0x1p110)
                fill!(p.x[1], 2.25)
                p.weight .= weight
                p.v[1] .= v
                return resident(p)
            end
            rows = [
                stream(1, Float64[], 0),
                stream(1, [w, 1.0], speed),
                stream(-1, Float64[], 0),
                stream(-1, [w, 1.0], (speed, 0.0)),
                stream(1, Float64[], 0),
            ]
            st = cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                rows;
                dt = 1.0,
                max_periods = max(1, turns),
                max_crossings = turns == 1 ? 8 : 0,
            )
            return snapshot(step!(init!(st)))
        end
        reference, opposed = beam(0.0), beam(0x1p60)
        @test sum(reference.impulse[1]) ≈ speed
        @test opposed.impulse == reference.impulse
        @test opposed.fields == reference.fields
    end
end

@testset "Periodic Lorentz admission uses the unrounded tolerance" begin
    for defect in (0.125, 0x1p-37)
        function trial(atol)
            p = ParticleSet{1,Float64}(1; q = 1, m = 1)
            p.x[1][1], p.weight[1] = 2.0, 0.0
            return init!(
                cuda_implicit_yee_em_stepper(
                    (8,),
                    (8.0,),
                    resident(p);
                    dt = 0.125,
                    mean_electric_x = -8defect,
                    atol,
                    rtol = defect / 2,
                    max_iterations = 1,
                ),
            )
        end
        strict = prevfloat(defect / 2)
        @test strict + defect / 2 == defect
        @test BigFloat(strict) + defect / 2 < defect
        st = trial(strict)
        before = snapshot(st)
        @test_throws "iteration budget" step!(st)
        @test isequal(snapshot(st), before)
        @test snapshot(step!(trial(defect / 2))).latest.velocity_residual == defect
    end
end
