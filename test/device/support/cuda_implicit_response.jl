import LinearAlgebra

# The homogeneous charged mode has a two-by-two complex midpoint system.
# Keep a nonzero current, electric field and both transverse components.
function responding_plasma(h, q, m, b, frequency; budget = 2)
    n = 8
    ps = ParticleSet{1,Float64}(n; q, m)
    ps.x[1] .= 0:(n-1)
    ps.v[2] .= 1 / 16
    ps.v[3] .= 1 / 4
    ps.weight .= 1
    return init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            resident(ps);
            dt = h,
            E = map(device, (zeros(n), fill(0.25, n), fill(-0.125, n))),
            B = map(device, (fill(b, n), zeros(n), zeros(n))),
            response_frequency = frequency,
            max_iterations = budget,
            background_charge = -q,
        ),
    )
end

@testset "Frozen magnetic rotation and uniform cold plasma response" begin
    for q in (-1.0, 2.0), b in (-8.0, 0.0, 8.0)
        h, m = 4.0, q^2
        picard = responding_plasma(h, q, m, b, nothing; budget = 4)
        seed = snapshot(picard)
        @test_throws "iteration budget" step!(picard)
        @test isequal(snapshot(picard), seed)
        st = responding_plasma(h, q, m, b, 1.0)
        e, v = 1 / 4 - im / 8, 1 / 16 + im / 4
        for k = 1:4
            s = snapshot(step!(st))
            w = (v + h * q / (2m) * e) / (1 + h^2 * q^2 / (4m) + im * h * q * b / (2m))
            e, v = e - h * q * w, 2w - v
            @test s.schema == 33
            @test s.latest.iterations == 2
            @test s.latest.velocity_residual <= 1.01e-11
            @test maximum(abs, s.fields.E[2] .+ im .* s.fields.E[3] .- e) < 1e-12
            u = only(s.species).v
            @test maximum(abs, u[2] .+ im .* u[3] .- v) < 1e-12
            @test abs(report(st).work.energy_defect) < 1e-12
        end
    end
end

@testset "Magnetic rotation with oblique field and both velocity laws" begin
    for proper in (false, true), q in (-1.0, 1.0)
        p = ParticleSet{1,Float64}(1; q, m = 1)
        p.x[1][1] = 2.0
        u = [0.125, -0.25, 0.25]
        for d = 1:3
            p.v[d][1] = u[d]
        end
        p.weight[1] = 0
        h, b = 1 / 2, [24.0, -18.0, 6.0]
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(p);
                dt = h,
                B = map(x -> device(fill(x, 8)), Tuple(b)),
                kinematics = proper ? :relativistic : :nonrelativistic,
                response_frequency = 0,
                max_iterations = 2,
            ),
        )
        # For pure rotation the exact endpoint gamma equals the initial one.
        γ = proper ? sqrt(1 + sum(abs2, u)) : 1.0
        R = [0.0 b[3] -b[2]; -b[3] 0.0 b[1]; b[2] -b[1] 0.0]
        M = q * h / (2γ) * R
        reference = (LinearAlgebra.I - M) \ ((LinearAlgebra.I + M) * u)
        s = snapshot(step!(st))
        @test s.latest.iterations == 2
        @test collect(map(only, only(s.species).v)) ≈ reference atol = 2e-14
        @test only(only(s.species).x[1]) ≈ 2 + h * (u[1] + reference[1]) / (2γ) atol = 2e-14
    end
end

@testset "Response policy, variable interval and retained trajectory" begin
    for frequency in (true, -1.0, NaN, Inf, floatmax(Float64), floatmin(Float64))
        @test_throws ArgumentError coupled(; response_frequency = frequency)
    end
    for proper in (false, true), limit in (0, 8)
        build(frequency) = init!(
            coupled(;
                response_frequency = frequency,
                variable_dt = true,
                max_crossings = limit,
                kinematics = proper ? :relativistic : :nonrelativistic,
            ),
        )
        st, reference = build(1.0), build(nothing)
        for h in (H, H / 2, 0.1)
            s, r = snapshot(step!(st; dt = h)), snapshot(step!(reference; dt = h))
            @test s.schema == r.schema + 32
            @test s.latest.velocity_residual <= 1.1e-12
            for d = 1:3
                @test s.fields.E[d] ≈ r.fields.E[d] atol = 5e-12
                @test s.fields.B[d] ≈ r.fields.B[d] atol = 5e-12
                for (ps, ref) in zip(s.species, r.species)
                    @test ps.v[d] ≈ ref.v[d] atol = 5e-12
                end
            end
        end
        mktempdir() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 41)
            saved = snapshot(st)
            expected = snapshot(step!(st; dt = H / 4))
            for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
                other = build(0.0)
                before = snapshot(other)
                @test_throws ArgumentError restore!(other, file)
                @test isequal(snapshot(other), before)
                dest = build(1.0)
                restore!(dest, file)
                @test isequal(snapshot(dest), saved)
                @test isequal(snapshot(step!(dest; dt = H / 4)), expected)
            end
        end
    end
    # A misleading response may stall the update. Only the unscaled
    # physical defect can decide acceptance, even for a tiny update.
    stalled = responding_plasma(1.0, -1.0, 1.0, 0.0, 1.0e10)
    before = snapshot(stalled)
    @test_throws "iteration budget" step!(stalled)
    @test isequal(snapshot(stalled), before)
end

@testset "The opening of step two was an admitted duration" begin
    make() = init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            empty_population();
            dt = 0.125,
            variable_dt = true,
            response_frequency = 1.0,
        ),
    )
    h = 0x1p-512
    st = make()
    before = snapshot(st)
    @test_throws ArgumentError step!(st; dt = h)
    @test isequal(snapshot(st), before)
    step!(st; dt = 0.0625)
    s = snapshot(step!(st))
    interval = (; s.interval..., time = h)
    bad = (; s..., interval, time = h + interval.dt)
    mktempdir() do dir
        path = joinpath(dir, "state")
        serialize(path, bad)
        dest = make()
        @test_throws ArgumentError load_checkpoint!(dest, path)
        @test isequal(snapshot(dest), before)
    end
end

@testset "Large magnetic response preserves a stationary equilibrium" begin
    for q in (-1, 1), frequency in (nothing, 0, 1)
        ps = ParticleSet{1,Float64}(1; q, m = 0x1p-800)
        ps.x[1][1] = 2
        ps.weight[1] = 0
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                resident(ps);
                dt = 1,
                B = map(device, (fill(0x1p256, 8), zeros(8), zeros(8))),
                response_frequency = frequency,
            ),
        )
        before = snapshot(st)
        s = snapshot(step!(st))
        @test s.latest.iterations == 1
        @test iszero(s.latest.velocity_residual)
        @test isequal(before.species, s.species)
        @test isequal(before.fields, s.fields)
    end
end
