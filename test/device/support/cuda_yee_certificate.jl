@testset "Certified restart $shape $subcycles $correction" for (j, shape) in
                                                               enumerate((CIC(), TSC(), PCS())),
    subcycles in (1, 2),
    correction in (:none, :longitudinal)

    build() = periodic(
        shape,
        false;
        subcycles,
        boris_certificate = :particle,
        current_correction = correction,
    )
    model = build()
    w = only(model.motion)
    @test all(isempty, (w.Ep..., w.Bp..., w.scales...))
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "arc")
        save_checkpoint(raw, model)
        @test isequal(snapshot(load_checkpoint!(build(), raw)), snapshot(model))
        step!(model)
        s = snapshot(model)
        @test only(s.previous_position) == X
        @test only(s.previous_velocity) == V
        @test s.schema == 24 + j + 3 * (subcycles == 2) + 12 * (correction === :longitudinal)
        save_checkpoint(raw, model)
        archive_run(arc, model; rng_seed = 23)
        step!(model)
        next = snapshot(model)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            restored = build()
            @test loader(restored, path) === restored
            @test isequal(snapshot(restored), s)
            y = snapshot(step!(restored))
            for d = 1:3
                @test maximum(abs, y.species[1].v[d] - next.species[1].v[d]) < 2e-13
                @test maximum(abs, y.fields.E[d] - next.fields.E[d]) < 2e-13
            end
        end
        batch = periodic(shape, false; subcycles, current_correction = correction)
        @test_throws ArgumentError load_checkpoint!(batch, raw)
        for alter! in (
            a -> a.previous_position[1][1] += 1 / 64,
            a -> a.previous_velocity[1][1][1] += 1 / 64,
            a -> a.species[1].v[2][2] += 1 / 64,
        )
            bad = deepcopy(s)
            alter!(bad)
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(model, raw)
            @test isequal(snapshot(model), next)
        end
    end
end

@testset "Unsupported certificates and failed kicks" begin
    @test_throws ArgumentError periodic(CIC(), true; boris_certificate = :particle)
    @test_throws ArgumentError periodic(CIC(), false; boris_certificate = true)
    model = periodic(TSC(), false; boris_certificate = :particle)
    step!(model)
    saved = snapshot(model)
    # The magnetic rotation denominator overflows. No partial kick,
    # field, clock or new position history can become visible.
    copyto!(model.fields.B[3], fill(1e270, N))
    @test_throws ArgumentError step!(model)
    copyto!(model.fields.B[3], saved.fields.B[3])
    @test isequal(snapshot(model), saved)
    @test step!(model) === model
end

@testset "The overflow midpoint is outside the native Boris range" for direction in (-1.0, 1.0),
    weight in (0.0, 0x1p-128)
    # The two increments in one half kick each round away separately.
    # Their sum is exactly half the spacing of the last finite binade.
    for field in (prevfloat(0x1p971), 0x1p971, 1.5 * 0x1p971)
        y = direction * floatmax(Float64)
        speed = (zeros(4), fill(y, 4), zeros(4))
        ps = population([0.0, 2.0, 4.0, 6.0], speed; q = 1, weight = fill(weight, 4))
        E = map(device, (zeros(4), fill(direction * field, 4), zeros(4)))
        st = init!(
            cuda_yee_em_stepper(
                (4,),
                (8.0,),
                ps;
                dt = 1.0,
                c = 1.0,
                E,
                boris_certificate = :particle,
            ),
        )
        before = snapshot(st)
        exact = setprecision(BigFloat, 256) do
            Float64(BigFloat(y) + direction * BigFloat(field) / 2)
        end
        if isfinite(exact)
            @test step!(st) === st
            @test all(==(exact), only(snapshot(st).species).v[2])
        else
            @test_throws ArgumentError step!(st)
            @test isequal(snapshot(st), before)
        end
    end
end
