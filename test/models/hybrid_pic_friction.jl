using HybridPlasmaPIC, Test, Main.TestSupport

function beams()
    g = FourierGrid((4,), (2.0,))
    model = HybridModel(TransportElectrons(5 / 3); η = 1 / 32)
    st = HybridStepper(g, model, CIC(), 0)
    fill!(st.fields.pe, 1)
    ions = [ParticleSet{1,Float64}(4; q = s, m = s^2) for s = 1:3]
    for (s, p) in enumerate(ions)
        p.x[1] .= (0:3) ./ 2
        fill!(p.weight, 1 / (2s))
        fill!(p.v[3], isodd(s) ? 1 / 4 : -1 / 4)
    end
    return init!(st, ions), ions
end

@testset "Rejected changes to the ion mixture preserve the next kick" begin
    st, ions = beams()
    h = 1 / 64
    before = recommended_dt(st)
    for count in (1, 2, 3)
        empty = deepcopy(ions[1:count])
        foreach(p -> fill!(p.weight, 0), empty)
        empty[1].m = 1 / 256
        check_rejected(() -> init!(st, empty), "Ohm-law density", st, ions)
        check_rejected(() -> step!(st, empty, h), "midpoint density", st, ions)
        @test recommended_dt(st) == before
    end
    # Each species contributes one unit of charge density. With n = 3,
    # Γz = 1/4 and Σ q² n_s = 6, E vanishes and the accelerations are
    # η times (-1/4, 1/2, -1/4). The first kick advances half a step.
    step!(st, ions, h)
    for (s, a) in enumerate((-1 / 4, 1 / 2, -1 / 4))
        v = isodd(s) ? 1 / 4 : -1 / 4
        @test all(==(v + h * a / 64), ions[s].v[3])
    end
    control, reference = beams()
    step!(control, reference, h)
    bad = deepcopy(ions[1:2])
    bad[1].v[1][1] = NaN
    in_directory() do directory
        path = joinpath(directory, "accepted")
        save_checkpoint(path, st, ions)
        accepted = read(path)
        for save in
            (() -> save_checkpoint(path, st, bad), () -> archive_run(path, st, bad; rng_seed = 0))
            check_rejected(save, "velocity component 1", st, ions)
            @test read(path) == accepted
        end
    end
    step!(st, ions, h / 2)
    step!(control, reference, h / 2)
    @test saved_state(st, ions) == saved_state(control, reference)
end
