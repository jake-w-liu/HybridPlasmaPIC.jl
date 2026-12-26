function origin_state(resident, schema, mean)
    p = ParticleSet{1,Float32}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 1.25f0, 0.1f0, 0.25f0
    grid = YeeGrid((8,), (8.0f0,); boundaries = (:periodic,))
    return metal_yee_em_stepper(
        grid,
        [resident(p)];
        dt = 0.125f0,
        background_charge = -0.25f0 / 8,
        mean_electric_x = mean,
        shape = (CIC(), TSC(), PCS())[mod1(schema, 3)],
        subcycles = schema <= 3 ? 1 : 2,
    )
end

function refused(resident, saved, schema, raw, arc)
    snap = metal_yee_em_host_snapshot
    mean = saved.configuration.mean_electric_x
    dest = origin_state(resident, schema, mean)
    before = snap(dest)
    @test before.configuration == saved.configuration
    serialize(raw, saved)
    save_run(arc, saved, load_run(arc).meta)
    for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
        @test_throws "restored synchronized phase" restore!(dest, path)
        @test isequal(snap(dest), before)
    end
    @test isequal(snap(step!(dest)), snap(step!(origin_state(resident, schema, mean))))
end

function check_metal_yee_origin(resident)
    @testset "Periodic Yee opening and closing field replay, schema $schema" for schema = 1:6
        snap = metal_yee_em_host_snapshot
        state = origin_state(resident, schema, 0.25f0)
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            for k = 0:2
                saved = snap(state)
                @test (saved.step, saved.schema) == (k, schema)
                @test (sum(saved.previous.E[1]) / 8 ≈ 0.25f0) == (k <= 1)
                save_checkpoint(raw, state)
                archive_run(arc, state; rng_seed = 12)
                expected = snap(step!(state))
                for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                    dest = origin_state(resident, schema, 0.25f0)
                    restore!(dest, path)
                    @test isequal(snap(dest), saved)
                    @test isequal(snap(step!(dest)), expected)
                end
                if k <= 1
                    # A uniform offset is invisible to the divergence.
                    cfg = (; saved.configuration..., mean_electric_x = 0.0f0)
                    refused(resident, (; saved..., configuration = cfg), schema, raw, arc)
                end
                if k > 0
                    # The stored impulse cannot produce this transverse field.
                    bad = deepcopy(saved)
                    bad.fields.E[2][1] += 0.25f0
                    refused(resident, bad, schema, raw, arc)
                end
            end
        end
    end
end
