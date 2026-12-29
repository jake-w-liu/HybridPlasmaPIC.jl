include("density.jl")
@testset "Raw and archive, reversed mixture" begin
    for T in (Float32, Float64)
        run = coupled(T)
        step!(run..., STEP)
        mktempdir() do dir
            good = joinpath(dir, "good")
            bad = joinpath(dir, "bad")
            archive_run(good, run...)
            archived = H.load_run(good)
            saved = deepcopy(archived.state)
            d, t = only(saved.rf_feedback.samples)
            saved.rf_feedback.samples[1] = (2d, t / 2)
            H.save_run(bad, saved, archived.meta)
            current = H._checkpoint_state(run...)
            @test_throws "opening electron density" load_archive!(run..., bad)
            after = H._checkpoint_state(run...)
            @test after.fields == current.fields && after.species == current.species
            @test after.rf_feedback.samples == current.rf_feedback.samples &&
                  after.ion_rf_phase.moments == current.ion_rf_phase.moments
            dest = coupled(T)
            load_archive!(dest..., good)
            for dt in (0.0, STEP / 2, STEP)
                step!(dest..., dt)
                step!(run..., dt)
            end
            primary = H._checkpoint_state(run...)
            replayed = H._checkpoint_state(dest...)
            @test primary.fields == replayed.fields && primary.species == replayed.species
            @test primary.rf_feedback.samples == replayed.rf_feedback.samples &&
                  primary.ion_rf_phase.moments == replayed.ion_rf_phase.moments
        end
    end
end
@testset "Averaged charge, SI normalization and range extremes" begin
    for T in (Float32, Float64)
        for x in (
            nextfloat(zero(T)),
            floatmin(T),
            prevfloat(one(T)),
            one(T),
            nextfloat(one(T)),
            prevfloat(floatmax(T)),
            floatmax(T),
        )
            lower = (Q(prevfloat(x)) + Q(x)) / 2
            upper = Q(x) + Q(eps(x)) / 2
            for w in (Q(1 // 7), Q(1 // 2), Q(1))
                average = w * Q(x) + (1 - w) * Q(prevfloat(x))
                unit = Q(1) / average
                for total in
                    (w * lower + (1 - w) * Q(prevfloat(x)), w * upper + (1 - w) * Q(prevfloat(x)))
                    @test H._tah_rf_density_matches(T, 1.0, total, unit)
                    x >= floatmin(T) && @test !H._tah_rf_density_matches(T, 1.25, total, unit)
                end
            end
        end
    end
end
