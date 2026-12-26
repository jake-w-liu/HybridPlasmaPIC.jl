# A model can read its checkpoint with the schedule repaired. While the
# schedule is damaged it must neither apply the source nor replace the files.
const SCHEDULE_ERROR = "linear schedule knots or exposure prefix changed"

function check_schedule_damage(run, advance, observe, cases...; idle = nothing)
    before = saved_state(run...)
    in_directory() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, run...)
        archive_run(archive, run...; rng_seed = 0)
        intact = read(raw), read(archive)
        for (message, (values, index, replacement)) in cases
            original = values[index]
            values[index] = replacement
            @test_throws message advance()
            if idle !== nothing
                @test_throws message idle()
            end
            @test_throws message observe()
            @test_throws message save_checkpoint(raw, run...)
            @test_throws message archive_run(archive, run...; rng_seed = 0)
            @test (read(raw), read(archive)) == intact
            @test_throws message load_checkpoint!(run..., raw)
            @test_throws message load_archive!(run..., archive)
            values[index] = original
            @test isempty(differences(saved_state(run...), before))
        end
    end
end
