# Two fixed steps leave a nonzero opening clock for the last interval. Recover
# that state in a variable-step destination and use both half intervals in its
# next kick. Sparse deposits have at most two contributions per node.
function check_legacy_hybrid(fresh, snapshot, old, schema, dt)
    reference = step!(step!(fresh()))
    before = snapshot(reference)
    @test (before.schema, before.step, before.time) == (schema, 2, 2dt)
    @test (before.last_dt, before.velocity_offset) == (dt, -dt / 2)
    step!(reference; dt = dt / 2)
    after = snapshot(reference)
    @test (after.step, after.time, after.last_dt, after.velocity_offset) ==
          (3, 5dt / 2, dt / 2, -dt / 4)
    in_directory() do directory
        raw, archive = joinpath(directory, "old"), joinpath(directory, "old.run")
        meta = capture_metadata(; rng_seed = 0)
        serialize(raw, old)
        save_run(archive, old, meta)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            other = step!(fresh(); dt = dt / 2)
            load!(other, path)
            @test isempty(differences(contents(snapshot(other)), contents(before)))
            step!(other; dt = dt / 2)
            @test isempty(differences(contents(snapshot(other)), contents(after)))
        end
        # Keep the archive checksum correct so the fixed-step clock check must run.
        save_run(archive, (; old..., time = nextfloat(old.time)), meta)
        check_rejected(() -> load_archive!(reference, archive), "fixed step history", reference)
    end
end
