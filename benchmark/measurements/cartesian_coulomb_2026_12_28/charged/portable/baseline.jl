include(joinpath(@__DIR__, "header.jl"))
@testset "Complete matching constrains both self histories" for (T, count) in
                                                                ((Float32, 2), (Float64, 3))
    # The first species occupies one cell, the other has one row in
    # the second cell. Complete matching in an earlier interval would
    # require identical per-cell occupancies. The self counts in that
    # interval would then be even for both pairs and triplets.
    function paired(; third = false, pairing = :matched, enabled = true)
        rows = map(1:(third ? 3 : 2)) do i
            ps = ParticleSet{1,T}(count; q = i == 1 ? -1 : 1, m = i)
            fill!(ps.x[1], T(0.25))
            i == 2 && !third && (ps.x[1][end] = T(1.25))
            ps.v[3] .= T(0.125i) .* (1:count)
            resident(ps)
        end
        cross = (; species = (1, 2), gcoeff = 0.125, pairing)
        gcoeff = enabled ? 1.0 : (1.0, 0.0)
        coulomb = (; gcoeff, u_floor = 1 / 8, seed = 89, cross)
        st = cuda_electrostatic_stepper((2,), (T(2),), rows; dt = 1 / 64, shape = NGP(), coulomb)
        return step!(step!(init!(st)))
    end
    st = paired()
    original = snapshot(st)
    src = original.coulomb_source
    phase = src.phase
    @test (phase.pair_events, phase.triplets) == (count == 2 ? (1, 0) : (4, 1))
    @test (phase.cross.pair_events, phase.cross.total_pair_events) == (count - 1, 2count - 2)
    change = (; phase.cross..., total_pair_events = 2count - 1)
    bad = (; phase..., cross = change)
    mktempdir() do dir
        raw, archive = joinpath(dir, "bad"), joinpath(dir, "saved")
        serialize(raw, (; original..., coulomb_source = (; src..., phase = bad)))
        archive_run(archive, st; rng_seed = 89)
        bytes = read(archive)
        load_checkpoint!(st, raw)
        restored = snapshot(st).coulomb_source.phase
        @test restored == bad
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 89)
        @test read(archive) != bytes
        step!(st)
        @test st.step == 3
        println((;
            T,
            count,
            prior_self = restored.total_pair_events - restored.pair_events,
            prior_triplets = restored.total_triplets - restored.triplets,
            prior_matched = restored.cross.total_pair_events - restored.cross.pair_events,
            loaded = true,
            resaved = true,
            overwrote_archive = true,
            advanced = true,
        ))
    end
end
