using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization

function beams(count = 3; ηH = 0.0)
    g = FourierGrid((4,), (2.0,))
    model = HybridModel(TransportElectrons(5 / 3); η = 1 / 32, ηH)
    st = HybridStepper(g, model, CIC(), 0)
    fill!(st.fields.pe, 1)
    ions = [ParticleSet{1,Float64}(4; q = s, m = s^2) for s = 1:count]
    for (s, p) in enumerate(ions)
        p.x[1] .= (0:3) ./ 2
        fill!(p.weight, 1 / (2s))
        fill!(p.v[3], isodd(s) ? 1 / 4 : -1 / 4)
    end
    return init!(st, ions), ions
end

function with_tracer(ions)
    tracer = deepcopy(first(ions))
    fill!(tracer.weight, 0)
    foreach(v -> fill!(v, 0), tracer.v)
    return [ions; tracer]
end

@testset "A new tracer sees the same two beams after a rejection or restart" begin
    h = 1 / 64
    # Equal charge densities, opposite drifts. Γ = 0 and Gz = -1/6, so
    # E_z = -η/6. With J = 0 a new tracer starts with zero recoil.
    function check_kick(st, ions)
        rows = with_tracer(ions)
        step!(st, rows, h)
        @test all(==(-h / (32 * 12)), last(rows).v[3])
    end
    for rejected in (init!, (st, ps) -> step!(st, ps, h))
        st, ions = beams(2)
        empty = deepcopy(ions)
        foreach(ps -> fill!(ps.weight, 0), empty)
        check_rejected(() -> rejected(st, empty), "density", st, ions)
        check_kick(st, ions)
    end
    in_directory() do directory
        source, ions = beams(2)
        raw, run = joinpath(directory, "raw"), joinpath(directory, "run")
        save_checkpoint(raw, source, ions)
        archive_run(run, source, ions; rng_seed = 0)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, run))
            fresh = HybridStepper(source.g, source.model, CIC(), 0)
            rows = deepcopy(ions)
            load!(fresh, rows, path)
            check_kick(fresh, rows)
        end
        # A single beam can acquire tracers while writing the record. This
        # needs only the single-species E and carried force, even after restore.
        single, beam = beams(1)
        rows = with_tracer(beam)
        save_checkpoint(raw, single, rows)
        @test deserialize(raw).friction_current === nothing
        load_checkpoint!(source, ions, raw)
        extra = with_tracer(ions)
        step!(source, extra, h)
        @test all(iszero, last(extra).v[3])
    end
end

@testset "Transport restart checks the drift correction against its Ohm law" begin
    fresh() = beams(2; ηH = 1 / 1024)
    function advance!(st, ions)
        step!(st, ions, 1 / 64)
        # The current belongs to the carried E, even if a drive next edits B.
        st.fields.B[2] .+= (0, 1 / 8, 0, -1 / 8)
    end
    refused = [
        "missing required fields: friction_field" =>
            s -> Base.structdiff(s, (; friction_field = 0)),
        "missing required fields: friction_current" =>
            s -> Base.structdiff(s, (; friction_current = 0)),
        "unsupported checkpoint friction field policy" =>
            s -> merge(s, (; friction_field_policy = 2)),
        "requires common recoil" => s -> merge(s, (; friction_current = nothing)),
        "independent storage" => s -> merge(s, (; friction_field = s.E)),
        "independent storage" => s -> merge(s, (; friction_current = s.species[1].v)),
    ]
    for c = 1:3
        push!(
            refused,
            "checkpoint friction_field must be finite" => s -> (s.friction_field[c][2] = NaN; s),
            "checkpoint friction_current must be finite" =>
                s -> (s.friction_current[c][2] = Inf; s),
            "friction field disagrees" => s -> (s.friction_field[c][2] += 1; s),
            "friction field disagrees" => s -> (s.friction_current[c][2] += 1; s),
        )
    end
    check_restart(fresh, advance!; refused)
end

@testset "Legacy transport mixtures keep their next fixed-population kick" begin
    in_directory() do directory
        reference, ions = beams(2)
        path = joinpath(directory, "legacy")
        save_checkpoint(path, reference, ions)
        old = Base.structdiff(
            deserialize(path),
            (; friction_field_policy = 0, friction_field = 0, friction_current = 0),
        )
        serialize(path, old)
        st, rows = beams(2)
        load_checkpoint!(st, rows, path)
        h = 1 / 64
        extra = with_tracer(rows)
        for grow in (() -> step!(st, extra, h), () -> save_checkpoint(path, st, extra))
            check_rejected(grow, "older transport checkpoint", st, rows)
        end
        step!(st, rows, h)
        step!(reference, ions, h)
        @test saved_state(st, rows) == saved_state(reference, ions)
        added, control = with_tracer(rows), with_tracer(ions)
        step!(st, added, h)
        step!(reference, control, h)
        @test saved_state(st, added) == saved_state(reference, control)
        load_checkpoint!(st, rows, path)
        @test init!(st, with_tracer(rows)) === st
    end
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
