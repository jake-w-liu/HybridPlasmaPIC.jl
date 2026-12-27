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

@testset "Equal bulk velocities give zero recoil and heating at J = 0, $T" for (T, n, b) in (
    (Float32, 13, 21),
    (Float64, 25, 50),
)
    # Each species has two markers per node with mean speed 7/n. Rounding
    # this quotient before multiplying by n leaves 2^-b instead of zero.
    dx = T(2)^(b ÷ 2 + 4)
    grid = FourierGrid((4,), (4dx,))
    h = T(1 / 8)
    for charges in ((1,), (1, 2), (1, 11))
        ions = [ParticleSet{1,T}(q == 11 ? 0 : 8; q, m = q) for q in charges]
        for ps in ions
            isempty(ps.weight) && continue
            ps.x[1] .= repeat(dx .* (0:3), 2)
            ps.weight .= dx .* repeat([7, n - 7], inner = 4)
            ps.v[2] .= repeat(T[1, 0], inner = 4)
        end
        η = length(ions) == 1 ? T(2)^b : T(1 / 8192)
        model = CoulombHybridModel(TransportElectrons(T(2)); resistivity = η)
        st = HybridStepper(grid, model, CIC(), 0)
        pressure = T(charges == (1, 2) ? 3n : n)
        fill!(st.fields.pe, pressure)
        init!(st, ions)
        @test h <= recommended_dt(st)
        @test all(iszero, st.fields.E[2])
        @test all(iszero, st.friction.heat)
        @test all(r -> all(iszero, r[2]), st.friction.recoil)
        step!(st, ions, h)
        @test all(iszero, st.fields.E[2])
        @test all(==(pressure), st.fields.pe)
        @test first(ions).v[2] == repeat(T[1, 0], inner = 4)
        if charges == (1, 11)
            st.fields.B[3] .= (0, 1, 0, -1)
            init!(st, ions)
            @test any(!iszero, st.fields.J[2])
            @test st.friction.recoil[1][2] == st.friction.resistivity .* st.fields.J[2]
        end
    end
end

@testset "Slip resolves one spacing on either side of a common velocity" begin
    for (T, e) in ((Float32, 75), (Float64, 600)), exponent in (-e, 0, e)
        # n = 3ρ and Γ = 3f. The slip is exactly 3 times the change in f,
        # even when the products n*f and ρ*Γ are outside the grid range.
        ρ, f = T(25) * T(2)^exponent, T(7) * T(2)^exponent
        flux = (f, nextfloat(f), prevfloat(f))
        slip = HybridPlasmaPIC._species_slip(3ρ, flux, ρ, (3f, 3f, 3f))
        @test slip == (zero(T), 3eps(f), -3eps(f))
    end
end

@testset "A rounded total flux preserves co-motion and adjacent drifts" begin
    for T in (Float32, Float64), q in (1, 2)
        grid = FourierGrid((4,), (T(4),))
        st = HybridStepper(grid, HybridModel(TransportElectrons(T(2)); η = one(T)), CIC(), 0)
        ions = [ParticleSet{1,T}(4; q = s, m = s^2) for s in (1, q)]
        # Both fluxes are exact at speed 3/4, but their sum is halfway
        # between two grid values. With d₁ = 1 and d₂ = d, let A be the
        # second flux minus 3d/4. The two slips are -A and A/d.
        d, v = T(1 / 2) + 2eps(T), T(3 / 4)
        for (ps, density) in zip(ions, (one(T), d))
            ps.x[1] .= 0:3
            fill!(ps.weight, density / ps.q)
            fill!(ps.v[2], v)
        end
        for u in (prevfloat(v), v, nextfloat(v))
            fill!(ions[2].v[2], u)
            fill!(st.fields.pe, zero(T))
            init!(st, ions)
            A = d * u - d * v
            @test iszero(A) == (u == v)
            P = 1 + q * d
            G = (q - 1) * A / P
            S = A^2 * (1 + q / d) / P
            part = (1 + d) / P
            for (gridvalues, expected) in (
                (st.fields.E[2], G),
                (st.friction.heat, S),
                (st.friction.recoil[1][2], -part * A),
                (st.friction.recoil[2][2], part * q * A / d),
            )
                @test all(x -> isapprox(x, expected; rtol = 4eps(T)), gridvalues)
            end
            h = T(1 / 16)
            @test h <= recommended_dt(st)
            step!(st, ions, h)
            @test all(x -> isapprox(x, h * S; rtol = 4eps(T)), st.fields.pe)
        end
    end
end

@testset "Electron heating survives a lost or overflowing weighted slip square $T" for (
    T,
    scale,
    speed,
) in (
    (Float32, 60, 12),
    (Float64, 500, 100),
)

    # Each beam has density d, unit charge and mass. The uniform opposite
    # velocities cancel Γ, G and J. With η₀ = 1/d the only acceleration
    # at the first kick is −2v. The midpoint speed is therefore 7V/8.
    for kind in (:tiny, :large, :coulomb)
        d = T(2)^(kind == :large ? scale : -scale)
        dx = kind == :large ? one(T) : T(2)^(scale ÷ 2 + 4)
        V = T(2)^-(kind == :coulomb && T == Float32 ? 20 : speed)
        h = T(1 / 8)
        initial = 2d * V^2
        closure = TransportElectrons(T(2))
        model = if kind == :coulomb
            # At p₀ = 2d V² the initial temperature is V².
            CoulombHybridModel(closure; resistivity = V^3 / d, nfloor = d / 4)
        else
            HybridModel(closure; η = inv(d), nfloor = d / 4)
        end
        st = HybridStepper(FourierGrid((4,), (4dx,)), model, CIC(), 0)
        kind == :coulomb && fill!(st.fields.pe, initial)
        ions = [ParticleSet{1,T}(4) for _ = 1:2]
        for (p, v) in zip(ions, (V, -V))
            p.x[1] .= (0:3) .* dx
            fill!(p.weight, d * dx)
            fill!(p.v[2], v)
        end
        init!(st, ions)
        step!(st, ions, h)
        @test all(==(7V / 8), ions[1].v[2])
        @test all(==(-7V / 8), ions[2].v[2])
        # Heating is 4ηd²(7V/8)². For Coulomb resistivity, y = p/p₀
        # satisfies y' = 2(7/8)² y^(-3/2) during the frozen RK interval.
        if kind == :coulomb
            increment(y) = 2 * (7 / 8)^2 * h / (y * sqrt(y))
            k1 = increment(1)
            k2 = increment(1 + k1 / 2)
            k3 = increment(1 + k2 / 2)
            k4 = increment(1 + k3)
            expected = 1 + (k1 + 2k2 + 2k3 + k4) / 6
            @test all(p -> isapprox(p / initial, expected; rtol = 4eps(T)), st.fields.pe)
        else
            @test all(==(initial * (2h * (7 / 8)^2)), st.fields.pe)
        end
    end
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
