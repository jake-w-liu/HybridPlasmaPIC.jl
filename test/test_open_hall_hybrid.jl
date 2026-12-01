using Test
using Random
using HybridPlasmaPIC

@testset "Synchronous open Hall essentials" begin
    for T in (Float32, Float64)
        @testset "$T" begin
            op = MixedShockOperators((3, 3), (T(2), T(3)))
            p = ParticleSet{2,T}(prod(op.n))
            for (i, I) in enumerate(CartesianIndices(op.n))
                for d = 1:2
                    p.x[d][i] = op.coordinates[d][I[d]]
                end
                p.weight[i] = op.sbp.H[I[1]] * op.dx[2]
            end
            # Unit inward speed, density 8, face area 3 and dt=1/8 give
            # exactly three births. No old particle moves or exits initially.
            left = OpenHallReservoir(T(8), one(T), zero(T))
            right = OpenHallReservoir(zero(T), zero(T), zero(T))
            species = [p]
            rng = T === Float32 ? Xoshiro(41) : MersenneTwister(41)
            st = OpenHallHybrid(
                op,
                HybridModel(IsothermalElectrons(zero(T))),
                species,
                [(left, right)];
                rng,
                max_levels = 0,
                max_births = 3,
                max_particles = 32,
                max_draws = 1024,
            )
            init!(st, species)
            snapshot() = (
                x = map(copy, p.x),
                v = map(copy, p.v),
                weight = copy(p.weight),
                id = copy(p.id),
                tag = copy(p.tag),
                fields = deepcopy(HybridPlasmaPIC._hybrid_field_state(st.fields)),
                time = st.time[],
                step = st.step[],
                last_dt = st.last_dt[],
                alpha = copy(st.alpha),
                next_index = copy(st.next_index),
                elapsed = st.source_elapsed,
                future = rand(deepcopy(st.rng), UInt64, 8),
            )
            initial = snapshot()
            @test step!(st, species, zero(T)) === st
            @test isequal(snapshot(), initial)
            @test_throws ArgumentError step!(st, species, -one(T))
            @test isequal(snapshot(), initial)
            h = T(1 / 8)
            step!(st, species, h)
            @test st.time[] == h && st.step[] == 1 && st.last_dt[] == h
            @test nparticles(p) == prod(op.n) + 3
            @test st.births[1].count == st.last_births[1].count == 3
            @test all(e -> iszero(e.count), st.exits)
            @test st.last_report.births == 3 && st.last_report.exits == 0
            @test 0 < st.last_report.uniform_requests <= st.controls.max_draws
            @test st.next_index[1] == prod(op.n) + 4
            @test all(a -> all(isfinite, a), st.fields.B)
            diagnostics = open_hall_diagnostics(st)
            @test diagnostics.particle_totals.count == nparticles(p)
            @test diagnostics.source.source_elapsed == h
            mktempdir() do directory
                checkpoint = joinpath(directory, "hall.bin")
                archive = joinpath(directory, "hall.run")
                save_checkpoint(checkpoint, st, species)
                saved = snapshot()
                step!(st, species, h)
                @test st.births[1].count == 6 && st.last_births[1].count == 3
                load_checkpoint!(st, species, checkpoint)
                @test isequal(snapshot(), saved)
                archive_run(archive, st, species; rng_seed = 41)
                step!(st, species, h)
                load_archive!(st, species, archive)
                @test isequal(snapshot(), saved)
            end
        end
    end
end

@testset "Mixed Hall operator identities" begin
    for T in (Float32, Float64), D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        L = ntuple(d -> T(d + 1), D)
        op = MixedShockOperators(n, L)
        rng = MersenneTwister(19)
        a = rand(rng, T, op.n)
        b = rand(rng, T, op.n)
        grad = ntuple(_ -> zeros(T, op.n), D)
        mixed_gradient!(grad, a, op)
        tol = T === Float32 ? T(2e-4) : T(2e-11)
        for d = 1:D
            dt = zeros(T, op.n)
            mixed_derivative_transpose!(dt, b, op, d)
            lhs = sum(grad[d] .* b)
            rhs = sum(a .* dt)
            @test isapprox(lhs, rhs; rtol = tol, atol = tol * max(one(T), abs(lhs), abs(rhs)))
        end
        A = ntuple(_ -> rand(rng, T, op.n), 3)
        curlA = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(curlA, A, op)
        divcurl = zeros(T, op.n)
        mixed_divergence!(divcurl, curlA, op)
        scale = max(one(T), maximum(abs, curlA[1]))
        @test maximum(abs, divcurl) <= tol * scale
        f = rand(rng, T, op.n)
        gf = ntuple(_ -> zeros(T, op.n), D)
        mixed_gradient!(gf, f, op)
        v = ntuple(c -> c <= D ? gf[c] : zeros(T, op.n), 3)
        curlg = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(curlg, v, op)
        scale2 = max(one(T), maximum(abs, gf[1]))
        @test maximum(maximum(abs, c) for c in curlg) <= tol * scale2
        B = ntuple(_ -> rand(rng, T, op.n), 3)
        E = ntuple(_ -> rand(rng, T, op.n), 3)
        J = ntuple(_ -> zeros(T, op.n), 3)
        rate = ntuple(_ -> zeros(T, op.n), 3)
        mixed_curl!(J, B, op)
        mixed_curl!(rate, E, op)
        foreach(a -> a .*= -one(T), rate)
        budget = mixed_magnetic_rate_budget(B, E, J, rate, op)
        reference =
            abs(budget.magnetic_power) + abs(budget.current_work) + abs(budget.outward_poynting)
        relative = abs(budget.identity_residual) / max(one(budget.identity_residual), reference)
        @test relative <= tol
    end
end

@testset "Mixed Hall uniform upstream equilibrium" begin
    for T in (Float32, Float64), D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
        B = (zeros(T, op.n), zeros(T, op.n), fill(T(0.7), op.n))
        density = fill(T(1.3), op.n)
        ui = (fill(T(0.4), op.n), zeros(T, op.n), zeros(T, op.n))
        physics = HybridModel(IsothermalElectrons(T(0.2)))
        work = MixedHallWorkspace(op)
        out = ntuple(_ -> zeros(T, op.n), 3)
        report = mixed_hall_rhs!(out, B, density, ui, physics, op, work)
        @test all(a -> all(iszero, a), out)
        @test all(a -> all(iszero, a), report.J)
        @test all(a -> all(isfinite, a), report.E)
        # Uniform flow has no current or pressure gradient, so the Ohm field is
        # exactly -ui x B and spatially uniform in every component.
        expected_ey = T(0.4) * T(0.7)
        @test all(iszero, report.E[1])
        @test all(==(expected_ey), report.E[2])
        @test all(iszero, report.E[3])
        @test iszero(report.budget.identity_residual)
    end
end

@testset "Open Hall SAT perturbation control" begin
    for T in (Float32, Float64), D in (2, 3)
        n = D == 2 ? (5, 4) : (4, 3, 3)
        op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
        p = ParticleSet{D,T}(prod(op.n))
        for (i, I) in enumerate(CartesianIndices(op.n))
            for d = 1:D
                p.x[d][i] = op.coordinates[d][I[d]]
            end
            p.weight[i] = op.sbp.H[I[1]] * prod(op.dx[2:end])
        end
        left = OpenHallReservoir(T(8), one(T), zero(T))
        right = OpenHallReservoir(zero(T), zero(T), zero(T))
        targets = ((zero(T), zero(T)), (zero(T), zero(T)))
        Bseed = ntuple(_ -> zeros(T, op.n), 3)
        width = op.L[1] / T(4)
        for I in CartesianIndices(op.n)
            Bseed[3][I] = T(0.1) * exp(-op.coordinates[1][I[1]] / width)
        end
        st = OpenHallHybrid(
            op,
            HybridModel(IsothermalElectrons(zero(T))),
            [p],
            [(left, right)];
            rng = Xoshiro(41),
            max_levels = 4,
            max_births = 32,
            max_particles = 256,
            max_draws = 1024,
            targets = targets,
            sat_speeds = (T(0.5), T(0.5)),
            B = Bseed,
        )
        init!(st, [p])
        before = copy(st.fields.B[3])
        step!(st, [p], T(1 / 8))
        @test st.last_report.field.sat_work < 0
        @test st.last_report.births > 0
        @test maximum(abs, st.fields.B[3]) < maximum(abs, before)
        @test all(isfinite, st.fields.n)
    end
end

@testset "Open Hall SAT 2D distance/perturbation sweep" begin
    for T in (Float32, Float64), (frac, amp) in ((1 / 4, T(0.05)), (1 / 8, T(0.1)))
        D = 2
        n = (5, 4)
        L = (T(2), T(3))
        op = MixedShockOperators(n, L)
        nppc = 8
        count = nppc * prod(op.n)
        p = ParticleSet{D,T}(count)
        rng = MersenneTwister(91)
        for k = 1:count, d = 1:D
            p.x[d][k] = L[d] * T(rand(rng))
        end
        fill!(p.weight, prod(L) / count)
        left = OpenHallReservoir(T(8), one(T), zero(T))
        right = OpenHallReservoir(zero(T), zero(T), zero(T))
        targets = ((zero(T), zero(T)), (zero(T), zero(T)))
        Bseed = ntuple(_ -> zeros(T, op.n), 3)
        width = L[1] * T(frac)
        for I in CartesianIndices(op.n)
            Bseed[3][I] = amp * exp(-op.coordinates[1][I[1]] / width)
        end
        st = OpenHallHybrid(
            op,
            HybridModel(IsothermalElectrons(zero(T))),
            [p],
            [(left, right)];
            rng = Xoshiro(41),
            max_levels = 6,
            max_births = 128,
            max_particles = 2048,
            max_draws = 2048,
            targets = targets,
            sat_speeds = (T(0.5), T(0.5)),
            B = Bseed,
        )
        init!(st, [p])
        before = maximum(abs, st.fields.B[3])
        step!(st, [p], T(1 / 8))
        @test st.last_report.field.sat_work < 0
        @test st.last_report.births > 0
        @test maximum(abs, st.fields.B[3]) < maximum(abs, before)
        @test all(isfinite, st.fields.n)
    end
end
