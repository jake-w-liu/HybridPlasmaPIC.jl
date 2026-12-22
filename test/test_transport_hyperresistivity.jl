using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
include("transport_hyperresistivity/reference.jl")

# Agreement with an independent reference within a fixed rounding budget.
thyp_close(a, b) = maximum(abs, a .- b) <= 512eps(eltype(a)) * max(1.0, maximum(abs, b))
thyp_close(a::Tuple, b::Tuple) = all(c -> thyp_close(a[c], b[c]), 1:3)

@testset "Hyperresistive model contract" begin
    g = FourierGrid((8,), (2pi,))
    closure = TransportElectrons(5 / 3)
    @test HybridStepper(g, HybridModel(closure; η = 0.02, ηH = 0.03), CIC(), 0) isa HybridStepper
    @test_throws ArgumentError HybridModel(closure; ηH = NaN)
    @test_throws ArgumentError HybridModel(closure; ηH = 0.03, de2 = 0.01)
    @test_throws ArgumentError HybridModel(EvolvingElectrons(); ηH = 0.03)
    @test_throws ArgumentError CAMCLStepper(g, HybridModel(closure; ηH = 0.03), CIC(), 0)
    @test_throws ArgumentError HallMHDModel(closure; ηH = 0.03)
    st, ps = tr_fixture(Float64, Val(1), closure; ηH = 0.03)
    saved = map(copy, tr_state(st))
    clock = tr_clock(st)
    particles = tr_particles(ps)
    @test step!(st, ps, 0.0) === st
    @test all(isequal(a, b) for (a, b) in zip(saved, tr_state(st)))
    @test tr_clock(st) == clock && tr_same_particles(ps, particles)
    # A nonzero coefficient must neither underflow nor overflow at grid precision.
    g = FourierGrid((8,), (Float32(2pi),))
    for bad in (1e-50, 1e300)
        @test_throws ArgumentError HybridStepper(
            g,
            HybridModel(TransportElectrons(); ηH = bad),
            CIC(),
            0,
        )
    end
    @test HybridStepper(g, HybridModel(TransportElectrons(); ηH = 1e-40), CIC(), 0) isa
          HybridStepper
end

@testset "Independent full Fourier hyperresistive stages and SBP" begin
    # The kernels are generic in T; cover each dimension, odd/even grids and η.
    T = Float64
    for (D, even, η) in ((1, true, 0.0), (2, true, 0.03), (3, false, 0.03))
        n = ntuple(d -> even ? 6 : 5, D)
        L = ntuple(d -> T(2pi), D)
        g = FourierGrid(n, L)
        st = HybridStepper(g, HybridModel(TransportElectrons(T(5 / 3)); η, ηH = 0.025), CIC(), 0)
        f = st.fields
        for I in CartesianIndices(n)
            phase = sum(T(I[d] - 1) * g.dx[d] for d = 1:D)
            f.pe[I] = T(0.7) + T(0.02) * cos(phase)
            f.n[I] = T(1.1) + T(0.03) * sin(phase)
            f.ninv[I] = inv(f.n[I])
            st.fn[I] = f.n[I]
            for c = 1:3
                f.B[c][I] = T(0.3 / c) * sin(phase + T(c))
                st.fui[c][I] = T(0.02 / c) * cos(phase + T(c / 3))
            end
            if even && D >= 2
                f.B[3][I] += T(0.6) * (-one(T))^(I[1] - 1) * sin(T(I[2] - 1) * g.dx[2])
            end
        end
        ref = th_reference(f.B, f.pe, f.n, st.fui, L, T(5 / 3), η, 0.025)
        HybridPlasmaPIC._bpressure_rhs!(st.k1, st.pressure_work.kp[1], f.B, f.pe, st, 1, 1)
        @test thyp_close(f.J, ref.J) && thyp_close(f.lapJ, ref.LJ)
        @test thyp_close(st.Escr, ref.E) && thyp_close(st.k1, ref.outB)
        @test thyp_close(st.pressure_work.kp[1], ref.outp)
        # Isolate the dissipative exchange from ideal flow/pressure work.
        heat = zeros(T, n)
        args = (heat, f.J, f.gradp, st.pressure_work.divue, T(5 / 3), T(0.025), g)
        @test HybridPlasmaPIC._add_represented_hyperresistive_heating!(args...)
        loss = -T(0.025) * sum(dot(vec(f.J[c]), vec(f.lapJ[c])) for c = 1:3)
        @test minimum(heat) >= 0
        @test isapprox(sum(heat) / (T(5 / 3) - 1), loss; rtol = 512eps(T), atol = 512eps(T))
        if even && D >= 2
            # Reject omission of the Nyquist channel and reversal of the field sign.
            missing = 0.025sum(ref.nyquist)
            @test missing > 1
            @test abs(loss - 0.025sum(ref.ordinary)) > missing / 2
            @test abs(-loss - sum(heat) / (T(5 / 3) - 1)) > loss
        end
        # A second, distinct stage rejects stale-current/heat implementations.
        nextB = map(a -> T(0.8) .* a, f.B)
        nextp = T(0.9) .* f.pe
        second = th_reference(nextB, nextp, f.n, st.fui, L, T(5 / 3), η, 0.025)
        HybridPlasmaPIC._bpressure_rhs!(st.k2, st.pressure_work.kp[2], nextB, nextp, st, 1, 2)
        @test thyp_close(st.pressure_work.kp[2], second.outp) && thyp_close(st.k2, second.outB)
        # Direct/public carried field uses the same split and same full Laplacian.
        copyto!.(f.ui, st.fui)
        ohms_law!(f, st.model, g)
        @test thyp_close(f.E, ref.E)
    end
end

@testset "Hyperresistive analytic field/heat and energy refinement" begin
    for (D, NB, η) in ((1, 1, 0.0), (2, 2, 0.01), (3, 2, 0.0))
        r = tr_beltrami(Float64, Val(D), η, 0.04, 8; NB, ηH = 0.2 / D^2)
        @test r.field < 1e-10 && r.pressure < 1e-10 && r.energy < 1e-10 * r.total
        @test r.speed < 64eps() && r.force < 128eps()
        @test r.split && r.heated > 0.003
    end
    results = [tr_beltrami(Float64, Val(2), 0.05, 0.4 / k, k; ηH = 0.1) for k in (2, 4, 8)]
    for name in (:field, :pressure, :energy)
        errors = [getproperty(r, name) for r in results]
        @test all(12 .< errors[1:2] ./ errors[2:3] .< 20)
    end
    for multispecies in (false, true)
        errors =
            [tr_energy_error(k; multispecies, η = 0.02, ηH = 0.03, NB = 128) for k in (8, 16, 32)]
        @test all(3 .< errors[1:2] ./ errors[2:3] .< 5)
    end
end

@testset "Hyperresistive rollback and restart" begin
    T = Float64
    for (D, collection) in ((1, false), (2, true))
        source, ps =
            tr_fixture(T, Val(D), TransportElectrons(T(5 / 3)); η = 0.02, ηH = 0.03, collection)
        step!(source, ps, T(0.002); NB = 2)
        # Failed direct density, failed step model and late pressure rejection.
        saved = source.model
        source.model = HybridModel(saved.closure, saved.η, -0.1, saved.nfloor, saved.de2)
        tr_rejected(() -> step!(source, ps, T(0.002)), source, ps, "ηH")
        source.model = saved
        target, restored =
            tr_fixture(T, Val(D), TransportElectrons(T(5 / 3)); η = 0.8, ηH = 0.9, collection)
        mktempdir() do dir
            path = joinpath(dir, "hyper.ser")
            save_checkpoint(path, source, ps)
            raw = deserialize(path)
            @test raw.transport_policy_version === 1
            @test raw.model.ηH === 0.03
            load_checkpoint!(target, restored, path)
            @test target.model.ηH === 0.03 && target.model.η === 0.02
            @test isequal(HybridPlasmaPIC._checkpoint_state(target, restored), raw)
            for (dt, NB) in ((T(0.003), 1), (T(0.001), 3))
                step!(source, ps, dt; NB)
                step!(target, restored, dt; NB)
                @test all(isequal(a, b) for (a, b) in zip(tr_state(source), tr_state(target)))
                @test tr_clock(source) == tr_clock(target)
                @test tr_same_particles(ps, tr_particles(restored))
            end
            archive = joinpath(dir, "hyper.arc")
            archive_run(archive, source, ps; rng_seed = 711)
            archived = load_archive(archive).state
            HybridPlasmaPIC._restore_checkpoint_state!(target, restored, archived)
            @test isequal(HybridPlasmaPIC._checkpoint_state(target, restored), archived)
            step!(source, ps, T(0.001))
            step!(target, restored, T(0.001))
            @test isequal(
                transport_io_public_state(source, ps),
                transport_io_public_state(target, restored),
            )
        end
    end
    # Positive sources cannot conceal loss of pressure admissibility.
    st, ps = tr_fixture(T, Val(1), TransportElectrons(T(3)); η = 0.02, ηH = 0.03)
    @. ps.v[1] = sin(ps.x[1])
    init!(st, ps)
    tr_rejected(() -> step!(st, ps, T(0.8); NB = 2), st, ps, "subcycle")
end

@testset "Final carried fields after hyperresistive scratch reuse" begin
    T = Float64
    for (D, collection) in ((1, true), (3, false))
        st, ps =
            tr_fixture(T, Val(D), TransportElectrons(T(5 / 3)); η = 0.02, ηH = 0.03, collection)
        step!(st, ps, T(0.001); NB = 2)
        f = st.fields
        reference = th_reference(f.B, f.pe, f.n, f.ui, st.g.L, T(5 / 3), 0.02, 0.03)
        @test thyp_close(st.pressure_work.Eforce, reference.force)
        @test thyp_close(f.E, reference.E) && thyp_close(f.J, reference.J)
        @test thyp_close(f.lapJ, reference.LJ)
        for d = 1:D
            expected = th_apply(th_matrix(st.g.n[d], st.g.L[d], :first), f.pe, d)
            @test thyp_close(f.gradp[d], expected)
        end
    end
end
