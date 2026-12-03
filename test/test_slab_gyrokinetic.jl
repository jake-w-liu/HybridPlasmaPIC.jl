using Test
using HybridPlasmaPIC

@testset "Full-f slab gyrokinetic essentials" begin
    H = HybridPlasmaPIC
    for T in (Float32, Float64)
        @testset "$T" begin
            g = FourierGrid((4, 3, 3), (T(4), T(3), T(3)))
            p = GyrocentreSet{T}(prod(g.n))
            for (i, I) in enumerate(CartesianIndices(g.n)), d = 1:3
                p.X[d][i] = T(I[d] - 1)
            end
            # Base.mod may round a negative near-zero coordinate to L. The
            # public boundary must still use the canonical half-open interval.
            p.X[1][1] = -nextfloat(zero(T))
            fill!(p.vpar, T(1 / 8))
            species = [p, GyrocentreSet{T}(0)]
            st = SlabGyrokineticPIC(g, species; B0 = one(T), Te = one(T), nring = 4)
            init!(st, species)
            @test iszero(p.X[1][1])
            @test all(x -> 0 <= x < g.L[1], p.X[1])
            @test maximum(abs, st.rho_gc .- one(T)) <= T(16) * eps(T)
            @test maximum(abs, st.phi) <= T(64) * eps(T)

            # A zonal even-grid checkerboard has nonzero full-k polarization
            # despite the zero centered first derivative at Nyquist.
            for I in CartesianIndices(g.n)
                st.work.rho[I] = one(T) + (isodd(I[1]) ? T(1 / 8) : -T(1 / 8))
            end
            receipt = H._sg_field!(st)
            amplitude = T(1 / 8) / (st.chi * (T(2π) / T(4) * T(2))^2)
            expected = [isodd(I[1]) ? amplitude : -amplitude for I in CartesianIndices(g.n)]
            @test isapprox(
                st.work.phi,
                expected;
                rtol = T(64) * eps(T),
                atol = T(64) * eps(T) * amplitude,
            )
            @test receipt.residual <= receipt.tolerance
            sample = H._sg_sample(fill(T(3), g.n), (T(0.2), T(0.3), T(0.4)), g)
            @test all(iszero, sample[2:4])

            before = H._checkpoint_state(st, species)
            @test step!(st, species, zero(T)) === st
            @test isequal(H._checkpoint_state(st, species), before)
            @test_throws ArgumentError step!(st, species, -one(T))
            @test isequal(H._checkpoint_state(st, species), before)
            old_z = copy(p.X[3])
            identity = p.X
            h = T(1 / 8)
            step!(st, species, h)
            @test p.X === identity
            @test st.time == h && st.step == 1 && st.last_dt == h
            @test isapprox(
                p.X[3],
                mod.(old_z .+ h * T(1 / 8), g.L[3]);
                atol = T(64) * eps(T),
                rtol = zero(T),
            )
            @test isapprox(
                p.vpar,
                fill(T(1 / 8), length(p.vpar));
                atol = T(64) * eps(T),
                rtol = zero(T),
            )
            @test isapprox(st.rho_gc, fill(one(T), g.n); atol = T(64) * eps(T), rtol = zero(T))
            diagnostics = slab_gyrokinetic_diagnostics(st)
            @test diagnostics.range_resolved
            @test diagnostics.charge[1] == prod(g.n)

            mktempdir() do directory
                checkpoint = joinpath(directory, "slab.bin")
                archive = joinpath(directory, "slab.run")
                save_checkpoint(checkpoint, st, species)
                saved = H._checkpoint_state(st, species)
                step!(st, species, h)
                load_checkpoint!(st, species, checkpoint)
                @test isequal(H._checkpoint_state(st, species), saved)
                archive_run(archive, st, species; rng_seed = 0)
                step!(st, species, h)
                load_archive!(st, archive)
                @test isequal(H._checkpoint_state(st, species), saved)
                @test p.X === identity
            end
        end
    end
end

module SlabPitchCollisionTests
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

@testset "Lorentz angular moments and represented kinetic invariant" begin
    for T in (Float32, Float64)
        h = T(1 / 8)
        law = H._sg_pitch_law(T, T(2), h)
        b, p = law.loss, law.probability
        @test 0 < b < 2 && 0 < p < 1
        @test abs(T(1 - p * b) - exp(-h)) <= 4eps(T)
        @test abs(T(1 - 3p * b + (3p * b^2) / 2) - exp(-3h)) <= 4eps(T)
        for (v, mu, cosine) in ((1.0, 0.0, 0.0), (0.0, 1.0, -1.0), (0.5, 0.25, 1.0))
            v0, mu0 = T(v), T(mu)
            v1, mu1 = H._sg_pitch_row(T, v0, mu0, T(2), T(1), b, T(cosine))
            physical = Q(v0)^2 + Q(mu0)
            @test mu1 >= 0 && abs(Q(v1)^2 + Q(mu1) - physical) <= Q(eps(T)) * physical
            # The isolated polar orbit must create magnetic moment even though
            # its initial gyro ring is a single point.
            if iszero(mu)
                @test mu1 > 0 && isapprox(v1, T((1 - b) * Q(v0)); rtol = eps(T))
            end
        end
    end
end

function fixture(::Type{T}; rate = T(2), rng = Xoshiro(314), initial_mu = T(1 / 64)) where {T}
    g = FourierGrid((4, 3, 3), (T(4), T(3), T(3)))
    p = GyrocentreSet{T}(prod(g.n))
    for (i, I) in enumerate(CartesianIndices(g.n))
        for d = 1:3
            p.X[d][i] = T(I[d] - 1)
        end
        p.weight[i] = one(T) + (isodd(I[1]) ? T(1 / 32) : -T(1 / 32))
        p.vpar[i] = isodd(i) ? T(1 / 4) : T(-1 / 8)
    end
    fill!(p.mu, initial_mu)
    populations = [p, GyrocentreSet{T}(0)]
    st = SlabGyrokineticPIC(
        g,
        populations;
        B0 = one(T),
        Te = one(T),
        nring = 4,
        pitch_collision_rate = rate,
        collision_rng = rng,
    )
    init!(st, populations)
    return st, populations
end

stream(rng) = rand(deepcopy(rng), UInt64, 8)
function snapshot(st, populations)
    report = st.pitch.report[]
    return (
        fields = (copy(st.rho_gc), copy(st.phi)),
        phase = (st.time, st.step, st.last_dt, st.last_report),
        markers = [deepcopy(H._sg_arrays(p)) for p in populations],
        radii = deepcopy(st._radius),
        stream = stream(st.pitch.rng),
        ledger = (
            report.scattered,
            report.kinetic_rounding,
            report.field_energy_change,
            report.parallel_impulse,
        ),
    )
end

@testset "Real ring-coupled pitch step, RNG transaction and restart" begin
    for T in (Float32, Float64)
        owner_rng = Xoshiro(314)
        seed_stream = stream(owner_rng)
        st, populations = fixture(T; rng = owner_rng)
        p = populations[1]
        h = T(1 / 32)
        before = snapshot(st, populations)
        mu_owner = p.mu
        @test step!(st, populations, zero(T)) === st
        @test isequal(snapshot(st, populations), before)

        # Inject a bad divisor in the private solve after advancing the trial
        # collision RNG. Physical arrays and the live stream must survive.
        symbol = st._lambda[2, 1, 1]
        st._lambda[2, 1, 1] = zero(T)
        @test_throws ArgumentError step!(st, populations, h)
        @test stream(st.pitch.trial_rng) != before.stream
        @test isequal(snapshot(st, populations), before)
        st._lambda[2, 1, 1] = symbol
        step!(st, populations, h)
        @test p.mu === mu_owner && p.mu != before.markers[1][5]
        @test stream(owner_rng) == seed_stream && stream(st.pitch.rng) != before.stream
        @test st.time == h && st.last_dt == h && st.step == 1

        receipt = slab_gyrokinetic_diagnostics(st).last_pitch_collision
        @test all(>(0), receipt.scattered)
        @test !iszero(receipt.field_energy_change)
        @test abs(receipt.kinetic_rounding) <= Q(16eps(T)) * sum(p.weight)
        @test all(>=(zero(T)), p.mu)

        # A restored marker state changes mu relative to the destination's
        # original values. The endpoint density must use its current radii.
        mktempdir() do directory
            raw = joinpath(directory, "pitch.bin")
            archive = joinpath(directory, "pitch.run")
            save_checkpoint(raw, st, populations)
            archive_run(archive, st, populations; rng_seed = 314)
            saved = H._checkpoint_state(st, populations)
            @test saved.schema === 2 && saved.populations[1].mu != before.markers[1][5]
            bad = merge(
                saved,
                (last_pitch_collision = H._SlabPitchReport((-1, 0), zero(Q), zero(Q), zero(Q)),),
            )
            stable = snapshot(st, populations)
            @test_throws ArgumentError H._restore_checkpoint_state!(st, populations, bad)
            @test_throws ArgumentError H._restore_checkpoint_state!(
                st,
                populations,
                merge(saved, (pitch_runtime = nothing,)),
            )
            @test isequal(snapshot(st, populations), stable)
            rs, rp = fixture(T; rng = Xoshiro(12), initial_mu = T(1 / 8))
            ars, ap = fixture(T; rng = Xoshiro(13), initial_mu = T(1 / 8))
            load_checkpoint!(rs, rp, raw)
            load_archive!(ars, ap, archive)
            @test isequal(snapshot(rs, rp), stable)
            @test isequal(snapshot(ars, ap), stable)
            step!(st, populations, h / 2)
            step!(rs, rp, h / 2)
            step!(ars, ap, h / 2)
            after = snapshot(st, populations)
            @test isequal(snapshot(rs, rp), after)
            @test isequal(snapshot(ars, ap), after)

            # Rebind the published marker inventory to an independent
            # collisionless field solve. Stale radii would change deposition.
            fresh = [deepcopy(pop) for pop in populations]
            g = FourierGrid(st.g.n, st.g.L)
            legacy = SlabGyrokineticPIC(g, fresh; B0 = one(T), Te = one(T), nring = 4)
            init!(legacy, fresh)
            @test isequal(legacy.rho_gc, st.rho_gc)
            @test H._checkpoint_state(legacy, fresh).schema === 1
            @test_throws ArgumentError H._restore_checkpoint_state!(legacy, fresh, saved)
        end
    end
end
end
