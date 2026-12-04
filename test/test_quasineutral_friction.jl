module TestQuasineutralFriction
using HybridPlasmaPIC, Test, Serialization

# Drifting two-ion equilibration through electron-ion friction in the
# quasineutral inertial hybrid. The oracle is the uniform linear ODE built
# here from the friction law alone, in exact rationals.

const Q = Rational{BigInt}
const CELLS = 8
const LENGTH = 1.0
const ELECTRON_MASS = 1 / 64
const RATES = (2.0, 1.0)
const MASSES = (1.0, 4.0)
const DRIFTS = (0.1, -0.1)
const WEIGHT = 1 / 16
const INTERNAL = 0.01
const QNF_DT = 1.0

function population(::Type{T}, m, drift) where {T}
    ps = ParticleSet{1,T}(CELLS; q = 1, m = m)
    # Dyadic cell centres give each population CIC charge density exactly 1/2.
    ps.x[1] .= ((0:CELLS-1) .+ T(0.5)) ./ CELLS
    ps.weight .= T(WEIGHT)
    ps.v[2] .= T(drift)
    return ps
end
species(::Type{T} = Float64; drifts = DRIFTS) where {T} =
    [population(T, MASSES[s], drifts[s]) for s = 1:2]
grid(::Type{T} = Float64) where {T} = YeeGrid((CELLS,), (T(LENGTH),); boundaries = (:periodic,))

function frictional_model(;
    electron_mass = ELECTRON_MASS,
    collision_rates = RATES,
    drifts = DRIFTS,
)
    return QuasineutralInertialHybrid(
        grid(),
        species(; drifts);
        electron_mass,
        adiabatic_index = 5 / 3,
        collision_rates,
        internal_energy = fill(INTERNAL, CELLS),
    )
end

particle_snapshot(ps) =
    (map(copy, ps.x), map(copy, ps.v), copy(ps.weight), copy(ps.id), copy(ps.tag), ps.q, ps.m)
function snapshot(model)
    s = quasineutral_inertial_state(model)
    return (
        map(particle_snapshot, s.particles),
        s.magnetic,
        s.internal_energy,
        s.electric,
        s.electron_velocity,
        s.time,
        s.step,
        s.last_dt,
        s.energy,
        s.last_energy_change,
        s.cumulative_energy_change,
        s.last_joule_heating,
        s.cumulative_joule_heating,
    )
end

# Uniform reduction of the law with unit charges, number density nₛ=1/2:
# uₑ=Σnₛvₛ/n, E=mₑΣνₛ(uₑ−vₛ)(−nₛ−mₑnₛ/mₛ)/(n+mₑβ) with β=Σnₛ/mₛ, and
# dvₛ/dt=(E+mₑνₛ(uₑ−vₛ))/mₛ.
function rate_matrix(electron_mass)
    me = Q(electron_mass)
    n = (Q(1, 2), Q(1, 2))
    m = map(Q, MASSES)
    nu = map(Q, RATES)
    total, beta = sum(n), sum(n ./ m)
    columns = map(1:2) do k
        v = ntuple(s -> s == k ? one(Q) : zero(Q), 2)
        ue = sum(n .* v) / total
        drive = sum(s -> nu[s] * (ue - v[s]) * (-n[s] - me * n[s] / m[s]), 1:2)
        E = me * drive / (total + me * beta)
        [(E + me * nu[s] * (ue - v[s])) / m[s] for s = 1:2]
    end
    return hcat(columns...)
end

# Classical RK4 applied to v' = M v is the Taylor polynomial of degree four.
function rk4_map(M, h)
    hM = Q(h) * M
    hM2 = hM * hM
    hM3 = hM2 * hM
    return Q[1 0; 0 1] + hM + hM2 / 2 + hM3 / 6 + hM3 * hM / 24
end

function expected_joule(electron_mass, v)
    me, n = Q(electron_mass), Q(1, 2)
    ue = sum(v) / 2
    return Q(LENGTH) * me * sum(s -> Q(RATES[s]) * n * (ue - v[s])^2, 1:2)
end

# Every marker of a population must carry the same y velocity.
function drifts_of(model)
    particles = quasineutral_inertial_state(model).particles
    return map(particles) do ps
        @test all(==(ps.v[2][1]), ps.v[2])
        @test all(iszero, ps.v[1]) && all(iszero, ps.v[3])
        ps.v[2][1]
    end
end

# Total momentum is ion momentum plus mₑ dx Σ nuₑ = mₑ Σₚ q w v (J sums to zero).
total_momentum(particles) = sum(
    Q(ps.weight[p]) * (Q(ps.m) + Q(ELECTRON_MASS) * Q(ps.q)) * Q(ps.v[2][p]) for
    ps in particles for p in eachindex(ps.weight)
)

@testset "quasineutral electron-ion friction" begin
    @testset "initial friction rates" begin
        model = frictional_model()
        diagnostics = quasineutral_inertial_diagnostics(model)
        friction = diagnostics.friction
        v0 = map(Q, DRIFTS)
        @test friction.joule == expected_joule(ELECTRON_MASS, v0)
        @test friction.joule > 0
        @test iszero(friction.electron_work + friction.ion_work + friction.joule)
        @test friction.ion_work < 0
        @test iszero(sum(diagnostics.energy_rate))
        # Uniform pressure and zero flow leave Joule heat as the only source.
        @test diagnostics.energy_rate.internal == friction.joule
        state = quasineutral_inertial_state(model)
        @test state.collision_rates === RATES
        @test iszero(state.last_joule_heating) && iszero(state.cumulative_joule_heating)
        @test all(iszero, state.magnetic[1]) && all(iszero, state.magnetic[2])
    end

    @testset "massless scaling of Joule heating" begin
        v0 = map(Q, DRIFTS)
        scaled = map((1 / 64, 1 / 1024, 2.0^-20)) do electron_mass
            model = frictional_model(; electron_mass)
            friction = quasineutral_inertial_diagnostics(model).friction
            @test friction.joule == expected_joule(electron_mass, v0)
            @test iszero(friction.electron_work + friction.ion_work + friction.joule)
            friction.joule / Q(electron_mass)
        end
        @test all(==(scaled[1]), scaled)
        @test scaled[1] > 0
    end

    @testset "one RK4 step" begin
        model = frictional_model()
        before = quasineutral_inertial_state(model)
        step!(model, QNF_DT)
        expected = rk4_map(rate_matrix(ELECTRON_MASS), QNF_DT) * collect(map(Q, DRIFTS))
        drifts = drifts_of(model)
        # Intermediate stages are stored before evaluation; their rounding
        # enters the endpoint only through h M, far below one final ulp.
        for s = 1:2
            @test abs(Q(drifts[s]) - expected[s]) <= 2 * Q(eps(0.1))
        end
        after = quasineutral_inertial_state(model)
        @test all(isequal(a.x, b.x) for (a, b) in zip(before.particles, after.particles))
        @test after.step == 1 && after.time == QNF_DT
        @test after.last_joule_heating == after.cumulative_joule_heating > 0
    end

    @testset "drifting equilibration over 400 steps" begin
        model = frictional_model()
        steps = 400
        M = rate_matrix(ELECTRON_MASS)
        # Momentum conservation makes M singular: M² = tr(M) M exactly.
        @test iszero(M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1])
        lambda = M[1, 1] + M[2, 2]
        @test lambda < 0
        R = BigFloat.(rk4_map(M, QNF_DT))
        v0 = collect(map(Q, DRIFTS))
        rk4 = BigFloat.(v0)
        p0 = total_momentum(quasineutral_inertial_state(model).particles)
        # Each stored marker velocity is rounded once per step by at most
        # half an ulp (|v| < 1/8), and every exact stage rate conserves p.
        momentum_bound =
            steps * sum(
                Q(WEIGHT) * (Q(MASSES[s]) + Q(ELECTRON_MASS)) * CELLS * Q(eps(0.1)) / 2 for
                s = 1:2
            )
        separation = abs(DRIFTS[1] - DRIFTS[2])
        for _ = 1:steps
            step!(model, QNF_DT)
            rk4 = R * rk4
            drifts = drifts_of(model)
            gap = abs(drifts[1] - drifts[2])
            @test gap < separation
            separation = gap
        end
        drifts = drifts_of(model)
        t = BigFloat(steps * QNF_DT)
        # With M² = λM the exponential is I + M (exp(λt) - 1)/λ.
        growth = (exp(BigFloat(lambda) * t) - 1) / BigFloat(lambda)
        exact = BigFloat.(v0) .+ BigFloat.(M * v0) .* growth
        for s = 1:2
            # R^k has nonnegative entries with unit row sums, so per-step
            # rounding (at most about half an ulp) accumulates without growth.
            @test abs(BigFloat(drifts[s]) - rk4[s]) <= steps * eps(0.1)
            # RK4 global error ~ t|λ|⁵h⁴/120 |Δv| is about 1e-12 here.
            @test abs(BigFloat(drifts[s]) - exact[s]) <= 1e-10
        end
        @test separation < 0.01 * abs(DRIFTS[1] - DRIFTS[2])

        state = quasineutral_inertial_state(model)
        @test abs(total_momentum(state.particles) - p0) <= momentum_bound
        @test p0 != 0

        heat = state.cumulative_joule_heating
        @test heat >= state.last_joule_heating > 0
        change = state.cumulative_energy_change
        @test iszero(change.magnetic)
        # Internal storage rounds dx Σ e at most half an ulp of e < 1/32 per step.
        @test abs(change.internal - heat) <= steps * Q(eps(0.02))
        # The Joule receipt is the RK4 quadrature of the augmented system, so
        # it matches the kinetic loss to the O(h⁴) truncation of the run.
        @test abs(change.ion + change.electron_bulk + heat) <= Q(1e-9)
        @test heat > Q(0.007)
        diagnostics = quasineutral_inertial_diagnostics(model)
        @test iszero(sum(diagnostics.energy_rate))
        @test iszero(
            diagnostics.friction.electron_work +
            diagnostics.friction.ion_work +
            diagnostics.friction.joule,
        )
    end

    @testset "admission" begin
        g, ions = grid(), species()
        @test_throws ArgumentError QuasineutralInertialHybrid(
            g,
            ions;
            electron_mass = ELECTRON_MASS,
            collision_rates = RATES,
        )
        quiet = QuasineutralInertialHybrid(
            g,
            ions;
            electron_mass = ELECTRON_MASS,
            collision_rates = (0.0, -0.0),
        )
        @test quasineutral_inertial_state(quiet).collision_rates === (0.0, 0.0)
        for rates in ((2.0, -1.0), (NaN, 1.0), (Inf, 1.0), ("2", 1.0))
            @test_throws ArgumentError frictional_model(; collision_rates = rates)
        end
        @test_throws DimensionMismatch frictional_model(; collision_rates = (2.0,))
        @test_throws DimensionMismatch frictional_model(; collision_rates = [2.0, 1.0, 0.0])
        @test frictional_model(; collision_rates = [2, 1]) isa QuasineutralInertialHybrid
        @test_throws ArgumentError QuasineutralInertialHybrid(
            grid(Float32),
            species(Float32);
            electron_mass = ELECTRON_MASS,
            adiabatic_index = 5 / 3,
            collision_rates = (1e-60, 1.0),
            internal_energy = fill(Float32(INTERNAL), CELLS),
        )

        model = frictional_model()
        step!(model, QNF_DT)
        before = snapshot(model)
        # The third stage materializes an ion velocity beyond Float64 range.
        @test_throws ArgumentError step!(model, 1e300)
        @test isequal(snapshot(model), before)
        step!(model, QNF_DT)
        @test quasineutral_inertial_state(model).step == 2
    end

    @testset "restart and schema selection" begin
        reference = frictional_model()
        for _ = 1:3
            step!(reference, QNF_DT)
        end
        mktempdir() do directory
            path = joinpath(directory, "friction.jls")
            archive = joinpath(directory, "friction.run")
            save_checkpoint(path, reference)
            archive_run(archive, reference; rng_seed = 41)
            saved = deserialize(path)
            @test saved.schema_version == 2
            @test saved.integrator_policy === :periodic_cic_differentiated_current_friction_rk4_v1
            @test keys(saved)[end-1:end] == (:last_joule_heating, :cumulative_joule_heating)
            @test saved.config.collision_rates === RATES
            midpoint = snapshot(reference)
            for _ = 1:3
                step!(reference, QNF_DT)
            end
            final = snapshot(reference)
            for restore! in (load_checkpoint!, load_archive!)
                fresh = frictional_model(; drifts = (0.05, -0.02))
                source = restore! === load_checkpoint! ? path : archive
                restore!(fresh, source)
                @test isequal(snapshot(fresh), midpoint)
                for _ = 1:3
                    step!(fresh, QNF_DT)
                end
                @test isequal(snapshot(fresh), final)
            end

            quiet = frictional_model(; collision_rates = (0.0, 0.0))
            @test_throws ArgumentError load_checkpoint!(quiet, path)
            @test_throws ArgumentError load_checkpoint!(
                frictional_model(; collision_rates = (1.0, 1.0)),
                path,
            )
            step!(quiet, QNF_DT)
            @test iszero(quasineutral_inertial_state(quiet).cumulative_joule_heating)
            legacy = joinpath(directory, "quiet.jls")
            save_checkpoint(legacy, quiet)
            legacy_saved = deserialize(legacy)
            @test legacy_saved.schema_version == 1
            @test legacy_saved.integrator_policy === :periodic_cic_differentiated_current_rk4_v1
            @test length(keys(legacy_saved)) == 13
            @test !haskey(legacy_saved.config, :collision_rates)
            @test_throws ArgumentError load_checkpoint!(frictional_model(), legacy)
            restored = frictional_model(; collision_rates = (0.0, 0.0))
            load_checkpoint!(restored, legacy)
            @test isequal(snapshot(restored), snapshot(quiet))

            # Receipts must be exact, ordered and consistent with the clock.
            tampered = [
                merge(saved, (cumulative_joule_heating = saved.last_joule_heating / 2,)),
                merge(saved, (last_joule_heating = -saved.last_joule_heating,)),
                merge(saved, (last_joule_heating = Float64(saved.last_joule_heating),)),
            ]
            for (k, bad) in enumerate(tampered)
                file = joinpath(directory, "tampered$k.jls")
                serialize(file, bad)
                target = frictional_model()
                untouched = snapshot(target)
                @test_throws ArgumentError load_checkpoint!(target, file)
                @test isequal(snapshot(target), untouched)
            end
            single = frictional_model()
            step!(single, QNF_DT)
            one_step = deserialize(save_checkpoint(joinpath(directory, "first.jls"), single))
            file = joinpath(directory, "first_bad.jls")
            serialize(
                file,
                merge(one_step, (cumulative_joule_heating = 2 * one_step.last_joule_heating,)),
            )
            @test_throws ArgumentError load_checkpoint!(frictional_model(), file)
        end
    end
end

end
