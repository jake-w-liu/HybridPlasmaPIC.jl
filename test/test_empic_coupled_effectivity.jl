module EMPICCoupledEffectivityTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function proposal(::Type{T}; h, tol, trials = 4096) where {T}
    return (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :cic_tsc_continuous_v1,
        atol = (x = tol, v = tol, E = tol, B = tol, clock = T(128) * eps(T)),
        rtol = (x = zero(T), v = zero(T), E = zero(T), B = zero(T), clock = zero(T)),
        h_min = h / T(64),
        h_max = h,
        max_trials = trials,
        max_force_evals = 1_000_000,
        max_deposits = 10_000_000,
        max_fft_calls = 1_000_000,
        max_report_cells = 20_000_000,
    )
end
# One mobile zero-weight marker: it is pushed by the seeded fields but deposits
# no charge or current, so the uniform seeded fields stay constant.
function marker(::Type{T}, D; x, v) where {T}
    ps = ParticleSet{D,T}(1; q = 1, m = 1)
    for d = 1:D
        ps.x[d][1] = T(x[d])
    end
    for c = 1:3
        ps.v[c][1] = T(v[c])
    end
    ps.weight[1] = zero(T)
    return [ps]
end
function planar(
    ::Type{T};
    Ex = zero(T),
    Bz = zero(T),
    shape = CIC(),
    x0,
    v0,
    h,
    tol,
    trials = 4096,
) where {T}
    ps = marker(T, 1; x = (x0,), v = v0)
    es = EMPIC1D(
        FourierGrid((8,), (one(T),)),
        ps;
        c = one(T),
        shape,
        species_dt = T[1/2],
        event_budget = 64,
        error_control = proposal(T; h, tol, trials),
    )
    fill!(es.Ex, T(Ex))
    fill!(es.Bz, T(Bz))
    return es, ps
end
# Uniform Ex = 1/4 on a q/m = 1 marker at x0 = 5/16 with v0 = (1/8, 0, 0).
function constant_force(::Type{T}; trials = 4096) where {T}
    return planar(
        T;
        Ex = 1 / 4,
        x0 = 5 / 16,
        v0 = (1 / 8, 0, 0),
        h = T(1 / 16),
        tol = T(1 / 4),
        trials,
    )
end
snapshot(es, ps) = H._checkpoint_state(es, ps)

@testset "Exact constant-force effectivity (Heun reproduces the quadratic orbit)" begin
    # x(t)=x0+v0 t+a t^2/2 with a=q E0/m. Every gather weight and product is
    # dyadic, so each substep reference equals the exact orbit.
    for T in (Float32, Float64)
        h = T(1 / 16)
        es, ps = constant_force(T)
        twin, twinrows = constant_force(T)
        @test_throws ArgumentError empic_error_effectivity(es, ps) # Not initialized.
        init_empic!(es, ps)
        init_empic!(twin, twinrows)
        @test all(==(T(1 / 4)), es.Ex) # The seeded DC mode is retained.
        @test_throws ArgumentError empic_error_effectivity(es, ps) # No accepted interval.
        step_empic!(es, ps, h)
        step_empic!(twin, twinrows, h)
        report = electromagnetic_diagnostics(es, ps).last_error_control_report
        @test length(report.intervals) == 1 && isempty(report.rejections)
        @test ps[1].x[1][1] == T(657 / 2048) && ps[1].v[1][1] == T(9 / 64)

        before = snapshot(es, ps)
        observed = electromagnetic_diagnostics(es, ps)
        r = empic_error_effectivity(es, ps; refinements = 3)
        @test snapshot(es, ps) == before
        @test isequal(electromagnetic_diagnostics(es, ps), observed)

        a = Q(1) / 4
        scale = Q(1) / 4
        lowx = a * Q(h)^2 / 2 / scale
        @test lowx == Q(1) / 512
        @test r.interval == 1 && r.dt == h && r.refinements == 3
        @test r.estimated_roles.x == lowx && r.estimated == lowx
        @test all(iszero, (r.estimated_roles.v, r.estimated_roles.E, r.estimated_roles.B))
        @test [level.substeps for level in r.levels] == [2, 4, 8]
        for (l, level) in enumerate(r.levels)
            @test level.step == h / 2^l
            @test level.high.max == 0 && level.change.max == 0
            @test level.low.x == lowx && level.low.max == lowx
            @test all(iszero, (level.low.v, level.low.E, level.low.B))
        end
        @test r.extrapolated.low.max == lowx && iszero(r.extrapolated.high.max)
        @test r.effectivity.low == 1 && r.effectivity.high === nothing
        @test length(r.contraction) == 2 && all(isnothing, r.contraction)
        finest = r.references.finest
        exact_x = Q(5) / 16 + Q(1) / 8 * Q(h) + a * Q(h)^2 / 2
        @test exact_x == Q(657) / 2048
        @test finest.lifted[1][1][1] == exact_x
        @test finest.v[1][1][1] == Q(1) / 8 + a * Q(h) && iszero(finest.v[1][2][1])
        @test all(==(Q(1) / 4), finest.E[1]) && all(iszero, finest.E[2])
        @test r.references.extrapolated.lifted[1][1][1] == exact_x
        # Ready replays the one accepted trial; level l adds 2^l trials.
        @test r.costs.ready.trials == 1
        @test r.costs.reference.trials == 2 + 4 + 8
        @test r.costs.total.trials == r.costs.ready.trials + r.costs.reference.trials

        # Observation publishes nothing: continuation matches an unobserved twin.
        step_empic!(es, ps, h)
        step_empic!(twin, twinrows, h)
        @test snapshot(es, ps) == snapshot(twin, twinrows)
    end
end

@testset "Generic EMPIC constant-force effectivity" begin
    T = Float64
    h = T(1 / 16)
    ps = marker(T, 2; x = (5 / 16, 3 / 8), v = (1 / 8, 1 / 16, 0))
    es = EMPIC(
        FourierGrid((8, 8), (one(T), one(T))),
        ps;
        c = one(T),
        shape = CIC(),
        species_dt = T[1/2],
        event_budget = 64,
        error_control = proposal(T; h, tol = T(1 / 4)),
    )
    fill!(es.E[1], T(1 / 4))
    init_empic!(es, ps)
    step_empic!(es, ps, h)
    before = snapshot(es, ps)
    r = empic_error_effectivity(es, ps; refinements = 2)
    @test snapshot(es, ps) == before
    @test isapprox(Float64(r.estimated), 1 / 512; rtol = 1e-12)
    @test r.effectivity.low !== nothing
    @test isapprox(Float64(r.effectivity.low), 1; atol = 1e-9)
    @test all(level -> Float64(level.high.max) <= 1e-9, r.levels)
    @test length(r.levels) == 2 && length(r.contraction) == 1
    @test r.costs.reference.trials == 2 + 4
end

@testset "Gyration true error against the closed-form rotation" begin
    # dv/dt = (q/m) v x B with B = Bz e_z: v(t) = V(cos wt, -sin wt), w = qBz/m.
    T = Float64
    h, V, w, levels = 1 / 16, 1 / 8, 1.0, 3
    theta = w * h
    tol = T(2)^-10
    for shape in (CIC(), TSC())
        es, ps = planar(T; Bz = 1, shape, x0 = 5 / 16, v0 = (V, 0, 0), h, tol)
        init_empic!(es, ps)
        step_empic!(es, ps, h)
        report = electromagnetic_diagnostics(es, ps).last_error_control_report
        @test length(report.intervals) == 1
        before = snapshot(es, ps)
        r = empic_error_effectivity(es, ps; refinements = levels)
        @test snapshot(es, ps) == before
        # Heun: v_high - v_low = h^2 A^2 v0 / 2, i.e. theta^2 V/2 in v_x.
        @test isapprox(Float64(r.estimated_roles.v), theta^2 * V / 2 / tol; rtol = 1e-9)
        finest = r.references.finest
        # Global Heun error after 2^m substeps: about theta^3 V/(6*4^m) in v and
        # h theta^2 V/(6*4^m) in x. Both bounds keep a factor-6 margin.
        vbound = theta^3 * V / 4^levels
        xbound = h * theta^2 * V / 4^levels
        @test abs(Float64(finest.v[1][1][1]) - V * cos(theta)) <= vbound
        @test abs(Float64(finest.v[1][2][1]) + V * sin(theta)) <= vbound
        @test abs(Float64(finest.lifted[1][1][1]) - (5 / 16 + V * sin(theta) / w)) <= xbound
        @test [level.substeps for level in r.levels] == [2, 4, 8]
        @test length(r.contraction) == levels - 1
        @test all(c -> c !== nothing && Q(7) / 2 <= c <= Q(9) / 2, r.contraction)
        @test r.effectivity.low !== nothing
        @test Q(9) / 10 <= r.effectivity.low <= Q(11) / 10
        @test r.effectivity.high !== nothing && r.effectivity.high > 1
    end
end

@testset "Reference trials are metered against the historical caps" begin
    for T in (Float32, Float64)
        h = T(1 / 16)
        # Step: one trial plus one verification replay. Observation: one ready
        # replay plus 2+4 reference trials for refinements=2.
        exact, rows = constant_force(T; trials = 7)
        init_empic!(exact, rows)
        step_empic!(exact, rows, h)
        r = empic_error_effectivity(exact, rows; refinements = 2)
        @test r.costs.total.trials == 7 && r.costs.ready.trials == 1
        es, ps = constant_force(T; trials = 6)
        init_empic!(es, ps)
        step_empic!(es, ps, h)
        before = snapshot(es, ps)
        observed = electromagnetic_diagnostics(es, ps)
        @test_throws ArgumentError empic_error_effectivity(es, ps; refinements = 2)
        @test snapshot(es, ps) == before
        # The operation guard is released after the failed observation.
        @test isequal(electromagnetic_diagnostics(es, ps), observed)
    end
end

@testset "Effectivity admission" begin
    T = Float64
    h = T(1 / 16)
    rows = marker(T, 1; x = (5 / 16,), v = (1 / 8, 0, 0))
    plain = EMPIC1D(FourierGrid((8,), (one(T),)), rows)
    @test_throws ArgumentError empic_error_effectivity(plain, rows)
    counted = EMPIC1D(FourierGrid((8,), (one(T),)), 1)
    @test_throws ArgumentError empic_error_effectivity(counted, rows)
    es, ps = constant_force(T)
    init_empic!(es, ps)
    step_empic!(es, ps, h)
    before = snapshot(es, ps)
    for kwargs in (
        (interval = 0,),
        (interval = 2,),
        (interval = true,),
        (refinements = 1,),
        (refinements = 17,),
        (refinements = true,),
    )
        @test_throws ArgumentError empic_error_effectivity(es, ps; kwargs...)
    end
    @test snapshot(es, ps) == before
    r = empic_error_effectivity(es, ps; interval = 1, refinements = 2)
    @test r.interval == 1 && r.effectivity.low == 1
end
end
