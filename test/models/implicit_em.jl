# Implicit midpoint particles and Maxwell fields on a periodic Fourier grid.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../support/implicit_em.jl")

@testset "Particle publication keeps the original population object" begin
    for yee in (false, true)
        p = ParticleSet{1,Float64}(1; q = 0, m = 1)
        p.v[1][1], p.weight[1] = 0.5, 1
        st = if yee
            g = YeeGrid((5,), (5.0,); boundaries = (:periodic,))
            ImplicitYeeEMPICStepper(g, [p]; shape = YeeTriangularCloud(0.5))
        else
            ImplicitEMPICStepper(FourierGrid((5,), (5.0,)), CIC(), [p])
        end
        diagnostics = yee ? implicit_yee_em_diagnostics : implicit_em_diagnostics
        init!(st, st.owners)
        mktempdir() do dir
            file, archive = joinpath(dir, "state"), joinpath(dir, "archive")
            save_checkpoint(file, st, st.owners)
            archive_run(archive, st, st.owners; rng_seed = 17)
            saved = read(file), read(archive)
            clone = ParticleSet{1,Float64}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
            @test clone !== p && only(clone.x) === only(p.x)
            st.owners[1] = clone
            @test_throws "population identity" diagnostics(st)
            @test_throws "population identity" step!(st, st.owners, 0)
            @test_throws "population identity" step!(st, st.owners, 1 / 4)
            @test_throws "population identity" init!(st, st.owners)
            @test_throws "population identity" save_checkpoint(file, st, st.owners)
            @test_throws "population identity" load_checkpoint!(st, st.owners, file)
            @test_throws "population identity" archive_run(archive, st, st.owners; rng_seed = 17)
            @test_throws "population identity" load_archive!(st, st.owners, archive)
            @test (read(file), read(archive)) == saved && st.step[] == 0
            @test only(clone.x) === only(p.x) && iszero(only(only(p.x)))
            st.owners[1] = p
            for (restore!, path) in ((load_checkpoint!, file), (load_archive!, archive))
                @test restore!(st, st.owners, path) === st
                @test step!(st, st.owners, 1 / 4) === st
                @test only(only(p.x)) == 1 / 8
            end
        end
    end
end

@testset "A transverse offset cannot hide a Maxwell pulse in $T" for T in (Float32, Float64)
    build(n, L, ps; options...) = ImplicitEMPICStepper(FourierGrid(n, L), CIC(), ps; options...)
    for n in ((3,), (3, 3), (3, 3, 5))
        check_midpoint_curls(T, n, build)
    end
    for n in ((3, 3), (3, 3, 5))
        check_transverse_curls(T, n, build, copyto!)
        check_amplified_curls(T, n, build)
    end
end

@testset "Gauss detects an axial perturbation on a uniform field in $T" for T in (Float32, Float64)
    ps = ParticleSet{1,T}[]
    st = ImplicitEMPICStepper(FourierGrid((7,), (T(7),)), CIC(), ps)
    a = st.fields.E[1]
    fill!(a, T(4608))
    init!(st, ps)
    @test iszero(implicit_em_diagnostics(st).gauss)
    # The largest derivative of a single sample on this odd grid
    # occurs one node away. Three spacings fit the gate, five exceed it.
    level, direction = T === Float32 ? (T(111), -1) : (T(96), 1)
    fill!(a, level)
    a[1] = nextfloat(level, 3direction)
    expected = abs(a[1] - level) * pi / (7sinpi(1 / 7))
    @test implicit_em_diagnostics(st).gauss ≈ expected rtol = 16eps(T)
    a[1] = nextfloat(level, 5direction)
    before = copy(a)
    @test_throws H._ImplicitEMTrialError step!(st, ps, zero(T))
    @test_throws H._ImplicitEMTrialError implicit_em_diagnostics(st)
    @test a == before && iszero(st.step[]) && !st.busy
end

@testset "A transverse field cannot hide a longitudinal pulse in $T" for T in (Float32, Float64)
    for n in ((7, 11), (7, 11, 3))
        ps = ParticleSet{length(n),T}[]
        st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ps)
        init!(st, ps)
        for d = 1:length(n)
            a = st.fields.E[d]
            line = selectdim(a, mod1(d + 1, length(n)), 1)
            fill!(line, T(4608))
            saved = copy(a)
            init!(st, ps)
            @test a == saved && iszero(implicit_em_diagnostics(st).gauss)
            level, direction = T === Float32 ? (T(91), 1) : (T(94), -1)
            fill!(line, level)
            # A single sample changes only its own derivative line.
            a[1] = nextfloat(level, 3direction)
            expected = 3eps(level) * pi / (n[d] * sinpi(1 / n[d]))
            @test implicit_em_diagnostics(st).gauss ≈ expected rtol = 32eps(T)
            a[1] = nextfloat(level, 5direction)
            saved = copy(a)
            @test_throws H._ImplicitEMTrialError step!(st, ps, zero(T))
            @test a == saved && iszero(st.step[]) && !st.busy
            fill!(a, zero(T))
        end
    end
end

@testset "A positive step preserves transverse trial data in $T" for T in (Float32, Float64)
    for n in ((11, 3), (3, 11, 3))
        g = FourierGrid(n, T.(n))
        build(ps; kwargs...) = ImplicitEMPICStepper(g, CIC(), ps; kwargs...)
        check_transverse_trial(T, n, 1:prod(n), build, copyto!)
    end
end

@testset "Continuity keeps the largest exact row in $T" for T in (Float32, Float64)
    e, tiny, hi = eps(T), nextfloat(zero(T)), floatmax(T)
    Q = Rational{BigInt}
    for (before, after, rate, h) in (
        # A rounded tie, then a difference whose lost tail would hide the winner.
        (T[0, 0], T[1, 1], T[0, e/4], one(T)),
        (T[0, -e/4], T[e/8, 1], T[0, -1], one(T)),
        # The second product rounds to one but leaves a larger fused defect.
        (T[0, 1], T[e^2/2, 0], T[0, 1-e], 1 + e),
        (T[0, 0], T[0, 0], T[tiny, 2tiny], tiny),
        (T[0, -hi], T[hi, hi], T[hi, hi], one(T)),
    )
        w = (divergence = (after, zeros(T, 2), rate),)
        fields = (rho_np1 = after,)
        expected = maximum(abs, Q.(after) .- Q.(before) .+ Q(h) .* Q.(rate))
        @test H._implicit_em_constraint_defects(w, fields, before, h, true) == (expected, 0, 0)
    end
end

@testset "Longitudinal projections retain the uniform mode in $T" for T in (Float32, Float64)
    g = FourierGrid(DC_CELLS, T.(DC_CELLS))
    build(ps; kwargs...) = ImplicitEMPICStepper(g, CIC(), ps; kwargs...)
    check_projection_dc(T, build, 1:prod(DC_CELLS), copyto!)
    check_projection_planes(T, build, 1:prod(DC_CELLS), copyto!)
    tiny, large = nextfloat(zero(T)), floatmax(T)
    row = repeat(T[large, large, tiny, -large, -large], 1024)
    expected = 1024 * Rational{BigInt}(tiny)
    @test H._implicit_em_dc((row, -row)) == (expected, -expected)
end

@testset "Transverse vacuum field on an odd line or plane" begin
    for T in (Float32, Float64), n in ((11,), (7, 11))
        D = length(n)
        g = FourierGrid(n, T.(n))
        rows = ParticleSet{D,T}[]
        st = ImplicitEMPICStepper(
            g,
            CIC(),
            rows;
            c = 2,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
        )
        for d = (D+1):3
            fill!(st.fields.B[d], T(512))
            init!(st, rows)
            step!(st, rows, T(1 / 4))
            @test all(a -> all(iszero, a), st.fields.E)
            @test all(==(T(512)), st.fields.B[d])
            @test iszero(st.last_report.initial_residual)
            # A unit change over a large bias must retain its full curl.
            level = T(2)^(precision(T) - 4)
            f = ntuple(_ -> zeros(T, n), 3)
            result = map(similar, f)
            fill!(f[d], level)
            selectdim(f[d], 1, 2) .+= one(T)
            saved = copy(f[d])
            H._implicit_em_curl!(result, f, g, map(similar, f))
            @test f[d] == saved
            N = n[1]
            derivative(x) = (4pi / N^2) * sum(k -> k * sinpi(2k * (x - 2) / N), 1:(N÷2))
            expected = [(d == 2 ? -1 : 1) * derivative(I[1]) for I in CartesianIndices(n)]
            @test maximum(abs, result[5-d] .- expected) < 64eps(T)
            fill!(st.fields.B[d], zero(T))
        end
    end
end

@testset "Curl of an axial field with a resolved transverse perturbation" begin
    for T in (Float32, Float64)
        n = (7, 7, 3)
        g = FourierGrid(n, T.(n))
        vector() = ntuple(_ -> zeros(T, n), 3)
        field, result, scratch = vector(), vector(), vector()
        for d = 1:3
            foreach(a -> fill!(a, zero(T)), field)
            # Every component depending only on its own coordinate
            # has exactly zero curl, even on a prime transverse axis.
            for I in CartesianIndices(n)
                field[d][I] = (isodd(I[d]) ? T(1) : T(-1)) / (4eps(T))
            end
            gradient = copy(field[d])
            H._implicit_em_curl!(result, field, g, scratch)
            @test all(a -> all(iszero, a), result)
            @test field[d] == gradient
            # Add a represented unit impulse along a transverse axis.
            # Its curl must survive the much larger axial component.
            index = mod1(d + 1, 3)
            selectdim(field[d], index, 1) .+= one(T)
            reference, perturbation = vector(), vector()
            perturbation[d] .= field[d] .- gradient
            curl!(reference, perturbation, g)
            H._implicit_em_curl!(result, field, g, scratch)
            @test maximum(a -> maximum(abs, a), reference) > T(1 / 2)
            @test all(j -> maximum(abs, reference[j] .- result[j]) < 32eps(T), 1:3)
            @test field[d] == gradient .+ perturbation[d]
        end
    end
end

@testset "The curl of a transverse impulse on axial planes in $T" for T in (Float32, Float64)
    n = (7, 11, 3)
    g = FourierGrid(n, T.(n))
    vector() = ntuple(_ -> zeros(T, n), 3)
    fields, scratch, out = vector(), vector(), vector()
    scale = T(2)^(precision(T) - 4)
    for I in CartesianIndices(n)
        fields[3][I] = scale * T((1.125, -1.25, 0)[I[3]])
    end
    H._implicit_em_curl!(out, fields, g, scratch)
    @test all(a -> all(iszero, a), out)
    # Add a unit impulse at x = 1. Its derivative uses both signs of
    # every nonzero mode on the odd grid, with curl_y = -dE_z/dx.
    fields[3][2, :, :] .+= one(T)
    original = copy(fields[3])
    H._implicit_em_curl!(out, fields, g, scratch)
    @test fields[3] == original
    N = n[1]
    signal(x) = (4pi / N^2) * sum(k -> k * sinpi(2k * (x - 2) / N), 1:(N÷2))
    expected = [signal(I[1]) for I in CartesianIndices(n)]
    @test maximum(abs, out[1]) <= 32eps(T)
    @test maximum(abs, out[2] .- expected) <= 32eps(T)
    @test all(iszero, out[3])
end

@testset "Weak kicks in shifted three-plane streams" begin
    T = Float32
    for (n, factor, middle, shift, forcing) in (
        ((3, 3, 3), 1, 1, 0, false),
        ((3, 3, 3), 1, 1, 1, false),
        ((3, 3, 3), 1, 1, 2, false),
        ((7, 7, 3), 2, 2, 1, false),
        ((7, 7, 3), 2, 2, 1, true),
        ((7, 7, 3), 2, 1, 1, true),
        ((7, 11, 3), 2, 2, 0, true),
    )
        cells = CartesianIndices(n)
        ps = [ParticleSet{3,T}(length(cells); q, m = factor * 4096^2) for q in (1, -1)]
        for (i, cell) in enumerate(cells)
            plane = mod1(cell[3] + shift, 3)
            for p in ps
                p.weight[i] = plane == 2 ? middle : factor * 4096
                for k = 1:3
                    p.x[k][i] = cell[k] - 1
                end
            end
            ps[1].v[3][i] = plane == 3 ? -1 : 1
        end
        opening = copy(ps[1].v[3])
        tol = 128eps(T)
        model = ImplicitEMPICStepper(
            FourierGrid(n, T.(n)),
            CIC(),
            ps;
            mobile = [true, false],
            c = 2,
            reduce_turns = true,
            nonlinear_rtol = 0,
            nonlinear_atol = tol,
            max_jv_shrink = 0,
            component_forcing = forcing,
        )
        init!(model, ps)
        step!(model, ps, T(6factor))
        r = implicit_em_diagnostics(model).last_report
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
              r.tolerance ==
              tol
        @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
        @test r.residual_evaluations ==
              2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        # The midpoint electric field is negative everywhere. A vanishing
        # or positive kick on any plane would reverse its represented force.
        @test all(<(zero(T)), model.fields.E[3])
        @test all(ps[1].v[3] .< opening)
        @test !all(iszero, model.fields.rho_np1)
        if factor == 1
            @test r.delta_kinetic < 0
        end
    end
end

@testset "A vacuum correction resolves a stalled linear solve at a CIC knot" begin
    T = Float32
    for width in (5, 7), (weight, sign) in ((4096, -1), (8192, 1)), forcing in (false, true)
        n = (width, width, 3)
        cells = CartesianIndices(n)
        g = FourierGrid(n, T.(n))
        ps = [ParticleSet{3,T}(length(cells); q, m = 4096weight) for q in (1, -1)]
        for (i, I) in enumerate(cells)
            for p in ps
                p.weight[i] = I[3] == 1 ? 3 : weight
                for d = 1:3
                    p.x[d][i] = I[d] - 1
                end
            end
            ps[1].v[3][i] = I[3] == 2 ? -sign : sign
        end
        opening = copy(ps[1].v[3])
        st = ImplicitEMPICStepper(
            g,
            CIC(),
            ps;
            c = 2,
            mobile = [true, false],
            reduce_turns = true,
            max_jv_shrink = 0,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
            component_forcing = forcing,
        )
        init!(st, ps)
        step!(st, ps, T(6))
        r = st.last_report
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
              r.tolerance ==
              128eps(T)
        @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
        @test r.residual_evaluations ==
              2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        @test r.energy_change == sum(r.defects)
        @test all(x -> sign * x < 0, st.fields.E[3])
        @test all(x -> sign * x < 0, ps[1].v[3] .- opening)
        @test !all(iszero, st.fields.rho_np1)
    end
end

@testset "A first Maxwell update can mask both mobile responses" begin
    # Both streams are uniform, with a stationary compensating population.
    # The first line trial used to leave all 18 components unchanged.
    T = Float32
    mass, h, tolerance = T(2)^17, T(1.5), 128eps(T)
    opening = ((1, -1 / 2, 1 / 4), (1 / 8, -1 / 4, 1), (0, 0, 0))
    ps = [ParticleSet{1,T}(3; q, m) for (q, m) in ((1, mass), (-1, 8mass), (-1, mass))]
    for (s, p) in enumerate(ps)
        p.x[1] .= (0, 1, 2)
        p.weight .= s == 1 ? 1 : 1 / 2
        for d = 1:3
            fill!(p.v[d], opening[s][d])
        end
    end
    model = ImplicitEMPICStepper(
        FourierGrid((3,), (T(3),)),
        CIC(),
        ps;
        c = 2,
        mobile = [true, true, false],
        reduce_turns = true,
        nonlinear_atol = tolerance,
        nonlinear_rtol = 0,
        max_jv_shrink = 0,
    )
    init!(model, ps)
    step!(model, ps, h)
    # The uniform Maxwell mode satisfies E1 = -h*Jmid, with
    # Jmid = J0 + h/4 * (1/m + 1/(16m)) * E1.
    current = opening[1] .- opening[2] ./ 2
    field = -Float64(h) .* current ./ (1 + Float64(h)^2 * 17 / (64 * Float64(mass)))
    for s = 1:2, d = 1:3
        dv = Float64(h) * ps[s].q * field[d] / (2 * ps[s].m)
        observed = ps[s].v[d] .- opening[s][d]
        @test all(>(0), observed .* dv)
        @test maximum(abs, observed .- dv) <= eps(T)
    end
    report = implicit_em_diagnostics(model).last_report
    @test all(v -> all(iszero, v), ps[3].v)
    @test report.delta_kinetic < 0 && report.particle_work < 0
    @test report.energy_change == sum(report.defects)
    @test report.residual_evaluations ==
          2 + report.linear_iterations + 2report.newton_iterations + report.backtracks
end

@testset "The Armijo bound in $T" for T in (Float32, Float64)
    Q = Rational{BigInt}
    rho = prevfloat(one(T), 6)
    limit = 3Q(rho) / 4
    trial = T(limit)
    @test Q(trial) > limit
    @test !H._implicit_pic_armijo(trial, rho, one(T))
    @test H._implicit_pic_armijo(prevfloat(trial), rho, one(T))
    @test H._implicit_pic_armijo(T(3 / 4), one(T), one(T))
    @test !H._implicit_pic_armijo(rho, rho, eps(T) / 2)
end

@testset "A uniform field reverses while two Boris half kicks round away" begin
    T = Float32
    h, m = T(1 / 8), T(2)^15
    e0 = 3h / 8
    # Unit density, charge and opening speed give E1 = E0 - h*(1+v1)/2
    # and v1 = 1 + h*(E0+E1)/(2m). The exact impulse is negative.
    Q = Rational{BigInt}
    change = Q(h) * (Q(e0) - Q(h) / 2) / (Q(m) + Q(h)^2 / 4)
    expected = T(1 + change)
    @test expected == prevfloat(one(T))
    for c in (1, 2), forcing in (false, true)
        ps = [ParticleSet{1,T}(3; q, m) for q in (1, -1)]
        for p in ps
            p.x[1] .= (0, 1, 2)
            fill!(p.weight, one(T))
        end
        fill!(ps[1].v[c], one(T))
        st = ImplicitEMPICStepper(
            FourierGrid((3,), (T(3),)),
            CIC(),
            ps;
            mobile = [true, false],
            c = 2,
            reduce_turns = true,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
            component_forcing = forcing,
            max_jv_shrink = 0,
        )
        fill!(st.fields.E[c], e0)
        init!(st, ps)
        step!(st, ps, h)
        r = implicit_em_diagnostics(st).last_report
        @test all(==(expected), ps[1].v[c])
        @test all(e -> T(1 + Q(h) * (Q(e0) + Q(e)) / (2Q(m))) == expected, st.fields.E[c])
        @test r.delta_kinetic < 0 && r.particle_work < 0
        @test r.energy_change == sum(r.defects)
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= r.tolerance
        @test r.residual_evaluations ==
              2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    end
end

@testset "A raw Maxwell step can round outside tolerance after projection" begin
    T = Float32
    function build()
        # A stationary population balances two streams in a 3:1 density ratio.
        mass = T(2)^26
        ps = [ParticleSet{1,T}(3; q, m) for (q, m) in ((-1, mass), (1, mass), (1, mass / 4))]
        for (s, p) in enumerate(ps)
            p.x[1] .= (0, 1, 2)
            p.weight .= (1, 16384, 16384) .* (1, 3 / 4, 1 / 4)[s]
            s > 1 && (p.v[1] .= (1, -1, 1))
        end
        st = ImplicitEMPICStepper(
            FourierGrid((3,), (T(3),)),
            CIC(),
            ps;
            mobile = [false, true, true],
            c = 2,
            reduce_turns = true,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
            max_jv_shrink = 0,
        )
        init!(st, ps)
        return st, ps
    end
    function advance!(st, ps)
        first = iszero(st.step[])
        h = first ? T(12) : T(12 / 256)
        opening = copy(st.fields.E[1])
        step!(st, ps, h)
        if first
            @test all(p -> all(p.v[1] .< (1, -1, 1)), ps[2:3])
        else
            # The longitudinal curl vanishes. On the second step a single
            # spacing near 631 exceeds the allowed electric defect.
            r = st.last_report
            @test r.tolerance == 128eps(T)
            @test r.electric_residual <= r.tolerance
            Q = Rational{BigInt}
            required = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            bound = Q(r.tolerance) * Q(r.scales[2])
            for field in (st.work.z[19:21], st.fields.E[1])
                @test maximum(abs, Q.(field) .- required) <= bound
            end
            @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
    end
    check_restart(build, advance!)
end

@testset "Longitudinal motion when one field spacing reaches tolerance" begin
    T = Float32
    for forcing in (false, true), shifted in (false, true)
        m = shifted ? T(2)^24 : T(2)^26
        ps = [ParticleSet{1,T}(3; q, m = a) for (q, a) in ((-1, m), (1, m), (1, 4m))]
        for (s, p) in enumerate(ps)
            p.x[1] .= (0, 1, 2)
            weights = shifted ? (1, 4096, 4096) : (4096, 1, 4096)
            p.weight .= weights .* (1, 3 / 4, 1 / 4)[s]
            s > 1 && (p.v[1] .= shifted ? (1, -1, 1) : (1, 1, -1))
        end
        st = ImplicitEMPICStepper(
            FourierGrid((3,), (T(3),)),
            CIC(),
            ps;
            mobile = [false, true, true],
            c = 2,
            reduce_turns = true,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
            max_jv_shrink = 0,
            component_forcing = forcing,
        )
        init!(st, ps)
        step!(st, ps, shifted ? T(6) : T(12))
        before = shifted ? (1, -1, 1) : (1, 1, -1)
        @test all(p -> all(p.v[1] .< before), ps[2:3])
        opening = copy(st.fields.E[1])
        velocities = map(p -> copy(p.v[1]), ps[2:3])
        h = shifted ? T(6 / 16) : T(12 / 64)
        step!(st, ps, h)
        r = st.last_report
        Q = Rational{BigInt}
        target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
        bound = Q(r.tolerance) * Q(r.scales[2])
        @test maximum(eps, st.fields.E[1]) >= bound
        for field in (st.work.z[19:21], st.fields.E[1])
            @test maximum(abs, Q.(field) .- target) <= bound
        end
        for (v0, p) in zip(velocities, ps[2:3])
            if shifted
                @test p.v[1][2] > v0[2] && p.v[1][3] < v0[3]
            else
                @test p.v[1][1] < v0[1] && p.v[1][3] > v0[3]
            end
        end
        @test r.velocity_residual <= eps(T)
        @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
        @test r.residual_evaluations ==
              2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        @test implicit_em_diagnostics(st).last_report.energy_change == r.energy_change
    end
end

@testset "A resolved axial kick can need the opposite current correction" begin
    T = Float32
    # Both mobile streams start at nodes with four nominal turns.
    # On the shorter interval even the nearest axial field can fail at
    # the unmodified kick and at its neighbor toward zero mean current.
    for sign in (-1, 1), forcing in (false, true)
        function build()
            m = T(2)^26
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, 4m))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                p.weight .= (1, 16384, 16384) .* (1, 3 / 4, 1 / 4)[s]
                s > 1 && (p.v[1] .= (1, -1, 1))
            end
            st = ImplicitEMPICStepper(
                FourierGrid((3,), (T(3),)),
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                nonlinear_rtol = 0,
                nonlinear_atol = 128eps(T),
                max_jv_shrink = 0,
                component_forcing = forcing,
            )
            init!(st, ps)
            return st, ps
        end
        function advance!(st, ps)
            iszero(st.step[]) && return step!(st, ps, T(12))
            opening = copy(st.fields.E[1])
            velocity = map(p -> copy(p.v[1]), ps[2:3])
            h = T(12 / 64)
            step!(st, ps, h)
            r = st.last_report
            Q = Rational{BigInt}
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            limit = Q(r.tolerance) * Q(r.scales[2])
            for field in (st.work.z[19:21], st.fields.E[1])
                @test maximum(abs, Q.(field) .- target) <= limit
            end
            for (v, p) in zip(velocity, ps[2:3])
                @test p.v[1][2] > v[2] && p.v[1][3] < v[3]
            end
            @test r.velocity_residual <= eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test abs(r.delta_kinetic - r.particle_work) <= abs(r.particle_work) / 100
            @test r.energy_change == sum(r.defects)
            @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
        check_restart(build, advance!)
    end
end

@testset "Counterstreaming markers need independent axial corrections" begin
    # Two coherent Float32 shifts still miss the axial row. The Float64
    # case also needs a more accurate projection of the conjugate modes.
    Q = Rational{BigInt}
    for T in (Float32, Float64), sign in (-1, 1), forcing in (false, true)
        double = T === Float64
        function build()
            m = T(2)^26
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, m / 4))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                weights = double ? (1, 16384, 16384) : (4096, 1, 4096)
                p.weight .= weights .* (1, 3 / 4, 1 / 4)[s]
                s > 1 && (p.v[1] .= double ? (1, -1, 1) : (1, 1, -1))
            end
            st = ImplicitEMPICStepper(
                FourierGrid((3,), (T(3),)),
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                nonlinear_rtol = 0,
                nonlinear_atol = 128eps(T),
                max_jv_shrink = 0,
                component_forcing = forcing,
            )
            init!(st, ps)
            return st, ps
        end
        function advance!(st, ps)
            if iszero(st.step[])
                step!(st, ps, T(12))
                # An opening kick unresolved by a few spacings can make
                # the next Float64 Ampere target unrepresentable.
                if double
                    @test st.last_report.velocity_residual <= eps(T)
                end
                return st
            end
            opening = copy(st.fields.E[1])
            before = map(p -> copy(p.v[1]), ps[2:3])
            h = double ? T(12 / 64) : T(12 / 16)
            step!(st, ps, h)
            r = st.last_report
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            err = maximum(a -> maximum(abs, Q.(a) .- target), (st.work.z[19:21], st.fields.E[1]))
            @test err <= Q(r.tolerance) * Q(r.scales[2])
            @test r.electric_residual == T(err / Q(r.scales[2]))
            for (v0, p) in zip(before, ps[2:3])
                if double
                    @test p.v[1][2] > v0[2] && p.v[1][3] < v0[3]
                else
                    @test p.v[1][1] < v0[1] && p.v[1][3] > v0[3]
                end
            end
            @test implicit_em_diagnostics(st, ps).last_report.energy_change == r.energy_change
            @test r.velocity_residual <= eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test r.energy_change == sum(r.defects)
            @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
        check_restart(build, advance!)
    end
end

@testset "A projected axial miss can require an earlier beam correction" begin
    # The nearest raw Ampere targets pass, but their projected
    # fields can still fail. Delaying a shift until the next Newton
    # update can make only the worse signed kick pass the linear test.
    T = Float32
    Q = Rational{BigInt}
    for sign in (-1, 1), forcing in (false, true)
        function build()
            m = T(2)^28
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, 4m))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                p.weight .= (8192, 1 / 2, 8192) .* (1, 1023 / 1024, 1 / 1024)[s]
                s > 1 && (p.v[1] .= (1, 1, -1))
            end
            st = ImplicitEMPICStepper(
                FourierGrid((3,), (T(3),)),
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                nonlinear_rtol = 0,
                nonlinear_atol = 128eps(T),
                max_jv_shrink = 0,
                component_forcing = forcing,
            )
            init!(st, ps)
            return st, ps
        end
        function advance!(st, ps)
            iszero(st.step[]) && return step!(st, ps, T(12))
            opening = copy(st.fields.E[1])
            h = T(12 / 64)
            step!(st, ps, h)
            r = st.last_report
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            err = maximum(a -> maximum(abs, Q.(a) .- target), (st.work.z[19:21], st.fields.E[1]))
            @test err <= Q(r.tolerance) * Q(r.scales[2])
            @test r.electric_residual == T(err / Q(r.scales[2]))
            @test r.velocity_residual <= eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test abs(r.delta_kinetic - r.particle_work) <= abs(r.particle_work) / 8
            @test r.energy_change == sum(r.defects)
            @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
        check_restart(build, advance!)
    end
end

@testset "Only opposite peaks qualify at two velocity spacings" begin
    T = Float32
    p = ParticleSet{1,T}(3; q = 1, m = 1)
    p.v[1] .= (1, 1, -1)
    p.weight .= (1, 1 / 2, 1)
    d = eps(T)
    v = T[0, 0, 1-2d, 1, -1+2d]
    pair() = H._implicit_em_opposite_pair(p, one(T), v, 2, d)
    @test pair() == (3, 5)
    v[5] = nextfloat(v[5])
    @test pair() === nothing
    v[3], v[5] = 1 - d, -1 + d
    @test pair() === nothing
    v[3], v[5] = 1 - 2d, -1 + 2d
    p.weight[2] = 1
    @test pair() === nothing
    p.weight[2] = 1 / 2
    p.v[1][3] = 1
    @test pair() === nothing
    p.v[1] .= (2d, 1, -2d)
    v[3], v[5] = floatmin(T), -floatmin(T)
    @test d - v[3] == d - v[5] == d
    @test pair() === nothing
end

@testset "A balanced pair can resolve the two-spacing axial kick" begin
    # At six time units the opening is neutral and nearly ballistic.
    # The next interval needs the same displacement for both peak-weight
    # markers. An independent correction at this scale is excluded.
    T = Float32
    Q = Rational{BigInt}
    for sign in (-1, 1), forcing in (false, true)
        function build()
            m = T(2)^28
            ps = [
                ParticleSet{1,T}(3; q = sign * q, m = mass) for
                (q, mass) in ((-1, m), (1, m), (1, m / 4))
            ]
            for (s, p) in enumerate(ps)
                p.x[1] .= (0, 1, 2)
                p.weight .= (16384, 1, 16384) .* (1, 3 / 4, 1 / 4)[s]
                s > 1 && (p.v[1] .= (1, 1, -1))
            end
            st = ImplicitEMPICStepper(
                FourierGrid((3,), (T(3),)),
                CIC(),
                ps;
                mobile = [false, true, true],
                c = 2,
                reduce_turns = true,
                nonlinear_rtol = 0,
                nonlinear_atol = 128eps(T),
                max_jv_shrink = 0,
                component_forcing = forcing,
            )
            init!(st, ps)
            return st, ps
        end
        function advance!(st, ps)
            iszero(st.step[]) && return step!(st, ps, T(6))
            opening = copy(st.fields.E[1])
            h = T(6 / 64)
            step!(st, ps, h)
            r = st.last_report
            target = Q.(opening) .- Q(h) .* Q.(st.fields.J[1])
            limit = Q(r.scales[2]) * Q(r.tolerance)
            for field in (st.work.z[19:21], st.fields.E[1])
                @test maximum(abs, Q.(field) .- target) <= limit
            end
            @test r.velocity_residual <= eps(T)
            @test r.tolerance == 128eps(T)
            @test r.delta_kinetic < 0 && r.particle_work < 0
            @test abs(r.delta_kinetic - r.particle_work) <= abs(r.particle_work) / 8
            @test r.energy_change == sum(r.defects)
            @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
            @test r.linear_iterations <= r.newton_iterations * st.controls.max_linear
            @test r.residual_evaluations ==
                  2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        end
        check_restart(build, advance!)
    end
end

@testset "Longitudinal means are independent of BigFloat precision" begin
    T = Float32
    ps = [ParticleSet{1,T}(3; q, m = T(2)^24) for q in (1, -1)]
    st = ImplicitEMPICStepper(
        FourierGrid((3,), (T(3),)),
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
    )
    @test st.work.longitudinal === nothing
    function advance!(bits)
        for p in ps
            p.x[1] .= (0.25, 1.25, 2.25)
            fill!(p.weight, T(96.125))
        end
        fill!(ps[1].v[1], one(T))
        fill!(st.fields.E[1], T(0.3))
        init!(st, ps)
        setprecision(BigFloat, bits) do
            step!(st, ps, one(T))
        end
        r = st.last_report
        return copy(ps[1].v[1]), copy(st.fields.E[1]), copy(st.fields.J[1]), r.energy_change
    end
    expected = advance!(256)
    cache = st.work.longitudinal
    fill!(cache.modes, complex(NaN, NaN))
    @test isequal(advance!(8), expected)
    @test st.work.longitudinal === cache
end

@testset "Transverse work on $n in $T" for T in (Float32, Float64), n in ((3,), (3, 5))
    g = FourierGrid(n, T.(n))
    large = T(2)^(precision(T) + 5)
    ps = [ParticleSet{length(n),T}(3; q, m = 1) for q in (1, -1)]
    for p in ps
        p.x[1] .= (0, 1, 2)
        p.weight .= (large, 1, large)
    end
    ps[1].v[3] .= (1, 1, -1)
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, false],
        nonlinear_atol = 1 / 4,
        nonlinear_rtol = 0,
    )
    st.fields.E[3][2] = 1
    init!(st, ps)
    # The initial guess passes. Only the small central marker does
    # work, and the current is invisible to the divergence operator.
    h = inv(8large)
    step!(st, ps, h)
    r = implicit_em_diagnostics(st).last_report
    @test r.newton_iterations == 0
    @test st.fields.J[3] == st.fields.Jraw[3]
    @test r.current_work == r.raw_work == r.particle_work == h
end

@testset "A constant transverse plane on prime-length axes in $T" for T in (Float32, Float64)
    n = (3, 7, 11)
    g = FourierGrid(n, T.(n))
    empty = ParticleSet{3,T}[]
    st = ImplicitEMPICStepper(g, CIC(), empty)
    large = T(2)^(precision(T) + 5)
    for I in CartesianIndices(n)
        st.fields.E[1][I] = (large, one(T), -large)[I[1]]
    end
    init!(st, empty)
    @test maximum(abs, st.fields.E[1] .- T(1 / 3)) <= 8eps(T)
    @test all(a -> maximum(abs, a) <= 8eps(T), st.fields.E[2:3])
end

@testset "Tied final residuals in $T" for T in (Float32, Float64)
    g = FourierGrid(ROW_CELLS, T.(ROW_CELLS))
    build(ps; kwargs...) = ImplicitEMPICStepper(g, CIC(), ps; kwargs...)
    check_tied_rows(T, build, true)
    # A positive product rounds to the same tolerance from above.
    tol = T(64) * eps(T)
    h, rate = nextfloat(one(T)), prevfloat(tol)
    @test h * rate == tol
    @test Rational{BigInt}(h) * Rational{BigInt}(rate) > tol
    z, u = zero(T), one(T)
    faraday(final) = H._implicit_em_faraday_defect(z, z, h, rate, u, true, final, tol)
    ampere(final) = H._implicit_em_ampere_defect(z, z, z, -rate, h, u, u, true, final, tol)
    for row in (faraday, ampere)
        @test row(false) == -tol
        @test_throws "exact_final_residual" row(true)
    end
end

@testset "Raw and projected Maxwell residuals in $T" for T in (Float32, Float64)
    g = FourierGrid(ROW_CELLS, T.(ROW_LENGTHS))
    function set_by!(a, amplitude)
        for i in CartesianIndices(a)
            a[i] = amplitude * cospi(2(i[2] - 1) / 5)
        end
    end
    for mixed in (false, true)
        ps = row_plasma(T, mixed)
        st = ImplicitEMPICStepper(g, CIC(), ps; c = 2, mobile = [true, false])
        check_maxwell_rows!(st, ps, mixed, set_by!, identity, () -> saved_state(st, ps))
    end
end

# Two axes are the fewest on which the electric field has
# a rotation and a divergence and the magnetic field can lose its zero divergence.
const CELLS, LENGTHS, C, STEP = (5, 3), (2.5, 2.0), 2.0, 1 / 2
const SPACING = LENGTHS ./ CELLS
const VOLUME = prod(SPACING)
const ELECTRIC = ntuple(c -> [sin(c * i + 2j) / 2 for i = 1:5, j = 1:3], 3)
# Bx depends on y only and By on x only, so the divergence is zero.
const MAGNETIC = (
    [1 / 2 + cospi(2j / 3) / 4 for i = 1:5, j = 1:3],
    [sinpi(2i / 5) / 2 for i = 1:5, j = 1:3],
    [cos(i - 2j) / 2 for i = 1:5, j = 1:3],
)

# Electrons and light ions move. The heavy ions are a fixed charge. The total charge is
# -5/4 + 2*2/8 + 3/4 = 0. Further options go to the constructor.
function plasma(;
    numbers = [5, 2, 3],
    speed = 1,
    electric = 1,
    magnetic = 1,
    ready = true,
    options...,
)
    charges, masses = [-1, 2, 1], [1 / 2, 3, 1]
    species = map((n, q, m) -> ParticleSet{2,Float64}(n; q, m), numbers, charges, masses)
    for (s, p) in enumerate(species), i in eachindex(p.weight)
        p.weight[i] = (1 / 4, 1 / 8, 1 / 4)[s]
        for d = 1:2
            p.x[d][i] = LENGTHS[d] * mod(0.37i + 0.2d + 0.3s + 0.06, 1)
        end
        for c = 1:3
            p.v[c][i] = s == 3 ? 0 : speed * sin(i + 2c + s - 1)
        end
    end
    st = ImplicitEMPICStepper(
        FourierGrid(CELLS, LENGTHS),
        CIC(),
        species;
        c = C,
        mobile = [true, true, false],
        nonlinear_rtol = 1e-12,
        max_newton = 60,
        options...,
    )
    foreach((a, seed) -> a .= electric .* seed, st.fields.E, ELECTRIC)
    foreach((a, seed) -> a .= magnetic .* seed, st.fields.B, MAGNETIC)
    ready && init!(st, species)
    return st, species
end

# Derivative of the trigonometric interpolant through an odd number of nodes.
derivative(n, L) = [j == k ? 0.0 : pi / L * cospi(j - k) / sinpi((j - k) / n) for j = 1:n, k = 1:n]
const DERIVATIVES = map(derivative, CELLS, LENGTHS)
ddx(F) = DERIVATIVES[1] * F
ddy(F) = F * DERIVATIVES[2]'
curl(F) = (ddy(F[3]), -ddx(F[3]), ddx(F[2]) - ddy(F[1]))
divergence(F) = ddx(F[1]) + ddy(F[2])

# Shares of a linear cloud in the nodes, which lie at multiples of the spacing.
function shares(point)
    x, y = map(1:2) do d
        distance = point[d] / SPACING[d] .- (0:(CELLS[d]-1))
        max.(0, 1 .- abs.(rem.(distance, float(CELLS[d]), RoundNearest)))
    end
    return x * y'
end
density(species) =
    sum(species) do p
        sum(i -> p.q * p.weight[i] / VOLUME * shares(map(x -> x[i], p.x)), eachindex(p.weight))
    end

largest(arrays) = maximum(a -> maximum(abs, a), arrays)
near(a, b, limit) = all(c -> largest(a[c] .- b[c]) <= limit, eachindex(a))
kinetic(species) = sum(p -> p.m / 2 * sum(v -> dot(p.weight, v .^ 2), p.v), species)
momentum(species) = map(c -> sum(p -> p.m * dot(p.weight, p.v[c]), species), (1, 2, 3))
field(f) = VOLUME / 2 * sum(c -> sum(abs2, f.E[c]) + C^2 * sum(abs2, f.B[c]), 1:3)

# Take one step and compare it with the midpoint equations, written with the matrices above.
# Without an index, v, E and B are means of the old and the new value:
#
#     x1 = x0 + h*v,    v1 = v0 + h*q/m*(E + v x B) at x0 + h/2*v,
#     B1 = B0 - h*curl(E),    E1 = E0 + h*(c^2*curl(B) - J),    div(E1) = rho1.
#
# J is the current of the clouds at x0 + h/2*v plus the gradient that conserves the charge.
function check_step(st, species, h)
    start, old = deepcopy(species), deepcopy(st.fields)
    step!(st, species, h)
    new, report = st.fields, st.last_report
    solved, rounded = 32 * (report.tolerance + eps()), 64eps()
    E, B = ((new.E .+ old.E) ./ 2, (new.B .+ old.B) ./ 2)
    current = map(zero, E)
    for (s, (p, q)) in enumerate(zip(start, species)), i in eachindex(p.weight)
        x0, x1 = map(x -> x[i], p.x), map(x -> x[i], q.x)
        v0, v1 = map(v -> v[i], p.v), map(v -> v[i], q.v)
        v = (v0 .+ v1) ./ 2
        cloud = shares(x0 .+ h / 2 .* v[1:2])
        e, b = map(F -> dot(cloud, F), E), map(F -> dot(cloud, F), B)
        gain = s == 3 ? 0 : h * p.q / p.m
        @test near(v1 .- v0, gain .* (e .+ Tuple(cross([v...], [b...]))), solved)
        @test near(rem.(x1 .- x0 .- h .* v[1:2], LENGTHS, RoundNearest), (0, 0), 8eps())
        foreach((J, u) -> J .+= p.q * p.weight[i] * u / VOLUME .* cloud, current, v)
    end
    @test new.rho_n == old.rho_np1
    @test largest(new.rho_np1 - density(species)) <= 16eps()
    @test near((divergence(new.E), divergence(new.B)), (new.rho_np1, 0), 256eps())
    @test largest((new.rho_np1 - new.rho_n) / h + divergence(new.J)) <= 256eps()
    gradient = new.J .- new.Jraw
    @test near(new.Jraw, current, 16eps())
    @test near((gradient[3], curl(gradient)[3], sum.(gradient)...), zeros(5), 256eps())
    @test near(new.B, old.B .- h .* curl(E), solved)
    @test near(new.E, old.E .+ h .* (C^2 .* curl(B) .- new.J), solved)

    # The gather is the transpose of the deposition, so the particles gain the work of the
    # uncorrected current. The fields lose the work of the corrected one.
    raw, corrected = map(J -> h * VOLUME * sum(dot.(E, J)), (new.Jraw, new.J))
    gains = (kinetic(species) - kinetic(start), field(new) - field(old))
    works = (report.particle_work, report.raw_work, report.current_work)
    @test near(gains, (raw, -corrected), solved)
    @test near((report.delta_kinetic, report.delta_field), gains, rounded)
    @test near(works, (raw, raw, corrected), rounded)
    @test near(report.defects, (0, 0, raw - corrected, 0), solved)
    @test report.energy_change == sum(report.defects)
    @test near(report.momentum_change, momentum(species) .- momentum(start), rounded)

    # Residuals are relative to the largest old value, but at least to one. Constraints are
    # relative to the density of all charges in one cell and to the largest B over dx.
    velocities = [v for p in start for v in p.v]
    @test report.scales == map(a -> max(1, largest(a)), (velocities, old.E, old.B))
    references = (5 / 2 / VOLUME, max(1, largest(old.B) / SPACING[1]))
    @test near(report.constraint_scales, references, rounded)
    @test report.tolerance ≈ 64eps() + 1e-12 * report.initial_residual
    # Each linear solution leaves at most a quarter of the residual, and 4^20 is about 1e12.
    # The residual is evaluated at both ends, for each Krylov vector, and twice for each
    # Newton iteration, to verify the linear solution and to try it.
    @test report.newton_iterations <= 20
    fixed = 2 + report.linear_iterations + 2 * report.newton_iterations
    @test report.residual_evaluations == fixed + report.backtracks
    return nothing
end

@testset "One step solves the midpoint equations and books all work" begin
    # The first two steps take every Newton correction as a whole.
    st, species = plasma(; max_backtrack = 0, max_jv_shrink = 0)
    # Initialization adds a gradient to E, so that its divergence is the charge density.
    gradient = st.fields.E .- ELECTRIC
    @test near((gradient[3], curl(gradient)[3], sum.(gradient)...), zeros(5), 256eps())
    rho = density(species)
    @test near((st.fields.rho_n, divergence(st.fields.E)), (rho, rho), 256eps())
    @test st.fields.B == MAGNETIC && all(iszero, st.fields.J)

    check_step(st, species, STEP)
    check_step(st, species, STEP / 2)
    @test (st.time[], st.step[], st.last_dt[]) == (3STEP / 2, 2, STEP / 2)
    d = implicit_em_diagnostics(st, species)
    @test near((d.kinetic, d.field), (kinetic(species), field(st.fields)), 64eps())
    @test d.total ≈ d.kinetic + d.field && d.particle_charge == 0
    @test near(d.momentum, momentum(species), 64eps())
    @test max(d.gauss, d.magnetic_divergence) <= 256eps()
    offsets = (d.velocity_time_offset, d.magnetic_time_offset, d.current_time_offset)
    @test offsets == (0, 0, -STEP / 4)
    @test d.mobile == (true, true, false) && d.last_report.step == 2
    before = saved_state(st, species)
    step!(st, species, 0)
    @test isempty(differences(saved_state(st, species), before))

    # Light crosses 8 cells in a long step, and a whole Newton correction is once too large.
    st, species = plasma()
    check_step(st, species, 4STEP)
    @test st.last_report.backtracks > 0
    # An empty box solves the equations without any tolerance.
    st, species = plasma(; numbers = [0, 0, 0], electric = 0, magnetic = 0, nonlinear_atol = 0)
    step!(st, species, STEP)
    @test (st.step[], implicit_em_diagnostics(st, species).total) == (1, 0)
    # Energies beyond the range of numbers are shown as such.
    st, species = plasma(; numbers = [0, 0, 0], magnetic = 1e200)
    @test implicit_em_diagnostics(st, species).field == Inf
end

@testset "The difference quotient is the derivative of the residual" begin
    # In vacuum the equations are linear. Transverse changes e and b of the new fields change
    # the residual by e - h/2*c^2*curl(b) and b + h/2*curl(e). All scales are one.
    function derivative_of_vacuum(change! = tuple; options...)
        st, species = plasma(; numbers = [0, 0, 0], options...)
        step!(st, species, STEP)
        change!(st.work.z)
        jacobian = H._ImplicitHybridJacobian(st)
        jacobian.scale .= 1
        return jacobian
    end
    A = derivative_of_vacuum()
    e, b = curl(MAGNETIC), curl(ELECTRIC)
    flat(F, G) = reduce(vcat, map(vec, (F..., G...)))
    direction = flat(e, b)
    change = flat(e .- STEP / 2 * C^2 .* curl(b), b .+ STEP / 2 .* curl(e))
    @test mul!(zero(change), A, direction) ≈ change rtol = 1e-6
    @test iszero(mul!(copy(change), A, zero(change)))
    action(p) = () -> mul!(zero(p), A, p)
    check_inputs(
        "nonfinite_jv_direction" => action(fill(NaN, length(change))),
        "jv_scale" => action(fill(5e-324, length(change))),
    )
    # The largest number, 2^1024 - 2^971, leaves no room for a positive change. The first try is
    # 2^998 and too large. After 28 halvings the change is less than half a unit in the last
    # place and has no effect.
    first_only = Float64.(eachindex(change) .== 1)
    for (max_jv_shrink, message) in ((27, ["jv_domain", "probe_range"]), (28, "unresolved_jv"))
        full = derivative_of_vacuum(z -> z[1] = floatmax(); max_jv_shrink)
        @test_throws message mul!(zero(change), full, first_only)
    end
end

@testset "The line vacuum inverse keeps both axial inputs in $T" for T in (Float32, Float64)
    n = 9
    g = FourierGrid((n,), (T(8),))
    # Neither axial component has a curl. Exercise both packing policies
    # and both directions of interference with a nonzero particle prefix.
    for c in (T(2), T(2)^(T === Float32 ? 28 : 57))
        st = ImplicitEMPICStepper(g, CIC(), ParticleSet{1,T}[]; c)
        st.work.h = T(1 / 4)
        inverse = H._implicit_pic_right_preconditioner(st)
        weak = T(2)^-(T === Float32 ? 50 : 100)
        for offset in (0, 3n)
            src = zeros(T, 3 + 6n)
            src[1:3] .= (1, -2, 3)
            for i = 1:n
                src[3+offset+i] = T(sinpi(2i / n) + 0.5) / 2
                src[3+3n-offset+i] = weak
            end
            @test mul!(similar(src), inverse, src) == src
        end
    end

    # A nonlinear sheet deformation excites the axial electric field.
    # A weak uniform guide field must retain its sign and amplitude.
    p = 4n
    rows = [ParticleSet{1,T}(p; q, m = 1) for q in (-1, 1)]
    for (j, ps) in enumerate(rows), i = 1:p
        ps.x[1][i] = 8 * (i - 0.5) / p
        ps.weight[i] = 8 / p
        ps.id[i] = (j - 1) * p + i
    end
    rows[1].v[1] .= 1 / 4 .+ (3 / 8) .* sinpi.(rows[1].x[1] ./ 4)
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        rows;
        mobile = [true, false],
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = T === Float32 ? 64eps(T) : 1e-12,
    )
    seed = T(2)^-(T === Float32 ? 100 : 200)
    fill!(st.fields.B[1], seed)
    init!(st, rows)
    @test all(==(seed), st.fields.B[1])
    step!(st, rows, T(1 / 4))
    @test maximum(abs, st.fields.E[1]) > 1 / 8
    @test all(==(seed), st.fields.B[1])
end

@testset "A weak transverse response is independent of the axial input in $T" for T in
                                                                                  (Float32, Float64)
    # On this grid a finite FFT of a repeated line can have nonzero
    # off-axis modes. Even separate transforms can mix the components.
    n = (9, 11, 13)
    m = prod(n)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    for c in (T(2), T(2)^(T === Float32 ? 28 : 57))
        st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ParticleSet{3,T}[]; c)
        st.work.h = T(1 / 4)
        inverse = H._implicit_pic_right_preconditioner(st)
        src = zeros(T, 6m)
        want = zeros(T, 6m)
        a = π * c / (4n[1])
        for (i, I) in enumerate(CartesianIndices(n))
            phase = 2I[1] / n[1]
            src[m+i] = weak * T(sinpi(phase))
            want[m+i] = weak * sinpi(phase) / (1 + a^2)
            want[5m+i] = -weak * (a / c) * cospi(phase) / (1 + a^2)
        end
        base = mul!(similar(src), inverse, src)
        @test maximum(abs, base - want) <= 64eps(T) * weak
        for (i, I) in enumerate(CartesianIndices(n))
            src[i] = T(sinpi(2I[1] / n[1]) + 0.5) / 2
            src[3m+i] = weak
        end
        base[1:m] .= src[1:m]
        base[3m+1:4m] .= weak
        @test mul!(similar(src), inverse, src) == base
    end
end

@testset "Transverse polarizations evolve independently in $T" for T in (Float32, Float64)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    for (n, d) in (((9,), 1), ((11, 9), 2), ((11, 13, 9), 3))
        t, r = mod1(d + 1, 3), mod1(d + 2, 3)
        D, m = length(n), prod(n)
        rows = ParticleSet{D,T}[]
        st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), rows; c = 2)
        st.work.h = T(1 / 4)
        inverse = H._implicit_pic_right_preconditioner(st)
        src, want = zeros(T, 6m), zeros(T, 6m)
        a = π / (2n[d])
        for (i, I) in enumerate(CartesianIndices(n))
            phase = 2I[d] / n[d]
            s, q = sinpi(phase), cospi(phase)
            src[(t-1)*m+i] = T(s)
            src[(t+2)*m+i] = weak * T(q)
            want[(t-1)*m+i] = s / (1 + a^2)
            want[(r+2)*m+i] = -a * q / (2 * (1 + a^2))
            want[(r-1)*m+i] = -2a * weak * s / (1 + a^2)
            want[(t+2)*m+i] = weak * q / (1 + a^2)
        end
        out = mul!(similar(src), inverse, src)
        for c in (t, r + 3, r, t + 3)
            idx = (c-1)*m+1:c*m
            scale = c == r || c == t + 3 ? weak : one(T)
            @test maximum(abs, out[idx] - want[idx]) <= 64eps(T) * scale
        end
        if D == 1
            # The y-polarized pulse drives B_z. A uniform B_y and the
            # initial zero E_z remain unchanged in the same solve.
            st.fields.E[t] .= src[m+1:2m]
            fill!(st.fields.B[t], weak)
            init!(st, rows)
            step!(st, rows, T(1 / 4))
            @test maximum(abs, st.fields.B[r]) > 0.1
            @test all(==(weak), st.fields.B[t])
            @test iszero(st.fields.E[r])
        end
    end
end

@testset "Axial inputs avoid mixing the fields in $T" for T in (Float32, Float64)
    for n in ((9, 3), (3, 9, 5))
        D, m = length(n), prod(n)
        st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ParticleSet{D,T}[]; c = 2)
        st.work.h = T(1 / 4)
        inverse = H._implicit_pic_right_preconditioner(st)
        weak = T(2)^-(T === Float32 ? 50 : 100)
        cells = CartesianIndices(n)
        for offset in (0, 3m)
            src = zeros(T, 6m)
            for d = 1:D, i = 1:m
                base = (d - 1) * m + i
                src[offset+base] = T(sinpi(2cells[i][d] / n[d]) + 0.5) / 2
                src[3m-offset+base] = weak
            end
            @test mul!(similar(src), inverse, src) == src
        end
        # Add a transverse wave on the same axis. Its curl couples the
        # other two components without changing the axial input pair.
        for d = 1:D
            t, r = mod1(d + 1, 3), mod1(d + 2, 3)
            a = π / (2n[d])
            src = zeros(T, 6m)
            want = similar(src)
            fill!(want, 0)
            for i = 1:m
                phase = 2cells[i][d] / n[d]
                src[(d-1)*m+i] = T(sinpi(phase) + 0.5) / 2
                src[(d+2)*m+i] = weak
                src[(t-1)*m+i] = T(cospi(phase)) / 8
                want[(t-1)*m+i] = cospi(phase) / (8 * (1 + a^2))
                want[(r+2)*m+i] = a * sinpi(phase) / (16 * (1 + a^2))
            end
            out = mul!(similar(src), inverse, src)
            @test out[(d-1)*m+1:d*m] == src[(d-1)*m+1:d*m]
            @test all(==(weak), out[(d+2)*m+1:(d+3)*m])
            @test maximum(abs, out[(t-1)*m+1:t*m] - want[(t-1)*m+1:t*m]) <= 64eps(T)
            @test maximum(abs, out[(r+2)*m+1:(r+3)*m] - want[(r+2)*m+1:(r+3)*m]) <= 64eps(T)
        end
        # E_z that varies in x has a curl even on a two-dimensional grid.
        src = zeros(T, 6m)
        for i = 1:m
            src[2m+i] = T(sinpi(2cells[i][1] / n[1]))
        end
        out = mul!(similar(src), inverse, src)
        @test maximum(abs, out[4m+1:5m]) > 1e-3
    end
end

@testset "The inverse of the vacuum equations is exact for every wave" begin
    st, species = plasma(; numbers = [0, 0, 0])
    step!(st, species, STEP)
    st.work.electric_scale, st.work.magnetic_scale = 3.0, 1 / 2
    noise(s) = ntuple(c -> [cos(i^2 + s * j + c) for i = 1:5, j = 1:3], 3)
    # Changes or residuals of E and B in the units of the unknowns.
    flat(E, B) = [reduce(vcat, map(vec, E)) ./ 3; reduce(vcat, map(vec, B)) .* 2]
    function solve(h, E, B)
        st.work.h = h
        N, residual = H._implicit_pic_right_preconditioner(st), flat(E, B)
        return mul!(similar(residual), N, residual)
    end
    # The changes contain gradients and constants, too. Light crosses up to 200 cells.
    e, b = noise(1), noise(4)
    for h in (STEP, 100STEP)
        @test solve(h, e .- h / 2 * C^2 .* curl(b), b .+ h / 2 .* curl(e)) ≈ flat(e, b)
    end
    # In an endless step gradients and constants stay, and all other waves vanish.
    slope, constant = (ddx(e[1]), ddy(e[1]), zeros(5, 3)), map(x -> fill(x, 5, 3), (1.0, 2.0, 3.0))
    @test solve(1e200, slope, constant) ≈ flat(slope, constant)
    @test maximum(abs, solve(1e200, curl(e), curl(b))) <= 64eps()
end

@testset "Light that crosses many cells costs one Krylov vector for each iteration" begin
    st, species = plasma(; numbers = [0, 0, 0])
    step!(st, species, 100)
    @test st.last_report.linear_iterations == st.last_report.newton_iterations <= 3
end

# Copy a structure with some fields replaced.
function replaced(x; changes...)
    values = (; changes...)
    return typeof(x)(map(name -> get(values, name, getfield(x, name)), fieldnames(typeof(x)))...)
end

@testset "The residual count allows a final restart only after a full GMRES pass" begin
    # After one Arnoldi vector, a fresh restart residual can be zero. The
    # driver still checks the linear action and the accepted nonlinear trial.
    function allowed(evaluations, memory, max_linear; linear = 1)
        controls = (; memory, max_linear, max_newton = 1, max_jv_shrink = 0, max_backtrack = 0)
        counts = (
            initial_residual = 1.0,
            tolerance = 0.25,
            newton_iterations = 1,
            linear_iterations = linear,
            backtracks = 0,
            residual_evaluations = evaluations,
        )
        return H._implicit_pic_counters_valid(counts, controls, 6prod(CELLS))
    end
    # Initial, Arnoldi, verification, trial and final, plus at most one restart.
    @test allowed(5, 1, 2)
    @test allowed(6, 1, 2)
    @test !allowed(7, 1, 2)
    @test !allowed(6, 2, 2)
    @test !allowed(6, 1, 1)
    # Even an early breakdown on the last direction cannot explain
    # a hundred Arnoldi iterations with only five residual evaluations.
    @test !allowed(5, 100, 100; linear = 100)
    @test allowed(104, 100, 100; linear = 100)
    @test !allowed(typemax(Int), 1, typemax(Int); linear = typemax(Int))
end

@testset "Zero Newton updates preserve spectral particle moments and resting sources" begin
    function pair(speed = 0.0)
        species = [ParticleSet{1,Float64}(1; q, m = 1) for q in (-1, 1)]
        species[1].v[2][1] = speed
        solver = ImplicitEMPICStepper(FourierGrid((5,), (5.0,)), CIC(), species)
        return init!(solver, species), species
    end
    message = "without mobile weight or charge motion"
    refused = [
        message => s -> (s.fields.J[2][1] = 1; s),
        message => s -> (s.fields.Jraw[3][1] = 1; s),
        message => s -> (s.fields.J[2][1] = s.fields.Jraw[2][1] = 1; s),
    ]
    check_restart(pair, (st, ps) -> step!(st, ps, 1 / 4); refused)
    st, ps = pair()
    step!(st, ps, 1 / 4)
    @test iszero(st.last_report.newton_iterations) && iszero(st.last_report.electric_residual)
    st.fields.J[2][1] = st.fields.Jraw[2][1] = 1
    @test_throws message implicit_em_diagnostics(st)
    @test_throws message step!(st, ps, 0)
    @test_throws message step!(st, ps, 1 / 4)
    @test st.step[] == 1 && st.time[] == 1 / 4 && !st.busy
    st.fields.J[2][1] = st.fields.Jraw[2][1] = 0
    @test step!(st, ps, 1 / 4) === st

    # A short interval can accept the initial velocity with a real current.
    st, ps = pair(0.5)
    step!(st, ps, eps())
    r = st.last_report
    @test iszero(r.newton_iterations) && any(!iszero, st.fields.J[2])
    @test step!(st, ps, 0) === st
    for field in (st.fields.J[3], st.fields.Jraw[3], st.fields.Jraw[1])
        field[1] = 1
        @test_throws "without motion along its axis" implicit_em_diagnostics(st)
        field[1] = 0
        @test step!(st, ps, 0) === st
    end
    # The short step accepts a nonzero transverse row on zero fields.
    # Its maximum must still be reached after a restart or a live edit.
    ampere = "current differs from the recorded Ampère residual"
    original = copy(st.fields.J[2])
    @test r.electric_residual == eps() * maximum(abs, original) > 0
    for a in (st.fields.J[2], st.fields.Jraw[2])
        fill!(a, 0)
    end
    @test_throws ampere implicit_em_diagnostics(st)
    @test_throws ampere step!(st, ps, 0)
    foreach(a -> copyto!(a, original), (st.fields.J[2], st.fields.Jraw[2]))
    @test step!(st, ps, 0) === st
    # Uniform axial current has zero divergence, even though no
    # charged particle can have changed position on this interval.
    spatial = "without spatial motion"
    fill!(st.fields.J[1], 1)
    @test_throws spatial implicit_em_diagnostics(st)
    @test_throws spatial step!(st, ps, 0)
    @test_throws spatial step!(st, ps, 1 / 4)
    @test st.step[] == 1 && st.time[] == eps() && !st.busy
    fill!(st.fields.J[1], 0)
    @test step!(st, ps, 0) === st
    # Real current need not imply work. The exact field endpoints vanish,
    # so a ledger with opposite unit defects is still impossible. The small
    # grid edit fits the generic Cauchy bound for rounded midpoints.
    z = zero(r.delta_kinetic)
    u, w = one(z), Rational{BigInt}(eps())^2
    badwork = "electric work on zero endpoint fields"
    badrow = "velocity or Faraday defect on zero fields"
    damaged = (
        badwork => replaced(r; particle_work = u, defects = (-u, u, z, z)),
        badwork => replaced(r; raw_work = w, current_work = w, defects = (z, -w, z, w)),
        badrow => replaced(r; velocity_residual = eps()),
        badrow => replaced(r; magnetic_residual = eps()),
    )
    for (error, report) in damaged
        st.last_report = report
        @test_throws error implicit_em_diagnostics(st)
        @test_throws error step!(st, ps, 0)
        @test_throws error step!(st, ps, 1 / 4)
        @test st.step[] == 1 && st.time[] == eps() && !st.busy
    end
    st.last_report = r
    check_restart(
        () -> pair(0.5),
        (st, ps) -> step!(st, ps, eps());
        refused = [
            spatial => s -> (fill!(s.fields.J[1], 1); s),
            spatial => s -> (s.fields.rho_n[1] = eps(); s),
            (msg => (s -> (; s..., last_report = bad)) for (msg, bad) in damaged)...,
        ],
    )
    function balanced()
        model, species = pair()
        for row in species, axis in row.v
            axis[1] = 0.5
        end
        return model, species
    end
    # All three direction bits are set. Equal opposite charges move
    # together, so the field endpoints and the actual current are zero.
    check_restart(
        balanced,
        (st, ps) -> step!(st, ps, 1 / 4);
        refused = [ampere => s -> (s.fields.J[3][1] = s.fields.Jraw[3][1] = 1; s)],
    )
    p = (z, big(1) // 2, z)
    st.last_report = replaced(r; momentum_change = p)
    @test_throws "without a Newton update" implicit_em_diagnostics(st)
    dk = -big(1) // 8
    st.last_report = replaced(r; delta_kinetic = dk, energy_change = dk, defects = (dk, z, z, z))
    @test_throws "without a Newton update" step!(st, ps, 0)
    st.last_report = r
    @test step!(st, ps, 0) === st
end

@testset "Both restart formats continue the run, and damaged files are refused" begin
    edit(; changes...) = state -> merge(state, (; changes...))
    report(; changes...) =
        state -> merge(state, (; last_report = replaced(state.last_report; changes...)))
    function rescaled(s, charge, magnetic)
        q, b = s.last_report.constraint_scales
        return report(; constraint_scales = (charge * q, magnetic * b))(s)
    end
    function inflated(s)
        # Inflating the divisor by 1/eps would hide a unit current error.
        s.fields.J[1][1] += 1
        return rescaled(s, inv(H._exact_rational(eps())), 1)
    end
    refused = [
        "missing required fields: time" => s -> Base.structdiff(s, (; time = 0)),
        "unsupported fields" => edit(; extra = 1),
        "family/schema/phase" => edit(; schema = 1),
        "fixed configuration" =>
            s -> merge(s, (; configuration = merge(s.configuration, (; c = 3.0)))),
        "completed clock/history" => edit(; time = 2STEP),
        "clock cannot follow" => s -> merge(report(; time = 2STEP)(s), (; time = 2STEP)),
        "zero current and equal charges" =>
            edit(; time = 0.0, step = 0, last_dt = 0.0, last_report = nothing),
        "ordered species count" => s -> merge(s, (; species = s.species[1:2])),
        "fixed original factors" => s -> (s.species[1] = merge(s.species[1], (; m = 1.0)); s),
        "ordinary matching field Arrays" => s -> (s.fields.E[1][1] = NaN; s),
        "roles must be independent" =>
            s -> merge(s, (; fields = merge(s.fields, (; rho_n = s.fields.rho_np1)))),
        "differs from its particles" => s -> (s.species[1].x[1][1] = 1; s),
        # The charge no longer balances the current or the electric field.
        "constraint_tolerance" => s -> (s.fields.J[1][1] += 1; s),
        "constraint_tolerance" => s -> (s.fields.E[1][1] += 1; s),
        # A nonzero correction work is impossible for identical currents.
        "common midpoint" => s -> (foreach(copyto!, s.fields.Jraw, s.fields.J); s),
        "opening charge scale differs" => inflated,
        "opening charge scale differs" => s -> rescaled(s, 1 // 2, 1),
        "opening magnetic scale differs" => s -> rescaled(s, 1, 2),
        "opening magnetic scale differs" => s -> rescaled(s, 1, 1 // 2),
        "exact report scalar" => report(; delta_kinetic = big(1) // 0),
        "report scalar must be finite" => report(; tolerance = NaN),
        "residual/scale policy" => report(; velocity_residual = 1.0),
        "fixed solver policy" => report(; backtracks = -1),
        "fixed solver policy" => report(; linear_iterations = 0),
        "fixed solver policy" => report(; residual_evaluations = 2),
        "fixed solver policy" => report(; residual_evaluations = typemax(Int)),
        "constraint metrics" => report(; gauss = 1.0),
        "work ledger" => report(; energy_change = big(1) // 1),
    ]
    check_restart(plasma, (st, species) -> step!(st, species, STEP); refused)

    # Above a unit field the opening magnetic scale is determined exactly.
    strong() = plasma(; numbers = [0, 0, 0], magnetic = 2)
    reduced = ["opening magnetic scale differs" => s -> rescaled(s, 1, 1 // 2)]
    check_restart(strong, (st, species) -> step!(st, species, STEP); refused = reduced)

    # Fixed charges produce a nonuniform electric field. Neither the raw
    # current nor a divergence-free transverse current can have a source.
    fixed() = plasma(; speed = 0, mobile = falses(3))
    message = "without mobile weight"
    spurious = [
        message => s -> (s.fields.Jraw[1][1] = 1; s),
        message => s -> (s.fields.J[3][1] = 1; s),
        message => report(; momentum_change = (big(1) // 1, big(0) // 1, big(0) // 1)),
    ]
    check_restart(fixed, (st, species) -> step!(st, species, STEP); refused = spurious)
    st, species = fixed()
    start = copy(st.fields.E[3])
    step!(st, species, STEP)
    @test !iszero(st.fields.rho_np1) && st.fields.E[3] != start
    @test all(iszero, (st.fields.J..., st.fields.Jraw...))
    st.fields.Jraw[1][1] = 1
    @test_throws message step!(st, species, 0.0)
    st.fields.Jraw[1][1] = 0
    @test step!(st, species, 0.0) === st

    # Positive mass and weight do not make a neutral marker a current
    # source. Its ballistic motion can coexist with a propagating wave.
    function neutral()
        species = [ParticleSet{2,Float64}(1; q = 0, m = 1)]
        foreach(x -> fill!(x, 0.25), species[1].x)
        species[1].v[1][1] = 1 / 2
        st = ImplicitEMPICStepper(FourierGrid(CELLS, LENGTHS), CIC(), species; c = C)
        copyto!(st.fields.E[3], ELECTRIC[3])
        return init!(st, species), species
    end
    check_restart(neutral, (st, species) -> step!(st, species, STEP); refused = spurious)

    # With no fields or particles only the initial and final residuals are evaluated.
    empty = (; numbers = [0, 0, 0], electric = 0, magnetic = 0, max_newton = 0)
    stationary() = plasma(; empty...)
    # A tiny *last* step cannot advance a clock near one. An equally
    # tiny opening time can round away when the next interval is one.
    impossible = (time = 1.0, step = 2, dt = eps() / 8)
    extra = [
        "fixed solver policy" => report(; residual_evaluations = 3),
        "clock cannot follow" =>
            s -> merge(
                report(; impossible...)(s),
                (time = impossible.time, step = impossible.step, last_dt = impossible.dt),
            ),
    ]
    check_restart(stationary, (st, species) -> step!(st, species, STEP); refused = extra)
    st, species = stationary()
    step!(st, species, eps() / 8)
    step!(st, species, 1.0)
    @test st.time[] == st.last_dt[] == 1.0
    @test step!(st, species, 0.0) === st

    # The old particles of the model that receives a file do not matter, nor does their number.
    st, species = plasma()
    other, few = plasma(; numbers = [1, 1, 0])
    few[1].v[1][1] = NaN
    mktempdir() do directory
        path = joinpath(directory, "state")
        save_checkpoint(path, st, species)
        load_checkpoint!(other, few, path)
    end
    # A file from before the first step has to satisfy Gauss's law as well.
    saved = H._checkpoint_state(st, species)
    saved.fields.E[1][1] += 1
    check_inputs("constraint_tolerance" => () -> H._validate_checkpoint_state(saved, st))
    step!(st, species, STEP)
    step!(other, few, STEP)
    @test isempty(differences(saved_state(other, few), saved_state(st, species)))
end

@testset "A failed solve leaves the model unchanged" begin
    weak = (; numbers = [0, 0, 0], electric = 1e-30, magnetic = 1e-30, nonlinear_atol = 0)
    failures = (
        "implicit EM nonlinear_limit; velocity/E/B residuals=" => (STEP, (; max_newton = 0)),
        # The field accelerates the electrons beyond all numbers in the longest time.
        ["initial_domain", "outside admitted boris_range domain"] => (floatmax(), (;)),
        # The fastest particle moves farther than the largest number.
        ["initial_domain", "lift_range"] => (floatmax(), (; speed = 3 / 2)),
        # One Krylov vector cannot halve the residual when the plasma oscillates during the step.
        "linear_residual" => (40STEP, (; max_linear = 1)),
        # The long step above needs a shorter correction.
        "backtrack_limit" => (4STEP, (; max_backtrack = 0)),
        # No number is near enough to the solution for this tolerance.
        "unresolved_line_search" =>
            (STEP, (; nonlinear_atol = 0, nonlinear_rtol = 1e-300, max_backtrack = 1200)),
        # The tolerance of 1e-300 times the residual underflows for weak fields.
        "tolerance_range" => (STEP, (; weak..., nonlinear_rtol = 1e-300)),
        # The largest curl of B is 1.9e306, so h*c^2*curl(B) is finite but its norm is not.
        "linear_tolerance_range" => (20, (; weak..., electric = 0, magnetic = 1e306)),
    )
    for (message, (h, options)) in failures
        st, species = plasma(; options...)
        check_rejected(() -> step!(st, species, h), message, st, species)
        @test !st.busy
    end
end

@testset "Nonfinite trial deposits reject a solve in $T" for T in (Float32, Float64)
    for charge in (false, true)
        # Coincident populations cancel exactly at the opening. The
        # moving charge either reaches the next node or travels two
        # full periods with an unrepresentable midpoint current.
        count = charge ? 2 : 1
        ps = [ParticleSet{1,T}(count; q, m = 1) for q in (1, -1)]
        for p in ps
            fill!(p.weight, floatmax(T) * (charge ? T(0.75) : T(0.5)))
        end
        fill!(ps[1].v[1], charge ? T(0.125) : T(4))
        st = ImplicitEMPICStepper(FourierGrid((3,), (T(3),)), CIC(), ps; mobile = [true, false])
        init!(st, ps)
        h = charge ? T(8) : T(1.5)
        before = saved_state(st, ps)
        failure = try
            step!(st, ps, h)
        catch err
            err isa ImplicitEMConvergenceError || rethrow()
            err
        end
        @test failure.reason === :initial_domain
        @test failure.cause.ex.reason === (charge ? :charge_range : :current_range)
        @test !st.busy && failure.residual_evaluations == 1
        @test failure.linear_iterations == failure.newton_iterations == 0
        @test isempty(differences(saved_state(st, ps), before))
        fill!(ps[1].v[1], zero(T))
        step!(st, ps, one(T))
        @test st.step[] == 1 && iszero(st.last_report.energy_change)
    end

    # The first probe increases the midpoint speed by sqrt(eps)/2.
    # Halving it makes the current representable again.
    ps = [ParticleSet{1,T}(1; q, m = 1) for q in (1, -1)]
    for p in ps
        p.x[1][1] = T(0.25)
        p.weight[1] = floatmax(T) * (1 - 3sqrt(eps(T)) / 8)
    end
    ps[1].v[1][1] = one(T)
    st = ImplicitEMPICStepper(
        FourierGrid((1,), (one(T),)),
        CIC(),
        ps;
        mobile = [true, false],
        max_jv_shrink = 1,
    )
    init!(st, ps)
    H._implicit_em_stage!(st, ps, 2floatmin(T))
    H._implicit_em_ready_constraints!(st)
    w = st.work
    H._implicit_pic_residual!(w.residual, st, w.z)
    A = H._ImplicitHybridJacobian(st)
    fill!(A.scale, one(T))
    direction = zero(w.z)
    direction[1] = one(T)
    H._implicit_pic_jv!(w.action, A, direction)
    @test w.residual_evaluations == 3
    @test w.probe[1] == 1 + sqrt(eps(T)) / 2
    @test all(isfinite, w.action)
end

@testset "A rejected finite probe or line trial reports its actual residuals" begin
    for (reason, h, options) in (
        (:linear_residual, 40STEP, (; max_linear = 1)),
        (:backtrack_limit, 4STEP, (; max_backtrack = 0)),
    )
        st, species = plasma(; options...)
        failure = try
            step!(st, species, h)
        catch err
            err isa ImplicitEMConvergenceError || rethrow()
            err
        end
        @test failure.reason == reason
        @test failure.backtracks == 0
        w = st.work
        out, z =
            reason == :linear_residual ? (w.probe_residual, w.probe) : (w.trial_residual, w.trial)
        @test failure.residuals == H._implicit_em_residual!(out, st, z)
        @test all(isfinite, failure.residuals)
    end
end

@testset "Fields and charges may miss the constraints by a relative tolerance" begin
    st, species = plasma(; constraint_rtol = 1e-3)
    diagnose() = implicit_em_diagnostics(st, species)
    # The largest change of the divergence by a unit change of Ex or Bx in one node.
    slope = maximum(abs, DERIVATIVES[1][:, 1])
    scales = (gauss = 5 / 2 / VOLUME, magnetic_divergence = max(1, 3 / 4 / SPACING[1]))
    for (F, name) in ((st.fields.E[1], :gauss), (st.fields.B[1], :magnetic_divergence))
        unit = 1e-3 * scales[name] / slope
        F[1] += 0.99 * unit
        @test diagnose()[name] ≈ 0.99e-3
        F[1] += 0.02 * unit
        check_inputs("constraint_tolerance" => diagnose)
        F[1] -= 1.01 * unit
    end
    foreach(rho -> rho[1] += 0.99e-3 * scales.gauss, (st.fields.rho_n, st.fields.rho_np1))
    @test diagnose().gauss <= 256eps()
    foreach(rho -> rho[1] += 0.02e-3 * scales.gauss, (st.fields.rho_n, st.fields.rho_np1))
    check_inputs("cached charge differs" => diagnose)

    # The same holds for the current in a file and the change of the charge.
    st, species = plasma(; constraint_rtol = 1e-3)
    step!(st, species, STEP)
    saved = H._checkpoint_state(st, species)
    validate() = H._validate_checkpoint_state(saved, st)
    unit = Float64(1e-3 * st.last_report.constraint_scales[1] / (STEP * slope))
    saved.fields.J[1][1] += 0.99 * unit
    @test validate() === nothing
    saved.fields.J[1][1] += 0.02 * unit
    check_inputs("constraint_tolerance" => validate)
    # A live call must still check continuity before advancing past the
    # interval, including when the endpoint charge has not changed.
    st.fields.J[1][1] += 0.99 * unit
    @test step!(st, species, 0.0) === st
    st.fields.J[1][1] += 0.02 * unit
    damaged = contents(st.fields, species, st.time[], st.step[], st.last_report)
    @test_throws "constraint_tolerance" diagnose()
    @test_throws "constraint_tolerance" step!(st, species, 0.0)
    @test_throws "constraint_tolerance" step!(st, species, STEP)
    @test contents(st.fields, species, st.time[], st.step[], st.last_report) == damaged

    # A saved density halfway between vacuum and div E differs by just
    # 0.75 tolerance units from each. The actual Gauss error is 1.5.
    empty = (; numbers = [0, 0, 0], electric = 0, magnetic = 0)
    vacuum, particles = plasma(; empty..., constraint_rtol = 1e-3)
    record = H._checkpoint_state(vacuum, particles)
    k = 2pi / LENGTHS[1]
    for i = 1:CELLS[1]
        angle = 2pi * (i - 1) / CELLS[1]
        record.fields.E[1][i, :] .= 1.5e-3 * sin(angle) / k
        record.fields.rho_n[i, :] .= 0.75e-3 * cos(angle)
    end
    copyto!(record.fields.rho_np1, record.fields.rho_n)
    @test_throws "constraint_tolerance" H._validate_checkpoint_state(record, vacuum)
    record.fields.E[1] ./= 2
    @test H._validate_checkpoint_state(record, vacuum) === nothing
end

@testset "A shrinking magnetic field must still pass its own divergence gate" begin
    tol = 1e-3
    st, species = plasma(;
        numbers = [0, 0, 0],
        electric = 0,
        magnetic = 0,
        ready = false,
        constraint_rtol = tol,
    )
    fill!(st.fields.B[3], 8)
    init!(st, species)
    step!(st, species, STEP)
    before = contents(st.fields, species, st.time[], st.step[], st.last_report)
    # Manufacture a trial with div B = 2tol. The opening and closing
    # scales are both 16 until the uniform transverse field is removed.
    trial = st.work.endpoint.B
    trial[1][1] = 2tol / maximum(abs, DERIVATIVES[1][:, 1])
    report() = H._implicit_em_report(st, STEP, 1)
    @test report().magnetic_divergence ≈ 2tol / 16
    fill!(trial[3], 0)
    @test_throws "constraint_tolerance" report()
    @test contents(st.fields, species, st.time[], st.step[], st.last_report) == before
    @test step!(st, species, STEP) === st
end

@testset "Subunit magnetic amplitude can fix a nonzero opening energy" begin
    species = ParticleSet{1,Float64}[]
    st = ImplicitEMPICStepper(FourierGrid((5,), (2.5,)), CIC(), species)
    fill!(st.fields.B[3], 3 / 4)
    init!(st, species)
    step!(st, species, 1 / 8)
    @test st.last_report.scales[3] == 1
    @test st.last_report.constraint_scales[2] == 3 // 2
    fill!(st.fields.B[3], 0)
    @test_throws "opening field energy" implicit_em_diagnostics(st)
    fill!(st.fields.B[3], 3 / 4)
    @test step!(st, species, 0) === st
end

@testset "Gauss uses the closing electric field and the original charge floor" begin
    # A deliberately wide tolerance makes div E, rather than the charge
    # floor, set the opening scale for this neutral pair on two nodes.
    st, species = plasma(;
        numbers = [1, 0, 1],
        speed = 0,
        electric = 0,
        magnetic = 0,
        ready = false,
        constraint_rtol = 0.75,
    )
    for (ps, x) in ((species[1], 0.0), (species[3], SPACING[1]))
        ps.x[1][1], ps.x[2][1] = x, 0
    end
    init!(st, species)
    foreach(a -> a .*= 3, st.fields.E)
    step!(st, species, 0.0)
    w = st.work
    @test Float64(w.charge_scale) ≈ 2.25
    # With div E = -3ρ/4 the defect is 1.3125. Dividing by 2.25 passes,
    # but dividing by the physical charge floor 1.5 must reject.
    foreach(a -> a .*= -0.25, w.endpoint.E)
    defects = H._implicit_em_field_defects!(st, w.endpoint, 0.0)
    @test Float64(defects[2]) ≈ 1.3125
    @test_throws "constraint_tolerance" H._implicit_em_endpoint_gate(st, defects)
    @test step!(st, species, 0.0) === st
end

@testset "Invalid arguments and damaged models are refused" begin
    _, species = plasma()
    function model(; cells = CELLS, list = species, mobile = [true, true, false], options...)
        return ImplicitEMPICStepper(FourierGrid(cells, LENGTHS), CIC(), list; mobile, options...)
    end
    check_inputs(
        "odd spatial grid lengths" => () -> model(; cells = (4, 3)),
        "ordinary typed Vector" => () -> model(; list = Any[species...]),
        "one Boolean per species" => () -> model(; mobile = [true]),
        "implicit EM c must be finite and positive" => () -> model(; c = 0),
        "rtol < 1 and a positive tolerance" => () -> model(; nonlinear_rtol = 1),
        "rtol < 1 and a positive tolerance" =>
            () -> model(; nonlinear_rtol = 0, nonlinear_atol = 0),
        "tolerances must survive conversion" => () -> model(; nonlinear_atol = big"1e-400"),
        "max_newton" => () -> model(; max_newton = -1),
        "max_linear" => () -> model(; max_linear = 0),
        "memory" => () -> model(; memory = 0),
        "max_backtrack" => () -> model(; max_backtrack = -1),
        "max_jv_shrink" => () -> model(; max_jv_shrink = -1),
        "define a positive gate" => () -> model(; constraint_rtol = 0),
        "define a positive gate" => () -> model(; constraint_rtol = 1),
    )
    @test model(; constraint_rtol = 0, constraint_atol = 1e-9).constraint_tolerances == (0, 1e-9)
    built = plasma()
    without_subnormals() do
        check_inputs(
            "gradual underflow" => model,
            "gradual underflow" => () -> step!(built..., STEP),
        )
    end

    # The action follows a change of the model or of its particles.
    function after(change!, action! = (st, s) -> step!(st, s, STEP); options...)
        return function ()
            run = plasma(; options...)
            change!(run...)
            return action!(run...)
        end
    end
    after_step(change!) = after((st, s) -> (step!(st, s, STEP); change!(st, s)))
    drop!(p) = foreach(pop!, (p.x..., p.v..., p.weight, p.id, p.tag))
    small = H._ImplicitEMFields(FourierGrid((3, 3), LENGTHS))
    check_inputs(
        "initial E/B must be finite" => after((st, _) -> st.fields.B[1][1] = NaN, init!),
        "outside admitted constraint_tolerance" => after((st, _) -> st.fields.B[1][1] += 1, init!),
        "weights must be finite and nonnegative" => after((_, s) -> s[1].weight[1] = -1, init!),
        "total charge zero" => after((_, s) -> s[1].weight[1] = 1, init!),
        "nonzero dt must survive" => after(tuple, (st, s) -> step!(st, s, big"1e-400")),
        "ordered ordinary population" => after(tuple, (st, s) -> step!(st, s[1:2], STEP)),
        "identity/order/storage changed" => after((_, s) -> s[1] = deepcopy(s[1])),
        "configuration binding changed" => after((st, _) -> st.work.mobile[1] = false),
        "charge/mass changed" => after((_, s) -> s[1].m = 1),
        "count changed" => after((_, s) -> drop!(s[1])),
        "must use one-based axes" => after((_, s) -> pop!(s[1].weight)),
        "weight/provenance binding changed" => after((_, s) -> s[1].id[1] = 9),
        "charge-only population positions" => after((_, s) -> s[3].x[1][1] = 1),
        "require zero velocities" => after((_, s) -> s[3].v[1][1] = 1),
        "velocity component 1 must be finite" => after((_, s) -> s[1].v[1][1] = NaN),
        "lie in the periodic domain" => after((_, s) -> s[1].x[1][1] = 3),
        "cached charge differs" => after((_, s) -> s[1].x[1][1] = 1),
        "fields must be finite" => after((st, _) -> st.fields.E[1][1] = NaN),
        "zero current and equal charge" => after((st, _) -> st.fields.J[1][1] = 1),
        "clock/history types or values" => after((st, _) -> st.time[] = NaN),
        "zero clock/history and no report" => after((st, _) -> st.time[] = 1),
        "last dt <= time" => after_step((st, _) -> st.last_dt[] = 1),
        "completed clock/history" => after_step((st, _) -> st.last_report = nothing),
        # Each private array has a fixed size and its own memory.
        "binding/cache row count" => after((st, _) -> pop!(st._population_counts)),
        "field dimensions" => after((st, _) -> st.work.old = small),
        "grid work dimensions" => after((st, _) -> st.work.density = zeros(3, 3)),
        "Fourier metadata dimensions" => after((st, _) -> pop!(st.g.kvec[1])),
        "private species count" => after((st, _) -> pop!(st.work.old_species)),
        "nonlinear/gather dimensions" => after((st, _) -> pop!(st.work.rhs)),
        "GMRES workspace dimensions" => after((st, _) -> pop!(st.work.solver.c)),
        "GMRES dimensions" => after((st, _) -> pop!(st.work.solver.x)),
        "roles must be independent" => after((st, _) -> st.work.rhs = st.work.action),
        "roles must be independent" => after((st, _) -> st.work.rhs = st.work.solver.p),
        "alias Fourier metadata" => after((st, _) -> st.work.current_work = st.g.kvec[1]),
        "clock references" =>
            after(tuple, (st, s) -> step!(replaced(st; last_dt = st.time), s, STEP)),
    )

    # Every function needs a model that no other call uses, and most need an initialized one.
    started = (
        (st, s) -> step!(st, s, STEP),
        implicit_em_diagnostics,
        (st, s) -> save_checkpoint("unused", st, s),
        (st, s) -> archive_run("unused", st, s),
    )
    others = (
        init!,
        (st, s) -> load_checkpoint!(st, s, "unused"),
        (st, s) -> load_archive!(st, s, "unused"),
    )
    for action! in started
        check_inputs("initialize implicit EM" => after(tuple, action!; ready = false))
    end
    for action! in (started..., others...)
        check_inputs("nonreentrant" => after((st, _) -> st.busy = true, action!))
    end
end

@testset "A cold neutral plasma has no self-acceleration" begin
    for T in (Float32, Float64), coupled in (false, true)
        g = FourierGrid((3,), (T(3),))
        function cold()
            large = ldexp(one(T), precision(T))
            e = ParticleSet{1,T}(3; q = -1, m = 1)
            i = ParticleSet{1,T}(3; q = 1, m = 1)
            probe = ParticleSet{1,T}(1; q = 1, m = 1)
            e.id .= 1:3
            i.id .= 4:6
            probe.id .= 7
            e.weight .= T[large, 1, 1]
            i.weight .= reverse(e.weight)
            probe.weight .= 0
            species = [e, i, probe]
            for ps in species
                foreach(a -> fill!(a, zero(T)), (ps.x..., ps.v...))
            end
            probe.x[1][1] = one(T)
            mobile = [false, false, true]
            if coupled
                st = ImplicitEMPICStepper(g, CIC(), species; c = 1, mobile)
                return init!(st, species), species
            end
            return init_empic!(EMPIC(g, species; c = 1, mobile), species), species
        end
        function stationary(st, species)
            fields = coupled ? st.fields : st
            @test iszero(fields.rho_np1)
            @test all(iszero, fields.E) && all(iszero, fields.B)
            @test only(only(species[3].x)) == 1
            @test all(iszero, species[3].v)
        end
        advance!(st, species) =
            coupled ? step!(st, species, T(1 / 32)) : step_empic!(st, species, T(1 / 32))
        run = cold()
        stationary(run...)
        advance!(run...)
        stationary(run...)
        mktempdir() do dir
            path = joinpath(dir, "cold")
            save_checkpoint(path, run...)
            restored = cold()
            load_checkpoint!(restored..., path)
            stationary(restored...)
            advance!(restored...)
            stationary(restored...)
        end
    end
end

@testset "Half and full periodic flights round independently" begin
    for T in (Float32, Float64)
        tiny, huge = nextfloat(zero(T)), floatmax(T)
        inputs = (
            (77 / 256, 5, turn_interval(T), 5),
            (77 / 256, -5, turn_interval(T), 5),
            (0.31, nextfloat(one(T)), turn_interval(T), 1.1),
            (1 / 2, eps(T) / 2, 1, 1),
            (prevfloat(one(T)), eps(T) / 4, 2, 1),
            (0, -eps(T) / 8, 1, 1),
            (tiny, 0.7, 12, 1.125),
            (0.25, huge, huge, 1.125),
            (0, -huge, huge, 3tiny),
            (tiny, tiny, 2floatmin(T), 1),
        )
        for input in inputs
            x, v, h, L = T.(input)
            # Enough bits for every dyadic remainder of two Float64 factors.
            expected = map((2, 1)) do divisor
                Q = Rational{BigInt}
                y = mod(Q(x) + Q(v) * Q(h) / divisor, Q(L))
                result = T(BigFloat(y; precision = 4608))
                result == L ? zero(T) : result
            end
            @test H._implicit_em_reduced_orbit(x, v, h, L) === expected
        end
    end
end

@testset "Periodic endpoint and current keep the subcell phase in $T" for T in (Float32, Float64)
    n = 5
    g = FourierGrid((n, n, n), (T(n), T(n), T(n)))
    ps = turn_pairs(T, n)
    st = ImplicitEMPICStepper(g, CIC(), ps; reduce_turns = true)
    init!(st, ps)
    step!(st, ps, turn_interval(T))
    check_turn_positions(st, n, 1)
    j = st.fields.Jraw
    @test all(i -> j[1][i] == turn_current(T, n, Tuple(i) .- 1), CartesianIndices(j[1]))
    @test all(iszero, j[2]) && all(iszero, j[3])
end

@testset "A moving cold plasma completes 65536 periods in $T" for T in (Float32, Float64)
    # Unit density of each sign, q = ±1, mass h², Ey(0) = h, and B = 0.
    # The uniform mode has ω²h² = 2. Its midpoint rotation gives Ey/h = 1/3,
    # vy = 2q/3 and Jy = 2/3. All five pairs return to their starting x.
    h = T(5 * 65536)
    g = FourierGrid((5,), (T(5),))
    x0 = T.(0:4) .+ 16eps(T)
    ps = [ParticleSet{1,T}(5; q, m = h^2) for q in (-1, 1)]
    for p in ps
        p.x[1] .= x0
        p.weight .= 1
        p.v[1] .= 1
    end
    tol = max(T(1e-11), 128eps(T))
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        c = 2,
        reduce_turns = true,
        nonlinear_atol = tol,
        nonlinear_rtol = 0,
    )
    fill!(st.fields.E[2], h)
    init!(st, ps)
    step!(st, ps, h)
    r = st.last_report
    @test r.newton_iterations > 0
    @test all(p -> p.x[1] == x0, ps)
    @test all(p -> maximum(abs, p.v[2] .- 2p.q / 3) <= 4tol, ps)
    @test maximum(abs, st.fields.E[2] ./ h .- 1 / 3) <= 4tol
    @test maximum(abs, st.fields.J[2] .- 2 / 3) <= 4tol
    # Each normalized work equals the kinetic gain of ten particles.
    for gain in (r.delta_kinetic, -r.delta_field, r.particle_work, r.raw_work, r.current_work)
        @test abs(Float64(gain) / h^2 - 20 / 9) <= 32tol
    end
end

function turn_run(reduce_turns, fixed; component_forcing = false)
    T = Float32
    g = FourierGrid((5,), (T(5),))
    ps = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
    for p in ps
        p.x[1][1] = 77 / 256
        p.weight[1] = 1
        p.v[1][1] = 5
    end
    fixed && push!(ps, ParticleSet{1,T}(1; q = 0, m = 1))
    mobile = fixed ? [true, true, false] : [true, true]
    st = ImplicitEMPICStepper(g, CIC(), ps; mobile, reduce_turns, component_forcing)
    return init!(st, ps), ps
end

@testset "Raw and archive restarts retain the periodic policy and signed work" begin
    @test_throws "must be Boolean" turn_run(1, false)
    h = turn_interval(Float32)
    for reduced in (false, true), fixed in (false, true)
        build() = turn_run(reduced, fixed)
        advance!(st, ps) = step!(st, ps, h)
        check_restart(build, advance!)
        st, ps = build()
        advance!(st, ps)
        # The legacy arithmetic rounds the lift before the remainder.
        legacy = mod(Float32(77 / 256) + 5h, 5.0f0)
        target = Float32(77 / 256 + 5 / 8)
        @test legacy != target
        @test ps[1].x[1][1] == (reduced ? target : legacy)
        @test H._checkpoint_state(st, ps).schema == 1 + fixed + 2reduced
        mktempdir() do dir
            file, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(file, st, ps)
            archive_run(archive, st, ps; rng_seed = 1)
            other = turn_run(!reduced, fixed)
            for (load!, path) in ((load_checkpoint!, file), (load_archive!, archive))
                check_rejected(() -> load!(other..., path), "family/schema/phase", other...)
            end
        end
    end
    # After a complete step an admitted longitudinal B fails the final
    # Faraday gate. Retain every prior marker, current, clock and work term.
    st, ps = turn_run(true, true)
    step!(st, ps, h)
    st.fields.B[1] .= 72eps(Float32) .* cospi.(2 .* (0:4) ./ 5)
    check_rejected(() -> step!(st, ps, h), "final_residual", st, ps)
    fill!(st.fields.B[1], 0)
    step!(st, ps, h)
    @test st.step[] == 2
    # A nonrepresentable lift can have a perfectly finite periodic image.
    for reduced in (false, true)
        st, ps = turn_run(reduced, false)
        if reduced
            step!(st, ps, floatmax(Float32))
            @test ps[1].x[1][1] == Float32(77 / 256)
        else
            check_rejected(() -> step!(st, ps, floatmax(Float32)), "lift_range", st, ps)
        end
    end
end

@testset "Many identical markers cannot mask the field residual" begin
    # The current in one cell is independent of the number of markers
    # representing each charge. The plasma has omega^2 h^2 = 2.
    for T in (Float32, Float64), reduced in (false, true), copies in (16, 64)
        h = T(5 * 65536)
        tol = max(T(1e-11), 128eps(T))
        x = T[mod(i, 5) + 1 / 4 for i = 0:(5copies-1)]
        ps = [ParticleSet{1,T}(length(x); q, m = h^2) for q in (-1, 1)]
        for p in ps
            p.x[1] .= x
            p.weight .= T(1 / copies)
            p.v[1] .= one(T)
        end
        st = ImplicitEMPICStepper(
            FourierGrid((5,), (T(5),)),
            CIC(),
            ps;
            c = 2,
            reduce_turns = reduced,
            component_forcing = true,
            nonlinear_atol = tol,
            nonlinear_rtol = 0,
        )
        fill!(st.fields.E[2], h)
        init!(st, ps)
        step!(st, ps, h)
        r = st.last_report
        @test r.newton_iterations > 0
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
              r.tolerance ==
              tol
        @test all(p -> p.x[1] == x, ps)
        @test all(p -> maximum(abs, p.v[2] .- 2p.q / 3) <= 4tol, ps)
        @test maximum(abs, st.fields.E[2] ./ h .- 1 / 3) <= 4tol
        @test maximum(abs, st.fields.J[2] .- 2 / 3) <= 4tol
        for gain in (r.delta_kinetic, -r.delta_field, r.particle_work, r.raw_work, r.current_work)
            @test abs(Float64(gain) / h^2 - 20 / 9) <= 32tol
        end
    end
end

@testset "Component forcing is part of the spectral restart policy" begin
    @test_throws "component_forcing must be Boolean" turn_run(false, false; component_forcing = 1)
    for reduced in (false, true), fixed in (false, true)
        build() = turn_run(reduced, fixed; component_forcing = true)
        advance!(st, ps) = step!(st, ps, 1 / 8)
        check_restart(build, advance!)
        model = build()
        advance!(model...)
        @test H._checkpoint_state(model...).schema == 5 + fixed + 2reduced
        mktempdir() do dir
            file, archive = joinpath(dir, "raw"), joinpath(dir, "arc")
            save_checkpoint(file, model...)
            archive_run(archive, model...; rng_seed = 44)
            old = turn_run(reduced, fixed)
            for (load!, path) in ((load_checkpoint!, file), (load_archive!, archive))
                check_rejected(() -> load!(old..., path), "family/schema/phase", old...)
            end
        end
    end
end

@testset "Separated Maxwell scales in $T" for T in (Float32, Float64)
    n = (3, 5, 5)
    grid = FourierGrid(n, T.(n))
    build(ps; kwargs...) = ImplicitEMPICStepper(grid, CIC(), ps; kwargs...)
    check_vacuum_scales(T, build, true)
end
