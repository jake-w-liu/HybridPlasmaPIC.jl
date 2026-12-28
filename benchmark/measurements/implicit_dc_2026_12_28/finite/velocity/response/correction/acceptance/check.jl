using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function vacuum(T)
    g = FourierGrid((3,), (T(3),))
    st = ImplicitEMPICStepper(g, CIC(), ParticleSet{1,T}[]; c = 1)
    h = T(2)^(T === Float32 ? 80 : 560)
    scale = T(2)^(T === Float32 ? 16 : 32)
    st.work.h = h
    st.work.magnetic_scale = scale
    inverse = H._implicit_pic_right_preconditioner(st)
    n = 3
    t = Q(h) * Q(st.g.kvec[1][2]) / 2
    factor = 1 / (1 + t^2)
    for d in (2, 5)
        src = zeros(T, 6n)
        src[n*(d-1)+1:n*d] .= T[0, h, -h]
        sol = mul!(similar(src), inverse, src)
        target = T.(factor .* Q.(src[n*(d-1)+1:n*d]))
        measured = sol[n*(d-1)+1:n*d]
        err = maximum(abs, measured - target) / maximum(abs, target)
        @test err <= 4eps(T)
    end
end
function armijotrial(T, g, n, m, w)
    species = [ParticleSet{1,T}(3n; q, m) for q in (1, -1)]
    for p in species
        p.x[1] .= repeat(T[0, 1, 2], n)
        fill!(p.weight, w)
    end
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        species;
        mobile = [true, false],
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_newton = 1,
        max_backtrack = 0,
        max_linear = 2,
    )
    fill!(st.fields.E[2], one(T))
    init!(st, species)
    err = try
        step!(st, species, one(T))
        return 0
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        e
    end
    r = st.work.initial_residual
    next = maximum(err.residuals)
    if Q(next) > 3Q(r) / 4 && next == T(3Q(r) / 4)
        @test err.reason === :backtrack_limit &&
              err.newton_iterations == 0 &&
              err.linear_iterations == 1 &&
              err.residual_evaluations == 4 &&
              err.backtracks == 0 &&
              st.step[] == 0 &&
              !st.busy
        return 2
    end
    return sign(Q(next) - 3Q(r) / 4)
end

function vac_cross(T)
    g = FourierGrid((3,), (T(3),))
    st = ImplicitEMPICStepper(g, CIC(), ParticleSet{1,T}[]; c = 1)
    h = T(2)^-(T === Float32 ? 85 : 550)
    strength = T(2)^-(T === Float32 ? 70 : 540)
    scale = T(2)^(T === Float32 ? 120 : 1000)
    st.work.h = h
    n = 3
    t = Q(h) * Q(st.g.kvec[1][2]) / 2
    factor = t * Q(scale) / (1 + t^2)
    for d in (2, 5)
        st.work.magnetic_scale = d == 5 ? scale : one(T)
        st.work.electric_scale = d == 2 ? scale : one(T)
        inverse = H._implicit_pic_right_preconditioner(st)
        src = zeros(T, 6n)
        src[n*(d-1)+1:n*d] .= T[0, strength, -strength]
        sol = mul!(similar(src), inverse, src)
        target = T.(factor .* Q(strength) / sqrt(big(3)) .* (d == 2 ? [-2, 1, 1] : [2, -1, -1]))
        o = (d == 2 ? 6 : 3)
        measured = sol[n*(o-1)+1:n*o]
        err = maximum(abs, measured - target) / maximum(abs, target)
        @test err <= 4eps(T)
    end
end

@testset "Upper roundoff ties and restored vacuum blocks" begin
    for T in (Float32, Float64)
        g = FourierGrid((3,), (T(3),))
        m = nextfloat(one(T), 3)
        w = T === Float32 ? 0.0972895f0 : 0.09730025040435539
        @test armijotrial(T, g, 16, m, w) == 2
        vacuum(T)
        vac_cross(T)
    end
end

function stream(T, budget)
    mass = T(2)^(precision(T) - 9)
    ps = [ParticleSet{1,T}(3; q, m = mass) for q in (1, -1)]
    ps[1].v[2] .= 1
    for p in ps
        p.x[1] .= (0, 1, 2)
        p.weight .= 1
    end
    st = ImplicitEMPICStepper(
        FourierGrid((3,), (T(3),)),
        CIC(),
        ps;
        c = 2,
        mobile = [true, false],
        reduce_turns = true,
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
        max_jv_shrink = 0,
        max_linear = budget,
    )
    st.fields.E[2] .= T(3 / 64)
    init!(st, ps)
    return st, ps
end
function check_state(T, budget)
    st, ps = stream(T, budget)
    h = T(1 / 8)
    step!(st, ps, h)
    r = st.last_report
    @test 1 <= r.linear_iterations <= budget * r.newton_iterations
    @test r.residual_evaluations == 2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    q0 = Q(3 / 64)
    energy = Q(ps[1].m) * sum(x -> Q(x)^2 - 1, ps[1].v[2]) / 2
    ef = Q.(st.fields.E[2])
    grid = sum(x -> x^2 - q0^2, ef) / 2
    mid = Q.(T.((ef .+ q0) ./ 2))
    pwork = Q(h) * sum((1 .+ Q.(ps[1].v[2])) .* mid) / 2
    raw = Q(h) * sum(Q.(st.fields.Jraw[2]) .* mid)
    curr = Q(h) * sum(Q.(st.fields.J[2]) .* mid)
    @test (r.delta_kinetic, r.delta_field, r.particle_work, r.raw_work, r.current_work) ==
          (energy, grid, pwork, raw, curr)
    @test r.energy_change == energy + grid == sum(r.defects)
    @test r.momentum_change[2] == Q(ps[1].m) * sum(x -> Q(x) - 1, ps[1].v[2])
    @test step!(st, ps, zero(T)) === st
    @test r === st.last_report
    @test !st.busy
    @show T budget r.linear_iterations r.newton_iterations r.residual_evaluations Float64(energy) Float64(
        pwork,
    )
    if budget == 200
        @test all(==(prevfloat(one(T))), ps[1].v[2])
        @test r.delta_kinetic < 0 && r.particle_work < 0
        mktempdir() do d
            f = joinpath(d, "save")
            save_checkpoint(f, st, ps)
            state, particles = stream(T, budget)
            load_checkpoint!(state, particles, f)
            @test state.last_report.defects == r.defects
            @test state.fields.J == st.fields.J
            @test particles[1].v == ps[1].v
            step!(state, particles, h / 2)
            step!(st, ps, h / 2)
            @test state.fields.E == st.fields.E && state.fields.B == st.fields.B
            @test state.fields.J == st.fields.J && state.fields.Jraw == st.fields.Jraw
            @test particles[1].x == ps[1].x && particles[1].v == ps[1].v
            @test state.last_report.defects == st.last_report.defects
            @test state.last_report.residual_evaluations == st.last_report.residual_evaluations
        end
    end
end
function resource(T)
    state, ps = stream(T, 200)
    function repeat_step()
        fill!(state.fields.E[2], T(3 / 64))
        fill!(ps[1].v[2], one(T))
        init!(state, ps)
        return @timed step!(state, ps, T(1 / 8))
    end
    repeat_step()
    warm = Base.summarysize(state.work)
    size = Int[]
    time = Float64[]
    for _ = 1:32
        a = repeat_step()
        push!(size, a.bytes)
        push!(time, a.time)
    end
    after = Base.summarysize(state.work)
    @show T warm after extrema(size) sort(time)[16] Sys.maxrss()
    @test warm == after
end
function wave(T)
    n = 7
    g = FourierGrid((n,), (T(n),))
    ps = ParticleSet{1,T}[]
    c = T(2)
    a = T(1 / 8)
    h = T(1 / 4)
    k = 2pi / n
    x = collect(0:n-1)
    st = ImplicitEMPICStepper(g, CIC(), ps; c, nonlinear_atol = 64eps(T), nonlinear_rtol = 0)
    st.fields.E[2] .= a .* cos.(k .* x)
    init!(st, ps)
    for t = 1:4
        step!(st, ps, h)
        angle = t * 2atan(Float64(h) * c * k / 2)
        ex = a * cos(angle) .* cos.(k .* x)
        bz = a * sin(angle) .* sin.(k .* x) ./ c
        @test maximum(abs, st.fields.E[2] .- ex) < 4096eps(T) * a
        @test maximum(abs, st.fields.B[3] .- bz) < 4096eps(T) * a
        @test all(iszero, st.fields.J) && all(iszero, st.fields.Jraw)
        @test implicit_em_diagnostics(st).last_report.continuity == 0
    end
end
@testset "Independent work, controls, restart and vacuum phases" begin
    for T in (Float32, Float64)
        for budget in (1, 2, 3, 4, 200)
            check_state(T, budget)
        end
        resource(T)
        wave(T)
    end
end
@testset "Represented continuity and divergences against direct rational maxima" begin
    for T in (Float32, Float64)
        normalmax = exponent(floatmax(T))
        submin = exponent(nextfloat(zero(T)))
        width = normalmax - submin + 1
        value(i) = ldexp(T(iseven(i) ? 1.0625 : -1.03125), mod(i * 967 + 123, width) + submin)
        for k = 1:128
            h = abs(value(37k))
            rho0 = T[value(79k + 3j) for j = 1:21]
            rho1 = T[value(23k + 5j) for j = 1:21]
            rate = T[value(53k + 11j) for j = 1:21]
            rho1[2] = nextfloat(rho0[2])
            rho1[4] = rho0[4]
            rho1[6] = -rho0[6]
            divE = reverse(rate)
            divB = reverse(rho0)
            f = (rho_np1 = rho1,)
            w = (divergence = (divE, divB, rate),)
            got = H._implicit_em_constraint_defects(w, f, rho0, h, true)
            want = (
                maximum(abs, Q.(rho1) .- Q.(rho0) .+ Q(h) .* Q.(rate)),
                maximum(abs, Q.(divE) .- Q.(rho1)),
                maximum(abs, Q.(divB)),
            )
            @test got == want
        end
    end
end
