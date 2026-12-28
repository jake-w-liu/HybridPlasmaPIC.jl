using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function survey(T, n)
    D = length(n)
    g = FourierGrid(n, T.(n))
    for d = 1:D
        active = mod1(d + 1, D)
        N = n[d]
        shape = ntuple(_ -> zeros(T, n), 3)
        for I in CartesianIndices(n)
            shape[d][I] = I[d] == 2 ? T((1, 0, -1)[mod1(I[active], 3)]) : zero(T)
        end
        want = deepcopy(shape)
        H._implicit_em_project!(want, nothing, g)
        for large in (T(2)^(precision(T) + 5), T(2)^(T == Float32 ? 100 : 900))
            source = deepcopy(shape)
            for I in CartesianIndices(n)
                source[d][I] += I[d] == 1 ? large : I[d] == 3 ? -large : zero(T)
            end
            raw = deepcopy(source)
            H._implicit_em_project!(source, nothing, g)
            err = maximum(i -> maximum(abs, source[i] .- want[i]), 1:3)
            @test err <= 64eps(T)
            J = map(similar, raw)
            z = zeros(T, n)
            H._empic_correct_current!(
                J,
                raw,
                z,
                z,
                g,
                T(2N);
                projection = H._implicit_em_projection(raw, g),
            )
            @test maximum(i -> maximum(abs, J[i] .- want[i]), 1:3) <= 64eps(T)
            @test H._implicit_em_dc(raw) == map(a -> sum(Q, a), raw)
        end
    end
end
function work(T)
    n = (3, 3, 3)
    g = FourierGrid(n, T.(n))
    large = T(2)^(precision(T) + 5)
    ps = [ParticleSet{3,T}(prod(n); q, m = 4096large) for q in (1, -1)]
    seed = [(large, one(T), -large)[I[1]] for I in CartesianIndices(n)]
    for i in eachindex(seed)
        I = CartesianIndices(n)[i]
        for p in ps
            p.weight[i] = abs(seed[i])
            p.id[i] = i
            for d = 1:3
                p.x[d][i] = I[d] - 1
            end
        end
        ps[1].v[1][i] = sign(seed[i])
    end
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        ps;
        mobile = [true, false],
        c = 2,
        reduce_turns = true,
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
    )
    init!(st, ps)
    step!(st, ps, T(6))
    mid = copy(st.work.midpoint.E[1])
    d = implicit_em_diagnostics(st)
    r = d.last_report
    @test st.fields.Jraw[1] == seed
    @test r.particle_work == 6sum(i -> Q(seed[i]) * Q(mid[i]), eachindex(seed))
    @test r.raw_work == r.particle_work
    @test r.current_work == 6sum(i -> Q(st.fields.J[1][i]) * Q(mid[i]), eachindex(seed))
    @test r.delta_field == sum(x -> Q(x)^2, st.fields.E[1]) / 2
    @test r.delta_kinetic == 0
    @test r.delta_field + r.delta_kinetic == sum(r.defects)
    @test all(iszero, r.momentum_change)
    @test d.particle_charge == 0
    @test step!(st, ps, zero(T)) === st
    println(
        "work ",
        T,
        " ",
        Float64.((r.particle_work, r.raw_work, r.current_work, r.delta_field)),
        " residual ",
        r.electric_residual,
    )
end
function cost(T)
    n = (11, 11, 11)
    g = FourierGrid(n, T.(n))
    fields = ntuple(c -> T[sinpi((I[mod1(c + 1, 3)] - 1) / 11) for I in CartesianIndices(n)], 3)
    raw = deepcopy(fields)
    z = zeros(T, n)
    p = H._implicit_em_projection
    p(raw, g)
    @test H._implicit_em_dc(raw) == map(a -> sum(Q, a), raw)
    for _ = 1:4
        p(raw, g)
    end
    b = @allocated p(raw, g)
    t = @elapsed for _ = 1:128
        p(raw, g)
    end
    println("projection metadata ", T, " bytes ", b, " seconds ", t / 128)
end
@testset "independent projection and exact work" begin
    for T in (Float32, Float64)
        for n in ((3, 5), (5, 3), (3, 3, 3), (5, 5, 3), (7, 5, 9), (11, 7, 5))
            survey(T, n)
        end
        work(T)
        cost(T)
    end
end
