include("complete.jl")
function make_oscillator(T; forcing = false, shift = false)
    ps = [ParticleSet{1,T}(5; q = q, m = 1) for q in (1, -1)]
    for (s, p) in enumerate(ps)
        p.x[1] .= (0, 1, 2, 3, 4)
        shift && (p.x[1] .+= T(0.25))
        p.weight .= one(T)
        s == 2 && (p.v[2] .= T(1 / 8))
    end
    st = ImplicitEMPICStepper(
        FourierGrid((5,), (T(5),)),
        CIC(),
        ps;
        c = 2,
        mobile = [false, true],
        reduce_turns = true,
        component_forcing = forcing,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
    )
    init!(st, ps)
    return st, ps
end
function analytic(T, steps; forcing = false, shift = false)
    h = T(1 / steps)
    st, ps = make_oscillator(T; forcing, shift)
    for i = 1:steps
        step!(st, ps, h)
        @assert iszero(st.last_report.defects[3]) || abs(st.last_report.defects[3]) < eps(T)
        @assert st.last_report.energy_change == sum(st.last_report.defects)
    end
    E = 8 .* Float64.(st.fields.E[2])
    V = 8 .* Float64.(ps[2].v[2])
    phi = 2steps * atan(0.5 / steps)
    err(t) = max(maximum(abs, E .- sin(t)), maximum(abs, V .- cos(t)))
    @test err(phi) < 512eps(T) * steps
    return err(1.0), err(phi)
end
@testset "Cold transverse plasma, fixed mesh" begin
    for typ in (Float32, Float64), forcing in (false, true)
        result = [analytic(typ, n; forcing, shift = forcing) for n in (4, 8, 16)]
        order = log2.(first.(result)[1:2] ./ first.(result)[2:3])
        @show typ forcing result order
        @test all(x -> 1.8 <= x <= 2.2, order)
    end
end
@testset "Persistent workspace reuse on repeated beam replays" begin
    st, ps, dt, h = buildwider(keys1[3175])
    step!(st, ps, dt)
    mktempdir() do d
        file = joinpath(d, "state.chk")
        save_checkpoint(file, st, ps)
        step!(st, ps, h)
        expected = state(st, ps)
        w = st.work
        cache = w.longitudinal
        buffers = (
            w.z,
            w.probe,
            w.rhs,
            w.solver.x,
            w.solver.p,
            w.solver.w,
            w.solver.update,
            w.solver.V...,
            cache.modes,
        )
        bytes = zeros(Int, 32)
        for i in eachindex(bytes)
            load_checkpoint!(st, ps, file)
            bytes[i] = @allocated step!(st, ps, h)
            @test isempty(differences(expected, state(st, ps)))
            @test w.longitudinal === cache
            @test all(
                t -> t[1] === t[2],
                zip(
                    buffers,
                    (
                        w.z,
                        w.probe,
                        w.rhs,
                        w.solver.x,
                        w.solver.p,
                        w.solver.w,
                        w.solver.update,
                        w.solver.V...,
                        cache.modes,
                    ),
                ),
            )
        end
        @show extrema(bytes) bytes[end]
    end
end
