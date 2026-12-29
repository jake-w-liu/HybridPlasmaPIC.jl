using HybridPlasmaPIC, LinearAlgebra, FFTW, Random, SHA, Test
const d0 = joinpath(pwd(), "benchmark", "measurements", "implicit_dc_2026_12_28")
const T = Float32

const ar = 19:21
const ε = eps(T)
include(joinpath(d0, "beams/base.jl"))
@assert VERSION >= v"1.13" &&
        abspath(pathof(H)) == abspath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@show VERSION pathof(H) Base.active_project() Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
const cases = [
    (pow, k, kind, s, mid, h, ex, flip) for pow = 11:15 for k = 11:15 for
    kind in (:split, :slow, :splitbias) for s = 0:2 for mid in (0.5, 1, 2) for h in (6, 12) for
    ex in (4, 6) for flip in (false, true)
]
@assert length(cases) == 5400

function open_wide(k)
    p, g, kind, s, m, d, e, flip = cases[k]
    st, ps, h = varying(T, (3,), p, m, s, kind, d, false, g)
    if flip
        for p in ps
            p.v[1] .*= -1
        end
        init!(st, ps)
    end
    st, ps, h, ldexp(h, -e)
end
function assert_report(st, ps, h)
    r = st.last_report
    @assert !st.busy && r.dt == h
    @assert maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <=
            r.tolerance ==
            128eps(typeof(h))
    @assert maximum((r.continuity, r.gauss, r.magnetic_divergence)) <= 256eps(typeof(h))
    @assert r.energy_change == sum(r.defects) == r.delta_field + r.delta_kinetic
    @assert r.residual_evaluations == 2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
    @assert r.backtracks <= r.newton_iterations * st.controls.max_backtrack
    @assert r.newton_iterations <= st.controls.max_newton
    @assert H._implicit_pic_counters_valid(r, st.controls, 18)
    J = Q.(st.fields.J[1])
    Jr = Q.(st.fields.Jraw[1])
    e0 = Q.(st.work.old.E[1])
    e1 = Q.(st.fields.E[1])
    mid = Q.(st.work.midpoint.E[1])
    @assert Q(h) * dot(mid, J) == r.current_work && Q(h) * dot(mid, Jr) == r.raw_work
    @assert (sum(abs2, e1) - sum(abs2, e0)) / 2 == r.delta_field
    target = e0 .- Q(h) .* J
    d = maximum(e -> maximum(abs, Q.(e) .- target), (st.work.z[ar], st.fields.E[1]))
    @assert d <= Q(r.tolerance) * Q(r.scales[2])
    @assert typeof(h)(d / Q(r.scales[2])) == r.electric_residual
    K = wp = zero(Q)
    old = st.work.old_species
    for s = 2:3, j = 1:3
        p = ps[s]
        a, b = Q(old[s].v[1][j]), Q(p.v[1][j])
        K += Q(p.m) * Q(p.weight[j]) * (b - a) * (a + b) / 2
        wp += Q(h) * Q(p.q) * Q(p.weight[j]) * (a + b) / 2 * Q(st.work.Ep[1][3*(s-2)+j])
    end
    @assert K == r.delta_kinetic && wp == r.particle_work
end
function cmpref(ref, st, ps)
    r = st.last_report
    v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
    a = v1 .- ref.v0
    b = ref.v1 .- ref.v0
    return (
        Float64(ref.DK),
        Float64(r.delta_kinetic),
        Float64(r.particle_work),
        Float64(maximum(abs, v1 .- ref.v1) / eps(typeof(st.c))),
        Float64(maximum(abs, BigFloat.(st.fields.E[1]) .- ref.E1) / maximum(abs, ref.E1)),
        count(a .* b .< 0),
        count((a .== 0) .& (abs.(b) .> 2eps(typeof(st.c)))),
    )
end
function replay!(st, ps, h)
    before = state(st, ps)
    tag = advance(st, ps, h)
    if tag === :ok
        assert_report(st, ps, h)
    else
        @assert !st.busy && isempty(differences(before, state(st, ps)))
    end
    return tag
end

function holdcase(input)
    p, k, m, h, e, sign, cap, shift, wscale, mratio, bias, reverse = input
    W = ldexp(T(wscale), p)
    M = ldexp(W, k)
    ps = [
        ParticleSet{1,T}(3; q = q, m = mass) for
        (q, mass) in ((-sign, M), (sign, M), (sign, M * mratio))
    ]
    for (s, b) in enumerate(ps)
        b.x[1] .= (0, 1, 2)
        b.id .= 1:3
        b.weight .= circshift(T[W, m, W], shift) .* (1, 1 - bias, bias)[s]
        s > 1 && (b.v[1] .= circshift(T[1, 1, -1], shift) .* (reverse ? -1 : 1))
    end
    st = ImplicitEMPICStepper(
        FourierGrid((3,), (T(3),)),
        CIC(),
        ps;
        mobile = [false, true, true],
        c = 2,
        reduce_turns = true,
        component_forcing = cap,
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
        max_jv_shrink = 0,
    )
    init!(st, ps)
    st, ps, h, ldexp(h, -e)
end
# Vary charge sign, forcing, translation, odd and even multiples of the
# period, mobile species fractions, relative masses, and beam reversal.
function stress_one(n)
    g = MersenneTwister(0x7f1)
    [
        (
            rand(g, 10:15),
            rand(g, 9:13),
            T(rand(g, 1:48) / 16),
            T(rand(g, (3, 6, 9, 12, 15))),
            rand(g, 2:8),
            rand(g, (-1, 1)),
            rand(g, Bool),
            rand(g, 0:2),
            T(rand(g, (1 / 2, 3 / 4, 1, 5 / 4))),
            T(rand(g, (1 / 4, 1 / 2, 2, 4))),
            T(rand(g, (1 / 1024, 1 / 8, 3 / 8, 1 / 2, 5 / 8, 7 / 8))),
            rand(g, Bool),
        ) for _ = 1:n
    ]
end
function stress_two(n)
    g = MersenneTwister(0x1c7)
    [
        (
            rand(g, 9:16),
            rand(g, 9:14),
            T(rand(g, 2:52) / 16),
            T(rand(g, (6, 12, 18))),
            rand(g, 1:10),
            rand(g, (-1, 1)),
            rand(g, Bool),
            rand(g, 0:2),
            T(rand(g, (3 / 8, 5 / 8, 1, 3 / 2))),
            T(rand(g, (1 / 8, 1 / 4, 1 / 2, 2, 4, 8))),
            T(rand(g, (1 / 2048, 1 / 512, 3 / 16, 7 / 16, 3 / 4, 15 / 16))),
            rand(g, Bool),
        ) for _ = 1:n
    ]
end
const group1 = stress_one(4800)
const group2 = stress_two(4800)
function stress_three(n)
    g = Xoshiro(0xa2040591)
    [
        (
            rand(g, 9:15),
            rand(g, 9:14),
            T(rand(g, 1:56) / 16),
            T(rand(g, (3, 6, 9, 12, 15, 18))),
            rand(g, 2:8),
            rand(g, (-1, 1)),
            rand(g, Bool),
            rand(g, -1:1),
            T(rand(g, (0.5, 0.75, 1, 1.25, 1.75))),
            T(rand(g, (0.125, 0.25, 0.5, 1, 2, 4, 8))),
            T(rand(g, 1:15) / 16),
            rand(g, Bool),
        ) for _ = 1:n
    ]
end
const group3 = stress_three(1600)
function stamp(st, ps)
    f = st.fields
    val = (
        [(p.x, p.v, p.weight, p.id, p.tag) for p in ps],
        f.E,
        f.B,
        f.J,
        f.Jraw,
        f.rho_n,
        f.rho_np1,
        st.step[],
        st.time[],
        st.last_dt[],
        st.last_report,
    )
    return bytes2hex(sha256(repr(val)))
end
function available_case(name, i)
    name == :main && return open_wide(i)
    return holdcase((name == :one ? group1 : name == :two ? group2 : group3)[i])
end
function measured(name, tag)
    n = name == :main ? 5400 : name == :three ? length(group3) : 4800
    for i in (85, 86, 141, 310, 1, 4, min(n, 3175))
        st, ps, h, t = available_case(name, i)
        advance(st, ps, h) == :ok && advance(st, ps, t)
    end
    c1 = c2 = calls = bytes = 0
    elapsed = 0.0
    GC.gc()
    open(joinpath(outdir, string(name, "-", tag, ".csv")), "w") do f
        for i = 1:n
            st, ps, h, t = available_case(name, i)
            z = String[]
            for (step, dt) in enumerate((h, t))
                attempt = @timed advance(st, ps, dt)
                calls += st.work.residual_evaluations
                bytes += attempt.bytes
                elapsed += attempt.time
                code = attempt.value
                @assert !st.busy
                if code === :ok
                    assert_report(st, ps, dt)
                    step == 1 ? (c1 += 1) : (c2 += 1)
                end
                r = st.last_report
                println(
                    f,
                    join(
                        (
                            i,
                            step,
                            code,
                            stamp(st, ps),
                            st.work.newton_iterations,
                            st.work.linear_iterations,
                            st.work.residual_evaluations,
                            st.work.backtracks,
                            code === :ok ? r.velocity_residual / eps(T) : NaN,
                            code === :ok ? Float64(r.delta_kinetic) : NaN,
                            code === :ok ? Float64(r.particle_work) : NaN,
                        ),
                        ",",
                    ),
                )
                code === :ok || break
            end
        end
    end
    @show name tag n c1 c2 calls bytes elapsed
    flush(stdout)
end
