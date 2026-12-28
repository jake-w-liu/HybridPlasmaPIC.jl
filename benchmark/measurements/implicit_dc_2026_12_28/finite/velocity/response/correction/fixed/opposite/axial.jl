# Run with base first and then proposal. Each invocation takes one output directory.
using HybridPlasmaPIC, Test, FFTW, LinearAlgebra
const Q = Rational{BigInt}
const rootdir = mkpath(abspath(ARGS[1]))
const hd = joinpath(
    pkgdir(HybridPlasmaPIC),
    "benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction",
)
include(joinpath(hd, "split.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()

function independent(st, ps, dt)
    # Solve the three-point midpoint equations at the represented opening.
    # The Fourier inverse derivative at the three nodes is a single
    # signed neighbor difference divided by sqrt(3) times 2pi/3.
    n = 3
    x0 = vcat([BigFloat.(p.x[1]) for p in ps]...)
    v0 = vcat([BigFloat.(p.v[1]) for p in ps]...)
    q = vcat([fill(BigFloat(p.q), n) for p in ps]...)
    m = vcat([fill(BigFloat(p.m), n) for p in ps]...)
    weight = vcat([BigFloat.(p.weight) for p in ps]...)
    qweight = q .* weight
    rate = q ./ m
    rate[1:n] .= 0
    E0 = BigFloat.(st.fields.E[1])
    h = BigFloat(dt)
    k = 2 * big(pi) / 3
    z = copy(v0)
    for itr = 1:100
        vm = (v0 + z) ./ 2
        x1 = mod.(x0 .+ h .* vm, 3)
        xh = mod.(x0 .+ (h / 2) .* vm, 3)
        rho = zeros(BigFloat, 3)
        for (x, w) in zip(x1, qweight)
            a = floor(Int, x)
            f = x - a
            rho[a+1] += w * (1 - f)
            rho[mod1(a + 2, 3)] += w * f
        end
        E1 =
            ((sum(E0) - h * dot(vm, qweight)) / 3) .-
            (circshift(rho, -1) - circshift(rho, 1)) ./ (sqrt(big(3)) * k)
        Em = (E0 + E1) ./ 2
        gather = map(xh) do x
            a = floor(Int, x)
            f = x - a
            Em[a+1] * (1 - f) + Em[mod1(a + 2, 3)] * f
        end
        v1 = v0 .+ h .* rate .* gather
        if maximum(abs, v1 - z) < big"1e-60"
            DK = dot(weight .* m, v1 .^ 2 - v0 .^ 2) / 2
            Wp = h * dot(vm .* qweight, gather)
            @assert abs(DK - Wp) < big"1e-40"
            @assert maximum(
                abs,
                (circshift(E1, -1) - circshift(E1, 1)) .* (k / sqrt(big(3))) - rho,
            ) < big"1e-60"
            return (; v1, DK, E1, Wp, rho, v0, q, m, weight, gather)
        end
        z = v1
    end
    error("fixed point did not converge")
end
function gained(pow, k, kind, s, h, ex, force, flip = false)
    T = Float32
    st, ps, dt = varying(T, (3,), pow, 1, s, kind, h, force, k)
    if flip
        for p in ps
            p.q *= -1
        end
        st = ImplicitEMPICStepper(
            st.g,
            CIC(),
            ps;
            mobile = [false, true, true],
            c = 2,
            reduce_turns = true,
            nonlinear_rtol = 0,
            nonlinear_atol = 128eps(T),
            max_jv_shrink = 0,
            component_forcing = force,
        )
        init!(st, ps)
    end
    step!(st, ps, dt)
    for i = 2:3
        d = ldexp(dt, -ex)
        E0 = copy(st.fields.E[1])
        ref = independent(st, ps, d)
        result = advance(st, ps, d)
        if result !== :ok
            println(join((pow, k, kind, s, h, ex, force, flip, i, result), " "))
            return
        end
        r = st.last_report
        q = Q
        v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
        raw = st.work.z[19:21]
        req = q.(E0) .- q(d) .* q.(st.fields.J[1])
        bound = q(r.tolerance) * q(r.scales[2])
        @assert maximum(abs, q.(raw) .- req) <= bound
        @assert maximum(abs, q.(st.fields.E[1]) .- req) <= bound
        @assert r.energy_change == sum(r.defects)
        @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= r.tolerance
        @assert max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
        @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
        @assert r.residual_evaluations ==
                2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
        err = maximum(abs, v1 .- ref.v1) / eps(T)
        dv = ref.v1 .- ref.v0
        ds = v1 .- ref.v0
        wrong = count((dv .* ds .< 0))
        missed = count((abs.(dv) .> 2eps(T)) .& (ds .== 0))
        vals =
            Float64.((
                err,
                r.delta_kinetic,
                ref.DK,
                r.particle_work,
                abs((r.delta_kinetic - ref.DK) / ref.DK),
                (r.particle_work - ref.DK) / ref.DK,
                maximum(abs, st.fields.E[1] .- ref.E1) / maximum(abs, ref.E1),
            ))
        println(join((pow, k, kind, s, h, ex, force, flip, i, result, wrong, missed, vals...), " "))
    end
end
function design()
    rows = Tuple[]
    for pow = 11:15,
        k = 11:15,
        kind in (:split, :slow, :splitbias),
        s = 0:2,
        mid in (0.5, 1, 2),
        h in (6, 12),
        ex in (4, 6),
        flip in (false, true)

        push!(rows, (pow, k, kind, s, mid, h, ex, flip))
    end
    rows
end
function buildwider(key)
    pow, k, kind, s, mid, h, ex, flip = key
    st, ps, dt = varying(Float32, (3,), pow, mid, s, kind, h, false, k)
    if flip
        for p in ps
            p.v[1] .*= -1
        end
        init!(st, ps)
    end
    return st, ps, dt, ldexp(dt, -ex)
end
function widerrun(tag)
    rows = design()
    open(joinpath(rootdir, "wide" * tag * ".tsv"), "w") do io
        for (id, key) in enumerate(rows)
            st, ps, dt, d = buildwider(key)
            status = advance(st, ps, dt)
            a = status === :ok ? advance(st, ps, d) : :skip
            if a === :ok
                r = st.last_report
                @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
                        r.tolerance
                @assert max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(Float32)
                @assert r.energy_change == sum(r.defects)
                @assert r.residual_evaluations ==
                        2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
                @assert r.linear_iterations <= st.controls.max_linear * r.newton_iterations
                println(
                    io,
                    join(
                        (
                            id,
                            status,
                            a,
                            r.linear_iterations,
                            r.residual_evaluations,
                            Float64(r.delta_kinetic),
                            Float64(r.particle_work),
                        ),
                        " ",
                    ),
                )
            else
                println(io, join((id, status, a), " "))
            end
        end
    end
end
function comparewide(tag)
    old = readlines(joinpath(rootdir, "widebase.tsv"))
    new = readlines(joinpath(rootdir, "wide" * tag * ".tsv"))
    @assert length(old) == length(new) == 5400
    lost = changed = gained = 0
    rows = design()
    open(joinpath(rootdir, "diff" * tag * ".tsv"), "w") do io
        for i in eachindex(old)
            old[i] == new[i] && continue
            if split(old[i])[3] == "ok"
                if split(new[i])[3] == "ok"
                    changed += 1
                else
                    lost += 1
                end
                continue
            end
            split(new[i])[3] == "ok" || continue
            gained += 1
            key = rows[i]
            st, ps, dt, d = buildwider(key)
            step!(st, ps, dt)
            ref = independent(st, ps, d)
            step!(st, ps, d)
            r = st.last_report
            v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
            err = maximum(abs, v1 .- ref.v1) / eps(Float32)
            dv = ref.v1 .- ref.v0
            ds = v1 .- ref.v0
            wrong = count((dv .* ds .< 0))
            missed = count((abs.(dv) .> 2eps(Float32)) .& (ds .== 0))
            vals =
                Float64.((
                    err,
                    r.delta_kinetic,
                    ref.DK,
                    r.particle_work,
                    (r.delta_kinetic - ref.DK) / ref.DK,
                    (r.particle_work - ref.DK) / ref.DK,
                    maximum(abs, st.fields.E[1] .- ref.E1) / maximum(abs, ref.E1),
                ))
            @assert iszero(wrong) && iszero(missed)
            @assert sign(r.delta_kinetic) == sign(r.particle_work) == sign(ref.DK)
            println(io, join((i, key..., wrong, missed, vals...), " "))
        end
    end
    @show length(old) lost changed gained
    @assert iszero(lost) && iszero(changed)
end

tag = ARGS[2]
@assert tag in ("base", "proposal")
@time widerrun(tag)
if tag == "proposal"
    setprecision(BigFloat, 256) do
        comparewide(tag)
        for key in (
                (12, 14, :slow, 1, 12, 4),
                (14, 12, :split, 1, 12, 6),
                (14, 12, :split, 2, 12, 6),
                (14, 14, :slow, 2, 12, 6),
            ),
            force in (true, false),
            flip in (true, false)

            gained(key..., force, flip)
        end
    end
end
