include("base.jl")
using SHA
const tag, outdir = ARGS
@assert tag in ("base", "candidate")
mkpath(outdir)
const allrows = filter(s -> startswith(s, "Float"), readlines(joinpath(@__DIR__, "scan0.txt")))
@assert length(allrows) == 496
function setup(row)
    T, pow, k, kind, s, forcing, h, e = split(row, ",")[1:8]
    tt = T == "Float32" ? Float32 : Float64
    st, ps, dt = varying(
        tt,
        (3,),
        parse(Int, pow),
        1,
        parse(Int, s),
        Symbol(kind),
        parse(Int, h),
        parse(Bool, forcing),
        parse(Int, k),
    )
    return st, ps, dt, ldexp(dt, -parse(Int, e))
end
function dt_digest(st, ps)
    p = [(p.x, p.v, p.weight, p.id, p.tag) for p in ps]
    f = st.fields
    return bytes2hex(
        sha256(
            repr((
                st.time[],
                st.step[],
                st.last_dt[],
                p,
                f.E,
                f.B,
                f.J,
                f.Jraw,
                f.rho_n,
                f.rho_np1,
                st.last_report.delta_kinetic,
                st.last_report.particle_work,
            )),
        ),
    )
end
function audit(st, ps, h, ref, id)
    w = st.work
    f = st.fields
    T = typeof(h)
    Q = Rational{BigInt}
    r = st.last_report
    @assert maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <= r.tolerance
    @assert maximum((r.gauss, r.magnetic_divergence, r.continuity)) <= 256eps(T)
    @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
    @assert r.residual_evaluations == 2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
    @assert iszero(r.magnetic_residual) && all(z -> all(iszero, z), f.B)
    bound = Q(r.tolerance) * Q(r.scales[2])
    target = Q.(w.old.E[1]) .- Q(h) .* Q.(f.J[1])
    maxerr = maximum(a -> maximum(abs, Q.(a) .- target), (w.z[19:21], f.E[1]))
    @assert maxerr <= bound && T(maxerr / Q(r.scales[2])) == r.electric_residual
    v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
    wrong = count((v1 .- ref.v0) .* (ref.v1 .- ref.v0) .< 0)
    missing = count((v1 .== ref.v0) .& (abs.(ref.v1 .- ref.v0) .> 2eps(T)))
    @assert wrong == missing == 0
    @assert sign(r.delta_kinetic) == sign(r.particle_work) == sign(ref.DK)
    ev = maximum(abs, v1 .- ref.v1) / eps(T)
    eE = maximum(abs, BigFloat.(f.E[1]) .- ref.E1) / maximum(abs, ref.E1)
    errdk = (r.delta_kinetic - ref.DK) / ref.DK
    errwp = (r.particle_work - ref.Wp) / ref.Wp
    dkround = dot(ref.weight .* ref.m, BigFloat.(T.(ref.v1)) .^ 2 .- ref.v0 .^ 2) / 2
    # The three-node nonzero modes have inverse derivative P.
    k = BigFloat(st.g.kvec[1][2])
    P(x) = (circshift(BigFloat.(x), 1) .- circshift(BigFloat.(x), -1)) ./ (sqrt(BigFloat(3)) * k)
    p0, p1 = P(w.old.rho_n), P(f.rho_np1)
    jt = sum(BigFloat, f.Jraw[1]) / 3 .+ (p0 .- p1) ./ BigFloat(h)
    et = sum(BigFloat, w.z[19:21]) / 3 .+ p1
    errj = maximum(abs, jt .- BigFloat.(f.J[1])) / maximum(abs, jt) / eps(T)
    erre = maximum(abs, et .- BigFloat.(f.E[1])) / maximum(abs, et) / eps(T)
    @assert errj < 2 && erre < 2 (id, errj, erre)
    # Physical t+1 velocities and direct, separately rounded orbits.
    DK = Wp = zero(Q)
    vmax = zero(Q)
    midfields = T.((Q.(w.old.E[1]) .+ Q.(f.E[1])) ./ 2)
    @assert midfields == w.midpoint.E[1]
    for s = 2:3, i = 1:3
        p0, p = w.old_species[s], ps[s]
        vm = (Q(p0.v[1][i]) + Q(p.v[1][i])) / 2
        d = Q(h) * Q(T(vm))
        xh = T(mod(Q(p0.x[1][i]) + d / 2, 3))
        x1 = T(mod(Q(p0.x[1][i]) + d, 3))
        @assert p.x[1][i] == (x1 == 3 ? 0 : x1)
        @assert w.midpoint_species[s].x[1][i] == (xh == 3 ? 0 : xh)
        j = floor(Int, xh)
        theta = Q(xh) - j
        ep = (1 - theta) * Q(midfields[mod1(j + 1, 3)]) + theta * Q(midfields[mod1(j + 2, 3)])
        actual = Q(w.Ep[1][3(s-2)+i])
        @assert abs(actual - ep) <= 4Q(eps(T)) * maximum(abs, Q.(midfields))
        inc = T(Q(h) * Q(p.q) * actual / (2Q(p.m)))
        native = T(Q(T(Q(p0.v[1][i]) + Q(inc))) + Q(inc))
        vmax = max(vmax, abs(Q(native) - Q(p.v[1][i])))
        DK += Q(p.weight[i]) * Q(p.m) * (Q(p.v[1][i])^2 - Q(p0.v[1][i])^2) / 2
        Wp += Q(h) * Q(p.weight[i]) * Q(p.q) * actual * vm
    end
    @assert T(vmax / Q(r.scales[1])) == r.velocity_residual
    @assert DK == r.delta_kinetic && Wp == r.particle_work
    @assert Q(h) * dot(Q.(midfields), Q.(f.J[1])) == r.current_work
    @assert Q(h) * dot(Q.(midfields), Q.(f.Jraw[1])) == r.raw_work
    @assert r.delta_field == (sum(abs2, Q.(f.E[1])) - sum(abs2, Q.(w.old.E[1]))) / 2
    @assert DK + r.delta_field == sum(r.defects) == r.energy_change
    @assert isempty(differences(contents(implicit_em_diagnostics(st, ps).last_report), contents(r)))
    println(
        join(
            (
                id,
                wrong,
                missing,
                Float64.((
                    ev,
                    eE,
                    ref.DK,
                    DK,
                    Wp,
                    errdk,
                    errwp,
                    (dkround - ref.DK) / ref.DK,
                    errj,
                    erre,
                    r.velocity_residual / eps(T),
                    maxerr / bound,
                ))...,
                r.newton_iterations,
                r.linear_iterations,
                r.residual_evaluations,
            ),
            ",",
        ),
    )
end
function sweep(tag, digest = true; reps = 1)
    open(joinpath(outdir, "perf" * tag * ".csv"), "w") do io
        for rep = 1:reps
            GC.gc()
            times = zeros(Float64, 3)
            bytes = zeros(Int, 3)
            success = zeros(Int, 3)
            calls = zeros(Int, 3)
            for (id, row) in enumerate(allrows)
                st, ps, dt, h = setup(row)
                for (j, step) in enumerate((dt, h, h))
                    a = @timed advance(st, ps, step)
                    times[j] += a.time
                    bytes[j] += a.bytes
                    success[j] += a.value == :ok
                    calls[j] += st.work.residual_evaluations
                    if rep == 1
                        digestval = (a.value == :ok && digest) ? dt_digest(st, ps) : ""
                        println(
                            io,
                            join(
                                (
                                    id,
                                    j,
                                    a.value,
                                    digestval,
                                    st.work.linear_iterations,
                                    st.work.residual_evaluations,
                                    a.bytes,
                                ),
                                ",",
                            ),
                        )
                    end
                    a.value == :ok || break
                end
            end
            println((; tag, rep, times, bytes, success, calls))
            flush(stdout)
        end
    end
end
function gained(tag)
    old = readlines(joinpath(outdir, "perfbase.csv"))
    new = readlines(joinpath(outdir, "perf" * tag * ".csv"))
    function key(d)
        s = split(d, ",")
        return (parse(Int, s[1]), parse(Int, s[2]))
    end
    records(lines) = Dict(key(r) => split(r, ",")[3:4] for r in lines)
    before, after = records(old), records(new)
    gains = Set{Int}()
    changes = Set{Int}()
    for (k, b) in before
        if b[1] == "ok"
            @assert after[k][1] == "ok" (k, b, after[k])
            if after[k] != b
                @assert startswith(allrows[k[1]], "Float64") (k, b, after[k])
                push!(changes, k[1])
            end
        elseif after[k][1] == "ok"
            push!(gains, k[1])
        end
    end
    println("gains ", sort(collect(gains)))
    println("changes ", sort(collect(changes)))
    for i in sort(collect(union(gains, changes)))
        st, ps, h = loadcase(allrows[i])
        for j = 2:3
            ref = independent(st, ps, h)
            step!(st, ps, h)
            audit(st, ps, h, ref, string(i, "-", j))
        end
    end
end
function go(tag)
    for i in (1, 6, 61, 62, 405)
        st, ps, dt, h = setup(allrows[i])
        for hh in (dt, h, h)
            advance(st, ps, hh) == :ok || break
        end
    end
    sweep(tag; reps = 3)
end
go(tag)
if tag == "candidate"
    setprecision(BigFloat, 256) do
        gained(tag)
    end
end
