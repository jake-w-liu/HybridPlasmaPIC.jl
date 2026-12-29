const T = Float32
const rootdir = mkpath(ENV["HPIC_BEAM_OUT"])
const dir1 = dirname(@__DIR__)
include(joinpath(dir1, "beams/base.jl"))
Base.include_string(
    @__MODULE__,
    "function design()" * first(
        split(
            last(
                split(
                    read(joinpath(hd, "fixed", "opposite", "axial.jl"), String),
                    "function design()",
                ),
            ),
            "function widerrun",
        ),
    ),
)
const keys1 = design()
const gains =
    Set([parse(Int, split(l)[1]) for l in readlines(joinpath(dir1, "beams/diffproposal.txt"))])
const cand = readlines(joinpath(dir1, "beams/wideproposal.txt"))
const base = readlines(joinpath(dir1, "beams/widebase.txt"))
const idx = [1, 2, 3, 10, 11, 12]
function run(mode, tag; allgains = false, oldrun = false)
    @show VERSION Base.active_project() pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
    @assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
    for i in (3175, 5359, 1, 2, 21)
        st, ps, dt, h = buildwider(keys1[i])
        advance(st, ps, dt)
        advance(st, ps, h)
    end
    lines = String[]
    calls1 = calls2 = bytes1 = bytes2 = 0
    time1 = time2 = 0.0
    GC.gc()
    sizehint!(lines, 5400)
    open(joinpath(rootdir, tag * ".tsv"), "w") do io
        for (i, key) in enumerate(keys1)
            st, ps, dt, h = buildwider(key)
            t = @timed advance(st, ps, dt)
            status = t.value
            calls1 += st.work.residual_evaluations
            bytes1 += t.bytes
            time1 += t.time
            a = :skip
            if status === :ok
                t = @timed advance(st, ps, h)
                a = t.value
                calls2 += st.work.residual_evaluations
                bytes2 += t.bytes
                time2 += t.time
            end
            @assert !st.busy
            if a === :ok
                r = st.last_report
                @assert maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <=
                        r.tolerance
                @assert maximum((r.continuity, r.gauss, r.magnetic_divergence)) <= 256eps(T)
                @assert r.energy_change == sum(r.defects)
                @assert r.residual_evaluations ==
                        2 + r.linear_iterations + 2r.newton_iterations + r.backtracks
                @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
                req = Q.(st.work.old.E[1]) .- Q(h) .* Q.(st.fields.J[1])
                er = maximum(x -> maximum(abs, Q.(x) .- req), (st.work.z[19:21], st.fields.E[1]))
                @assert er <= Q(r.tolerance) * Q(r.scales[2])
                @assert T(er / Q(r.scales[2])) == r.electric_residual
                line = join(
                    (
                        i,
                        status,
                        a,
                        r.linear_iterations,
                        r.residual_evaluations,
                        Float64(r.delta_kinetic),
                        Float64(r.particle_work),
                    ),
                    " ",
                )
            else
                line = join((i, status, a), " ")
            end
            push!(lines, line)
            println(io, line)
        end
    end
    @show tag calls1 calls2 bytes1 bytes2 time1 time2
    good(l) = split(l)[3] == "ok"
    diff = filter(i -> cand[i] != lines[i], eachindex(cand))
    delta = filter(
        i -> good(lines[i]) && (!good(cand[i]) || split(cand[i])[6:7] != split(lines[i])[6:7]),
        diff,
    )
    lost = filter(i -> good(cand[i]) && !good(lines[i]), diff)
    more = filter(i -> !good(cand[i]) && good(lines[i]), diff)
    earlier = filter(i -> good(base[i]), delta)
    println(
        "ok ",
        count(good, lines),
        " changed=",
        length(diff),
        " physical changes=",
        length(delta),
        " old changes=",
        length(earlier),
        " lost=",
        lost,
        " more=",
        length(more),
    )
    @show first(delta, 35) first(earlier, 35)
    flush(stdout)
    if oldrun
        @assert isempty(diff)
        return
    end
    ids = allgains ? sort(collect(union(gains, delta))) : sort(delta)
    open(joinpath(rootdir, tag * "_change.csv"), "w") do io
        for i in ids
            st, ps, dt, h = buildwider(keys1[i])
            step!(st, ps, dt)
            ref = independent(st, ps, h)
            step!(st, ps, h)
            r = st.last_report
            dk = Float64(r.delta_kinetic)
            wp = Float64(r.particle_work)
            v1 = vcat([BigFloat.(p.v[1]) for p in ps]...)
            wrong = count((v1 .- ref.v0) .* (ref.v1 .- ref.v0) .< 0)
            miss = count((v1 .== ref.v0) .& (abs.(ref.v1 .- ref.v0) .> 2eps(T)))
            e = Float64((dk - ref.DK) / ref.DK)
            ew = Float64((wp - ref.Wp) / ref.Wp)
            ee = Float64(maximum(abs, BigFloat.(st.fields.E[1]) .- ref.E1) / maximum(abs, ref.E1))
            ev = Float64(maximum(abs, v1 .- ref.v1) / eps(T))
            prev =
                good(cand[i]) ? Float64((parse(Float64, split(cand[i])[6]) - ref.DK) / ref.DK) : NaN
            old = good(base[i])
            @assert isempty(
                differences(contents(implicit_em_diagnostics(st, ps).last_report), contents(r)),
            )
            println(
                io,
                join(
                    (
                        i,
                        mode,
                        old,
                        i in gains,
                        i in more,
                        :ok,
                        wrong,
                        miss,
                        e,
                        ew,
                        ee,
                        ev,
                        r.residual_evaluations,
                        0,
                        0,
                        dk,
                        wp,
                        Float64(ref.DK),
                        prev,
                    ),
                    ",",
                ),
            )
        end
    end
end
for arg in ARGS
    mode, tag = split(arg, ":")
    @time run(parse(Int, mode), tag; allgains = true, oldrun = tag == "base193")
end
