include("precision.jl")
using Random, SHA, Test
const Q = Rational{BigInt}
function shifted(shift, flip, forcing, mass, weight, ratio; budget = 200)
    n = 3
    ps = [ParticleSet{1,T}(n; q, m = a) for (q, a) in ((-1, mass), (1, mass), (1, mass * ratio))]
    for (s, p) in enumerate(ps)
        p.x[1] .= 0:n-1
        p.weight .= circshift(T[weight, 1, weight], shift) .* (1, 3 / 4, 1 / 4)[s]
        s > 1 && (p.v[1] .= circshift(T[1, 1, -1], shift) .* flip)
    end
    st = ImplicitEMPICStepper(
        FourierGrid((n,), (T(n),)),
        CIC(),
        ps;
        mobile = [false, true, true],
        c = 2,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 128eps(T),
        max_jv_shrink = 0,
        component_forcing = forcing,
        max_linear = budget,
    )
    init!(st, ps)
    return st, ps
end
function state(st, ps)
    r = st.last_report
    report = r === nothing ? nothing : map(k -> getfield(r, k), fieldnames(typeof(r)))
    return (
        st.time[],
        st.step[],
        st.last_dt[],
        report,
        map(copy, H._implicit_em_field_arrays(st.fields)),
        map(p -> (map(copy, p.x), map(copy, p.v), copy(p.weight), copy(p.id), copy(p.tag)), ps),
    )
end
function attempt(st, ps, h, label, io, timings)
    opening = state(st, ps)
    try
        timed = @timed step!(st, ps, h)
        r = st.last_report
        w = st.work
        n = length(st.fields.rho_n)
        nv = length(w.z) - 6n
        # Exact Ampere on all longitudinal unknowns and published endpoints.
        target = Q.(opening[5][1]) .- Q(h) .* Q.(st.fields.J[1])
        for field in (w.z[nv+1:nv+n], st.fields.E[1])
            @assert maximum(abs, Q.(field) .- target) <= Q(r.tolerance) * Q(r.scales[2])
        end
        @assert r.energy_change == sum(r.defects) == r.delta_kinetic + r.delta_field
        @assert r.linear_iterations <= r.newton_iterations * st.controls.max_linear
        if st.controls.memory >= st.controls.max_linear || r.linear_iterations < st.controls.memory
            @assert r.residual_evaluations ==
                    2 + 2r.newton_iterations + r.linear_iterations + r.backtracks
        end
        @assert max(r.velocity_residual, r.magnetic_residual, r.electric_residual) <= r.tolerance
        @assert max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps(T)
        @assert st.busy === false
        saved = state(st, ps)
        @assert implicit_em_diagnostics(st, ps).last_report.delta_kinetic == r.delta_kinetic
        @assert isequal(saved, state(st, ps))
        println(
            io,
            label,
            " ",
            r.newton_iterations,
            " ",
            r.linear_iterations,
            " ",
            r.residual_evaluations,
            " ",
            bytes2hex(sha256(repr(saved))),
        )
        push!(timings, (timed.time, timed.bytes))
        return true
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        @assert isequal(opening, state(st, ps))
        @assert st.busy === false
        @assert e.linear_iterations <= (e.newton_iterations + 1) * st.controls.max_linear
        println(
            io,
            label,
            " refused ",
            e.reason,
            " ",
            e.linear_iterations,
            " ",
            e.residual_evaluations,
        )
        return false
    end
end
med(xs) = sort(xs)[cld(length(xs), 2)]
function triples()
    for n in (3, 7, 17, 65)
        ts = Tuple{Float64,Int}[]
        # Reinitialize outside the timed step. Include cold first-use costs separately.
        st, ps = build(n)
        for rep = 1:15
            fill!(ps[1].v[1], one(T))
            for p in ps
                p.x[1] .= T.(0:n-1) .+ T(0.25)
            end
            fill!(st.fields.E[1], T(0.3))
            init!(st, ps)
            try
                t = @timed step!(st, ps, one(T))
                if rep == 2
                    println((; n, rep, t.time, t.bytes))
                elseif rep > 2
                    push!(ts, (t.time, t.bytes))
                end
            catch e
                e isa ImplicitEMConvergenceError || rethrow()
                println((; n, reason = e.reason))
                break
            end
        end
        isempty(ts) || println((;
            n,
            median_us = 1e6 * med(first.(ts)),
            bytes = med(last.(ts)),
            st.last_report.residual_evaluations,
        ))
        flush(stdout)
    end
end
function sweep(io)
    times = Tuple{Float64,Int}[]
    total = 0
    for forcing in (false, true),
        n in (1, 3, 5, 7, 11, 15, 17, 23, 31),
        weight in T[63.75, 64, 73.375, 96.125, 133.625],
        mass in T[2^22, 2^24]

        total += 1
        st, ps = build(n; weight, mass, forcing)
        attempt(st, ps, T(1), "uniform/$forcing/$n/$weight/$mass", io, times)
    end
    println((; total, passed = length(times)))
    for forcing in (false, true),
        shift = 0:2,
        flip in (-1, 1),
        h in T[6, 12],
        weight in T[3072, 4096, 5120],
        ratio in T[0.25, 2, 4]

        mass = T(2)^(h == 6 ? 24 : 26)
        label = "shift/$forcing/$shift/$flip/$h/$weight/$ratio"
        st, ps = shifted(shift, flip, forcing, mass, weight, ratio)
        total += 1
        attempt(st, ps, h, "$label/a", io, times) || continue
        total += 1
        attempt(st, ps, h / (h == 6 ? 16 : 64), "$label/b", io, times)
    end
    println((; total, passed = length(times)))
    for forcing in (false, true), budget = 1:10, shift in (0, 1)
        st, ps = shifted(shift, 1, forcing, T(2)^26, T(4096), T(4); budget)
        total += 1
        attempt(st, ps, T(12), "budget/$forcing/$budget/$shift/a", io, times) || continue
        total += 1
        attempt(st, ps, T(12 / 64), "budget/$forcing/$budget/$shift/b", io, times)
    end
    println((; total, passed = length(times)))
end
if abspath(PROGRAM_FILE) == @__FILE__
    triples()
    open(sweep, ARGS[1], "w")
end
