# Two admissible sets of six independent axial velocities are considered.
# The first relaxes every constraint except proximity to the local solution.
# The second holds each represented velocity mean fixed and also requires
# the actual Boris defect to remain inside the nonlinear tolerance.
const limits_dir = joinpath(d0, "beams", "reach")
const F = T
include(joinpath(limits_dir, "frontier.jl"))
include(joinpath(limits_dir, "continuation.jl"))
function closest_sum(terms, target)
    any(isempty, terms) && return (states = 0, low = NaN, high = NaN, best = Inf, signed = Inf)
    den = maximum(q -> maximum(denominator, q), terms)
    @assert ispow2(den)
    @assert sum(q -> maximum(abs, q), terms) * den < typemax(Int128)
    values = map(ts -> [Int128(q * den) for q in ts], terms)
    halves(a, b, c) = sort!([x + y + z for x in a for y in b for z in c])
    left, right = halves(values[1:3]...), halves(values[4:6]...)
    t = floor(Int128, target * den)
    lo = hi = nothing
    i, j = 1, length(right)
    while i <= length(left) && j > 0
        val = left[i] + right[j]
        if val <= t
            lo = (lo === nothing || val > lo) ? val : lo
            i += 1
        else
            hi = (hi === nothing || val < hi) ? val : hi
            j -= 1
        end
    end
    a = Q(first(left) + first(right)) / den
    b = Q(last(left) + last(right)) / den
    candidates = [Q(d) / den for d in (lo, hi) if d !== nothing]
    err(d) = abs((d - target) / target)
    best = minimum(err, candidates)
    aligned = filter(d -> sign(d) == sign(target), candidates)
    signed = isempty(aligned) ? Inf : Float64(minimum(err, aligned))
    @assert isfinite(signed) == (target > 0 ? b > 0 : a < 0)
    return (
        states = length(left) * length(right),
        low = Float64(a),
        high = Float64(b),
        best = Float64(best),
        signed = signed,
    )
end
function fixedmean(a, v)
    midpoint(z) = F((Q(a) + Q(z)) / 2)
    stored = midpoint(v)
    first = v
    while midpoint(prevfloat(first)) == stored
        first = prevfloat(first)
    end
    opts = F[]
    while midpoint(first) == stored
        push!(opts, first)
        @assert length(opts) <= 12
        first = nextfloat(first)
    end
    @assert v in opts
    opts
end
function admissible(st, ps, ref)
    w = st.work
    relaxed, same = Vector{Q}[], Vector{Q}[]
    b = Q(st.last_report.tolerance) * Q(w.velocity_scale)
    for s = 2:3, p = 1:3
        old = w.old_species[s]
        j = 3 * (s - 2) + p
        a = old.v[1][p]
        v = ps[s].v[1][p]
        factor = H._validated_boris_factor(old)
        native = H._kick_eval(
            Val(true),
            a,
            0.0f0,
            0.0f0,
            w.Ep[1][j],
            0.0f0,
            0.0f0,
            0.0f0,
            0.0f0,
            0.0f0,
            factor,
            w.h,
        )[1]
        @assert abs(Q(native) - Q(v)) <= b
        mass = Q(old.m) * Q(old.weight[p])
        term(u) = mass * (Q(u)^2 - Q(a)^2) / 2
        r = Q(ref.v1[3+j])
        first = -floor32(-r + 2Q(ε))
        last = floor32(r + 2Q(ε))
        box = Q[]
        x = first
        while x <= last
            @assert abs(Q(x) - r) <= 2Q(ε)
            push!(box, term(x))
            x = nextfloat(x)
        end
        @assert abs(Q(prevfloat(first)) - r) > 2Q(ε)
        @assert abs(Q(nextfloat(last)) - r) > 2Q(ε)
        push!(relaxed, box)
        frozen = Q[]
        for u in fixedmean(a, v)
            @assert H._implicit_pic_mean_value(a, u) == w.midpoint_species[s].v[1][p]
            abs(Q(u) - Q(native)) <= b && push!(frozen, term(u))
        end
        @assert term(v) in frozen
        push!(same, frozen)
    end
    target = Q(ref.DK)
    x = closest_sum(relaxed, target)
    y = closest_sum(same, target)
    k = st.last_report.delta_kinetic
    @assert y.low <= Float64(k) <= y.high && y.best <= Float64(abs((k - target) / target))
    return x, y
end
function energy_report!(f, name, i)
    st, ps, h, t = available_case(name, i)
    x = vcat([BigFloat.(p.x[1]) for p in ps]...)
    v = vcat([BigFloat.(p.v[1]) for p in ps]...)
    field = BigFloat.(st.fields.E[1])
    K0 = W0 = H0 = zero(Q)
    Kideal = Hideal = zero(BigFloat)
    for (j, dt) in enumerate((h, t))
        ref = independent(st, ps, dt)
        original = copy(st.fields.E[1])
        ideal = reference_step(x, v, field, ref.q, ref.m, ref.weight, dt)
        if j == 1
            @assert maximum(abs, ideal.u - ref.v1) < big"1e-55" &&
                    abs(ideal.K - ref.DK) < big"1e-41"
        end
        a = replay!(st, ps, dt)
        if a !== :ok
            println(f, join((name, i, j, a), ","))
            break
        end
        r = st.last_report
        loctotal = ref.DK + (sum(abs2, ref.E1) - sum(abs2, BigFloat.(original))) / 2
        total = ideal.K + (sum(abs2, ideal.E) - sum(abs2, field)) / 2
        K0 += r.delta_kinetic
        W0 += r.particle_work
        H0 += r.energy_change
        Kideal += ideal.K
        Hideal += total
        d = cmpref(ref, st, ps)
        newv = vcat([BigFloat.(p.v[1]) for p in ps]...)
        patherr = maximum(abs, newv .- ideal.u) / eps(F)
        x, v, field = ideal.x, ideal.u, ideal.E
        cm, mm = admissible(st, ps, ref)
        if d[4] <= 2
            @assert cm.best <= Float64(abs((r.delta_kinetic - Q(ref.DK)) / Q(ref.DK)))
        end
        report = (
            name,
            i,
            j,
            a,
            r.newton_iterations,
            r.linear_iterations,
            r.residual_evaluations,
            r.backtracks,
            Float64(ref.DK),
            Float64(ideal.K),
            Float64(r.delta_kinetic),
            Float64(r.particle_work),
            Float64(r.raw_work),
            Float64(r.current_work),
            Float64(loctotal),
            Float64(total),
            Float64(r.energy_change),
            Float64(K0),
            Float64(Kideal),
            Float64(W0),
            Float64(H0),
            Float64(Hideal),
            d[4],
            Float64(patherr),
            d[5],
            d[6],
            d[7],
            cm...,
            mm...,
            r.velocity_residual / eps(F),
            Float64(r.particle_work + r.delta_field),
        )
        println(f, join(report, ","))
    end
end
function energy_audit(names)
    open(joinpath(outdir, "energyall.csv"), "w") do f
        println(
            f,
            "group,row,step,status,newton,linear,calls,backtracks,klocal,kideal,kstored,particle,raw,corrected,hlocal,hideal,hstored,kcum,kcumideal,wcum,hcum,hcumideal,vel_local,vel_ideal,field_error,reversed,missed,states,low,high,best,signed,same_states,same_low,same_high,same_best,same_signed,native,hparticle",
        )
        for name in names
            newfile = joinpath(outdir, string(name, "-new.csv"))
            oldfile = joinpath(outdir, string(name, "-base.csv"))
            old = split.(readlines(oldfile), ',')
            successful = Set(parse(Int, r[1]) for r in old if r[2] == "1" && r[3] == "ok")
            new = split.(readlines(newfile), ',')
            gains = [
                parse(Int, r[1]) for
                r in new if r[2] == "1" && r[3] == "ok" && parse(Int, r[1]) ∉ successful
            ]
            @show name length(gains)
            for i in gains
                energy_report!(f, name, i)
            end
            flush(f)
            flush(stdout)
        end
    end
end

@testset "Signed nearest energy with mixed dyadic masses" begin
    rng = Xoshiro(204041)
    for _ = 1:96
        groups = [
            [Q(rand(rng, -200:200)) / Q(1 << rand(rng, 0:30)) for j = 1:rand(rng, 1:4)] for i = 1:6
        ]
        target = Q(rand(rng, 1:9999)) * rand(rng, (-1, 1)) / Q(3000)
        floor = closest_sum(groups, target)
        vals = map(sum, Iterators.product(groups...))
        same = filter(x -> sign(x) == sign(target), vec(vals))
        relative(x) = abs((x - target) / target)
        @test floor.states == length(vals)
        @test (floor.low, floor.high) == Float64.(extrema(vals))
        @test floor.best == Float64(minimum(relative, vals))
        @test floor.signed == (isempty(same) ? Inf : Float64(minimum(relative, same)))
    end
end
flush(stdout)
