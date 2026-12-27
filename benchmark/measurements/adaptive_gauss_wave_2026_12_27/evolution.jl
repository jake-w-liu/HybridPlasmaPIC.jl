# Compare both integrators against the same prescribed wave family.
# Only the initial electric cochain is converted from exact rationals
# to storage. No subsequent step receives any analytic data.
function advance(f, m, terms, input, middle, last, params)
    (; s, policy, steps, dt) = params
    e0, b0 = Float64.(input.e), copy(input.b)
    e, b = copy(e0), copy(b0)
    split = rounding = Z
    first = 0.0
    if isnothing(m)
        init!(f, e, b)
        initial =
            H._amv_energies(f, Q.(e), Q.(b), adaptive_yee_curl(f.topology, Q.(e)), Q(dt)).modified
        for i = 1:steps
            step!(f, dt)
            rounding += f.last_roundoff_work
            i == 1 && (first = errors(f, f.electric, f.magnetic, s, middle).norm)
        end
        @assert adaptive_maxwell_diagnostics(f).modified_energy == initial + rounding
        e, b = copy(f.electric), copy(f.magnetic)
    else
        # Independent public step checks the unmodified branch. The paired
        # integrations always start again from saved initial cochains.
        init!(m, e, b)
        control = split_step(m, Q.(e), Q.(b), nothing)
        step!(m)
        @assert control.electric == f.electric && control.magnetic == f.magnetic
        d = adaptive_maxwell_diagnostics(m)
        @assert d.splitting_work == control.work.splitting &&
                d.rounding_work == control.work.rounding
        E0 = squared(f, e, b) / 2
        if s == 0
            @assert E0 == prod(Q.(f.topology.L)) / 2
        end
        for i = 1:steps
            r = split_step(m, Q.(e), Q.(b), terms; check = i == 1 || i == steps)
            @assert r.work.initial == E0 + split + rounding
            e, b = r.electric, r.magnetic
            split += r.work.splitting
            rounding += r.work.rounding
            @assert r.work.stored_final == E0 + split + rounding
            i == 1 && (first = errors(f, e, b, s, middle).norm)
        end
        @assert squared(f, e, b) / 2 == E0 + split + rounding
    end
    stats = errors(f, e, b, s, last)
    if s == 0 && policy != :baseline
        @assert iszero(stats.norm) && iszero(first) && iszero(split) && iszero(rounding)
    end
    q0 = incidence(f, Q.(e0))
    q = incidence(f, Q.(e)) - q0
    dq = incidence(f, Q.(last.e)) - incidence(f, Q.(input.e))
    db = adaptive_yee_divergence(f.topology, Q.(b) - Q.(b0))
    stats = (;
        first,
        stats...,
        charge_start = Float64(maximum(abs, q0)),
        reference_change = Float64(maximum(abs, dq)),
        gauss = (Float64(maximum(abs, q)), Float64(maximum(abs, db))),
        split = Float64(split),
        rounding = Float64(rounding),
    )
    return (; e, b, q, stats)
end

function logrow(params, family, result)
    println((;
        params...,
        family,
        result.value.stats...,
        seconds = result.time,
        bytes = result.bytes,
        compile = result.compile_time,
        rss_B = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

function solve(n, k, s, policy; count = 2)
    fine = policy === :fine
    t = layout(n, s == 0 ? :static : :wave; count, fine)
    dt = 1 / (n * k * (fine ? 2 : 1))
    duration = s == 0 ? 1 / 32 : 1 / 16
    steps = round(Int, duration / dt)
    @assert steps * dt == duration
    m = policy in (:fine, :single) ? nothing : AdaptiveMaxwellMultirate(t; dt)
    f = isnothing(m) ? AdaptiveMaxwellVacuum(t) : m._field
    @assert dt < maxwell_cfl(f)
    terms = policy === :candidate ? operators(m) : nothing
    params = (; n, k, s, policy, count, dt, steps)

    projection = @timed begin
        project = fine || s == 0 ? identity_projector(f) : projector(f, n)
        input = samples(f, project, s, 0.0)
        middle = samples(f, project, s, dt)
        last = samples(f, project, s, duration)
        (; input, middle, last)
    end
    (; input, middle, last) = projection.value
    raw_run = @timed advance(f, m, terms, input.raw, middle.raw, last.raw, params)
    logrow(params, :raw, raw_run)
    raw = raw_run.value
    if s == 0
        return (; field = f, raw)
    end
    second =
        @timed advance(f, m, terms, input.compatible, middle.compatible, last.compatible, params)
    logrow(params, :compatible, second)
    compatible = second.value
    bound = compatibility_bound(f, input, last, raw, raw.q)
    de = Q.(raw.e) - Q.(compatible.e) - input.p
    db = Q.(raw.b) - Q.(compatible.b)
    residual = sqrt(Float64(squared(f, de, db) / squared(f, input.raw.e, input.raw.b)))
    @assert residual < 128 * n * eps(Float64)
    if fine
        @assert isequal(raw.e, compatible.e) && isequal(raw.b, compatible.b)
        @assert iszero(input.correction) && iszero(last.correction)
    end
    println((;
        n,
        k,
        s,
        policy,
        bound...,
        residual,
        start_correction = input.correction,
        final_correction = last.correction,
        projection_s = projection.time,
        projection_B = projection.bytes,
    ))
    return (; field = f, raw, compatible)
end

function timed(args...; kw...)
    # Release exact-arithmetic scratch storage between independent cases.
    GC.gc()
    setup = @timed solve(args...; kw...)
    println((;
        seconds = setup.time,
        bytes = setup.bytes,
        compilation = setup.compile_time,
        rss_B = Int(Sys.maxrss()),
    ))
    flush(stdout)
    return setup.value
end

function static()
    for policy in (:baseline, :candidate, :fine)
        for n in (2, 4, 8, 16, 32, 64)
            a = timed(n, 32, 0, policy)
            n == 4 || continue
            box = timed(n, 32, 0, policy; count = 4)
            @assert a.raw.stats.first == box.raw.stats.first &&
                    a.raw.stats.norm == box.raw.stats.norm
            if policy != :fine
                errs = [
                    a.raw.stats.norm,
                    [timed(n, k, 0, policy).raw.stats.norm for k in (64, 128, 256)]...,
                ]
                if policy == :baseline
                    ratios = errs[1:3] ./ errs[2:4]
                    println((; policy, n, ratios))
                    @assert all(3.9 .< ratios .< 4.1)
                else
                    @assert all(iszero, errs)
                end
            end
        end
    end
end

function wave()
    failures = String[]
    for s in (1, -1), policy in (:baseline, :candidate, :single, :fine)
        records = [timed(n, 32, s, policy) for n in (4, 8, 16)]
        if policy != :fine
            b, c = timed(4, 64, s, policy), timed(4, 128, s, policy)
        end
        for family in (:raw, :compatible)
            for key in (:norm, :opposite)
                errs = [r[family].stats[key] for r in records]
                ratios = errs[1:2] ./ errs[2:3]
                println((; family, policy, s, key, ratios))
                threshold = key == :norm ? 3.5 : 1.0
                for (i, ratio) in enumerate(ratios)
                    ratio > threshold || push!(failures, "$family $policy s=$s $key pair=$i")
                end
            end
            if policy != :fine
                a = records[1]
                gap(x, y) = squared(
                    a.field,
                    Q.(x[family].e) - Q.(y[family].e),
                    Q.(x[family].b) - Q.(y[family].b),
                )
                order = sqrt(Float64(gap(a, b) / gap(b, c)))
                println((; family, policy, s, time_ratio = order))
                3.9 < order < 4.1 || push!(failures, "$family $policy s=$s time")
            end
        end
    end
    println((; failures))
    flush(stdout)
    @assert isempty(failures)
end
