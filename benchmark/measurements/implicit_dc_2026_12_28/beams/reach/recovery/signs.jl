# Compare signs against the local and uninterrupted high precision
# references separately. A zero is neither a sign match nor a reversal.
function report_signs(path)
    lines = readlines(path)
    columns = Tuple(Symbol.(split(popfirst!(lines), ',')))
    records = split.(lines, ',')
    ok = filter(r -> r[4] == "ok", records)
    for r in records
        r[4] == "ok" || println("Unfinished ", join(r, ","))
    end
    rows = [
        NamedTuple{columns}((
            r[1],
            parse(Int, r[2]),
            parse(Int, r[3]),
            r[4],
            parse.(Float64, r[5:end])...,
        )) for r in ok
    ]
    flips(x, y) = (!iszero(x) && !iszero(y) && signbit(x) != signbit(y))
    for g in ("main", "one", "two", "three"), j = 1:2
        a = filter(r -> r.group == g && r.step == j, rows)
        isempty(a) && continue
        @assert all(
            r -> all(!iszero, (r.klocal, r.kideal, r.hlocal, r.hideal, r.kcumideal, r.hcumideal)),
            a,
        )
        b = filter(r -> flips(r.kstored, r.klocal), a)
        countflips(x, y) = count(r -> flips(r[x], r[y]), a)
        zeroes(x) = count(r -> iszero(r[x]), a)
        println((
            group = g,
            step = j,
            accepted = length(a),
            kinetic_local = length(b),
            kinetic_ideal = countflips(:kstored, :kideal),
            work_local = countflips(:particle, :klocal),
            work_ideal = countflips(:particle, :kideal),
            total_local = countflips(:hstored, :hlocal),
            total_ideal = countflips(:hstored, :hideal),
            kinetic_vs_particle = countflips(:kstored, :particle),
            particle_plus_field = countflips(:hparticle, :hlocal),
            particle_plus_field_ideal = countflips(:hparticle, :hideal),
            both_reversed = count(r -> flips(r.hstored, r.hlocal), b),
            over_two_eps = count(r -> r.vel_local > 2, a),
            over_two_eps_ideal = count(r -> r.vel_ideal > 2, a),
            zero = (zeroes(:kstored), zeroes(:particle), zeroes(:hstored)),
            cumulative = (
                countflips(:kcum, :kcumideal),
                countflips(:wcum, :kcumideal),
                countflips(:hcum, :hcumideal),
            ),
            impossible_sign_in_box = count(r -> !isfinite(r.signed), b),
            impossible_sign_same_mean = count(r -> !isfinite(r.same_signed), b),
            sign_cost_over_one = count(r -> r.signed > 1, b),
            minimum_over_half = count(r -> r.best > 0.5, b),
            max_velocity_eps = maximum(r -> r.vel_local, a),
            max_velocity_eps_ideal = maximum(r -> r.vel_ideal, a),
            max_relative_kinetic = maximum(r -> abs(r.kstored / r.klocal - 1), a),
            max_relative_particle = maximum(r -> abs(r.particle / r.klocal - 1), a),
            any_marker_reversed_or_missed = count(r -> r.reversed + r.missed > 0, a),
        ))
        if j == 1 || g == "main"
            for r in b
                println((
                    group = g,
                    row = r.row,
                    k = r.kstored,
                    ref = r.klocal,
                    work = r.particle,
                    best = r.best,
                    signed = r.signed,
                    same_signed = r.same_signed,
                ))
            end
        end
    end
end
report_signs(joinpath(outdir, "energyall.csv"))
