# Can be run separately using only Julia Base and a retained wave.csv.
include(joinpath(@__DIR__, "reference.jl"))

avg(x) = sum(x) / length(x)
sd(x) = sqrt(sum(abs2, x .- avg(x)) / (length(x) - 1))
sem(x) = sd(x) / sqrt(length(x))
function slope(x, y)
    lx, ly = log.(x), log.(y)
    return sum((lx .- avg(lx)) .* (ly .- avg(ly))) / sum(abs2, lx .- avg(lx))
end
function fit_with_se(x, measurements, transform)
    n = length(first(measurements))
    @assert all(y -> length(y) == n, measurements)
    estimate = slope(x, transform(measurements))
    leaveout = map(1:n) do j
        subset = [v[setdiff(1:n, j)] for v in measurements]
        slope(x, transform(subset))
    end
    e = sqrt((n - 1) / n * sum(abs2, leaveout .- avg(leaveout)))
    return estimate, e
end

function load_wave(path)
    lines = readlines(path)
    names = Tuple(Symbol.(split(first(lines), ',')))
    return [NamedTuple{names}(Tuple(parse.(Float64, split(s, ',')))) for s in lines[2:end]]
end

function score(out)
    data = load_wave(joinpath(out, "wave.csv"))
    @assert length(data) == 512
    good = Ref(0)
    bad = Ref(0)
    small, large = 2.0^-18, 2.0^-7
    function samples(key, N, M, k, T; A = small, n = 32)
        rows = filter(
            row -> row.N == N && row.M == M && row.inverse_h == k && row.T == T && row.A == A,
            data,
        )
        @assert length(rows) >= n
        x = rows[1:n]
        @assert all(j -> x[j].seed == 760000 + N + j + (A == large ? 100000 : 0), 1:n)
        return [getproperty(row, key) for row in x]
    end
    gates_path = joinpath(out, "gates.csv")
    ispath(gates_path) && error("refusing to overwrite gates")
    open(gates_path, "w") do io
        println(io, "test,observed,reference,error,se,lower,upper,status")
        function gate(id, measured, reference, se, lo, hi)
            err = measured - reference
            ok = all(isfinite, (measured, reference, se)) && lo <= err <= hi
            ok ? (good[] += 1) : (bad[] += 1)
            row = join((id, measured, reference, err, se, lo, hi, ok ? "PASS" : "FAIL"), ',')
            println(io, row)
            flush(io)
            if !ok ||
               startswith(id, "slope") ||
               startswith(id, "wrong") ||
               startswith(id, "hold") ||
               startswith(id, "finest")
                println(row)
            end
        end
        function compare(id, xs, ref, limit)
            gate(id, avg(xs), ref, sem(xs), -limit, limit)
        end
        function slope_gate(id, x, levels, transform, expected, tol_neg, tol_pos, max_se)
            p, se = fit_with_se(x, levels, transform)
            gate("slope_$id", p, expected, se, -tol_neg, tol_pos)
            gate("slope_$(id)_SE", se, 0, 0, 0, max_se)
            println("95% slope $id ", (p - 1.96 * se, p + 1.96 * se))
        end

        for (T, nodes) in ((0.5, 32), (1.0, Inf), (2.5, Inf))
            ref = continuous(T; nodes)
            coarse = continuous(T; nodes, steps_per_unit = 2048)
            gap = maximum(abs, values(ref) .- values(coarse))
            gate("RK4_$(T)_$nodes", gap, 0, 0, 0, 1e-11)
        end
        for (M, k) in ((32, 8), (32, 16), (32, 32), (32, 64), (4, 16), (8, 16), (16, 16))
            id = "M$(M)_k$k"
            pred = split_wave(0.5, 1 / k; nodes = M)
            xs = samples(:F, 16384, M, k, 0.5)
            compare("discrete_F_$id", xs, pred.F, 0.0005 + 4.5 * sem(xs))
            b = samples(:b, 16384, M, k, 0.5)
            compare(
                "discrete_b_$id",
                b,
                pred.b,
                4.5 * sqrt(pred.variance / (16384 * 32)) + 1 / 16384,
            )
        end

        ks = [8, 16, 32, 64]
        time_F = [samples(:F, 16384, 32, k, 0.5) for k in ks]
        fixed_M = continuous(0.5; nodes = 32).F
        for i in eachindex(time_F)
            y = time_F[i]
            gate("time_bias_k$(ks[i])", avg(y), fixed_M, sem(y), nextfloat(0.0), Inf)
            if i > 1
                diff = time_F[i-1] .- y
                gate("time_decreasing_$(ks[i])", avg(diff), 0, sem(diff), nextfloat(0.0), Inf)
            end
        end
        lastF = last(time_F)
        gate(
            "finest_time",
            avg(lastF),
            fixed_M,
            sem(lastF),
            nextfloat(2 * sem(lastF)),
            prevfloat(0.002),
        )
        slope_gate(
            "time",
            1 ./ ks,
            time_F,
            levels -> abs.(avg.(levels) .- fixed_M),
            1,
            0.2,
            0.4,
            0.2,
        )

        Ms = [4, 8, 16, 32]
        mesh_F = [samples(:F, 16384, M, 16, 0.5) for M in Ms]
        differences = [mesh_F[i+1] .- mesh_F[i] for i = 1:3]
        for (i, delta) in enumerate(differences)
            gate(
                "mesh_difference_M$(Ms[i])",
                avg(delta),
                0,
                sem(delta),
                nextfloat(2 * sem(delta)),
                Inf,
            )
        end
        fixed_h = split_wave(0.5, 1 / 16).F
        compare("finest_mesh", last(mesh_F), fixed_h, 0.002)
        slope_gate("mesh", 1 ./ Ms[1:3], differences, levels -> avg.(levels), 2, 0.25, 0.25, 0.1)

        Ns = [1024, 4096, 16384]
        for key in (:F, :b)
            levels = [samples(key, N, 16, 16, 0.5; n = 64) for N in Ns]
            for (j, N) in enumerate(Ns)
                x = levels[j]
                gate(
                    "noise_SD_$(key)_$N",
                    sd(x),
                    0,
                    0,
                    nextfloat(0.0),
                    j == 1 ? Inf : prevfloat(sd(levels[j-1])),
                )
                if key == :b
                    pred = split_wave(0.5, 1 / 16; nodes = 16)
                    sigma = sqrt(pred.variance / N)
                    compare("particle_b_$N", x, pred.b, 4.5 * sigma / 8 + 1 / N)
                    gate("particle_b_SD_ratio_$N", sd(x) / sigma, 1, 0, -0.4, 0.4)
                end
            end
            slope_gate("noise_$key", 1 ./ Ns, levels, a -> sd.(a), 0.5, 0.2, 0.2, 0.12)
        end

        for key in (:F, :C)
            x = samples(key, 16384, 32, 8, 1.0)
            limit = 0.001 + 4.5 * sem(x)
            target = getproperty(split_wave(1.0, 1 / 8; nodes = 32), key)
            compare("correct_$key", x, target, limit)
            wrong_methods = key == :F ? (:reverse, :uncorrected, :suppress) : (:fullkick,)
            for wrong in wrong_methods
                faulty = getproperty(split_wave(1.0, 1 / 8; nodes = 32, wrong), key)
                # Positive separation must exceed the same band used for the correct prediction.
                gate("wrong_$(wrong)_$key", abs(avg(x) - faulty), 0, sem(x), nextfloat(limit), Inf)
                println(
                    "challenge $wrong measured=",
                    avg(x),
                    " correct=",
                    target,
                    " wrong=",
                    faulty,
                )
            end
        end

        for (A, N, n) in ((small, 16384, 32), (large, 8192, 16)), T in (1.0, 2.5)
            id = A == small ? "linear_T$T" : "finite_T$T"
            x(key) = samples(key, N, 32, 32, T; A, n)
            pred = continuous(T)
            for key in (:F, :Q, :C, :b, :W)
                y = x(key)
                compare("hold_$(id)_$key", y, getproperty(pred, key), 0.010)
                gate("precision_$(id)_$key", sem(y), 0, 0, 0, prevfloat(0.0025))
            end
            energy = abs.(x(:defect))
            gate("hold_$(id)_abs_energy", avg(energy), 0, sem(energy), 0, 0.010)
            gate("hold_$(id)_max_energy", maximum(energy), 0, 0, 0, 0.020)
            if T == 1.0
                gate("hold_$(id)_minF", minimum(x(:F)), 0, 0, nextfloat(0.5), Inf)
                if A == large
                    gate("hold_$(id)_crossings", minimum(x(:crossings)), 0, 0, 1, Inf)
                end
            else
                gate("hold_$(id)_maxF", maximum(x(:F)), 0, 0, -Inf, prevfloat(-0.15))
            end
        end
    end
    for key in (:maxprime, :recoil, :loss, :peak_field)
        println("max ", key, " ", maximum(row -> getproperty(row, key), data))
    end
    println("seed observations ", length(data), " passed ", good[], " failed ", bad[])
    println("peak bytes ", Sys.maxrss())
    iszero(bad[]) || error("failed scientific criteria")
end

if abspath(PROGRAM_FILE) == @__FILE__
    score(only(ARGS))
end
