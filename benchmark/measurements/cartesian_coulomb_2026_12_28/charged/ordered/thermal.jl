# Run from the package root with CUDA outside MPI.
include("operators.jl")
include(joinpath(@__DIR__, "..", "portable", "header.jl"))
include(joinpath(pwd(), "benchmark", "support", "cuda_calls.jl"))
const SEEDS = 33201:33208
const GRIDS = ((16384,), (128, 128), (32, 32, 16))
wave(j) = (0, 1, 0, -1)[mod1(j, 4)]
charge(j) = (8, 0, -8, 0)[mod1(j, 4)]
widths(n) = ntuple(i -> i == length(n) ? 1.0 : i == 1 ? 1.5 : 2.0, length(n))

function model(n::NTuple{D}, T, k, seed; composed = true) where {D}
    dx = widths(n)
    volume = prod(dx)
    rows = map(1:3) do s
        c = (3, 2, 1)[s]
        p = ParticleSet{D,T}(c * prod(n); q = s == 1 ? -1 : 1, m = (1, 2, 4)[s])
        for (i, I) in enumerate(CartesianIndices(n)), u = 1:c
            z = c * (i - 1) + u
            p.weight[z] = volume * (s == 3 ? 9 + charge(I[D]) : 1)
            p.id[z] = 3prod(n) * (s - 1) + z
            for d = 1:D
                p.x[d][z] = (I[d] - 0.75) * dx[d]
            end
            if s < 3
                j = s == 1 ? u : 3 + u
                p.v[D][z] = BEAM[j]
                p.v[mod1(D + 1, 3)][z] = SIDE[j]
            end
        end
        resident(p)
    end
    a, b, x = RATE
    coulomb_log = [a/4 x*4/9 0; x*4/9 b 0; 0 0 0]
    coulomb = (; seed, coulomb_log, weight_to_number = 8pi * 8^3 / SPAN, epsilon0 = 1, u_floor = 8)
    bath = (; frequency = FREQ, temperature = THETA, seed)
    return init!(
        cuda_electrostatic_stepper(
            n,
            map(T, n .* dx),
            rows;
            dt = SPAN / k,
            shape = NGP(),
            background_charge = -8,
            coulomb,
            velocity_bath = composed ? bath : nothing,
            source_order = composed ? :bath_then_coulomb : nothing,
        ),
    )
end

function sample!(first, second, s, n::NTuple{D}, T, step, k) where {D}
    phase = s.coulomb_source.phase
    @test (s.step, s.time, s.schema) == (step, step * SPAN / k, 10)
    @test (phase.total_triplets, phase.total_pair_events, phase.cross.total_pair_events) ==
          (step * prod(n), 4step * prod(n), 3step * prod(n))
    @test s.coulomb_source.before[3] === nothing && all(isempty, s.bath_opening[3])
    dx = widths(n)
    u, side, out = zeros(5), zeros(5), zeros(6)
    dp = de = rho = field = displacement = bound = 0.0
    bathwork = 0.0
    bathimpulse = zeros(3)
    for (i, I) in enumerate(CartesianIndices(n))
        p = wave(I[D])
        rho = max(rho, abs(Float64(s.fields.rho[I]) - charge(I[D])))
        for (ps, c) in zip(s.species, (3, 2, 1)), j = 1:c, d = 1:D
            coordinate = Float64(ps.x[d][c*(i-1)+j]) / dx[d]
            displacement = max(displacement, abs(coordinate - (I[d] - 0.75)))
        end
        fill!(side, 0)
        energy = dk = 0.0
        for d = 1:3
            field = max(field, abs(Float64(s.fields.E[d][I]) - (d == D ? p * EMAX : 0.0)))
            momentum = 0.0
            for j = 1:5
                row = j <= 3 ? 1 : 2
                z = j <= 3 ? 3(i - 1) + j : 2(i - 1) + j - 3
                v = Float64(s.bath_opening[row][d][z])
                b = Float64(s.coulomb_source.before[row][d][z])
                w = Float64(s.species[row].v[d][z])
                energy += MASS[j] * b * b
                dk += MASS[j] * (w - b) * (w + b) / 2
                momentum += MASS[j] * (w - b)
                bathwork += MASS[j] * (b - v) * (b + v) / 2
                bathimpulse[d] += MASS[j] * (b - v)
                if d == D
                    u[j] = w
                else
                    side[j] += w * w
                end
            end
            dp = max(dp, abs(momentum))
        end
        # Any active pair has |v_i-v_j|^2 <= 2 sum m_i |v_i|^2.
        bound = max(bound, sqrt(2energy))
        de = max(de, abs(dk))
        step == k || continue
        a, b = (u[1] + u[2] + u[3]) / 3, (u[4] + u[5]) / 2
        out[1] = a - b
        out[2] = ((u[1] - a)^2 + (u[2] - a)^2 + (u[3] - a)^2) / 3
        out[3] = ((u[4] - b)^2 + (u[5] - b)^2) / 2
        out[4] = (side[1] + side[2] + side[3]) / 3
        out[5] = (side[4] + side[5]) / 2
        out[6] = a * b
        for j = 1:6
            first[j, p+2] += out[j]
            second[j, p+2] += out[j]^2
        end
    end
    @test rho == 0 && field <= 32eps(T)
    @test displacement < 0.25 && bound < 8
    @test dp <= 96eps(T) && de <= 256eps(T)
    scale = prod(n) * prod(dx)
    workerr = abs(s.bath_source.last_work / scale - bathwork / prod(n))
    imerr = maximum(abs, collect(s.bath_source.last_momentum) ./ scale .- bathimpulse ./ prod(n))
    @test max(workerr, imerr) < 2e-13
    return (rho, field, displacement, bound, dp, de, workerr, imerr)
end

function study(n, T)
    means = zeros(length(SEEDS), length(LEVELS))
    for (l, k) in enumerate(LEVELS)
        first, second = zeros(6, 3), zeros(6, 3)
        maxima = ntuple(_ -> 0.0, 8)
        for (j, seed) in enumerate(SEEDS)
            st = model(n, T, k, seed)
            old = sum(first[1, :])
            for step = 1:k
                step!(st)
                row = sample!(first, second, snapshot(st), n, T, step, k)
                maxima = max.(maxima, row)
            end
            means[j, l] = (sum(first[1, :]) - old) / prod(n)
        end
        count = (length(SEEDS) * prod(n) / 4) .* [1 2 1]
        sample = first ./ count
        se = sqrt.((second ./ count .- sample .^ 2) ./ (count .- 1))
        residual = maximum(abs, (sample .- FINITE[l]) ./ se)
        println((; n, T, k, maxima, residual, sample, se))
        @test residual <= 5
        if l == 1
            controls = map(w -> maximum(abs, (sample .- w) ./ se), WRONG_ORDER)
            println((; n, T, controls))
            @test minimum(controls) > 8
        end
        flush(stdout)
        GC.gc()
    end
    fit(ids) = power(LEVELS, abs.(vec(mean(means[ids, :]; dims = 1)) .- drift(EXACT)))
    ids = collect(eachindex(SEEDS))
    slope = fit(ids)
    uncertainty =
        std([fit(setdiff(ids, [j])) for j in ids]; corrected = false) * sqrt(length(ids) - 1)
    println((; n, T, slope, uncertainty, means))
    @test 0.70 <= slope <= 1.20
end

function measured(n, T, composed)
    st = model(n, T, 16, 117; composed)
    for _ = 1:4
        step!(st)
    end
    copies = transfers(() -> step!(st))
    @test copies.uploaded == 0 && 0 < copies.downloaded < 4096
    samples = map(6:16) do _
        @timed begin
            step!(st)
            CUDA.synchronize()
        end
    end
    println((;
        n,
        T,
        composed,
        copies,
        ms = 1e3median(getproperty.(samples, :time)),
        host_bytes = median(getproperty.(samples, :bytes)),
        live = CUDA.used_memory(),
        peak = Sys.maxrss(),
    ))
    return copies
end

if abspath(PROGRAM_FILE) == @__FILE__
    @show VERSION Threads.nthreads() BLAS.get_num_threads() pkgversion(CUDA) CUDA.name(
        CUDA.device(),
    )
    verify_theory()
    @testset "Electric field, bath and Coulomb $n $T" for n in GRIDS, T in (Float32, Float64)
        study(n, T)
        before = measured(n, T, false)
        after = measured(n, T, true)
        @test after.internal == before.internal
        flush(stdout)
    end
end
