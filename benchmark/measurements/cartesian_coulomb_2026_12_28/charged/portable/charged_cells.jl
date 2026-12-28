# Standalone at repository root, with HybridPlasmaPIC and CUDA in the project.
include(joinpath(@__DIR__, "moments.jl"))
using HybridPlasmaPIC
import CUDA
BLAS.set_num_threads(1)
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
const SEEDS = 22871:22878
const CELLS = 16384
const MESHES = ((CELLS,), (128, 128), (32, 32, 16))
const CONTINUOUS = predict(0)
const REFS = map(predict, LEVELS)
const FAULTS = (
    (; reuse = false),
    (; half = false),
    (; withfield = false),
    (; rates = (0.125, 0.0375, 0.125)),
    (; rates = (0.025, 0.1875, 0.125)),
)
const WRONG = map(f -> predict(2; f...), FAULTS)
plane(j) = (0, 1, 0, -1)[mod1(j, 4)]
charge(j) = (8, 0, -8, 0)[mod1(j, 4)]
widths(n) = ntuple(i -> i == length(n) ? 1.0 : i == 1 ? 1.5 : 2.0, length(n))

function build(n::NTuple{D}, T, k, seed) where {D}
    dx = widths(n)
    volume = prod(dx)
    rows = map(1:3) do s
        count = (3, 2, 1)[s]
        p = ParticleSet{D,T}(count * prod(n); q = s == 1 ? -1 : 1, m = (1, 2, 4)[s])
        for (i, I) in enumerate(CartesianIndices(n)), u = 1:count
            z = count * (i - 1) + u
            p.weight[z] = (s == 3 ? 9 + charge(I[D]) : 1) * volume
            p.id[z] = 3 * prod(n) * (s - 1) + z
            for d = 1:D
                p.x[d][z] = (I[d] - 0.75) * dx[d]
            end
            if s != 3
                label = s == 1 ? u : 3 + u
                p.v[D][z] = BEAM[label]
                p.v[mod1(D + 1, 3)][z] = SIDE[label]
            end
        end
        device(p)
    end
    a, b, x = RATE
    # log_ab = rate_ab * reduced_mass_ab^2. The active weight equals
    # the cell volume and the floor bounds every relative speed.
    coulomb_log = [a/4 x*4/9 0; x*4/9 b 0; 0 0 0]
    coulomb = (; seed, coulomb_log, weight_to_number = 8pi * 8^3 / SPAN, epsilon0 = 1, u_floor = 8)
    st = cuda_electrostatic_stepper(
        n,
        map(T, n .* dx),
        rows;
        dt = SPAN / k,
        shape = NGP(),
        background_charge = -8,
        coulomb,
    )
    return init!(st)
end

function checkcells(s, n::NTuple{D}, T, k) where {D}
    phase = s.coulomb_source.phase
    @test s.step == k && s.time == SPAN && s.schema == 6
    @test phase.total_triplets == k * prod(n)
    @test phase.total_pair_events == 4k * prod(n)
    @test phase.cross.total_pair_events == 3k * prod(n)
    @test s.coulomb_source.before[3] === nothing
    a, b, tracer = s.species
    dx = widths(n)
    block = zeros(6, 3)
    block2 = zeros(6, 3)
    # Maximum absolute error over cells in the last scatter, and in
    # total momentum including every field impulse since initialization.
    err_p = err_k = err_force = err_e = err_q = excursion = 0.0
    u, r = zeros(5), zeros(5)
    out = zeros(6)
    for (i, I) in enumerate(CartesianIndices(n))
        sign = plane(I[D])
        err_q = max(err_q, abs(Float64(s.fields.rho[I]) - charge(I[D])))
        for (ps, w) in ((a, 3), (b, 2), (tracer, 1)), l = 1:w, d = 1:D
            z = w * (i - 1) + l
            excursion = max(excursion, abs(Float64(ps.x[d][z]) / dx[d] - (I[d] - 0.75)))
        end
        fill!(r, 0)
        delta_k = 0.0
        for d = 1:3
            field = d == D ? sign * EMAX : 0.0
            err_e = max(err_e, abs(Float64(s.fields.E[d][I]) - field))
            delta_p = 0.0
            total_p = 0.0
            for j = 1:5
                pop = j <= 3 ? 1 : 2
                z = j <= 3 ? 3(i - 1) + j : 2(i - 1) + j - 3
                old = Float64(s.coulomb_source.before[pop][d][z])
                new = Float64((pop == 1 ? a : b).v[d][z])
                delta_k += MASS[j] * (new - old) * (new + old) / 2
                delta_p += MASS[j] * (new - old)
                start = d == D ? BEAM[j] : d == mod1(D + 1, 3) ? SIDE[j] : 0.0
                total_p += MASS[j] * (new - start - ACC[j] * field * SPAN)
                if d == D
                    u[j] = new
                else
                    r[j] += new^2
                end
            end
            err_p = max(err_p, abs(delta_p))
            err_force = max(err_force, abs(total_p))
        end
        err_k = max(err_k, abs(delta_k))
        ma, mb = (u[1] + u[2] + u[3]) / 3, (u[4] + u[5]) / 2
        out[1] = ma - mb
        out[2] = ((u[1] - ma)^2 + (u[2] - ma)^2 + (u[3] - ma)^2) / 3
        out[3] = ((u[4] - mb)^2 + (u[5] - mb)^2) / 2
        out[4] = (r[1] + r[2] + r[3]) / 3
        out[5] = (r[4] + r[5]) / 2
        out[6] = ma * mb
        for j = 1:6
            block[j, sign+2] += out[j]
            block2[j, sign+2] += out[j]^2
        end
    end
    @test err_q == 0
    @test err_e <= 32eps(T)
    @test excursion < 0.25
    @test err_p <= 96eps(T)
    @test err_k <= 256eps(T)
    @test err_force <= 64k * eps(T)
    return (; block, block2, checks = (err_p, err_k, err_force, err_q, err_e, excursion))
end

function trial(n, T, k, seed)
    st = build(n, T, k, seed)
    if k == 16 && seed == first(SEEDS)
        for i = 1:4
            step!(st)
        end
        copies = transfers(() -> step!(st))
        @test 0 < copies.downloaded < 4096 && copies.uploaded < 4096
        samples = map(6:k) do _
            @timed begin
                step!(st)
                CUDA.synchronize()
            end
        end
        println((;
            kind = :cost,
            n,
            T,
            k,
            seed,
            copies,
            median_ms = 1e3median(getproperty.(samples, :time)),
            host_bytes = median(getproperty.(samples, :bytes)),
            device_live = CUDA.used_memory(),
            process_peak = Sys.maxrss(),
        ))
    else
        for i = 1:k
            step!(st)
        end
    end
    s = cuda_electrostatic_host_snapshot(st)
    return checkcells(s, n, T, k)
end

function study(n, T)
    @test prod(n) == CELLS
    errors = zeros(length(SEEDS), length(LEVELS))
    for (j, k) in enumerate(LEVELS)
        data = [trial(n, T, k, seed) for seed in SEEDS]
        checks = reduce((a, b) -> max.(a, b), getproperty.(data, :checks))
        count = (CELLS * length(SEEDS) / 4) .* [1 2 1]
        sample = sum(getproperty.(data, :block)) ./ count
        stderr = sqrt.((sum(getproperty.(data, :block2)) ./ count .- sample .^ 2) ./ (count .- 1))
        worst = maximum(abs, (sample .- REFS[j]) ./ stderr)
        @test worst <= 5
        if j == 1
            faults = map(y -> maximum(abs, (sample .- y) ./ stderr), WRONG)
            @test minimum(faults) > 8
            println((; kind = :faults, n, T, faults))
        end
        for (i, row) in enumerate(data)
            errors[i, j] = sum(row.block[1, :]) / CELLS - drift(CONTINUOUS)
        end
        println((;
            kind = :moments,
            n,
            T,
            k,
            sample,
            stderr,
            worst,
            checks,
            drift = drift(sample),
            response = signal(sample),
            seeded_errors = errors[:, j],
        ))
        flush(stdout)
        GC.gc()
    end
    ids = collect(eachindex(SEEDS))
    fit(rows) = power(LEVELS, abs.(vec(mean(errors[rows, :]; dims = 1))))
    slope = fit(ids)
    jack = [fit(setdiff(ids, [i])) for i in ids]
    uncertainty = std(jack; corrected = false) * sqrt(length(jack) - 1)
    println((; kind = :drift_order, n, T, slope, uncertainty))
    @test 0.70 <= slope <= 1.20
    flush(stdout)
end

println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
flush(stdout)
@testset "NGP charged cells with 3:2 cross reuse and self triplets" begin
    bound = sqrt(dot(MASS, BEAM .^ 2 + SIDE .^ 2)) + SPAN * EMAX * sqrt(dot(MASS, ACC .^ 2))
    @test 2bound < 8 && bound * SPAN < 0.25
    for n in MESHES, T in (Float32, Float64)
        study(n, T)
    end
end
