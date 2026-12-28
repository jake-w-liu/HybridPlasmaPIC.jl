# Run with two, four or eight ranks and one Julia and BLAS thread.
using HybridPlasmaPIC, Random, Test, Statistics
import MPI, PencilArrays, PencilFFTs, LinearAlgebra

ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const NP = Int(MPI.Comm_size(COMM))
const INDEX = Int(MPI.Comm_rank(COMM))
@assert NP in (2, 4, 8) && Threads.nthreads() == LinearAlgebra.BLAS.get_num_threads() == 1
const N = (3, 9, 5)
const L = (1.5, 8.0, 2.5)
const V = prod(L)
const A = 1 / 8
const S = sinpi(1 / N[2])^2
const LIMIT = 1e-11
const LEVELS = (256, 1024, 4096)
const SEEDS = 89101:89132
const INTERVALS = (1 / 32, 1 / 64, 1 / 128)
largest(x) = MPI.Allreduce(x, max, COMM)
total(x) = MPI.Allreduce(x, +, COMM)

function prepare(grid, x, m, pol)
    function population(charge)
        ids = (INDEX+1):NP:m
        ps = ParticleSet{3,Float64}(length(ids); q = charge, m = 1)
        for (i, id) in enumerate(ids)
            ps.id[i] = id
            ps.weight[i] = V / m
            for k = 1:3
                ps.x[k][i] = x[k, id]
            end
        end
        return ps
    end
    species = [population(-1), population(1)]
    state = distributed_implicit_empic(
        grid,
        species;
        mobile = [true, false],
        c = 2.0,
        nonlinear_atol = LIMIT,
        nonlinear_rtol = 0,
        memory = 5,
    )
    ex, _, ez = map(PencilArrays.global_view, state.fields.E)
    for i in CartesianIndices(ex)
        z = A * cispi(2pol * (i[2] - 1) / N[2])
        ex[i], ez[i] = imag(z), real(z)
    end
    return init!(state, species)
end

function check_ids(state, m, x)
    bad = false
    for (s, ps) in enumerate(state.owners)
        seen = zeros(Int, m)
        for (p, key) in enumerate(ps.id)
            id = Int(key)
            if !(1 <= id <= m)
                bad = true
                continue
            end
            seen[id] += 1
            bad |= ps.weight[p] != V / m
            if s == 2
                bad |= any(d -> ps.x[d][p] != x[d, id] || !iszero(ps.v[d][p]), 1:3)
            end
        end
        bad |= !all(isone, total(seen))
    end
    return iszero(largest(Int(bad)))
end

function motion(state, x, h, pol)
    ps = state.owners[1]
    deviations = (0.0, 0.0, 0.0, 0.0)
    for (p, id) in enumerate(ps.id)
        j = x[2, id] * N[2] / L[2]
        cell = floor(Int, j)
        a = j - cell
        phase(i) = cispi(2pol * i / N[2])
        f = (1 - a) * phase(cell) + a * phase(cell + 1)
        v = complex(ps.v[3][p], ps.v[1][p]) / (A * h)
        vz = ps.v[2][p] / (A * h)
        # Exact initial gather and three deliberately different forces.
        deviation(u) = hypot(abs(v + u), vz)
        deviations =
            max.(deviations, (deviation(f), deviation(-f), deviation(phase(j)), deviation(conj(f))))
    end
    return map(largest, deviations)
end

function measure(grid, m, seed, x, h, target)
    pol = iseven(seed) ? 1 : -1
    MPI.Barrier(COMM)
    init = @timed prepare(grid, x, m, pol)
    st = init.value
    MPI.Barrier(COMM)
    solve = @timed step!(st, st.owners, h)
    MPI.Barrier(COMM)
    diag = @timed implicit_em_diagnostics(st)
    d = diag.value
    q = d.last_report
    scale = V * A^2 / 2
    estimated = Float64(d.kinetic) / (scale * h^2)
    work = Float64(q.particle_work) / scale
    constraint = max(q.gauss, q.continuity, q.magnetic_divergence)
    residual = max(q.velocity_residual, q.electric_residual, q.magnetic_residual)
    @test residual <= LIMIT
    @test constraint <= 256eps()
    @test st.step[] == 1 && st.time[] == h && d.particle_charge == 0
    @test abs(estimated * h^2 - work) <= 2e-8
    @test check_ids(st, m, x)
    drift = if h == last(INTERVALS)
        errors = motion(st, x, h, pol)
        @test abs(estimated - target) < 2e-4
        @test errors[1] < 0.0015
        @test all(>(0.0015), Base.tail(errors))
        errors
    else
        nothing
    end
    times = map(o -> largest(o.time), (init, solve, diag))
    bytes = map(o -> largest(o.bytes), (init, solve, diag))
    peak = largest(Int(Sys.maxrss()))
    if INDEX == 0
        println((;
            NP,
            m,
            seed,
            h,
            target,
            estimated,
            work,
            residual,
            constraint,
            drift,
            times,
            bytes,
            peak,
        ))
        flush(stdout)
    end
    return estimated
end

function series(grid, m)
    samples = map(SEEDS) do seed
        x = rand(Xoshiro(seed), 3, maximum(LEVELS))
        for k = 1:3
            x[k, :] .*= L[k]
        end
        target = mean(1 - 4S * a * (1 - a) for a in mod.(x[2, 1:m] .* (N[2] / L[2]), 1))
        observations = map(h -> measure(grid, m, seed, x, h, target), INTERVALS)
        extrapolated = (4observations[3] - observations[2]) / 3
        @test abs(extrapolated - target) < 1e-5
        (; target, observations, extrapolated)
    end
    err = [mean(abs(s.observations[j] - s.target) for s in samples) for j = 1:3]
    orders = log2.(err[1:2] ./ err[2:3])
    @test all(z -> 1.8 <= z <= 2.2, orders)
    dev = [s.extrapolated - (1 - 2S / 3) for s in samples]
    variance = 4S^2 / (45m)
    n = length(SEEDS)
    zmean = mean(dev) / sqrt(variance / n)
    zpower = (mean(abs2, dev) / variance - 1) / sqrt((2 - 6 / (7m)) / n)
    @test max(abs(zmean), abs(zpower)) <= 3.5
    measured = sqrt(mean(abs2, dev))
    INDEX == 0 &&
        println((; NP, m, err, orders, zmean, zpower, measured, expected = sqrt(variance)))
    return dev
end

function decay(lo, hi)
    return log(mean(abs2, lo) / mean(abs2, hi)) / (2log(last(LEVELS) / first(LEVELS)))
end
@testset "Independent spatial samples" begin
    INDEX == 0 && println((;
        VERSION,
        NP,
        mpi = pkgversion(MPI),
        pencils = pkgversion(PencilArrays),
        transforms = pkgversion(PencilFFTs),
    ))
    grid = distributed_fourier_grid(N, L; process_grid = (2, NP ÷ 2))
    lo, mid, hi = map(m -> series(grid, m), LEVELS)
    exponent = decay(lo, hi)
    jack = map(eachindex(lo)) do j
        keep = eachindex(lo) .!= j
        decay(lo[keep], hi[keep])
    end
    se = std(jack; corrected = false) * sqrt(length(jack) - 1)
    INDEX == 0 && println((; NP, exponent, se))
    @test 0.3 <= exponent <= 0.7
end
