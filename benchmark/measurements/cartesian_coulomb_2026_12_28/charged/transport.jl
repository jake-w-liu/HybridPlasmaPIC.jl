# Run from the repository root, outside MPI, in the physical CUDA project.
include(joinpath(@__DIR__, "portable", "moments.jl"))
include(joinpath(@__DIR__, "portable", "header.jl"))
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
BLAS.set_num_threads(1)
const STEPS = 4
const HSTEP = SPAN / STEPS
const VSHIFT = inv(HSTEP)
const ENSEMBLE = 41671:41678
const GRIDS = ((16384,), (128, 128), (32, 32, 16))
# j is the original, one-based index. A marker group shifts one node
# per step and the tracer charge wave advances by two.
wave(j) = (0, 1, 0, -1)[mod1(j, 4)]
charge(j) = (8, 0, -8, 0)[mod1(j, 4)]
impulse(j, k) = (wave(j - k + 1) + wave(j - k)) / 2
widths(n) = ntuple(d -> d == length(n) ? 1.0 : d == 1 ? 1.5 : 2.0, length(n))

function transition()
    a, b, x = RATE ./ STEPS
    edge(i, j, s) = event(i, j, s, false)
    small = edge(4, 5, b)
    large = zeros(NVAR, NVAR)
    cross = zeros(NVAR, NVAR)
    for (i, j, l) in PERMS
        large .+= (edge(l, i, a) * edge(j, l, a) * edge(i, j, a)) / 6
        for (p, q) in ((4, 5), (5, 4))
            cross .+= (edge(l, p, 1.5x) * edge(j, q, 3x) * edge(i, p, 1.5x)) / 12
        end
    end
    return cross * small * large
end
function expected(sign)
    C = transition()
    result = zeros(6, 4, STEPS)
    for j = 1:4
        y = initial()
        for k = 1:STEPS
            y = C * (electric(sign(j, k), STEPS, false) * y)
            result[:, j, k] .= outputs(y)
        end
    end
    return result
end

function moving(n::NTuple{D}, T, seed) where {D}
    dx = widths(n)
    volume = prod(dx)
    rows = map(1:3) do s
        count = (3, 2, 1)[s]
        p = ParticleSet{D,T}(count * prod(n); q = s == 1 ? -1 : 1, m = (1, 2, 4)[s])
        for (i, I) in enumerate(CartesianIndices(n)), u = 1:count
            z = count * (i - 1) + u
            p.weight[z] = (s == 3 ? 9 + charge(I[D]) : 1) * volume
            p.id[z] = 3prod(n) * (s - 1) + z
            for d = 1:D
                p.x[d][z] = (I[d] - 0.875) * dx[d]
            end
            if s == 3
                p.v[D][z] = 2VSHIFT
            else
                label = s == 1 ? u : 3 + u
                p.v[D][z] = VSHIFT + BEAM[label]
                p.v[mod1(D + 1, 3)][z] = SIDE[label]
            end
        end
        resident(p)
    end
    a, b, x = RATE
    coulomb_log = [a/4 x*4/9 0; x*4/9 b 0; 0 0 0]
    coulomb = (; seed, coulomb_log, weight_to_number = 8pi * 8^3 / SPAN, epsilon0 = 1, u_floor = 8)
    st = cuda_electrostatic_stepper(
        n,
        map(T, n .* dx),
        rows;
        dt = HSTEP,
        shape = NGP(),
        background_charge = -8,
        coulomb,
    )
    return init!(st)
end

function receipts!(sum1, sum2, s, n::NTuple{D}, T, k) where {D}
    phase = s.coulomb_source.phase
    @test (s.step, s.time, s.schema) == (k, k * HSTEP, 6)
    @test (phase.total_triplets, phase.total_pair_events, phase.cross.total_pair_events) ==
          (k * prod(n), 4k * prod(n), 3k * prod(n))
    xerr = eerr = perr = kerr = totalerr = qerr = maximum_speed = 0.0
    u, r = zeros(5), zeros(5)
    for (i, I) in enumerate(CartesianIndices(n))
        j = I[D]
        qerr = max(qerr, abs(Float64(s.fields.rho[I]) - charge(j - 2k)))
        for (a, p) in enumerate(s.species), z = 1:(3, 2, 1)[a], d = 1:D
            offset = d == D ? (a == 3 ? 2k : k) : 0
            target = I[d] - 0.875 + offset
            pos = Float64(p.x[d][(3, 2, 1)[a]*(i-1)+z]) / widths(n)[d]
            xerr = max(xerr, abs(rem(pos - target, n[d], RoundNearest)))
        end
        fill!(r, 0)
        energy = 0.0
        for d = 1:3
            field = d == D ? EMAX * wave(j - 2k) : 0.0
            eerr = max(eerr, abs(Float64(s.fields.E[d][I]) - field))
            force = d == D ? EMAX * HSTEP * sum(t -> impulse(j, t), 1:k) : 0.0
            momentum = accumulated = 0.0
            for m = 1:5
                a = m <= 3 ? 1 : 2
                z = m <= 3 ? 3(i - 1) + m : 2(i - 1) + m - 3
                shift = d == D ? VSHIFT : 0.0
                before = Float64(s.coulomb_source.before[a][d][z]) - shift
                after = Float64(s.species[a].v[d][z]) - shift
                initial_value = d == D ? BEAM[m] : d == mod1(D + 1, 3) ? SIDE[m] : 0.0
                momentum += MASS[m] * (after - before)
                energy += MASS[m] * (after - before) * (after + before) / 2
                accumulated += MASS[m] * (after - initial_value - ACC[m] * force)
                if d == D
                    u[m] = after
                else
                    r[m] += after^2
                end
            end
            perr = max(perr, abs(momentum))
            totalerr = max(totalerr, abs(accumulated))
        end
        kerr = max(kerr, abs(energy))
        maximum_speed = max(maximum_speed, sqrt(maximum(u[m]^2 + r[m] for m = 1:5)))
        ua, ub = (u[1] + u[2] + u[3]) / 3, (u[4] + u[5]) / 2
        vals = (
            ua - ub,
            ((u[1] - ua)^2 + (u[2] - ua)^2 + (u[3] - ua)^2) / 3,
            ((u[4] - ub)^2 + (u[5] - ub)^2) / 2,
            (r[1] + r[2] + r[3]) / 3,
            (r[4] + r[5]) / 2,
            ua * ub,
        )
        for m = 1:6
            sum1[m, mod1(j, 4), k] += vals[m]
            sum2[m, mod1(j, 4), k] += vals[m]^2
        end
    end
    @test iszero(qerr) && eerr <= 32eps(T)
    @test xerr < 0.21 && maximum_speed < 3.0
    # Subtracting the common velocity after storage retains its spacing.
    spacing = eps(T(VSHIFT))
    @test perr <= 96spacing && kerr <= 256spacing && totalerr <= 64k * spacing
    return (xerr, eerr, perr, kerr, totalerr, maximum_speed)
end

function continue_trial(n, T)
    seed = first(ENSEMBLE)
    st = moving(n, T, seed)
    step!(st)
    step!(st)
    current = snapshot(st)
    mktempdir() do dir
        paths = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(paths[1], st)
        archive_run(paths[2], st; rng_seed = seed)
        step!(st)
        step!(st)
        target = snapshot(st)
        for (load!, path) in zip((load_checkpoint!, load_archive!), paths)
            resumed = moving(n, T, seed)
            load!(resumed, path)
            @test isequal(snapshot(resumed), current)
            step!(resumed)
            step!(resumed)
            @test isequal(snapshot(resumed), target)
        end
    end
end
function run_transport(n, T, reference, wrong)
    s1, s2 = zeros(6, 4, STEPS), zeros(6, 4, STEPS)
    maxima = ntuple(_ -> 0.0, 6)
    for seed in ENSEMBLE
        st = moving(n, T, seed)
        for k = 1:STEPS
            if seed == first(ENSEMBLE) && k == 3
                copies = transfers(() -> step!(st))
                @test 0 < copies.downloaded < 4096 && copies.uploaded == 0
                println((; n, T, copies))
            else
                step!(st)
            end
            maxima = max.(maxima, receipts!(s1, s2, snapshot(st), n, T, k))
        end
    end
    N = length(ENSEMBLE) * prod(n) ÷ 4
    means = s1 ./ N
    se = sqrt.((s2 ./ N .- means .^ 2) ./ (N - 1))
    score(x) = maximum(abs, (means .- x) ./ se)
    misses = map(score, wrong)
    residual = score(reference)
    println((; n, T, N, maxima, residual, misses, means, se))
    flush(stdout)
    @test all(isfinite, se) && minimum(se) > 0
    @test residual <= 5 && minimum(misses) > 8
end

println((;
    VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
@testset "Coulomb pairs crossing a translating charge mode" begin
    reference = expected(impulse)
    wrong = map(
        expected,
        (
            (j, k) -> wave(j),
            (j, k) -> wave(j - k + 1),
            (j, k) -> wave(j - k),
            (j, k) -> impulse(j, -k + 1),
            (j, k) -> 0,
        ),
    )
    for n in GRIDS, T in (Float32, Float64)
        continue_trial(map(x -> min(16, x), n), T)
        run_transport(n, T, reference, wrong)
        GC.gc()
    end
end
