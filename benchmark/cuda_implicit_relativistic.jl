# A spatially uniform plasma mode with proper velocity, charge of both
# signs, three nonzero current components and a large drift across cells.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA hardware required")
CUDA.allowscalar(false)
include("../test/device/support/cuda_implicit_yee_em.jl")

const D = (0.8, 0.48, -0.36)
const WIDTH = 4.0
const LIGHT = 3.0

function uniform(n, markers, h, rel)
    dx = WIDTH / n
    v = rel ? 4.0 : 2.4
    populations = map((1, -1)) do sign
        p = ParticleSet{1,Float64}(n * markers; q = sign, m = 1)
        only(p.x) .= ((0:(n*markers-1)) .+ 0.5) .* (dx / markers)
        p.weight .= dx / markers
        for d = 1:3
            p.v[d] .= sign * v * D[d]
        end
        resident(p)
    end
    init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (WIDTH,),
            collect(populations);
            dt = h,
            c = LIGHT,
            kinematics = rel ? :relativistic : :nonrelativistic,
            max_crossings = n == 8 ? 0 : 6,
            E = map(a -> device(fill(a / 4, n)), D),
            mean_electric_x = D[1] / 4,
            rtol = 1e-12,
            atol = 5e-14,
        ),
    )
end

# The longitudinal and transverse responses coincide for a uniform
# curl-free field. E and p stay parallel to the initial beam.
function reference(rel, count)
    speed(p) = rel ? p / hypot(1, p / LIGHT) : p
    rhs(y) = [y[2], -2speed(y[1]), speed(y[1])]
    y = [rel ? 4.0 : 2.4, 0.25, 0.0]
    dt = 0.25 / count
    for _ = 1:count
        a = rhs(y)
        b = rhs(y + dt / 2 * a)
        c = rhs(y + dt / 2 * b)
        d = rhs(y + dt * c)
        y += dt / 6 * (a + 2b + 2c + d)
    end
    return y
end

function check(st, rel)
    a = snapshot(st)
    n = a.configuration.n
    @test a.time == 0.25
    p, e, x = reference(rel, 2048)
    dp = dx = de = 0.0
    for ps in a.species
        m = length(ps.weight)
        origin = ((0:(m-1)) .+ 0.5) .* (WIDTH / m)
        offset = only(ps.x) .- origin .- ps.q * D[1] * x
        dx = max(dx, maximum(abs, rem.(offset, WIDTH, RoundNearest)))
        for d = 1:3
            dp = max(dp, maximum(abs, ps.v[d] .- ps.q * p * D[d]))
            de = max(de, maximum(abs, a.fields.E[d] .- e * D[d]))
            @test maximum(abs, a.fields.B[d]) < 2e-12
        end
    end
    r = cuda_implicit_yee_em_host_diagnostics(st).latest
    @test maximum(abs, a.fields.rho) < 1e-10
    @test max(r.velocity_residual, r.ampere_residual, r.faraday_residual, r.continuity, r.gauss) <
          1.1e-12
    @test abs(r.work.energy_defect) < 1e-10
    @test abs(r.work.assembly_defect) < 1e-11
    error = max(dp, de, dx)
    println((;
        n,
        rel,
        a.step,
        dp,
        de,
        dx,
        error,
        r.gauss,
        r.continuity,
        r.iterations,
        energy_defect = Float64(r.work.energy_defect),
    ))
    return error
end

function refinement()
    @test maximum(abs, reference(true, 2048) - reference(true, 1024)) < 5e-14
    @test abs(reference(true, 2048)[2] - reference(false, 2048)[2]) > 0.001
    for n in (8, 128)
        errs = map((4, 8, 16, 32)) do count
            st = uniform(n, 1, 0.25 / count, true)
            foreach(_ -> step!(st), 1:count)
            check(st, true)
        end
        orders = log2.(errs[1:end-1] ./ errs[2:end])
        println((; n, orders))
        @test all(1.94 .< orders .< 2.06)
        @test last(errs) < 1e-5
    end
end

function costs(n, policy, pair, dir)
    rel = policy === :proper
    setup() = uniform(n, 8, 1 / 64, rel)
    function sample(f, op, trial)
        r = CUDA.@timed f()
        println((;
            n,
            policy,
            pair,
            op,
            trial,
            r.time,
            r.cpu_bytes,
            r.gpu_bytes,
            peak = Sys.maxrss(),
        ))
        return r.value
    end
    st = setup()
    for trial = 1:3
        st = sample(setup, :setup, trial)
    end
    run!() = step!(st)
    foreach(_ -> run!(), 1:3)
    GC.gc(true)
    CUDA.synchronize()
    for i = 1:13
        sample(run!, :step, i)
    end
    @test check(st, rel) < 1e-4
    saved = snapshot(st)
    target = setup()
    raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_implicit_yee_em_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(target, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 99)),
        (:resume, () -> load_archive!(target, archive)),
    )
        for i = 0:3
            sample(f, op, i)
        end
        op in (:load, :resume) && @test isequal(snapshot(target), saved)
    end
    if pair == 1
        trace = (CUDA.@profile external = false step!(st)).device
        counts = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            name = strip(trace.name[i])
            startswith(name, "[copy ") || continue
            key = (name, Int(trace.size[i]))
            counts[key] = get(counts, key, 0) + 1
        end
        isempty(counts) && error("CUPTI recorded no copies")
        for ((direction, bytes), calls) in sort!(collect(counts); by = first)
            println((; n, policy, direction, bytes, calls))
        end
    end
    flush(stdout)
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
if isempty(ARGS)
    @testset "Implicit proper momentum and physical trajectory" refinement()
elseif ARGS == ["--cost"]
    @testset "Implicit proper momentum services and transfers" begin
        policies = (:classical, :proper)
        for pair = 0:2
            for policy in (isodd(pair) ? reverse(policies) : policies), n in (8, 128)
                mktempdir(dir -> costs(n, policy, pair, dir))
            end
        end
    end
else
    error("pass --cost or no arguments")
end
