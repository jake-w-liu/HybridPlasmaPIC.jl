# Longitudinal plasma oscillator and an independent Gauss quadrature
# of every lifted particle impulse for the periodic multi-cell solver.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA hardware required")
CUDA.allowscalar(false)
include("../test/device/support/cuda_implicit_yee_em.jl")

const DX = 1 / 8
function beam(n, ppc, speed, h, limit; periods = 1)
    p = ParticleSet{1,Float64}(n * ppc; q = -1, m = 1)
    p.x[1] .= ((0:(n*ppc-1)) .+ 1 / 2) .* (DX / ppc)
    p.v[1] .= speed
    p.weight .= DX / ppc
    return init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (n * DX,),
            resident(p);
            dt = h,
            max_crossings = limit,
            max_periods = periods,
            c = 16.0,
            background_charge = 1.0,
            atol = 5e-14,
            rtol = 1e-13,
        ),
    )
end

function check_beam(st, speed, h)
    a = snapshot(st)
    theta = 2a.step * atan(h / 2)
    n, p = a.configuration.n, only(a.species)
    len = n * DX
    initial = ((0:(length(p.weight)-1)) .+ 1 / 2) .* (len / length(p.weight))
    pos_error = maximum(abs, rem.(only(p.x) .- initial .- speed * sin(theta), len, RoundNearest))
    v_error = maximum(abs, p.v[1] .- speed * cos(theta))
    e_error = maximum(abs, a.fields.E[1] .- speed * sin(theta))
    @test max(pos_error, v_error, e_error) < 1.0e-10
    @test max(a.latest.gauss, a.latest.continuity) < 1.0e-11
    work = cuda_implicit_yee_em_host_diagnostics(st).latest.work
    @test abs(work.assembly_defect) < 1.0e-11 * len
    @test abs(work.energy_defect) < 1.0e-10 * len
    err = maximum(abs, a.fields.E[1] .- speed * sin(h * a.step))
    println((;
        n,
        speed,
        h,
        a.step,
        pos_error,
        v_error,
        e_error,
        err,
        a.latest.gauss,
        a.latest.continuity,
        work_per_length = Float64(work.energy_defect) / len,
    ))
    return err
end

# Centered cardinal cubics for nodes and quadratics for the intervening
# faces. Two-point Gauss is exact after cutting the orbit at integer knots.
cardinal3(x) = x >= 2 ? 0.0 : x >= 1 ? (2 - x)^3 / 6 : (4 - 6x^2 + 3x^3) / 6
cardinal2(x) = x >= 1.5 ? 0.0 : x >= 0.5 ? (1.5 - x)^2 / 2 : 0.75 - x^2

function quadrature(a, h)
    n = a.configuration.n
    dx = a.configuration.dx
    reference = ntuple(_ -> zeros(n), 3)
    spans = Int[]
    for (old, p) in zip(a.opening.particles, a.species), j in eachindex(p.weight)
        x = old[1][j] / dx
        y = only(p.x)[j] / dx
        mover = get(a.configuration, :relativistic_mover, nothing)
        denominator = if mover === nothing
            2.0
        else
            g0 = sqrt(1 + sum(d -> old[d+1][j]^2, 1:3) / mover^2)
            g1 = sqrt(1 + sum(d -> p.v[d][j]^2, 1:3) / mover^2)
            g0 + g1
        end
        u = ntuple(d -> (old[d+1][j] + p.v[d][j]) / denominator, 3)
        y += n * round(Int, (x + h * u[1] / dx - y) / n)
        push!(spans, floor(Int, y) - floor(Int, x))
        charge = p.q * p.weight[j]
        lo, hi = minmax(x, y)
        cuts = [lo; collect((floor(Int, lo)+1):(ceil(Int, hi)-1)); hi]
        for (left, right) in zip(cuts, Iterators.drop(cuts, 1))
            for sign in (-1, 1)
                z = (left + right) / 2 + sign * (right - left) / sqrt(12.0)
                share = iszero(hi - lo) ? 0.5 : (right - left) / (2 * (hi - lo))
                for k = (floor(Int, z)-1):(floor(Int, z)+2)
                    i = mod(k, n) + 1
                    reference[1][i] += charge * (y - x) * share * cardinal2(abs(z - k - 1 / 2))
                    for d = 2:3
                        reference[d][i] += charge * h * u[d] * share * cardinal3(abs(z - k)) / dx
                    end
                end
            end
        end
    end
    errors = ntuple(d -> maximum(abs, reference[d] - a.impulse[d]), 3)
    println((; n, spans, errors))
    @test maximum(errors) < 1e-13
    return spans
end

function science()
    @testset "One complete winding plus two partial cells" begin
        for n in (6, 9), s in (-1, 1)
            p = ParticleSet{1,Float64}(6; q = -1, m = 1)
            p.x[1] .= (0, 1 / 8, 0.5, 1.75, n - 0.5, n - 0.25)
            p.v[1] .= s .* (0.0, 0.25, 1.5, 2.5, n - 0.25, n - 0.01)
            p.v[2] .= 0.5
            p.v[3] .= -0.25
            p.weight .= 1 / 1024
            st = init!(
                cuda_implicit_yee_em_stepper(
                    (n,),
                    (Float64(n),),
                    resident(p);
                    dt = 1.0,
                    c = 12.0,
                    background_charge = sum(p.weight) / n,
                    max_crossings = n,
                ),
            )
            a = snapshot(step!(st))
            spans = quadrature(a, 1.0)
            @test s * n in spans
            @test any(iszero, spans)
        end
        st = init!(coupled(fast_case(); max_crossings = 5, variable_dt = true))
        for h in (H, H / 3, H / 2)
            a = snapshot(step!(st; dt = h))
            spans = quadrature(a, h)
            @test minimum(spans) < 0 < maximum(spans)
        end
    end
    @testset "Multi-cell beam, sign=$s" for s in (-1, 1)
        errors = map((4, 8, 16, 32)) do steps
            h = 1 / steps
            speed = s * 8.0
            st = beam(64, 1, speed, h, 17)
            for _ = 1:steps
                step!(st)
            end
            check_beam(st, speed, h)
        end
        orders = log2.(errors[1:end-1] ./ errors[2:end])
        println((; s, orders))
        @test all(1.94 .< orders .< 2.06)
    end
end

function turn_science()
    @testset "Lifted diagonal current with complete turns" begin
        for n in (6, 9), s in (-1, 1), proper in (false, true)
            p = ParticleSet{1,Float64}(8; q = -1, m = 1)
            p.x[1] .= (0, 1 / 8, 0.5, 1.75, n - 0.5, n - 0.25, 3 / 8, n - 0.75)
            p.v[1] .= s .* (0.0, 0.25, 1.5, -2.5, n - 0.25, n + 0.2, 3n + 0.7, -2n - 0.3)
            p.v[2] .= 0.5
            p.v[3] .= -0.25
            p.weight .= 1 / 1024
            st = init!(
                cuda_implicit_yee_em_stepper(
                    (n,),
                    (Float64(n),),
                    resident(p);
                    dt = 1.0,
                    c = 96.0,
                    max_periods = 4,
                    background_charge = sum(p.weight) / n,
                    kinematics = proper ? :relativistic : :nonrelativistic,
                ),
            )
            a = snapshot(step!(st))
            spans = quadrature(a, 1.0)
            @test maximum(abs, spans) > 2n
            @test minimum(spans) < -n && maximum(spans) > n
            @test max(a.latest.gauss, a.latest.continuity) < 1e-11
            w = cuda_implicit_yee_em_host_diagnostics(st).latest.work
            @test abs(w.assembly_defect) < 1e-12
            @test abs(w.energy_defect) < 1e-10
            println((;
                n,
                s,
                proper,
                a.latest.gauss,
                a.latest.continuity,
                work = Float64(w.energy_defect),
            ))
        end
    end
    @testset "Multi-period plasma oscillator" begin
        for s in (-1, 1)
            errors = map((4, 8, 16, 32)) do steps
                h = 1 / steps
                st = beam(8, 1, s * 12.0, h, 0; periods = 4)
                for _ = 1:steps
                    step!(st)
                end
                check_beam(st, s * 12.0, h)
            end
            orders = log2.(errors[1:end-1] ./ errors[2:end])
            println((; s, orders))
            @test all(1.94 .< orders .< 2.06)
        end
    end
end

function costs(n, policy, pair, dir)
    # The first two policies are paired on the same slow beam. The last
    # beam crosses up to five interfaces and has no short-path counterpart.
    limit = policy === :short ? 0 : 6
    speed = policy === :fast ? 4.5 : 0.25
    h = 1 / 8
    periods = policy === :four ? 4 : policy === :large_budget ? 65536 : 1
    if periods > 1
        limit = 0
        speed = 20n * DX
    end
    setup() = beam(n, 8, speed, h, limit; periods)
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
    for i = 1:12
        sample(run!, :step, i)
    end
    check_beam(st, speed, h)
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
    science()
elseif ARGS == ["--cost"]
    @testset "Multi-cell services and transfers" begin
        policies = (:short, :long, :fast)
        for pair = 0:2
            for policy in (isodd(pair) ? reverse(policies) : policies), n in (64, 1024)
                mktempdir(dir -> costs(n, policy, pair, dir))
            end
        end
    end
elseif ARGS == ["--turns"]
    turn_science()
elseif ARGS == ["--turn-cost"]
    @testset "Same beam with two different turn budgets" begin
        for pair = 1:2,
            policy in (pair == 1 ? (:four, :large_budget) : (:large_budget, :four)),
            n in (16, 64)

            mktempdir(dir -> costs(n, policy, pair, dir))
        end
    end
else
    error("pass --cost, --turns, --turn-cost or no arguments")
end
