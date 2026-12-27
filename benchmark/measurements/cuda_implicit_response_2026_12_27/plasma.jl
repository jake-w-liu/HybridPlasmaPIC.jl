# Homogeneous magnetized plasma. The reference diagonalizes the
# continuous coupled equations and evolves both circular eigenmodes.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical GPU required")
CUDA.allowscalar(false)
dev(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
const E0 = 1 / 4 - im / 8
const V0 = 1 / 16 + im / 4
const N = 1024
function initial(steps, field, response; tolerance = 1e-11, budget = 128)
    p = ParticleSet{1,Float64}(N; q = -1)
    p.weight .= 1
    p.x[1] .= 0:(N-1)
    p.v[2] .= real(V0)
    p.v[3] .= imag(V0)
    row = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    return init!(
        cuda_implicit_yee_em_stepper(
            (N,),
            (Float64(N),),
            row;
            dt = 1 / steps,
            E = map(dev, (zeros(N), fill(real(E0), N), fill(imag(E0), N))),
            B = map(dev, (fill(field, N), zeros(N), zeros(N))),
            background_charge = 1,
            response_frequency = response,
            atol = 1e-13,
            rtol = tolerance,
            max_iterations = budget,
        ),
    )
end

function reference(b, steps)
    plus = (b + hypot(b, 2)) / 2
    minus = -1 / plus
    h = steps == 0 ? 0.0 : 1 / steps
    mode(w) = cis(iszero(h) ? w : 2steps * atan(w * h / 2))
    a = (-im * V0 - minus * E0) / (plus - minus)
    p, m = a * mode(plus), (E0 - a) * mode(minus)
    return (p + m, im * (plus * p + minus * m))
end

function advance!(st, steps)
    trials, largest = 0, 0.0
    for _ = 1:steps
        step!(st)
        r = st.last
        trials += r.iterations
        largest = max(largest, r.velocity_residual, r.ampere_residual, r.faraday_residual)
    end
    return (; trials, largest)
end

function run_plasma(steps, b, response, rtol = 1e-11)
    CUDA.synchronize()
    setup = CUDA.@timed initial(steps, b, response; tolerance = rtol)
    st = setup.value
    CUDA.synchronize()
    t = CUDA.@timed advance!(st, steps)
    s = cuda_implicit_yee_em_host_snapshot(st)
    a = cuda_implicit_yee_em_host_diagnostics(st).latest
    @test s.step == steps && s.time == 1
    @test t.value.largest <= rtol + 1e-13
    @test max(a.gauss, a.continuity) < 1e-12
    @test abs(a.work.energy_defect) < N * 2rtol
    ps = only(s.species)
    @test only(ps.x) == collect(0.0:(N-1))
    field = s.fields.E[2] .+ im .* s.fields.E[3]
    velocity = ps.v[2] .+ im .* ps.v[3]
    errors(ref) = (maximum(abs, field .- ref[1]), maximum(abs, velocity .- ref[2]))
    discrete, continuum = errors(reference(b, steps)), errors(reference(b, 0))
    @test maximum(discrete) <= 2steps * (rtol + 1e-13)
    return (;
        response,
        steps,
        b,
        rtol,
        t.value...,
        discrete,
        continuum,
        ms = 1e3 * t.time,
        host = t.cpu_bytes,
        device = t.gpu_bytes,
        setup_ms = 1e3 * setup.time,
    )
end

function paired(b, steps)
    runs = (NamedTuple[], NamedTuple[])
    for i = 0:7
        for k in (iseven(i) ? (1, 2) : (2, 1))
            t = run_plasma(steps, b, k == 1 ? nothing : 1.0)
            i > 0 && push!(runs[k], t)
            println((; i, t...))
            flush(stdout)
        end
    end
    for values in runs
        stats = map(k -> median(getproperty.(values, k)), (:trials, :ms, :host, :device, :setup_ms))
        println((; b, steps, response = first(values).response, stats))
    end
end

println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device()), N))
@testset "Coupled circular modes" begin
    for b in (0.25, 8.0)
        results = [run_plasma(s, b, 1.0) for s in (16, 32, 64)]
        foreach(println, results)
        for d = 1:2
            errors = [r.continuum[d] for r in results]
            orders = log2.(errors[1:2] ./ errors[2:3])
            @test all(o -> 1.8 < o < 2.2, orders)
            println((; b, d, orders))
        end
        for tol in (1e-7, 1e-9, 1e-11, 1e-13)
            println((sweep = run_plasma(16, b, nothing, tol),))
        end
        paired(b, 16)
    end
    println((; peak_rss = Sys.maxrss()))
end
