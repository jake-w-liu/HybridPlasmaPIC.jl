# Compare two public, synchronized Yee solvers on the same PCS loading.
# All selection uses the analytic amplitudes, before observing GPU errors.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
const AMPLITUDE = 1 / 8
const LIMIT = 2e-3
const LIGHT = 2.0
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function make(n, steps, implicit)
    dx = 8 / n
    ps = ParticleSet{1,Float64}(n; q = -1)
    ps.weight .= dx
    ps.x[1] .= dx .* (0:n-1)
    row = ParticleSet{1,Float64}(
        map(dev, ps.x),
        map(dev, ps.v),
        dev(ps.weight),
        dev(ps.id),
        dev(ps.tag),
        ps.q,
        ps.m,
    )
    phase = 2 .* (0:n-1) ./ n
    E = (zeros(n), AMPLITUDE .* cospi.(phase), AMPLITUDE .* sinpi.(phase))
    kwargs = (; dt = 1 / steps, c = LIGHT, E = map(dev, E), background_charge = 1)
    if implicit
        return init!(
            cuda_implicit_yee_em_stepper((n,), (8.0,), row; atol = 1e-14, rtol = 1e-13, kwargs...),
        )
    else
        return init!(
            cuda_yee_em_stepper(
                (n,),
                (8.0,),
                row;
                shape = PCS(),
                boris_certificate = :particle,
                kwargs...,
            ),
        )
    end
end

# Synchronized Verlet magnetic and velocity amplitudes contain a half-step
# cosine. The midpoint rotation preserves both unmodified amplitudes.
function mode(n, steps, implicit; continuum = false)
    K = continuum ? pi / 4 : n * sinpi(1 / n) / 4
    S = continuum ? 1.0 : (2 + cospi(2 / n)) / 3
    freq = hypot(LIGHT * K, S)
    x = steps == 0 ? 0.0 : freq / (2steps)
    theta = steps == 0 ? freq : 2steps * (implicit ? atan(x) : asin(x))
    a = sin(theta) / freq * (implicit ? 1 : sqrt(1 - x^2))
    return (; E = cos(theta), B = K * a, v = -S * a, theta)
end
function error_estimate(n, steps, implicit)
    !implicit && steps <= n * LIGHT / 8 && return Inf
    num = mode(n, steps, implicit)
    return maximum(
        abs(getproperty(num, quantity) - getproperty(mode(n, 0, implicit; continuum), quantity)) for
        quantity in keys(num), continuum in (true, false)
    )
end
function choose(n, implicit)
    for steps in (2 .^ (0:14))
        error_estimate(n, steps, implicit) < LIMIT && return steps
    end
    error("no admissible dyadic resolution")
end
function errors(snapshot, ref, n)
    f, p = snapshot.fields, only(snapshot.species)
    nodes = cispi.(2 .* (0:n-1) ./ n)
    faces = cispi.((2 .* (0:n-1) .+ 1) ./ n)
    diff(a, u) =
        max(maximum(abs, a[2] ./ AMPLITUDE - real.(u)), maximum(abs, a[3] ./ AMPLITUDE - imag.(u)))
    return (diff(f.E, ref.E .* nodes), diff(f.B, ref.B .* faces), diff(p.v, ref.v .* nodes))
end
function advance!(st, steps)
    trials = 0
    for j = 1:steps
        step!(st)
        trials += st isa CUDAImplicitYeeEMPICStepper ? st.last.iterations : 1
    end
    return trials
end
# Compare the same unprojected density equations for both solvers.
# Use exact rationals of the stored operands, including the integrated
# face current. Keep each solver's own diagnostic gates separately.
function density_defects(s, implicit, n)
    Q = Rational{BigInt}
    dx = Q(8) / n
    start = implicit ? s.opening.fields : s.previous
    current = implicit ? s.impulse[1] : s.last_impulse[1]
    rho, e = s.fields.rho, s.fields.E[1]
    gauss, continuity = zero(Q), zero(Q)
    for i = 1:n
        j = mod1(i - 1, n)
        g = (Q(e[i]) - Q(e[j])) / dx - Q(rho[i])
        c = Q(rho[i]) - Q(start.rho[i]) + (Q(current[i]) - Q(current[j])) / dx
        gauss = max(gauss, abs(g))
        continuity = max(continuity, abs(c))
    end
    return (; gauss = Float64(gauss), continuity = Float64(continuity))
end

function measure(n, implicit, steps)
    CUDA.synchronize()
    setup = CUDA.@timed make(n, steps, implicit)
    st = setup.value
    CUDA.synchronize()
    run = CUDA.@timed advance!(st, steps)
    s = implicit ? cuda_implicit_yee_em_host_snapshot(st) : cuda_yee_em_host_snapshot(st)
    @test s.time == 1 && s.step == steps
    discrete = errors(s, mode(n, steps, implicit), n)
    spatial = errors(s, mode(n, 0, implicit), n)
    physical = errors(s, mode(n, 0, implicit; continuum = true), n)
    @test maximum(discrete) < 1e-10
    @test max(maximum(spatial), maximum(physical)) < LIMIT
    @test maximum(abs, only(s.species).x[1] .- (8 / n) .* (0:n-1)) < 1e-10
    @test maximum(abs, s.fields.E[1]) < 1e-10 && maximum(abs, only(s.species).v[1]) < 1e-10
    gauss, continuity = if implicit
        b = cuda_implicit_yee_em_host_diagnostics(st).latest
        @test abs(b.work.energy_defect) < 1e-11
        (b.gauss, b.continuity)
    else
        b = cuda_yee_em_host_diagnostics(st)
        (Float64(b.projected_gauss_error), Float64(b.last_charge_continuity_error))
    end
    @test max(gauss, continuity) < 1e-11
    density = density_defects(s, implicit, n)
    @test max(density.gauss, density.continuity) < 1e-11
    return (;
        n,
        implicit,
        steps,
        courant = n * LIGHT / (8steps),
        trials = run.value,
        setup_ms = setup.time * 1e3,
        ms = run.time * 1e3,
        setup_host = setup.cpu_bytes,
        setup_device = setup.gpu_bytes,
        host = run.cpu_bytes,
        device = run.gpu_bytes,
        discrete,
        temporal = spatial,
        physical,
        native = (; gauss, continuity),
        density,
    )
end
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device()), LIMIT))
@testset "Same time and physical accuracy" begin
    for n in (64, 1024)
        for implicit in (false, true)
            steps = choose(n, implicit)
            predicted = error_estimate(n, steps, implicit)
            prior = error_estimate(n, steps ÷ 2, implicit)
            println((; n, implicit, steps, predicted, prior))
            @test predicted < LIMIT <= prior
            flush(stdout)
            println((warmup = measure(n, implicit, steps),))
            flush(stdout)
        end
        data = NamedTuple[]
        for i = 1:7
            for implicit in (isodd(i) ? (true, false) : (false, true))
                sample = measure(n, implicit, choose(n, implicit))
                push!(data, sample)
                println((; i, sample...))
            end
            flush(stdout)
        end
        for implicit in (false, true)
            rows = filter(x -> x.implicit == implicit, data)
            summary =
                map(k -> median(getproperty.(rows, k)), (:trials, :setup_ms, :ms, :host, :device))
            worst = maximum(maximum(x.physical) for x in rows)
            println((; n, implicit, summary, worst))
        end
    end
    println((; peak_rss = Sys.maxrss()))
end
