# Both period-reduced coordinates per axis, then a complete implicit step.
# Run from the project described in docs/IMPLICIT_EM.md.
using HybridPlasmaPIC, LinearAlgebra, Random
const H = HybridPlasmaPIC
const SAMPLES = 9
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1
median(xs) = sort(collect(xs))[cld(length(xs), 2)]

# The exact sum of two binary inputs and their product fits within 4608
# bits over the full Float64 exponent range. Compute both times directly.
function reference((x, v, h, L))
    Q = Rational{BigInt}
    T = typeof(x)
    return map((2, 1)) do divisor
        y = mod(Q(x) + Q(v) * Q(h) / divisor, Q(L))
        value = T(BigFloat(y; precision = 4608))
        value == L ? zero(T) : value
    end
end

function drift!(f, output, input)
    for i in eachindex(input)
        output[i] = f(input[i]...)
    end
end

function measure_drift(T, profile, input)
    wanted = map(reference, input)
    output = similar(wanted)
    for method in (H._implicit_em_reduced_orbit, H._implicit_em_wide_orbit)
        drift!(method, output, input)
        @assert isequal(output, wanted)
        trials = map(1:SAMPLES) do _
            result = @timed drift!(method, output, input)
            @assert isequal(output, wanted)
            return (ns = 1e9result.time / length(input), bytes = result.bytes / length(input))
        end
        ns = median(getproperty.(trials, :ns))
        bytes = median(getproperty.(trials, :bytes))
        println((; T, profile, method = nameof(method), n = length(input), ns, bytes))
    end
end

function orbits(T)
    rng = Xoshiro(14321)
    short =
        [(rand(rng, T) / 2 + T(1 / 4), rand(rng, T) - T(1 / 2), T(1 / 8), one(T)) for _ = 1:2048]
    long = [(rand(rng, T), (-one(T))^i * (1 + rand(rng, T)), T(65536.125), T(1.1)) for i = 1:2048]
    wide = [(nextfloat(zero(T)), T(0.7), T(i), T(1.125)) for i = 2:257]
    measure_drift(T, :interior, short)
    measure_drift(T, :long, long)
    measure_drift(T, :wide, wide)
end

# A transverse cold mode carries identical pairs per cell through
# 65536 periods. The quarter-cell offset is exactly representable in
# both lift policies, ensuring the two measurements solve the same case.
function coupled_step(T, reduced, copies; component_forcing = false)
    h = T(5 * 65536)
    ps = [ParticleSet{1,T}(5copies; q, m = h^2) for q in (-1, 1)]
    x = T[mod(i, 5) + 1 / 4 for i = 0:(5copies-1)]
    for p in ps
        p.x[1] .= x
        p.weight .= T(1 / copies)
        p.v[1] .= one(T)
    end
    tol = max(T(1e-11), 128eps(T))
    model = ImplicitEMPICStepper(
        FourierGrid((5,), (T(5),)),
        CIC(),
        ps;
        c = 2,
        reduce_turns = reduced,
        component_forcing,
        nonlinear_atol = tol,
        nonlinear_rtol = 0,
    )
    fill!(model.fields.E[2], h)
    init!(model, ps)
    trial = @timed step!(model, ps, h)
    r = model.last_report
    @assert r.newton_iterations > 0 && all(p -> p.x[1] == x, ps)
    electric = maximum(abs, model.fields.E[2] ./ h .- 1 / 3)
    velocity = maximum(p -> maximum(abs, p.v[2] .- 2p.q / 3), ps)
    work = abs(Float64(r.current_work) / h^2 - 20 / 9)
    @assert max(electric, velocity) <= 4tol && work <= 32tol
    check = (; electric, velocity, work, r.newton_iterations, r.residual_evaluations)
    return (; ms = 1e3trial.time, trial.bytes, check)
end

function campaign(T)
    orbits(T)
    copies = 4
    coupled_step(T, false, copies)
    coupled_step(T, true, copies)
    for i = 1:SAMPLES
        order = isodd(i) ? (false, true) : (true, false)
        a, b = map(flag -> coupled_step(T, flag, copies), order)
        @assert a.check == b.check
        println((; T, i, copies, order, ms = (a.ms, b.ms), bytes = (a.bytes, b.bytes), a.check))
    end
    # Repeat the same physical mode at higher multiplicity. Report
    # convergence failures explicitly, outside the timing comparison.
    for reduced in (false, true)
        try
            run = coupled_step(T, reduced, 16)
            println((; T, copies = 16, reduced, run.check))
        catch err
            err isa ImplicitEMConvergenceError || rethrow()
            println((; T, copies = 16, reduced, failure = err.reason, err.newton_iterations))
        end
    end
end

println((; VERSION, Sys.CPU_NAME, fftw = pkgversion(H.FFTW), SAMPLES))
# Change only the number of representatives of each physical marker.
# Report all failures in the original solver and require every capped
# solve to meet the same velocity, field and work error gates.
function forcing_study(T)
    for policy in (false, true), reduced in (false, true)
        coupled_step(T, reduced, 1; component_forcing = policy)
    end
    for copies in (1, 2, 4, 8, 15, 16, 17, 32, 64, 256), reduced in (false, true)
        for policy in (false, true)
            try
                result = coupled_step(T, reduced, copies; component_forcing = policy)
                println((; T, reduced, copies, policy, result...))
            catch err
                (policy || !(err isa ImplicitEMConvergenceError)) && rethrow()
                println((; T, reduced, copies, policy, failure = err.reason, err.newton_iterations))
            end
        end
    end
end

if isempty(ARGS)
    foreach(campaign, (Float32, Float64))
elseif ARGS == ["--forcing"]
    foreach(forcing_study, (Float32, Float64))
else
    error("expected no arguments or --forcing")
end
