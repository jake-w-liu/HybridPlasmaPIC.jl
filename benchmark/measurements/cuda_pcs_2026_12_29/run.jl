# Table 2 of Cheng, Gamba and Morrison, arXiv:1209.6413, section 4.1.
# Standalone non-linear PIC check of the linear Maxwellian pole.
module SpatialStudy
using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA, MPI
BLAS.set_num_threads(1)
@assert !MPI.Initialized() && CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
include(
    joinpath(pwd(), "validation", "37_production_electrostatic_kinetic_damping", "reference.jl"),
)
const ref = 1.41566 - 0.153359im
const DURATION = 24.0
const AMPLITUDE = 0.01
# Refine only the spatial quadrature. Four equal offsets along the
# cell diagonal integrate each one-axis spline alias of order 1,2,3
# exactly to zero. Mixed alias harmonics can remain. The momentum
# quadrature, amplitude, observation time and tests are unchanged.
const SUB = parse(Int, get(ENV, "HPIC_LANDAU_SUB", "4"))
@assert SUB in (1, 4)
const seed = "deterministic midpoint quadrature"
const folder =
    joinpath(get(ENV, "HPIC_LANDAU_OUT", @__DIR__), string("spatial", SUB, "_", pkgversion(CUDA)))
mkpath(folder)
println(
    "landau ",
    (;
        SUB,
        VERSION,
        cuda = pkgversion(CUDA),
        driver = CUDA.driver_version(),
        runtime = CUDA.runtime_version(),
        device = CUDA.name(CUDA.device()),
        seed,
        project = Base.active_project(),
        BLAS = BLAS.get_num_threads(),
        source = pathof(HybridPlasmaPIC),
    ),
)
gpu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
gpu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(gpu, p.x), map(gpu, p.v), gpu(p.weight), gpu(p.id), gpu(p.tag), p.q, p.m)

# The longitudinal marginal of the Maxwellian is the only velocity
# distribution entering this plane-symmetric electrostatic solution.
function load_electrons(T, n::NTuple{D}, beams, amplitude, h, policy) where {D}
    direction = D == 1 ? (1.0,) : D == 2 ? (3 / 5, 4 / 5) : (1 / 3, 2 / 3, 2 / 3)
    @assert abs(sum(abs2, direction) - 1) <= 4eps(Float64)
    L = ntuple(d -> T(4π / direction[d]), D)
    dx = L ./ n
    p = ParticleSet{D,T}(prod(n) * beams * SUB; q = -1, m = 1)
    speeds = [14 * ((j - 0.5) / beams - 0.5) for j = 1:beams]
    weights = exp.(-speeds .^ 2 ./ 2)
    weights ./= sum(weights)
    for b = 1:beams, a = 1:SUB, (i, I) in enumerate(CartesianIndices(n))
        j = ((b - 1) * SUB + (a - 1)) * prod(n) + i
        delta = (a - 0.5) / SUB
        theta = sum(d -> (I[d] - 1 + delta) / n[d], 1:D)
        p.id[j] = j
        p.weight[j] = prod(Float64.(dx)) * (weights[b] / SUB) * (1 + amplitude * cospi(2theta))
        for d = 1:D
            p.x[d][j] = (I[d] - 1 + delta) * dx[d]
            p.v[d][j] = direction[d] * speeds[b]
        end
    end
    st = cuda_electrostatic_stepper(
        n,
        L,
        gpu(p);
        dt = T(h),
        shape = PCS(),
        background_charge = 1,
        charge_sum = policy,
    )
    return init!(st), direction
end

function slope(t, a)
    z = t .- sum(t) / length(t)
    return dot(z, a) / dot(z, z)
end

# The initial value at t=0 is not a measured peak. Identify later local
# maxima without reference frequencies. Fit the 4th through 10th peaks.
function peaks(a, h)
    peakids = [i for i = 2:length(a)-1 if a[i-1] < a[i] && a[i] >= a[i+1]]
    length(peakids) >= 10 || error("insufficient observed peaks")
    t, logpeak = Float64[], Float64[]
    for i in peakids[4:10]
        l, c, r = log(a[i-1]), log(a[i]), log(a[i+1])
        u = (l - r) / (2 * (l + r - 2c))
        @assert abs(u) <= 0.5
        push!(t, (i - 1 + u) * h)
        push!(logpeak, c + (r - l) * u / 4)
    end
    frequency = π / slope(collect(4.0:10.0), t)
    damping = slope(t, logpeak)
    return (;
        frequency,
        damping,
        t,
        logpeak,
        count = length(peakids),
        errf = abs(frequency / real(ref) - 1),
        errd = abs(damping / imag(ref) - 1),
    )
end

function snapshot(st, direction, phase)
    fields = map(Array, st.fields.E)
    charge = Array(st.fields.rho)
    E = zeros(Float64, size(charge))
    for d in eachindex(direction)
        @. E += direction[d] * fields[d]
    end
    primary = 2 * sum(phase .* E) / length(E)
    second = 2 * sum(phase .^ 2 .* E) / length(E)
    rho = 2 * sum(phase .* charge) / length(E)
    gauss = abs(0.5im * primary - rho)
    return (maximum(abs, E), abs(primary), abs(second), gauss)
end
median(a) = sort(a)[cld(length(a), 2)]
function profile(T, n, h, beams, amplitude, policy)
    GC.gc(true)
    CUDA.synchronize()
    started = time_ns()
    st, direction = load_electrons(T, n, beams, amplitude, h, policy)
    CUDA.synchronize()
    setup = (time_ns() - started) * 1e-9
    N = Int(DURATION / h)
    phase = [cispi(-2sum(d -> (I[d] - 1) / n[d], eachindex(n))) for I in CartesianIndices(n)]
    samples = [snapshot(st, direction, phase)]
    times = Float64[]
    cpu, gpu_bytes = Int[], Int[]
    for j = 1:N
        timing = CUDA.@timed begin
            step!(st)
            CUDA.synchronize()
        end
        if j > 5
            push!(times, timing.time)
            push!(cpu, timing.cpu_bytes)
            push!(gpu_bytes, timing.gpu_bytes)
        end
        push!(samples, snapshot(st, direction, phase))
    end
    @test st.step == N && st.time == DURATION
    recurrence = 2π / (0.5 * 14 / beams)
    @test DURATION / recurrence <= 1 / 4
    file = joinpath(
        folder,
        string(T, "_", join(n, "x"), "_", beams, "_", h, "_", amplitude, "_", policy, ".csv"),
    )
    open(file, "w") do io
        println(io, "time,field_max,mode1,mode2,gauss")
        for (i, s) in enumerate(samples)
            println(io, join(((i - 1) * h, s...), ","))
        end
    end
    a = peaks(first.(samples), h)
    b = peaks(getindex.(samples, 2), h)
    maxgauss = maximum(last, samples) / amplitude
    harmonic = maximum(x -> x[3], samples) / maximum(x -> x[2], samples)
    println(
        "run ",
        (;
            T,
            n,
            h,
            beams,
            amplitude,
            policy,
            markers = prod(n) * beams * SUB,
            elapsed = N * h,
            setup,
            step_ms = median(times) * 1000,
            host_bytes = median(cpu),
            device_bytes = median(gpu_bytes),
            max_device = maximum(gpu_bytes),
            host_rss = Sys.maxrss(),
            memory = backend_memory_status(Val(:cuda)),
            maxgauss,
            harmonic,
            recurrence,
            file,
        ),
    )
    println("Emax ", a)
    println("mode ", b)
    flush(stdout)
    for fit in (a, b)
        @test fit.errf <= 0.02
        @test fit.errd <= 0.10
        @test fit.damping < 0
        @test all(diff(fit.logpeak) .< 0)
        @test fit.t[end] < DURATION
    end
    @test maximum(gpu_bytes) == 0
    @test maxgauss <= 64eps(T)
    @test harmonic <= 0.20
    @test abs(a.frequency - b.frequency) <= 0.01
    @test abs(a.damping - b.damping) <= 0.01
    return (a, b)
end

@testset "Published Maxwellian pole" begin
    roots = map(_ESKD_RULES) do q
        rule = _eskd_rule(q...)
        track = _eskd_langmuir_path(0.5, rule)
        pole = last(track)
        println("reference ", (; q, pole))
        @test pole.residual <= _ESKD_RESIDUAL
        @test abs(real(pole.omega) - real(ref)) <= 0.000005
        @test abs(imag(pole.omega) - imag(ref)) <= 0.0000005
        pole.omega
    end
    @test abs(roots[1] - roots[2]) <= _ESKD_QUADRATURE_SHIFT * abs(roots[1])
end
@testset "Landau damping on a single NVIDIA device" begin
    if get(ENV, "HPIC_LANDAU3", "0") == "1"
        @testset "$T D3" for T in (Float32, Float64)
            profile(T, (24, 24, 24), 1 / 16, 128, AMPLITUDE, nothing)
        end
    end
    if get(ENV, "HPIC_LANDAU12", "1") == "1"
        @testset "$T" for T in (Float32, Float64)
            for (n, h, m, a, policy) in (
                ((32,), 1 / 16, 128, AMPLITUDE, nothing),
                ((64,), 1 / 16, 128, AMPLITUDE, nothing),
                ((64,), 1 / 32, 128, AMPLITUDE, nothing),
                ((64,), 1 / 16, 256, AMPLITUDE, nothing),
                ((64,), 1 / 16, 128, AMPLITUDE / 2, nothing),
                ((64,), 1 / 16, 128, AMPLITUDE, :signed_bins),
                ((32, 32), 1 / 16, 128, AMPLITUDE, nothing),
            )
                @testset "$n $h $m $a $policy" begin
                    profile(T, n, h, m, a, policy)
                end
            end
        end
    end
end
end
