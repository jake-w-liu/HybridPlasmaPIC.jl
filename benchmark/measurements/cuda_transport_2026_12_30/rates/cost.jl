# Warm single-GPU phase costs. Run in separate, pinned Julia projects.
using HybridPlasmaPIC, Test, LinearAlgebra, Statistics
import CUDA, MPI
@assert VERSION >= v"1.13" && !MPI.Initialized() && Threads.nthreads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
BLAS.set_num_threads(1)
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function build(T, n)
    p = ParticleSet{3,T}(prod(n))
    k = 2pi / n[1]
    sigma = (im - 1 / 4) * k^2
    lambda = (sigma - sqrt(sigma^2 - 4k^2)) / 2
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:3
            p.x[d][j] = I[d] - 1
        end
        v = im * k / lambda * cispi(2 * (I[1] - 1) / n[1]) / 16
        p.v[2][j], p.v[3][j] = real(v), imag(v)
    end
    row = ParticleSet{3,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    mode = [cispi(2 * (I[1] - 1) / n[1]) / 16 for I in CartesianIndices(n)]
    B = map(dev, (ones(T, n), T.(real.(mode)), T.(imag.(mode))))
    m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 4)
    return init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            m,
            row;
            B,
            pe = dev(fill(T(1 / 64), n)),
            NB = 2,
            dt = T(1 / 32),
            shape = NGP(),
        ),
    )
end

# Unchanged prior seven maxima and archived stability calculation.
function separate(st, B, velocity)
    peak(v) = Float64(maximum(a -> maximum(abs, a), v))
    r = (speed = peak(velocity), field = peak(B), inverse_density = Float64(maximum(st.work.ninv)))
    return K._cx_bound(st, st.dt, r)
end

function phase(f, name, T, n, trial)
    t = CUDA.@timed f()
    println((; T, n, name, trial, t.time, t.cpu_bytes, t.gpu_bytes, peak = Int(Sys.maxrss())))
    return t.value
end
function copies(f, name, T, n)
    trace = (CUDA.@profile external = false f()).device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        op = strip(trace.name[i])
        startswith(op, "[copy ") || continue
        key = (op, Int(trace.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; T, n, name, direction, bytes, calls))
    end
end

function study(T, n, dir, trace)
    start() = build(T, n)
    st = start()
    for trial = 1:3
        st = phase(start, :setup, T, n, trial)
    end
    step!(st)
    for trial = 1:31
        phase(() -> step!(st), :step, T, n, trial)
    end
    saved = cuda_hybrid_host_snapshot(st)
    @test saved.step == 32 && saved.time == 1 && all(isone, saved.fields.n)
    k = 2pi / n[1]
    z = (im - 1 / 4) * k^2
    l = (z - sqrt(z^2 - 4k^2)) / 2
    b = [cispi(2 * (I[1] - 1) / n[1]) / 16 for I in CartesianIndices(n)]
    v = only(saved.species).v
    pressure = -(1 + (k / abs(l))^2) * expm1(2real(l)) / (4 * 16^2)
    heat = mean(Float64.(saved.fields.pe) .- 1 / 64 .+ saved.pressure_error)
    b_error = 16maximum(abs, complex.(saved.fields.B[2], saved.fields.B[3]) .- exp(l) .* b)
    v_error =
        16abs(l) / k *
        maximum(abs, complex.(v[2], v[3]) .- (im * k * exp((1 - 1 / 64) * l) / l) .* vec(b))
    heat_error = abs(heat / pressure - 1)
    println((; T, n, b_error, v_error, heat_error))
    @test max(b_error, v_error, heat_error) < 0.002
    receiver = start()
    raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
    for (name, f) in (
        (:report, () -> cuda_hybrid_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(receiver, raw)),
        (:archive, () -> archive_run(arc, st; rng_seed = 272)),
        (:resume, () -> load_archive!(receiver, arc)),
    )
        f()
        for trial = 1:3
            phase(f, name, T, n, trial)
        end
        if name in (:load, :resume)
            @test isequal(saved, cuda_hybrid_host_snapshot(receiver))
        end
    end
    if trace
        copies(() -> step!(st), :step, T, n)
        step!(receiver)
        @test isequal(cuda_hybrid_host_snapshot(st), cuda_hybrid_host_snapshot(receiver))
    end
    flush(stdout)
end

function measure(st, T, n, trace)
    K._ch_scope(st) do
        B = st.fields.B
        velocity = st.fields.ui
        copyto!(st.work.ninv, st.fields.ninv)
        functions = (
            (:prior, () -> separate(st, B, velocity)),
            (:current, () -> K._cx_frozen_rates(st, B, st.dt, velocity)),
        )
        expected = functions[1][2]()
        @test isequal(expected, functions[2][2]())
        for trial = 1:31
            for i in (isodd(trial) ? (1, 2) : (2, 1))
                name, f = functions[i]
                @test isequal(phase(f, name, T, n, trial), expected)
            end
        end
        if trace
            for (name, f) in functions
                copies(f, name, T, n)
            end
        end
    end
    flush(stdout)
end
@testset "Cartesian transfer and phase costs" begin
    mktempdir() do dir
        for T in (Float32, Float64), n in ((8, 4, 3), (32, 16, 8))
            if only(ARGS) == "prior"
                study(T, n, dir, false)
            elseif only(ARGS) == "current"
                study(T, n, dir, true)
                measure(build(T, n), T, n, true)
            else
                error("expected prior or current")
            end
            GC.gc()
            CUDA.reclaim()
        end
    end
end
