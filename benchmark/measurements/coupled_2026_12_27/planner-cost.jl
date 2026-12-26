# Cost of one forward transform on ordinary values. No solver policy is changed.
using HybridPlasmaPIC, FFTW, Random
const H = HybridPlasmaPIC
Threads.nthreads() == 1 || error("Use one Julia thread")
if Sys.iswindows()
    thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
    previous =
        ccall((:SetThreadAffinityMask, "kernel32"), UInt, (Ptr{Cvoid}, UInt), thread, UInt(1) << 5)
    iszero(previous) && error("Could not select logical CPU 5")
end
FFTW.set_num_threads(1)

function integer!(output, input::Array{Complex{T}}) where {T}
    values = map(input) do z
        complex(H._exact_rational(real(z)), H._exact_rational(imag(z)))
    end
    modes = H._em_wide_transform(values, T, 0, false)
    for i in eachindex(modes)
        output[i] = complex(H._from_exact(T, real(modes[i])), H._from_exact(T, imag(modes[i])))
    end
    return output
end

function batch(f::F, reps) where {F}
    t = @timed for _ = 1:reps
        f()
    end
    return (; ns = t.time * 1e9 / reps, bytes = t.bytes / reps)
end

function measure(f::F, reps) where {F}
    batch(f, 2)
    GC.gc()
    samples = [batch(f, reps) for _ = 1:11]
    return (;
        reps,
        ns = sort(getproperty.(samples, :ns))[6],
        bytes = sort(getproperty.(samples, :bytes))[6],
    )
end

function compare_cost(T, n)
    FFTW.forget_wisdom()
    input = rand(Xoshiro(1), Complex{T}, n)
    native = similar(input)
    lattice = similar(input)
    plan = plan_fft!(native)
    run_native() = plan * copyto!(native, input)
    run_integer() = integer!(lattice, input)
    fftw = measure(run_native, cld(1 << 20, length(input)))
    fixed = measure(run_integer, cld(1024, length(input)))
    discrepancy = maximum(abs, native - lattice) / maximum(abs, native)
    saved = copy(lattice)
    plan_fft!(similar(input); flags = FFTW.MEASURE)
    isequal(saved, run_integer()) || error("Changed integer transform")
    println((; T, n, fftw, fixed, ratio = fixed.ns / fftw.ns, discrepancy))
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println((; julia = VERSION, cpu = Sys.cpu_info()[1].model, fftw = Base.pkgversion(FFTW)))
    for T in (Float32, Float64), n in ((8,), (12,), (64,), (100,), (1024,), (32, 32), (16, 16, 16))
        compare_cost(T, n)
    end
end
