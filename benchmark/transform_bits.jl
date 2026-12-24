# Do the Fourier transforms of a grid give the same bits on every processor?
#
#   julia --startup-file=no --project=. benchmark/transform_bits.jl
#
# FFTW chooses its kernels by the instructions of the processor, and other kernels round in another
# order. Loading a checkpoint of some models repeats its last step with equal bits. Such a file can
# therefore move only between processors for which this script prints the same line for its grid.
using HybridPlasmaPIC, FFTW, Random, SHA

function fingerprint(::Type{T}, n) where {T}
    values = rand(Xoshiro(1), Complex{T}, n...)
    transformed = plan_fft!(copy(values)) * copy(values)
    back = plan_ifft!(copy(values)) * copy(transformed)
    bits = reinterpret(UInt8, [vec(transformed); vec(back)])
    return bytes2hex(sha256(collect(bits)))[1:16]
end

println(Sys.cpu_info()[1].model, ", ", Sys.CPU_NAME, ", ", Sys.MACHINE)
for n in ((8,), (12,), (64,), (100,), (1024,), (8, 8), (32, 32), (16, 16, 16), (10, 10, 10))
    println(rpad(join(n, "×"), 10), join((fingerprint(T, n) for T in (Float32, Float64)), "  "))
end
