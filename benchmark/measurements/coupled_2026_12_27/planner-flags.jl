# Check whether constraining native ESTIMATE plans also fixes their arithmetic.
# Run in an isolated Julia process because forgetting FFTW wisdom affects all users.
using FFTW, Random, SHA

Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function probe!(buffer, constraints, train)
    FFTW.forget_wisdom()
    if train
        plan_fft!(buffer; flags = FFTW.MEASURE | constraints)
        plan_ifft!(buffer; flags = FFTW.MEASURE | constraints)
    end
    forward = plan_fft!(buffer; flags = FFTW.ESTIMATE | constraints)
    inverse = plan_ifft!(buffer; flags = FFTW.ESTIMATE | constraints)
    rand!(Xoshiro(1), buffer)
    modes = copy(forward * buffer)
    back = inverse * buffer
    return [vec(modes); vec(back)]
end

digest(values) = bytes2hex(sha256(collect(reinterpret(UInt8, values))))[1:16]

println((; julia = VERSION, cpu = Sys.cpu_info()[1].model, fftw = Base.pkgversion(FFTW)))
for (policy, flags) in (
    (:default, UInt32(0)),
    (:no_simd, FFTW.NO_SIMD),
    (:unaligned, FFTW.UNALIGNED),
    (:both, FFTW.NO_SIMD | FFTW.UNALIGNED),
)
    for T in (Float32, Float64)
        for n in ((8,), (12,), (64,), (100,), (1024,), (8, 8), (32, 32), (16, 16, 16), (10, 10, 10))
            buffer = zeros(Complex{T}, n)
            fresh = probe!(buffer, flags, false)
            trained = probe!(buffer, flags, true)
            changed = count(i -> !isequal(fresh[i], trained[i]), eachindex(fresh))
            println((; policy, T, n, cold = digest(fresh), warm = digest(trained), changed))
        end
    end
end
