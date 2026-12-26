# Feasibility probe for a future arithmetic policy. Only power-of-two lines.
# This file has no solver dispatch and reads no checkpoints.
include("planner-cost.jl")
using SHA

function tables(T, n)
    ispow2(n) || error("Require a power of two")
    bits = 2precision(T) + 64
    unit = big(1) << bits
    roots = map(H._em_integer_roots(n, bits)) do z
        complex(H._from_exact(T, real(z) // unit), H._from_exact(T, imag(z) // unit))
    end
    shift = 8sizeof(Int) - trailing_zeros(n)
    permutation = [1 + (bitreverse(i) >>> shift) for i = 0:(n-1)]
    return (; roots, permutation)
end

function radix!(buffer, input, table, inverse)
    n = length(input)
    @inbounds for i = 1:n
        z = input[table.permutation[i]]
        buffer[i] = inverse ? conj(z) : z
    end
    width = 1
    while width < n
        step = 2width
        stride = n ÷ step
        @inbounds for start = 1:step:n, j = 0:(width-1)
            a, b = buffer[start+j], buffer[start+j+width]
            c, s = reim(table.roots[1+j*stride])
            x, y = reim(b)
            product = complex(c * x - s * y, c * y + s * x)
            buffer[start+j], buffer[start+j+width] = a + product, a - product
        end
        width *= 2
    end
    if inverse
        @inbounds for i = 1:n
            buffer[i] = conj(buffer[i]) / n
        end
    end
    return buffer
end

function dft_error(input, output)
    return setprecision(256) do
        n = length(input)
        roots = [cispi(-2 * BigFloat(i) / n) for i = 0:(n-1)]
        values = Complex{BigFloat}.(input)
        reference = map(0:(n-1)) do k
            sum(j -> values[j+1] * roots[1+mod(j * k, n)], 0:(n-1))
        end
        Float64(maximum(abs, reference - output) / maximum(abs, reference))
    end
end

function compare_radix(T, n)
    FFTW.forget_wisdom()
    input = rand(Xoshiro(1), Complex{T}, n)
    native, work = similar(input), similar(input)
    plan = plan_fft!(native)
    table = tables(T, n)
    reps = cld(1 << 20, n)
    fftw = measure(() -> plan * copyto!(native, input), reps)
    radix = measure(() -> radix!(work, input, table, false), reps)
    saved = copy(work)
    back = radix!(similar(input), saved, table, true)
    reference = dft_error(input, saved)
    roundtrip = maximum(abs, back - input) / maximum(abs, input)
    signature = bytes2hex(sha256(collect(reinterpret(UInt8, [saved; back]))))[1:16]
    plan_fft!(native; flags = FFTW.MEASURE)
    plan_ifft!(native; flags = FFTW.MEASURE)
    trained = tables(T, n)
    isequal(saved, radix!(work, input, trained, false)) || error("Changed forward transform")
    isequal(back, radix!(work, saved, trained, true)) || error("Changed inverse transform")
    println((; T, n, fftw, radix, ratio = radix.ns / fftw.ns, reference, roundtrip, signature))
    flush(stdout)
end

println((; julia = VERSION, cpu = Sys.cpu_info()[1].model, fftw = Base.pkgversion(FFTW)))
for T in (Float32, Float64), n in (8, 64, 1024)
    compare_radix(T, n)
end
