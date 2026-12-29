# A global atomic that flushes a subnormal operand or result must not be
# used where that would change the rounded sum. Compare against exact sums.
using HybridPlasmaPIC
import CUDA, MPI
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert VERSION >= v"1.13" && CUDA.functional() && !MPI.Initialized()
CUDA.allowscalar(false)
println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))

function compare!(status, a, b, t, count)
    i = K._ch_index()
    if i <= count
        @inbounds term = t[i]
        CUDA.atomic_add!(pointer(a, i), term)
        K._dcp_accumulate!(b, i, Float64(term)) || K._ch_flag!(status, 5, i, 1)
    end
    return nothing
end
function probe()
    values, terms = Float32[], Float32[]
    tiny = floatmin(Float32)
    for e = -126:127, s in (-1, 1)
        a = ldexp(1.0f0, e)
        for t in s .* (a, nextfloat(a), nextfloat(a, 2), 1.5f0 * a, prevfloat(2.0f0 * a))
            for x in (
                0.0f0,
                -0.0f0,
                tiny,
                -tiny,
                prevfloat(tiny),
                -prevfloat(tiny),
                nextfloat(0.0f0),
                -nextfloat(0.0f0),
                tiny / 2,
                -tiny / 2,
                t,
                -t,
                -prevfloat(t),
                -nextfloat(t),
                -prevfloat(t, 2),
                -nextfloat(t, 2),
            )
                if isfinite(x)
                    push!(terms, t)
                    push!(values, x)
                end
            end
        end
    end
    # At most 278 significant bits for the sum of two finite Float32 values.
    ref = setprecision(BigFloat, 384) do
        [Float32(BigFloat(x) + BigFloat(t)) for (x, t) in zip(values, terms)]
    end
    status = K._ch_device_vector(zeros(Int64, 3))
    a, b, t = map(K._ch_device_vector, (values, values, terms))
    count = length(values)
    CUDA.@cuda fastmath = false threads = 256 blocks = cld(count, 256) compare!(
        status,
        a,
        b,
        t,
        count,
    )
    @assert all(iszero, Array(status))
    native, guarded = Array(a), Array(b)
    @assert isequal(guarded, ref)
    wrong = findall(i -> !isequal(native[i], ref[i]), eachindex(ref))
    @assert !isempty(wrong)
    edge = Float32(0x1p-102)
    i = only(filter(i -> terms[i] == edge && values[i] == -prevfloat(tiny), wrong))
    @assert native[i] == edge && guarded[i] == prevfloat(edge)
    @assert maximum(abs, terms[wrong]) < Float32(0x1p-101)
    println((;
        count,
        guarded_errors = 0,
        native_errors = length(wrong),
        peak_bad_term = maximum(abs, terms[wrong]),
    ))
    println((;
        term = terms[i],
        prior = values[i],
        exact_round = ref[i],
        native = native[i],
        guarded = guarded[i],
    ))
end
probe()
