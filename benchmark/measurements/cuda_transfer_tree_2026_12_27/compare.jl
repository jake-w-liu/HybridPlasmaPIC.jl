using HybridPlasmaPIC, Test, Random, Statistics
import CUDA
CUDA.functional() || error("NVIDIA GPU required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const _ch_flag! = X._ch_flag!
const _ch_index = X._ch_index
const _ch_status! = X._ch_status!

# The previous reduction ran one kernel for each adjacent pair level.
function _ces_bath_add_pairs!(status, transfer, stride, count, pairs)
    p = _ch_index()
    if p <= pairs
        first = 2 * (p - 1) * stride + 1
        second = first + stride
        if second <= count
            @inbounds left, right = transfer[first], transfer[second]
            value = map(CUDA.add_rn, left, right)
            all(isfinite, value) || _ch_flag!(status, 4, first, 4)
            @inbounds transfer[first] = value
        end
    end
    return nothing
end

function previous!(st, transfer, receipt)
    count = length(transfer)
    fill!(st.status, Int64(0))
    # The adjacent-pair tree is defined by row indices, independent of CUDA
    # thread blocks. Each level writes disjoint roots on the same stream.
    stride = 1
    while stride < count
        pairs = cld(count, 2 * stride)
        CUDA.@cuda fastmath = false threads = 256 blocks = cld(pairs, 256) _ces_bath_add_pairs!(
            st.status,
            transfer,
            stride,
            count,
            pairs,
        )
        stride *= 2
    end
    _ch_status!(st.status, st.stream, "electrostatic bath energy and momentum reduction")
    copyto!(receipt, 1, transfer, 1, 1)
    return only(receipt)
end

function campaign(n)
    rng = Xoshiro(913)
    input = X._CESBathBuffer([ntuple(_ -> randn(rng), 4) for _ = 1:n])
    st = (status = X._CHStatus(undef, 3), stream = CUDA.stream())
    receipt = Vector{NTuple{4,Float64}}(undef, 1)
    work = similar(input)
    function call(f)
        copyto!(work, input)
        CUDA.synchronize()
        return CUDA.@timed begin
            result = f(st, work, receipt)
            CUDA.synchronize()
            result
        end
    end
    methods = (previous!, X._ces_bath_sum!)
    expected = call(first(methods)).value
    for f in methods
        for _ = 1:4
            @test isequal(call(f).value, expected)
        end
        copyto!(work, input)
        CUDA.synchronize()
        trace = (CUDA.@profile external = false f(st, work, receipt)).device
        launches = count(name -> occursin("_ces_bath_", name), trace.name)
        downloads = sort!([
            Int(trace.size[i]) for
            i in eachindex(trace.name) if occursin("[copy device to", trace.name[i])
        ])
        println((; n, fn = nameof(f), launches, downloads))
        @test launches == (f === previous! ? ceil(Int, log2(n)) : cld(ceil(Int, log2(n)), 8))
        @test downloads == [24, 32]
    end
    for trial = 1:4
        results = zeros(2, 31)
        for k = 1:31, i in (isodd(trial + k) ? (1, 2) : (2, 1))
            timed = call(methods[i])
            @test isequal(timed.value, expected)
            @test timed.gpu_bytes == 0
            results[i, k] = timed.time * 1e6
        end
        us = map(row -> median(row), eachrow(results))
        println((; n, trial, previous = us[1], current = us[2], ratio = us[2] / us[1], results))
        flush(stdout)
    end
end
@testset "Paired CUDA source reductions" begin
    for count in (3, 257, 4096, 65537, 1048576)
        campaign(count)
    end
end
