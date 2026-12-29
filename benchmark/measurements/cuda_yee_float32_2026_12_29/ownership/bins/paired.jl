using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function build(label, n)
    if label === :layer
        j = zeros(n + 1)
        j[2] = 0.25
        st = cuda_yee_em_stepper(
            (n,),
            (Float64(n),);
            dt = 1 / 32,
            boundaries = (:pec,),
            conductive_layer = (cells = ((2, 2),), peak_rate = ((1.0, 2.0),)),
            prescribed_current = true,
            E = (j, zeros(n + 1)),
        )
        current_impulse = (device(-j), device(j))
        return st, () -> step!(st; current_impulse), cuda_yee_em_host_snapshot
    end
    error("expected layer")
end

# Original power-series fold from 53536e68 with identical input bounds.
function reference(d, slot, bound)
    a = big(0)
    base = (slot - 1) * X._CYV_BIN_COUNT
    for i = (base+X._CYV_BIN_COUNT):-1:(base+1)
        x = d[i]
        0 <= x <= bound || throw(ArgumentError("bin bound"))
        a = (a << X._CYV_BIN_BITS) + x
    end
    return a // (big(1) << X._CYV_SQUARE_QUANTUM)
end
function full(f, st, n)
    a = ntuple(i -> f(st.layer.receipt, i, X._cyv_bin_headroom(n + 1)), 8)
    b = ntuple(i -> f(st.current.receipt, i, X._cyv_bin_headroom(n + 1, 4)), 2)
    (a, b)
end
function trial(f, st, n)
    v = full(f, st, n)
    for i = 2:32
        v = full(f, st, n)
    end
    return v
end
function test(n, st, advance)
    methods = (reference, X._cyv_decode_binary_sum)
    advance()
    elapsed = zeros(2, 13)
    allocations = zeros(Int, 2, 13)
    for j = 0:13
        advance()
        CUDA.synchronize()
        expected = full(reference, st, n)
        for index in (iseven(j) ? (1, 2) : (2, 1))
            a = @timed trial(methods[index], st, n)
            @test a.value == expected
            if j > 0
                elapsed[index, j] = 1e6 * a.time / 32
                allocations[index, j] = a.bytes ÷ 32
            end
        end
    end
    med(x) = ntuple(k -> sort(x[k, :])[7], 2)
    @show n elapsed allocations med(elapsed) med(allocations)
    @test last(med(allocations)) < first(med(allocations))
end
@testset "Paired exact reductions on physical receipts" begin
    for n in (64, 1024)
        st, advance, _ = build(:layer, n)
        test(n, st, advance)
    end
end
