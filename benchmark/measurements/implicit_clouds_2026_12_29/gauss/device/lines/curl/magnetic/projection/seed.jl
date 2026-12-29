using HybridPlasmaPIC, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert VERSION >= v"1.13" && BLAS.get_num_threads() == 1 && Threads.nthreads() == 1
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function check(T, level, pulse, h, c)
    p = ParticleSet{2,T}(0; q = 0, m = 1)
    ps = ParticleSet{2,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
    B = ntuple(d -> zeros(T, 3, 3), 3)
    B[3][:, 1] .= T(level)
    B[3][1, 2] = T(pulse)
    L = T.((3.0, 3 * 0x1p64))
    st = init!(
        cuda_implicit_empic((3, 3), L, ps; B = map(cu, B), dt = T(h), c = T(c), max_iterations = 2),
    )
    a = cuda_implicit_em_host_snapshot(st)
    exact = a.fields.B == B
    weight = BigFloat(Array(st.g.k[1])[2]) / sqrt(BigFloat(3))
    first = Float64(weight * BigFloat(pulse) * BigFloat(h) * BigFloat(c)^2)
    @show T level pulse h c exact a.fields.B[3][1, 2] a.fields.B[3][3, 2] first
    try
        step!(st)
    catch ex
        ex isa ArgumentError || rethrow()
        @show ex
        @assert isequal(a, cuda_implicit_em_host_snapshot(st))
        return
    end
    f = cuda_implicit_em_host_snapshot(st)
    @assert isequal(f, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
    expected =
        BigFloat(h) *
        BigFloat(c)^2 *
        weight *
        (BigFloat(pulse) + BigFloat(f.fields.B[3][1, 2]) - BigFloat(f.fields.B[3][3, 2])) / 2
    actual = f.fields.E[2][2, 2]
    wrong_opening = Float64(abs(BigFloat(actual) - expected) / eps(T))
    @show f.schema actual wrong_opening f.latest.ampere
    flush(stdout)
end
setprecision(BigFloat, 384) do
    check(Float64, 3.0, 0x1p-55, 0x1p-64, 0x1p40)
    check(Float64, 3 * 0x1p40, 0x1p-15, 0x1p-16, 1.0)
    check(Float32, 3 * 0x1p56, 0x1p-2, 0x1p-12, 1.0)
end
