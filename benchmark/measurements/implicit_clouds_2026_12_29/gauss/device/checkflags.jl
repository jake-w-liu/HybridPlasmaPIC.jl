using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical CUDA")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function empty_particles()
    p = ParticleSet{3,Float64}(0; q = -1, m = 1)
    return ParticleSet{3,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
end
function controls()
    println((
        VERSION,
        pathof(HybridPlasmaPIC),
        CUDA.name(CUDA.device()),
        pkgversion(CUDA),
        Threads.nthreads(),
        BLAS.get_num_threads(),
    ))
    n = (7, 11, 3)
    st = init!(cuda_implicit_empic(n, Float64.(n), empty_particles(); dt = 1 / 4, c = 2))
    field = st.fields
    atol = st.configuration.constraint_atol
    vmax = st.configuration.nonlinear_atol
    function check(v, e, b, g, d, r)
        data = zeros(Int64, 9)
        data[4:9] .= reinterpret(Int64, [v, e, b, g, d, r])
        copyto!(st.status, data)
        CUDA.synchronize()
        X._ces_scope(st) do
            X._cpem_constraints(st; trial = true, endpoint = field)
        end
    end
    @test check(-0.0, 0.0, 0.0, atol, atol, atol) == (0.0, 0.0, atol, atol, atol)
    @test check(-vmax, vmax, vmax, 2atol, atol, atol) == (vmax, vmax, 0.0, 0.0, atol)
    @test_throws "constraint residual" check(0.0, 0.0, 0.0, 2atol, 0.0, 0.0)
    @test_throws "constraint residual" check(-0.0, 0.0, 0.0, 0.0, 0.0, nextfloat(atol))
    for sign in (1, -1)
        @test check(sign * nextfloat(vmax), 0.0, 0.0, 0.0, 0.0, 0.0) === nothing
        @test_throws "Maxwell residual" check(sign * vmax, nextfloat(vmax), 0.0, 0.0, 0.0, 0.0)
        @test_throws "Maxwell residual" check(sign * vmax, 0.0, nextfloat(vmax), 0.0, 0.0, 0.0)
    end
    for a in (field.E, field.B), d = 1:3, direction in (1, -1), axis = 1:3, far in (false, true)
        input = fill(direction * 120.0, n)
        fill!(selectdim(input, axis, 1), direction * (far ? 2.0 : prevfloat(120.0)))
        copyto!(a[d], input)
        CUDA.synchronize()
        status = X._ces_scope(st) do
            fill!(st.status, 0)
            X._cpem_check!(st, st.fourier, field, field, 1 / 4, 4.0)
            CUDA.synchronize(st.stream)
            Array(st.status)
        end
        @test iszero(status[1])
        @test signbit(reinterpret(Float64, status[4])) == (d == axis && !far)
        @test iszero(reinterpret(Float64, status[4]))
        fill!(a[d], 0.0)
    end
end
@testset "No bypass of the independent acceptance gates and axis flags" begin
    controls()
end
