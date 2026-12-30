using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA, MPI
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional() && !MPI.Initialized()
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const fixed = only(ARGS) == "after"
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function opening(T, eta, A)
    n = (4, 4)
    k = T(pi / 2)
    ids = CartesianIndices(n)
    p = ParticleSet{2,T}(prod(n); q = 1, m = 1)
    B = (zeros(T, n), zeros(T, n), [T(1 + sinpi((I[2] - 1) / 2) / 2) for I in ids])
    pe = [A * T(2 + sinpi((I[1] - 1) / 2)) for I in ids]
    for (i, I) in enumerate(ids)
        x, y = Tuple(I) .- 1
        p.x[1][i], p.x[2][i] = x, y
        p.weight[i] = 1
        p.v[1][i] = k * T(cospi(y / 2)) / 2
        p.v[2][i] = -A * k * T(cospi(x / 2)) / B[3][i]
    end
    ions = ParticleSet{2,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    m = HybridModel(TransportElectrons(T(1.5)); η = eta)
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            m,
            ions;
            shape = NGP(),
            B = map(device, B),
            pe = device(pe),
            dt = inv(A) / 64,
        ),
    )
    return cuda_hybrid_host_snapshot(st)
end
@testset "Pressure cancellation preserves Ohmic E" begin
    for T in (Float32, Float64), sign in (-1, 1)
        A = T === Float32 ? T(2^30) : T(2^60)
        eta = T(1 / 4)
        i = sign == 1 ? 1 : 3
        f = opening(T, eta, A).fields
        ideal = opening(T, zero(T), A).fields
        measured = f.E[1][1, i]
        expected = eta * f.J[1][1, i]
        println((; T, sign, measured, expected, force = ideal.E[1][1, i]))
        @test f.J[1][1, i] == sign * T(pi / 4)
        @test iszero(ideal.E[1][1, i])
        @test measured == (fixed ? expected : zero(T))
        if fixed
            for c = 1:3
                @test f.E[c] == ideal.E[c] .+ eta .* f.J[c]
            end
        end
    end
end
