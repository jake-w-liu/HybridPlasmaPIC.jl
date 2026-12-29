# Run outside MPI on an NVIDIA device in the actual checkout with Julia >=1.13.
module PassivePulse
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION >= v"1.13"
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function sample(T, count, budget, h, sign, nfast)
    n = (nfast, 3)
    L = (T(nfast * 0x1p-7), T(3 * 0x1p58))
    c = T(T === Float32 ? 0x1p-20 : 0x1p-32)
    E = ntuple(_ -> zeros(T, n), 3)
    E[3][1, :] .= sign * eps(T) / 16
    E[3][:, 1] .= T(eps(T) / eps(Float64))
    p = ParticleSet{2,T}(count; q = 0, m = 1)
    p.weight .= T(1)
    p.v[1] .= T(1 / 128)
    p.v[2] .= -zero(T)
    rows = ParticleSet{2,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
    st = init!(
        cuda_implicit_empic(n, L, rows; dt = T(h), c, E = map(cu, E), max_iterations = budget),
    )
    snap = cuda_implicit_em_host_snapshot
    before = snap(st)
    @test before.fields.E == E
    result = try
        snap(step!(st))
    catch err
        @test isequal(snap(st), before)
        @show T count budget h sign nfast err
        return nothing
    end
    @test isequal(result, snap(step!(st; dt = 0)))
    if count > 0
        @test only(only(result.species).x[1]) == T(h / 128)
        @test only(result.species).v == p.v
    end
    λ = BigFloat(Array(st.g.k[1])[2]) / (2sinpi(BigFloat(1) / nfast))
    expected = -λ * BigFloat(h) * BigFloat(E[3][1, 2])
    actual = BigFloat(result.fields.B[2][2, 2])
    mismatch = Float64(abs(expected - actual) / eps(T))
    if mismatch > 1 / 8
        @show T count budget h sign nfast expected actual mismatch result.schema
    end
    @test mismatch <= 1 / 8
    @test all(iszero, result.latest.work[1:4])
    @test all(a -> all(iszero, a), (result.fields.J..., result.fields.Jraw...))
    return result
end
@testset "Passive tracers cannot remove the weak vacuum impulse" begin
    for T in (Float32, Float64), nfast in (3, 5), budget in (1, 2), h in (1, 2), sign in (-1, 1)
        a = sample(T, 0, budget, h, sign, nfast)
        b = sample(T, 1, budget, h, sign, nfast)
        @test a !== nothing && b !== nothing
        if a !== nothing && b !== nothing
            @test a.fields == b.fields
            @test a.latest.work == b.latest.work
        end
    end
end
end
