module CUDAImplicitEMLightSpeed
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
cu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
const snap = cuda_implicit_em_host_snapshot
const h = 0x1p-62
const c = 0x1.1a5e353f7ced9p+0
const tol = 64eps()
function build(pulse)
    B = ntuple(_ -> zeros(3, 3), 3)
    B[3][1, :] .= pulse
    vacuum = cu(ParticleSet{2,Float64}(0; q = 0, m = 1))
    return init!(
        cuda_implicit_empic(
            (3, 3),
            (3.0, 3 * 0x1p58),
            vacuum;
            B = map(cu, B),
            dt = h,
            c,
            max_iterations = 1,
        ),
    )
end
# A single conjugate pair gives a real-space derivative of k/sqrt(3)
# times the difference between neighboring Bz values. The first
# vacuum trial leaves B unchanged, since the opening E vanishes.
@testset "Ampère check uses both factors of light speed" begin
    for pulse in (0x1p68, 0x1p70)
        st = build(pulse)
        first = snap(st)
        @test first.fields.B[3][1, 1] == pulse
        k = BigFloat(Array(st.g.k[1])[2])
        curl = k * pulse / sqrt(BigFloat(3))
        proposed = h * (c * c) * Float64(curl)
        historical = abs(h * BigFloat(c * c) * curl - proposed)
        actual = abs(h * BigFloat(c)^2 * curl - proposed)
        @test historical < tol
        if pulse == 0x1p70
            @test actual > 2tol
            nearest = Float64(h * BigFloat(c)^2 * curl)
            @test abs(h * BigFloat(c)^2 * curl - nearest) > tol
            if only(ARGS) == "before"
                saved = snap(step!(st))
                @test saved.fields.E[2][2, 1] == proposed
                @test saved.fields.B == first.fields.B
                println((; pulse, proposed, tol, historical, actual, saved.latest))
            else
                @test_throws "Maxwell residual" step!(st)
                @test isequal(first, snap(st))
                @test isequal(first, snap(step!(st; dt = 0)))
            end
        else
            @test actual < tol
            saved = snap(step!(st))
            @test saved.fields.E[2][2, 1] == proposed
            @test saved.fields.B == first.fields.B
            @test saved.latest.ampere <= tol
            @test isequal(saved, snap(step!(st; dt = 0)))
            println((; pulse, proposed, tol, historical, actual, saved.latest))
        end
    end
end
end
