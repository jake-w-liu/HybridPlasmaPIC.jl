module CUDAImplicitEMLines

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A physical NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
function problem(T, n, axis)
    p = resident(ParticleSet{length(n),T}(0; q = -1, m = 1))
    return init!(cuda_implicit_empic(n, T.(n), p; dt = 1 / 8))
end
# The largest off-diagonal coefficient of the spectral differentiation
# matrix on an odd unit-spaced line is pi / (n sin(pi/n)). A transverse
# slice constant along this component's own axis contributes exactly zero.
function pulse!(r, axis, level, k)
    for I in CartesianIndices(r)
        transverse = I[mod1(axis + 1, ndims(r))]
        x = transverse == 1 ? level : zero(level)
        r[I] = transverse == 1 && I[axis] == 1 ? nextfloat(level, k) : x
    end
    m = size(r, axis)
    return abs(Float64(nextfloat(level, k)) - Float64(level)) * pi / (m * sinpi(1 / m))
end
function certificate(st, h)
    X._ces_scope(st) do
        fill!(st.status, 0)
        X._cpem_certificate!(st, st.fields, st.fields, h, 1.0)
    end
end
function check(T, n, axis)
    st = problem(T, n, axis)
    r = zeros(T, n)
    tol = st.configuration.constraint_atol
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 1)
        original = read(raw), read(arc)
        for (component, index) in ((:E, 3), (:B, 4))
            f = getproperty(st.fields, component)[axis]
            for (level, k) in ((4608, 0), (91, -3), (91, 4), (125, -4))
                reference = pulse!(r, axis, T(level), k)
                copyto!(f, r)
                if reference <= tol
                    @test step!(st; dt = 0) === st
                    # The duration keeps both curl increments below their
                    # independent bounds and leaves the divergence unchanged.
                    for h in (0.0, 0x1p-80)
                        value = certificate(st, h)[index]
                        if h == 0
                            @test abs(value - reference) <= 32eps(T) * tol
                        else
                            @test value <= tol
                        end
                    end
                else
                    @test_throws "constraint residual" step!(st; dt = 0)
                    @test_throws "constraint residual" certificate(st, 0x1p-80)
                    @test_throws "constraint residual" cuda_implicit_em_host_diagnostics(st)
                    @test_throws "constraint residual" save_checkpoint(raw, st)
                    @test_throws "constraint residual" archive_run(arc, st; rng_seed = 1)
                    @test (read(raw), read(arc)) == original
                end
                @test Array(f) == r
                @test iszero(st.step)
            end
            fill!(f, zero(T))
        end
        @test load_checkpoint!(st, raw) === st
        @test step!(st) === st
        @test load_archive!(st, arc) === st
        @test step!(st) === st
    end
end
@testset "Longitudinal derivatives on different transverse levels" begin
    for T in (Float32, Float64), D in (2, 3), axis = 1:D
        n = ntuple(i -> i == axis ? 7 : 3, D)
        check(T, n, axis)
    end
end
end
