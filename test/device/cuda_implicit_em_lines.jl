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
function certificate(st, h, opening = st.fields)
    X._ces_scope(st) do
        fill!(st.status, 0)
        X._cpem_certificate!(st, opening, st.fields, h, 1.0)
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

# A non-flat weak line cannot use its first sample as a common offset.
# A separate, strong constant line must still make no contribution.
function split_lines(T, D, axis)
    n = ntuple(_ -> 3, D)
    st = problem(T, n, axis)
    level = T(1024eps(T) / eps(Float64))
    tol = st.configuration.constraint_atol
    for f in (st.opening.E..., st.opening.B..., st.opening.rho)
        fill!(f, zero(T))
    end
    for pulse in (128eps(T), 256eps(T), -256eps(T))
        r = zeros(T, n)
        for I in CartesianIndices(r)
            line = I[mod1(axis + 1, D)]
            r[I] = line == 1 ? level : line == 2 && I[axis] == 1 ? pulse : zero(T)
        end
        peak = abs(Float64(pulse)) * pi / (3sinpi(1 / 3))
        for f in (st.fields.E[axis], st.fields.B[axis])
            copyto!(f, r)
            if peak <= tol
                @test step!(st; dt = 0) === st
                @test maximum(certificate(st, 0x1p-80)) <= tol
            else
                @test_throws "constraint residual" step!(st; dt = 0)
                @test_throws "constraint residual" certificate(st, 0x1p-80)
            end
            fill!(f, zero(T))
        end
        # E₀ = J/2 and E₁ = −J/2 satisfy both Maxwell rows at h = 1.
        # The electric divergence is admissible even on the failing
        # trials. Only continuity can reject them.
        @test peak / 2 < tol
        copyto!(st.fields.J[axis], r)
        copyto!(st.opening.E[axis], r ./ 2)
        copyto!(st.fields.E[axis], -r ./ 2)
        if peak <= tol
            @test certificate(st, 1.0, st.opening)[5] <= tol
        else
            @test_throws "constraint residual" certificate(st, 1.0, st.opening)
        end
        fill!(st.fields.J[axis], zero(T))
        fill!(st.fields.E[axis], zero(T))
    end
end

# Projection can leave a small longitudinal component at a different
# transverse level. Classify the actual stored candidate independently.
function split_projection(T)
    n = (3, 3)
    p = resident(ParticleSet{2,T}(0; q = 0, m = 1))
    st = cuda_implicit_empic(n, T.(n), p; dt = 1 / 8)
    seed = zeros(T, n)
    seed[:, 1] .= T(1024eps(T) / eps(Float64))
    seed[1, 2] = -1024eps(T)
    copyto!(st.fields.E[1], seed)
    accepted = try
        init!(st)
        true
    catch err
        err isa ArgumentError && occursin("constraint residual", err.msg) || rethrow()
        false
    end
    f = accepted ? st.fields : st.candidate
    x, y = map(a -> BigFloat.(Array(a)), f.E[1:2])
    peak = maximum(CartesianIndices(n)) do I
        i, j = Tuple(I)
        dx = x[mod1(i + 1, 3), j] - x[mod1(i - 1, 3), j]
        dy = y[i, mod1(j + 1, 3)] - y[i, mod1(j - 1, 3)]
        abs(dx + dy) * big(pi) / (3sinpi(big(1) / 3))
    end
    @test accepted == (peak <= st.configuration.constraint_atol)
    if !accepted
        @test !st.initialized && Array(st.fields.E[1]) == seed
        fill!(st.fields.E[1], zero(T))
        @test init!(st) === st
    end
end

@testset "A large transverse offset next to a weak longitudinal signal" begin
    for T in (Float32, Float64), D in (2, 3), axis = 1:D
        split_lines(T, D, axis)
    end
    for T in (Float32, Float64)
        split_projection(T)
    end
end
end
