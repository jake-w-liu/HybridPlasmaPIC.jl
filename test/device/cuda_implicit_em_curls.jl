module CUDAImplicitEMCurls

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function vacuum(T, D)
    p = ParticleSet{D,T}(0; q = 0, m = 1)
    return ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

# On an odd line of three nodes this is the magnitude of either nonzero
# coefficient of the spectral differentiation matrix in physical space.
factor(dx) = pi / (3dx * sinpi(1 / 3))

function certificate(st)
    X._ces_scope(st) do
        fill!(st.status, 0)
        X._cpem_certificate!(st, st.fields, st.fields, 1.0, 1.0)
    end
end

function controls(T, D, level_axis, pulse_axis)
    n = ntuple(_ -> 3, D)
    L = ntuple(d -> T(3 * (d == pulse_axis ? 0x1p-10 : 0x1p52)), D)
    st = init!(cuda_implicit_empic(n, L, vacuum(T, D); dt = 1))
    component = 6 - level_axis - pulse_axis
    level = T(eps(T) / eps(Float64))
    for field in (st.fields.E, st.fields.B), sign in (-1, 1), divisor in (32, 8), line in (1, 2)
        pulse = sign * eps(T) / divisor
        a = zeros(T, n)
        for I in CartesianIndices(n)
            a[I] = I[level_axis] == line ? level : I[pulse_axis] == 1 ? pulse : 0
        end
        copyto!(field[component], a)
        @test step!(st; dt = 0) === st
        reference = abs(pulse) * factor(0x1p-10)
        if reference > 64eps(T)
            @test_throws "Maxwell residual" certificate(st)
        else
            @test maximum(certificate(st)) <= 64eps(T)
        end
        fill!(field[component], zero(T))
    end
end

# The solve and the independent check take different transforms. With
# the long and short axes exchanged, one solve resolves the small mode
# and the other loses it. Classify the actual stored proposal directly.
function plane(level_axis, variable_dt)
    n = (3, 3)
    L = ntuple(d -> 3 * (d == level_axis ? 0x1p58 : 0x1p-7), 2)
    E = ntuple(_ -> zeros(n), 3)
    oriented(a) = level_axis == 1 ? a : transpose(a)
    seed = oriented(E[3])
    seed[1, :] .= 1
    seed[2:3, 1] .= eps() / 8
    st = init!(
        cuda_implicit_empic(
            n,
            L,
            vacuum(Float64, 2);
            dt = 8,
            c = 0x1p-32,
            variable_dt,
            E = map(device, E),
        ),
    )
    before = cuda_implicit_em_host_snapshot(st)
    @test before.fields.E == E
    success = try
        step!(st)
        true
    catch err
        err isa ArgumentError && occursin("Maxwell residual", err.msg) || rethrow()
        false
    end
    fields = success ? st.fields : st.candidate
    e = oriented(Array(fields.E[3]))
    b = oriented(Array(fields.B[level_axis]))
    residual = maximum(1:3) do i
        maximum(1:3) do j
            l, r = mod1(j - 1, 3), mod1(j + 1, 3)
            diff = (e[i, r] - e[i, l]) + (seed[i, r] - seed[i, l])
            abs(b[i, j] + (-1)^(level_axis - 1) * 4 * diff * factor(0x1p-7))
        end
    end
    @test success == (residual <= 64eps())
    if success
        @test st.latest.faraday <= 64eps()
        saved = cuda_implicit_em_host_snapshot(st)
        @test isequal(cuda_implicit_em_host_snapshot(step!(st; dt = 0)), saved)
        mktempdir() do dir
            path = joinpath(dir, "state")
            save_checkpoint(path, st)
            @test load_checkpoint!(st, path) === st
            @test isequal(cuda_implicit_em_host_snapshot(st), saved)
        end
    else
        @test_throws "Maxwell residual" step!(st)
        @test isequal(cuda_implicit_em_host_snapshot(st), before)
    end
end

@testset "Both Maxwell curls resolve a small signal on another line" begin
    for T in (Float32, Float64), D in (2, 3), i = 1:D, j = 1:D
        i == j || controls(T, D, i, j)
    end
    for level_axis in (1, 2), variable in (false, true)
        plane(level_axis, variable)
    end
end

end
