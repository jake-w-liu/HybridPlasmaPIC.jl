module CUDAImplicitEMPublication

using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
function plasma(T, shape)
    n = (7, 3)
    p = ParticleSet{2,T}(prod(n); q = -1, m = 1)
    p.weight .= 1
    for (j, idx) in enumerate(CartesianIndices(n))
        p.x[1][j], p.x[2][j] = idx[1] - 1, idx[2] - 1
    end
    ps = ParticleSet{2,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    return init!(cuda_implicit_empic(n, T.(n), ps; shape, dt = 1 / 8, background_charge = 1))
end
@testset "Opening validation survives the charge and Fourier kernels" begin
    for T in (Float32, Float64), shape in (CIC(), TSC(), PCS())
        st = plasma(T, shape)
        ps = only(st.species)
        snapshot = cuda_implicit_em_host_snapshot
        step!(st)
        before = snapshot(st)
        for (a, value) in (
            (ps.x[1], T(Inf)),
            (ps.x[2], T(NaN)),
            (ps.x[1], T(-2)),
            (ps.weight, T(Inf)),
            (ps.weight, T(-1)),
            (ps.v[3], T(NaN)),
            (only(st.motion).offsets.accepted[1], Inf),
        )
            good = Array(a)
            fill!(a, value)
            @test_throws ArgumentError step!(st; dt = 0)
            @test_throws ArgumentError step!(st)
            copyto!(a, good)
            @test isequal(snapshot(st), before)
        end
        @test step!(st) === st
        @test st.step == 2
    end
end

@testset "Work errors share the final status of converged trials only" begin
    st = plasma(Float64, CIC())
    saved = cuda_implicit_em_host_snapshot(st)
    X._ces_scope(st) do
        # Stage a finite trial with unrepresentable kinetic change.
        w = only(st.motion)
        foreach(a -> fill!(a, 0.0), (w.v..., w.vmid..., st.fourier.mid.E...))
        fill!(w.v[1], 0x1p600)
        points = [only(st.species).x]
        for converged in (false, true)
            status = zeros(Int64, 9)
            status[4] = reinterpret(Int64, converged ? 0.0 : 1.0)
            copyto!(st.status, status)
            X._cpem_enqueue_work!(st, true, points, 1 / 8, 1.0)
            if converged
                @test_throws "category 9" X._cpem_certificate!(
                    st,
                    st.fields,
                    st.fields,
                    0.0,
                    1.0;
                    trial = true,
                )
            else
                @test X._cpem_certificate!(st, st.fields, st.fields, 0.0, 1.0; trial = true) ===
                      nothing
                @test all(iszero, Array(st.work_digits))
            end
        end
    end
    @test isequal(cuda_implicit_em_host_snapshot(st), saved)
    @test step!(st) === st
    @test all(iszero, st.latest.work)
end

end
