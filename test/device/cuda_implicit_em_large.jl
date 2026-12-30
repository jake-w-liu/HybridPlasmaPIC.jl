module CUDAImplicitLargeVelocity
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION >= v"1.13"
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA hardware and cuFFT required")
CUDA.allowscalar(false)
device(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
function marker(q, w)
    p = ParticleSet{1,Float64}(2; q, m = 1)
    p.x[1] .= (1, 2)
    p.v[2] .= (0x1p1023, -floatmax(Float64))
    p.weight .= w
    ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

@testset "Finite spectral velocity midpoints beyond half the Float64 range" begin
    # Each pair has equal and opposite charge at both nodes. No source,
    # displacement, impulse or work survives. Only the unhalved sum overflows.
    cases = (((0, 1.0),), ((1, 0.0),), ((1, floatmin(Float64)), (-1, floatmin(Float64))))
    for populations in cases, n_sub in (1, 3)
        @testset "populations $populations count $n_sub" begin
            rows = map(x -> marker(x...), collect(populations))
            st = init!(cuda_implicit_empic((5,), (5.0,), rows; dt = 3 / 8, n_sub))
            snap = cuda_implicit_em_host_snapshot
            first = snap(st)
            accepted = snap(step!(st))
            @test isequal(accepted.species, first.species)
            @test isequal(accepted.fields, first.fields)
            @test all(iszero, accepted.latest.work)
            @test iszero(accepted.latest.velocity)
            @test accepted.time == 3 / 8
            @test isequal(accepted, snap(step!(st; dt = 0)))
            mktempdir() do dir
                path = joinpath(dir, "large")
                save_checkpoint(path, st)
                next = snap(step!(st))
                @test isequal(snap(load_checkpoint!(st, path)), accepted)
                @test isequal(snap(step!(st)), next)
            end
        end
    end
end

@testset "Nonzero work with a finite mean and overflowing velocity sum" begin
    X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    p = marker(1, floatmin(Float64))
    rows = [p, marker(-1, floatmin(Float64))]
    st = init!(cuda_implicit_empic((5,), (5.0,), rows; dt = 1 / 8))
    X._ces_scope(st) do
        a = 0x1p1023
        b = nextfloat(a, 2)
        @test isinf(a + b)
        fill!(st.status, 0)
        for (ps, m) in zip(st.species, st.motion)
            foreach(copyto!, m.v, ps.v)
            foreach(copyto!, m.vmid, ps.v)
        end
        m = first(st.motion)
        copyto!(m.v[2], [b, -floatmax(Float64)])
        copyto!(m.vmid[2], [nextfloat(a), -floatmax(Float64)])
        foreach(v -> fill!(v, 0.0), X._cpem_arrays(st.candidate))
        points = map(ps -> ps.x, st.species)
        X._cpem_enqueue_work!(st, true, points, 1 / 8, 1.0)
        X._ch_status!(st.status, st.stream, "staged implicit EM kinetic work")
        digits = Array(st.work_digits)
        Q = Rational{BigInt}
        expected = Q(floatmin(Float64)) * (Q(b)^2 - Q(a)^2) / 2
        @test X._ciy_digit_sum(digits, 1, 5) == expected
        @test all(k -> iszero(X._ciy_digit_sum(digits, k, 5)), 2:5)
    end
end
end
