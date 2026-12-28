include("planes.jl")
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
@show Base.pkgversion(CUDA) CUDA.name(CUDA.device())
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function advance(ps::ParticleSet{D,T}, m) where {D,T}
    row = ParticleSet{D,T}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    st = cuda_electrostatic_stepper(
        ntuple(_ -> m, D),
        ntuple(_ -> T(8), D),
        row;
        dt = T(1 / STEPS),
        shape = CIC(),
        background_charge = 1,
    )
    init!(st)
    for _ = 1:STEPS
        step!(st)
    end
    snap = cuda_electrostatic_host_snapshot(st)
    @test snap.step == STEPS && snap.time == one(T)
    CUDA.synchronize()
    return only(snap.species)
end

function measure(ps, m, ref)
    D, T = length(ps.x), eltype(ps.weight)
    n = ntuple(_ -> m, D)
    discrete = position = velocity = 0.0
    count = 0
    maxid = 0
    for (p, I) in enumerate(CartesianIndices(n))
        j = mod(sum(Tuple(I)) - D, m)
        initial = speed(j, D, m)
        for d = 1:D
            start = (I[d] - 0.5) * 8 / m
            raw = Float64(ps.x[d][p]) - start
            u = raw - 8round(raw / 8)
            v = Float64(ps.v[d][p])
            position = max(position, abs(u - initial * sin(1)))
            velocity = max(velocity, abs(v - initial * cos(1)))
            gap = max(abs(u - ref.x[j+1]), abs(v - ref.v[j+1]))
            if gap > discrete
                maxid = p
                discrete = gap
            end
            count += abs(raw) > 4
        end
    end
    return (;
        D,
        T,
        m,
        ref.extent,
        ref.shifts,
        count,
        maxid,
        position = position / AMPLITUDE,
        velocity = velocity / AMPLITUDE,
        discrete = discrete / AMPLITUDE,
    )
end
@testset "Periodic CIC diagonal traversal" begin
    for D = 1:3, T in (Float32, Float64)
        for m in (32, 64, 128, 256)
            D == 3 && m > 128 && continue
            reference = crossing(D, m)
            ps = advance(electrons(Val(D), m, T), m)
            e = measure(ps, m, reference)
            println(e)
            flush(stdout)
            @test e.discrete < (T === Float32 ? 6e-5 : 1e-9)
            @test (e.count > 0) == (m >= 128)
            if m == 32
                @test e == merge(e, compare_planes(ps, m, reference))
            end
            ps = nothing
            GC.gc(true)
            CUDA.reclaim()
        end
    end
end
