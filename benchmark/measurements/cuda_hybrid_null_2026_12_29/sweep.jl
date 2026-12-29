using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
println((VERSION, Base.pkgversion(CUDA), CUDA.name(CUDA.device()), Threads.nthreads()))
flush(stdout)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(dev, ps.x),
    map(dev, ps.v),
    dev(ps.weight),
    dev(ps.id),
    dev(ps.tag),
    ps.q,
    ps.m,
)
function solver(n::NTuple{D}, T; impulse = false, nc = prod(n)) where {D}
    p = ParticleSet{D,T}(nc)
    for (j, I) in enumerate(CartesianIndices(n))
        j > nc && break
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
    end
    p.id .= eachindex(p.id)
    scale = impulse ? T(maxintfloat(T) / 2) : T(1.25)
    p.weight .= scale
    b = (fill(one(T), n), fill(scale, n), fill(T(0.75), n))
    if impulse
        p.weight[1] += 1
        b[2][1] += 1
    end
    model = HybridModel(IsothermalElectrons(one(T)))
    return cuda_hybrid_stepper(
        n,
        T.(n),
        model,
        dev(p);
        dt = T(1 / 16),
        B = map(dev, b),
        shape = CIC(),
        NB = 1,
    )
end
function trial(n, T, impulse)
    st = solver(n, T; impulse)
    init!(st)
    s = cuda_hybrid_host_snapshot(st)
    ref = [
        -(2pi / n[1]^2) *
        sum(k * sinpi(2k * (I[1] - 1) / n[1]) for k = -((n[1] - 1) ÷ 2):((n[1]-1)÷2)) *
        prod(I[d] == 1 for d = 2:length(n); init = 1) for I in CartesianIndices(n)
    ]
    target = impulse ? ref : zero(ref)
    errorgrad = maximum(abs, s.fields.gradp[1] - target)
    errorcurl = maximum(abs, s.fields.J[3] - target)
    peak = maximum(maximum(abs, a) for a in s.fields.E)
    println((; n, T, impulse, errorgrad, errorcurl, peak))
    flush(stdout)
    if !impulse
        try
            step!(st)
            v = maximum(maximum(abs, Array(a)) for a in only(st.species).v)
            println((; n, T, v))
        catch e
            println((; n, T, refusal = e))
        end
        flush(stdout)
    end
end
for (T, d) in ((Float32, 2), (Float64, 1), (Float64, 3))
    for k in (11, 17, 19, 29, 31, 37, 53, 127)
        n = ntuple(i -> i == 1 ? k : (i == 2 ? 3 : 2), d)
        for impulse in (false, true)
            trial(n, T, impulse)
        end
    end
end
