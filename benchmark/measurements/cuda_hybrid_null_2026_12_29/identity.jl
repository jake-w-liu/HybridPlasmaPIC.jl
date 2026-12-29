using HybridPlasmaPIC
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println((VERSION, Base.pkgversion(CUDA), CUDA.name(CUDA.device()), Threads.nthreads()))
flush(stdout)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function lost_row(label)
    p = ParticleSet{1,Float64}(8; q = 1, m = 1)
    only(p.x) .= 0:7
    p.v[1] .= 0.25
    p.id .= 1:8
    row = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    h = 1 / 8
    st = if label == :es
        cuda_electrostatic_stepper((8,), (8.0,), row; dt = h)
    elseif label == :proper
        cuda_electrostatic_stepper((8,), (8.0,), row; dt = h, relativistic_c = 2.0)
    else
        cuda_hybrid_stepper((8,), (8.0,), HybridModel(IsothermalElectrons(0.0)), row; dt = h)
    end
    init!(st)
    clone = ParticleSet{1,Float64}(row.x, row.v, row.weight, row.id, row.tag, row.q, row.m)
    st.species[1] = clone
    try
        step!(st)
        println((;
            label,
            stale = Array(only(row.x))[1],
            current = Array(only(clone.x))[1],
            step = st.step,
        ))
    catch e
        println((; label, refusal = e))
    end
    flush(stdout)
end
for label in (:hybrid, :es, :proper)
    lost_row(label)
end
