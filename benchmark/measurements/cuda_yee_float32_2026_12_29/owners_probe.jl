module OwnerProbe

using HybridPlasmaPIC, Test
import CUDA
CUDA.allowscalar(false)

device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
function marker(T, n, x)
    h = ParticleSet{1,T}(n; q = 1, m = 1)
    only(h.x) .= x
    h.v[1] .= 0.25
    h.weight .= 0.125
    return ParticleSet{1,T}(
        map(device, h.x),
        map(device, h.v),
        device(h.weight),
        device(h.id),
        device(h.tag),
        h.q,
        h.m,
    )
end

for T in (Float32, Float64)
    p = marker(T, 1, 1.0)
    st = init!(cuda_yee_em_stepper((8,), (T(8),), p; dt = 1 / 8))
    clone = ParticleSet{1,T}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
    @assert clone !== p
    st.species[1] = clone
    step!(st)
    stale = only(p.x) === st.motion[1].x
    @assert stale
    original = Array(only(p.x))
    step!(st)
    changed = original != Array(only(p.x))
    @assert changed
    println((; T, clone_replacement_accepted = true, stale, changed))
    flush(stdout)
end
end
