# Particles and fields on an Apple GPU. The tests need the hardware and fail without it.
import Metal
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
prepare_gpu_backend!(Val(:metal)) # Refuses access to single elements from the host.

private(a::Array{T,D}) where {T,D} = Metal.MtlArray{T,D,Metal.PrivateStorage}(a)

"Copy particles to private memory of the GPU, which the models require."
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(private, ps.x),
    map(private, ps.v),
    private(ps.weight),
    private(ps.id),
    private(ps.tag),
    ps.q,
    ps.m,
)

"Particles in one dimension from rows `(position, velocity)`."
ions(rows...; options...) = ions(collect(rows); options...)
function ions(rows::Vector; q = 1, m = 1, weight = 1, first_id = 1)
    ps = ParticleSet{1,Float32}(length(rows); q = Float32(q), m = Float32(m))
    for (p, (x, v)) in enumerate(rows)
        ps.x[1][p] = x
        foreach(c -> ps.v[c][p] = v[c], 1:3)
    end
    ps.weight .= weight
    ps.id .= first_id .+ (0:length(rows)-1)
    return ps
end
