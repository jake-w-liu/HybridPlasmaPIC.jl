include("header.jl")
using Serialization: serialize
snapshot(st) = cuda_electrostatic_host_snapshot(st)
diagnose(st) = cuda_electrostatic_host_diagnostics(st)
function dev(ps::ParticleSet{D,T}) where {D,T}
    d(a) = CUDA.CuArray{eltype(a),1,CUDA.DeviceMemory}(a)
    ParticleSet{D,T}(map(d, ps.x), map(d, ps.v), d(ps.weight), d(ps.id), d(ps.tag), ps.q, ps.m)
end
function seed_rows(
    n::NTuple{D,Int},
    T;
    counts = (0, 0),
    origin = zero(UInt64),
    masses = (1, 3),
) where {D}
    map(1:2) do s
        p = ParticleSet{D,T}(counts[s]; q = T(2s - 3) / 8, m = T(masses[s]))
        for j in eachindex(p.weight)
            p.weight[j] = T(0.125) * j
            p.id[j] = origin + UInt64(j + (s == 1 ? 0 : counts[1]))
            p.tag[j] = 17s
            for d = 1:D
                p.x[d][j] = T(mod(j + s + 2d, n[d]) + 0.3125)
                p.v[d][j] = T(0.0625 * (j - d + 2s))
            end
        end
        dev(p)
    end
end
function setup(
    n,
    T,
    shape;
    rows = seed_rows(n, T),
    L = map(T, n),
    dt = T(1 / 16),
    charge_sum = :signed_bins,
    kwargs...,
)
    cuda_electrostatic_stepper(n, L, rows; dt, shape, charge_sum, kwargs...)
end
const seed = UInt64(0x9dba21ca06871f39)
const drift = (0.1, -0.125, 0.75)
const pairlaw = (; rate = 16, capacity = 3, weight = 1 / 64, velocity = drift, seed, tag = 3)
const photolaw = (;
    hazard = 2048,
    capacity = 3,
    weight = 1 / 64,
    photon_energy = 1.25,
    binding_energy = 1,
    seed,
    tag = 9,
)
const Q = Rational{BigInt}
const C = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
