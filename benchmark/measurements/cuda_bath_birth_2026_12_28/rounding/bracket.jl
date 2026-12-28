using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA Cartesian sources require a GPU")
CUDA.allowscalar(false)
function device(ps::ParticleSet{D,T}) where {D,T}
    f(x) = CUDA.CuArray{eltype(x),1,CUDA.DeviceMemory}(x)
    return ParticleSet{D,T}(
        map(f, ps.x),
        map(f, ps.v),
        f(ps.weight),
        f(ps.id),
        f(ps.tag),
        ps.q,
        ps.m,
    )
end
const H = HybridPlasmaPIC
const Q = H._exact_rational
const SUPPLY =
    (; rate = 25, capacity = 9, weight = 0.3, velocity = (0.125, -0.25, 0.1), seed = 17, tag = 3)
const PHOTO = (;
    capacity = 43,
    weight = 0.3,
    hazard = 5,
    seed = 23,
    photon_energy = 1.25,
    binding_energy = 1,
    tag = 12,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)
diagnose(st) = cuda_electrostatic_host_diagnostics(st)

function pair(n::NTuple{D}, T; counts = (0, 0), start = UInt64(0)) where {D}
    return map(1:2) do s
        ps = ParticleSet{D,T}(counts[s]; q = T(2s - 3) / 8, m = T(2s - 1))
        for i in eachindex(ps.weight)
            ps.id[i] = start + UInt64(i + (s == 1 ? 0 : counts[1]))
            ps.weight[i] = T(1 / 8)
            for d = 1:D
                ps.x[d][i] = T(1 / 2)
                ps.v[d][i] = T(d) / T(10)
            end
        end
        device(ps)
    end
end

function build(n, T, shape, signed; dt = 0.1, rows = pair(n, T), kwargs...)
    charge_sum = signed ? :signed_bins : nothing
    return init!(cuda_electrostatic_stepper(n, map(T, n), rows; dt, shape, charge_sum, kwargs...))
end

@testset "Rational source values and intervals bracket the rounding midpoint" begin
    n = (5, 4)
    for T in (Float32, Float64)
        a = 1 << (precision(T) + 1)
        lo = (a + 3) // (a + 1)
        hi = (a + 9) // (a + 6)
        @test lo < (big(a) + 2) // big(a) < hi
        drift = (lo, -hi, hi)
        law = (; SUPPLY..., capacity = 1, weight = hi, velocity = drift)
        st = build(n, T, CIC(), true; dt = lo, pair_supply = law)
        @test st.dt === one(T)
        s = snapshot(step!(st; dt = lo))
        u = nextfloat(one(T))
        @test all(p -> only(p.weight) === u, s.species)
        @test all(p -> map(only, p.v) === (one(T), -u, u), s.species)
        for h in (hi, 1 // 0, 1 // (big(1) << 2048))
            @test_throws ArgumentError step!(st; dt = h)
            @test isequal(snapshot(st), s)
        end
    end
end
