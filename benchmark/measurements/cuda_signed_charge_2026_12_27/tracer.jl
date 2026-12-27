# A stationary neutral mixture and a massless-in-density tracer.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA device required")
CUDA.allowscalar(false)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
function tracer(T, n::NTuple{D,Int}, policy) where {D}
    p = precision(T)
    a, b, c = ldexp.(one(T), (p, round(Int, 2p / 3), round(Int, p / 3)))
    populations = map(enumerate((T[a, 1], T[a-b], T[b-c], T[c+1], T[0]))) do (s, w)
        row = ParticleSet{D,T}(length(w); q = s in (1, 5) ? 1 : -1)
        row.weight .= w
        row.id .= s * 10 .+ (1:length(w))
        s == 5 && (row.x[1][1] = 1)
        device(row)
    end
    st = init!(
        cuda_electrostatic_stepper(n, T.(n), populations; dt = T(1 / 32), shape = NGP(), policy...),
    )
    q = cuda_electrostatic_host_snapshot(st)
    step!(st)
    endstate = cuda_electrostatic_host_snapshot(st)
    v = only(last(endstate.species).v[1])
    println((; T, n, policy, charge = first(q.fields.rho), peak = maximum(abs, q.fields.E[1]), v))
    @test iszero(q.fields.rho)
    @test all(iszero, q.fields.E)
    @test iszero(v)
end
mode = only(ARGS)
@assert mode in ("original", "signed")
options = mode == "original" ? (;) : (; charge_sum = :signed_bins)
@testset "Cancellation through a full step" begin
    for T in (Float32, Float64), n in ((3,), (3, 3), (3, 3, 3))
        tracer(T, n, options)
    end
end
