using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK")
@assert VERSION == v"1.13.5"
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
BLAS.set_num_threads(1)
@assert BLAS.get_num_threads() == 1
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
println(
    "Path ",
    pathof(HybridPlasmaPIC),
    " Julia ",
    VERSION,
    " CUDA.jl ",
    Base.pkgversion(CUDA),
    " ",
    CUDA.name(CUDA.device()),
    " scalar off, BLAS ",
    BLAS.get_num_threads(),
)
flush(stdout)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
function flight(D, shape, cam; marker = 1)
    n = (5, 3, 4)[1:D]
    L = (1.0f0, 3.0f0, 4.0f0)[1:D]
    p = ParticleSet{D,Float32}(prod(n) + 1)
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:D
        p.x[d][j] = (I[d] - 1) * (L[d] / n[d])
        p.v[d][j] = d == 1 ? 0.25f0 : 0.0f0
    end
    p.id .= eachindex(p.weight)
    p.weight .= 1
    half = shape isa Union{NGP,TSC}
    origin = half ? 0.5f0 : 0.6f0
    h = ldexp(1.0f0 - eps(1.0f0), -15)
    v = ldexp(nextfloat(1.0f0), -12) * (half ? 1.0f0 : -2.0f0)
    p.x[1][end] = origin
    p.v[1][end] = v * marker
    model = HybridModel(IsothermalElectrons(0.0f0))
    args = (; shape, dt = h, NB = 2, particle_coordinates = :compensated)
    st = init!(
        cam ? cuda_camcl_stepper(n, L, model, device(p); cartesian = true, args...) :
        cuda_hybrid_stepper(n, L, model, device(p); args...),
    )
    step!(st)
    a = cam ? cuda_camcl_host_snapshot(st).core : cuda_hybrid_host_snapshot(st)
    s = cam ? st.core : st
    Q = Rational{BigInt}
    dx = Q(1.0f0 / 5)
    resolved = Float64.(only(a.species).x[1])[end]
    exact = Float64(Q(origin) + Q(h) * Q(v) - Q(resolved))
    r = only(a.offsets)[1][end]
    knot = half ? 5 // 2 : 3
    t = abs(Q(origin) + Q(h) * Q(v) - knot * dx) / dx
    idx = shape isa NGP ? 3 : shape isa TSC ? 2 : shape isa CIC ? 5 : 1
    field = zeros(Float32, n)
    selectdim(field, 1, idx) .= shape isa NGP ? 1.0f0 : 2.0f0^100
    expected =
        shape isa NGP ? 1.0f0 :
        Float32((shape isa TSC ? t^2 / 2 : shape isa CIC ? t : t^3 / 6) * big(2)^100)
    force = cu._ch_scope(s) do
        m = only(s.motion)
        chart = cu._cx_chart(s, only(s.species).x, m, :accepted)
        cu._cx_gather!(s, m, chart, s.fields, map(device, (field, field, field)))
        Array(m.Ep[1])[end]
    end
    mid = Array(only(s.motion).offsets.middle[1])[end]
    println((D, shape, cam, h, v, r, exact, mid, exact / 2, force, expected, vec(a.fields.n)[1:5]))
    flush(stdout)
    if ARGS[1] == "test"
        @test r == exact
        @test mid == exact / 2
        @test force == expected
        if shape isa NGP
            @test vec(a.fields.n)[1:5] == Float32[5, 5, 10, 5, 5]
        end
    end
end
@testset "Non-dyadic cell count and compensated product" begin
    for shape in (NGP(), CIC(), TSC(), PCS()), (D, cam) in ((1, false), (2, false), (3, true))
        flight(D, shape, cam)
    end
end
