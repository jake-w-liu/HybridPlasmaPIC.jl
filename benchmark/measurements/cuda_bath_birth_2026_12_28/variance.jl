using HybridPlasmaPIC, Test, Serialization
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && Threads.nthreads(:interactive) == 0
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println((;
    VERSION,
    CUDA = Base.pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    src = pathof(HybridPlasmaPIC),
    extension = E,
))
flush(stdout)
dev(v) = CUDA.CuArray{eltype(v),1,CUDA.DeviceMemory}(v)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
snap(st) = cuda_electrostatic_host_snapshot(st)
function ou(D, T; N = 16384)
    n = ntuple(d -> (5, 4, 3)[d], D)
    p = ParticleSet{D,T}(N; q = 0, m = 1)
    fill!(p.weight, one(T))
    h = 3 * 0x1p-53
    bath = (frequency = 0x1p-1022, temperature = 0x1p1022, seed = 1023)
    st = init!(
        cuda_electrostatic_stepper(
            n,
            T.(n),
            dev(p);
            shape = CIC(),
            dt = h,
            velocity_bath = bath,
            charge_sum = :signed_bins,
        ),
    )
    actual = only(st.configuration.velocity_bath.coefficients).noise
    exact = Float64(sqrt(-expm1(-2BigFloat(h) * bath.frequency) * bath.temperature))
    step!(st)
    s = snap(st)
    observed = sum(v -> sum(abs2, Float64.(v)), only(s.species).v) / (3N)
    z = (observed / exact^2 - 1) * sqrt(3N / 2)
    println((;
        kind = :noise,
        D,
        T,
        actual,
        exact,
        ratio = actual / exact,
        variance_ratio = observed / exact^2,
        z,
    ))
    flush(stdout)
    @test actual === exact
    @test abs(z) < 5
end

@testset "Thermal noise after a small exposure" begin
    for D = 1:3, T in (Float32, Float64)
        ou(D, T)
    end
end
