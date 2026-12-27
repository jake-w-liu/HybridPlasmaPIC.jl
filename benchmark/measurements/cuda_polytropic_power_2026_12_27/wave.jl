# Longitudinal, periodic cold ions with no magnetic field. For p=a*n^gamma,
# linearization at n=1 gives n_t = -u_x, u_t = -a*gamma*n_x.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))

function wave(
    T,
    gamma,
    n,
    amplitude;
    ppc = 4,
    duration = 1 / 4,
    steps = n,
    detail = false,
    phase = 0.5,
)
    h = T(duration / steps)
    ions = ParticleSet{1,T}(ppc * n)
    x = [(j - 1 + phase) / (ppc * n) for j = 1:(ppc*n)]
    ions.x[1] .= x
    ions.v[1] .= amplitude .* sinpi.(2 .* x)
    ions.weight .= 1 / (ppc * n)
    g = T(gamma)
    a = inv(g)
    model = HybridModel(PolytropicElectrons(a, one(T), g))
    st = init!(
        cuda_hybrid_stepper(
            (n,),
            (one(T),),
            model,
            device(ions);
            dt = h,
            shape = TSC(),
            polytropic_power = :scaled,
        ),
    )
    for _ = 1:steps
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    @test s.time == T(duration)
    c = sqrt(Float64(g) * Float64(a))
    mode = cospi.(2 .* (0:n-1) ./ n)
    density = -2sum(mode .* (Float64.(s.fields.n) .- 1)) / (amplitude * n)
    pressure = -2sum(mode .* (Float64.(s.fields.pe) .- a)) / (amplitude * n)
    u = only(s.species).v[1]
    velocity = 2sum(Float64.(u) .* sinpi.(2 .* x)) / (length(x) * amplitude)
    ref = sinpi(2c * duration)
    err = (
        density = abs(density - ref / c),
        pressure = abs(pressure - c * ref),
        velocity = abs(velocity - cospi(2c * (duration - h / 2))),
    )
    println((; T, g, n, ppc, amplitude, density, pressure, velocity, err))
    flush(stdout)
    @test abs(sum(Float64, s.fields.n) / n - 1) <= 16eps(T)
    return detail ? (; density, pressure, velocity, err, c, state = s) : err
end
