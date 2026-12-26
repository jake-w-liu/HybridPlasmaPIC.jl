# Physical device check of the tensor force against a helix oblique to
# every active axis in D2 and D3. No host FFT or pressure owner is used.
using HybridPlasmaPIC, Test
using LinearAlgebra: cross, norm
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function helix(D, T, shape)
    n = ntuple(_ -> 6, D)
    count = prod(n)
    p = ParticleSet{D,T}(count)
    axis = [Float64(d <= D) for d = 1:3]
    k = (2pi / 6) * norm(axis)
    axis ./= norm(axis)
    first = D == 1 ? [0.0, 1.0, 0.0] : [-1.0, 1.0, 0.0] / sqrt(2)
    second = cross(axis, first)
    amplitude = 1 / 4
    strength = hypot(1.0, amplitude)
    perp = strength / 8
    parallel = (3 / 8) / strength^2
    fraction = (parallel - perp) / strength^2
    magnetic = ntuple(_ -> zeros(T, n), 3)
    predicted = [ntuple(_ -> zeros(Float64, n), 3) for _ = 1:3]
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        theta = 2 * sum(d -> I[d] - 1, 1:D) / 6
        b = amplitude * (cospi(theta) * first + sinpi(theta) * second)
        a = k * cross(axis, b)
        for d = 1:3
            magnetic[d][I] = T(axis[d] + b[d])
            predicted[1][d][I] = -k * b[d]
            predicted[2][d][I] = fraction * a[d]
            predicted[3][d][I] = (1 - fraction) * a[d]
        end
    end
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    model = HybridModel(CGLElectrons(T(1 / 8), T(3 / 8), one(T), one(T)))
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            model,
            ions;
            dt = T(1 / 256),
            NB = 2,
            shape,
            B = map(device, magnetic),
        ),
    )
    saved = cuda_hybrid_host_snapshot(st)
    f, g = saved.fields, saved.gyrotropic.fields
    force = get(g, :divergence, f.gradp)
    error(a, b) = maximum(abs, Float64.(a) .- b)
    current, stress, electric =
        map((x, y) -> maximum(map(error, x, y)), (f.J, force, f.E), Tuple(predicted))
    pressure = max(error(f.pe, perp), error(g.parallel, parallel))
    tol = 128eps(T)
    @test length(force) == 3
    @test error(f.n, 1.0) <= tol
    @test error(g.magnitude, strength) <= tol
    @test pressure <= tol
    @test current <= tol
    @test stress <= tol
    @test electric <= tol
    @test maximum(a -> maximum(abs, a), force) > 1e-2
    @test step!(st) === st
    report = cuda_hybrid_host_diagnostics(st)
    @test report.step == 1
    @test report.divergence_max <= tol
    println((; D, T, shape, pressure, current, stress, electric, report.divergence_max))
end

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "CGL helix" begin
    for D = 1:3, T in (Float32, Float64), shape in (NGP(), CIC(), TSC(), PCS())
        @testset "$D $T $shape" begin
            helix(D, T, shape)
        end
    end
end
