# Independent manufactured cold circular Hall wave. One marker per periodic
# node, no pressure, no initial density perturbation, |B_0| = q/m = n = 1.
# Let b = By + i Bz and u = uy + i uz. For the helical mode exp(i(kx + wt)),
# deposition and interpolation each apply the same scalar gain G.
# In the (b,u) basis the frequency matrix is [k² Gk; Gk G²-1].
# In-phase circular fields have no nonlinear axial force.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical GPU is required")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function wave(n, T, h, branch, shape = CIC())
    D = length(n)
    k = 2pi / n[1]
    gain = shape isa TSC ? (3 + cos(k)) / 4 : shape isa PCS ? (2 + cos(k)) / 3 : 1.0
    trace = k^2 + (gain^2 - 1)
    omega = (trace + branch * sqrt(trace^2 + 4k^2)) / 2
    ratio = gain * k / (omega + (1 - gain^2))
    amplitude = 1 / 1024
    mode = [cispi(2 * (I[1] - 1) / n[1]) for I in CartesianIndices(n)]
    field = amplitude * mode
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        u = isone(gain) ? k * field[I] / omega : ratio * field[I]
        p.v[2][j], p.v[3][j] = real(u), imag(u)
    end
    v = (map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
    ions = ParticleSet{D,T}(v...)
    B = map(dev, (ones(T, n), T.(real(field)), T.(imag(field))))
    model = HybridModel(IsothermalElectrons(zero(T)))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, ions; dt = T(h), B, shape, NB = 2))
    for _ = 1:Int(1 / h)
        step!(st)
    end
    state = cuda_hybrid_host_snapshot(st)
    f = state.fields
    b = complex.(Float64.(f.B[2]), Float64.(f.B[3]))
    v = only(state.species).v
    u = reshape(complex.(Float64.(v[2]), Float64.(v[3])), n)
    field_error = maximum(abs, b .- cis(omega) .* field) / amplitude
    velocity_error =
        maximum(abs, u .- ratio * cis(omega * (1 - h / 2)) .* field) / (amplitude * abs(ratio))
    frequency = angle(sum(b .* conj.(mode)))
    # A right-hand mode, a left-hand mode and an ideal Alfven
    # calculation must be distinct by much more than the finest error.
    phase_error = abs(frequency - omega)
    density_error = maximum(abs, Float64.(f.n) .- 1)
    divergence = cuda_hybrid_host_diagnostics(st).divergence_max
    result = (;
        n,
        T,
        shape,
        gain,
        h,
        branch,
        omega,
        frequency,
        phase_error,
        field_error,
        velocity_error,
        density_error,
        divergence,
    )
    println(result)
    return result
end

@testset "Cold ion and whistler waves $n $T $shape $branch" for (n, T, shape) in (
        ((8,), Float64, CIC()),
        ((8, 3), Float32, CIC()),
        ((8, 3, 2), Float64, CIC()),
        ((11, 3, 2), Float32, NGP()),
        ((11, 3, 2), Float32, CIC()),
        ((11, 3, 2), Float32, TSC()),
        ((11, 3, 2), Float32, PCS()),
        ((11, 3), Float64, PCS()),
    ),
    branch in (-1, 1)

    results = map(h -> wave(n, T, h, branch, shape), (1 / 8, 1 / 16, 1 / 32))
    k = 2pi / n[1]
    measured = last(results).frequency
    @test abs(measured - branch * k) > 0.05
    @test abs(measured + last(results).omega) > 0.5
    if !isone(last(results).gain)
        point = (k^2 + branch * sqrt(k^4 + 4k^2)) / 2
        @test abs(measured - point) > 0.01
    end
    for key in (:field_error, :velocity_error)
        errors = map(r -> getproperty(r, key), results)
        orders = log2.((errors[1] / errors[2], errors[2] / errors[3]))
        println((; n, T, shape, branch, key, orders))
        @test all(p -> 1.8 < p < 2.2, orders)
        @test last(errors) < 0.001
    end
    @test last(results).phase_error < 0.001
    @test maximum(r -> r.density_error, results) < 1e-5
    @test maximum(r -> r.divergence, results) <= 128eps(T)
end
