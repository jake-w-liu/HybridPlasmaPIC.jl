# Parallel propagation at unit density, guide field and q/m.
# The transverse tension factor A = 1 - (p_parallel - p_perp)/|B|^2
# enters both the ion acceleration and the Hall part of Faraday.
# For exp(i(kx + wt)) we have w u = k A b and w b = k u + k^2 A b.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical GPU is required")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function wave(n, T, h, branch)
    D = length(n)
    k = 2pi / n[1]
    amplitude = 1 / 32
    magnitude = hypot(1.0, amplitude)
    A = 1 - (3 / 8 / magnitude^2 - magnitude / 8) / magnitude^2
    beta = A * k^2
    omega = (beta + branch * sqrt(beta^2 + 4beta)) / 2
    cold = (k^2 + branch * sqrt(k^4 + 4k^2)) / 2
    mode = [cispi(2 * (I[1] - 1) / n[1]) for I in CartesianIndices(n)]
    field = amplitude * mode
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        u = k * A * field[I] / omega
        p.v[2][j], p.v[3][j] = real(u), imag(u)
    end
    v = (map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
    ions = ParticleSet{D,T}(v...)
    B = map(dev, (ones(T, n), T.(real(field)), T.(imag(field))))
    model = HybridModel(CGLElectrons(T(1 / 8), T(3 / 8), one(T), one(T)))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, ions; dt = T(h), B, shape = CIC(), NB = 2))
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
        maximum(abs, u .- (k * A / omega) * cis(omega * (1 - h / 2)) .* field) /
        (amplitude * abs(k * A / omega))
    frequency = angle(sum(b .* conj.(mode)))
    # Setting A to one removes the anisotropic force in both equations.
    phase_error = abs(frequency - omega)
    density_error = maximum(abs, Float64.(f.n) .- 1)
    divergence = cuda_hybrid_host_diagnostics(st).divergence_max
    result = (;
        n,
        T,
        h,
        branch,
        A,
        omega,
        cold_error = abs(frequency - cold),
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

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "CGL circular branches" begin
    @testset "CGL waves $n $T $branch" for (n, T) in (
            ((8,), Float32),
            ((8,), Float64),
            ((8, 3), Float32),
            ((8, 3), Float64),
            ((8, 3, 2), Float32),
            ((8, 3, 2), Float64),
        ),
        branch in (-1, 1)

        results = map(h -> wave(n, T, h, branch), (1 / 8, 1 / 16, 1 / 32))
        for key in (:field_error, :velocity_error)
            errors = map(r -> getproperty(r, key), results)
            orders = log2.((errors[1] / errors[2], errors[2] / errors[3]))
            println((; n, T, branch, key, orders))
            @test all(p -> 1.8 < p < 2.2, orders)
            @test last(errors) < 0.001
        end
        @test last(results).phase_error < 0.001
        @test last(results).cold_error > 0.04
        @test maximum(r -> r.density_error, results) < 1e-5
        @test maximum(r -> r.divergence, results) <= 128eps(T)
    end
end
