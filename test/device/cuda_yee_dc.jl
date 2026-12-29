module CUDAYeeDC

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The periodic Gauss tests require an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function state(T, n, weights, background; bias = 0)
    p = ParticleSet{1,T}(length(weights); q = 1, m = 1)
    only(p.x) .= 0:(length(weights)-1)
    p.weight .= weights
    particles = ParticleSet{1,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    return init!(
        cuda_yee_em_stepper(
            (n,),
            (T(n),),
            particles;
            dt = T(1 / 16),
            background_charge = background,
            mean_electric_x = bias,
        ),
    )
end

@testset "Periodic Yee DC projection on $n cells, $T" for T in (Float32, Float64), n in (17, 101)
    snap = cuda_yee_em_host_snapshot
    st = state(T, n, ones(T, n), T(1 / 4))
    seed = snap(st)
    @test seed.fields.rho == fill(T(1.25), n)
    @test all(iszero, seed.fields.E[1])
    @test iszero(cuda_yee_em_host_diagnostics(st).projected_gauss_error)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        for k = 0:1
            saved = snap(st)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 23)
            after = snap(step!(st))
            @test after.step == k + 1
            @test after.fields == seed.fields
            @test after.species == seed.species
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                target = state(T, n, T[], T(1 / 4))
                @test isequal(snap(restore!(target, path)), saved)
                @test isequal(snap(step!(target)), after)
            end
        end
    end

    for sign in (-1, 1)
        background = sign * T(2)^70
        bias = T(1 / 8)
        biased = state(T, n, T[], background; bias)
        @test Array(biased.fields.E[1]) == fill(bias, n)
        # A single node one spacing above a large constant. The inverse
        # of the backward difference is a zero-mean ramp on the faces.
        contrast = eps(abs(background))
        perturbed = state(T, n, T[contrast], background)
        @test Array(perturbed.fields.rho) == [background + contrast; fill(background, n - 1)]
        exact = [Rational{BigInt}(contrast) * (n + 1 - 2i) / (2n) for i = 1:n]
        error = maximum(abs, Rational{BigInt}.(Array(perturbed.fields.E[1])) .- exact)
        @test error <= 32eps(T) * contrast
        @test cuda_yee_em_host_diagnostics(perturbed).projected_gauss_error <= 32eps(T) * contrast
    end
end

end
