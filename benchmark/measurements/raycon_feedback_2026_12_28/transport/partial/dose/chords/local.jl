using Test, LinearAlgebra, FFTW, HybridPlasmaPIC
const H = HybridPlasmaPIC
const R = H.Raycon
@assert startswith(pathof(H), pwd()) && VERSION >= v"1.13"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
@testset "320-bit local losses, deliberately missing early dose" begin
    setprecision(BigFloat, 320) do
        count = [0, 0]
        for x in (
                -700.0,
                -680.0,
                -600.0,
                -40.0,
                -1.0,
                0.0,
                2.5,
                360.0,
                689.0,
                708.95,
                709.74,
                709.78,
                710.0,
                712.0,
                715.0,
                720.0,
            ),
            gap in (1e-7, 0.25, 2.0, 100.0),
            size in (1, 2, 3, 4, 8, 16, 64),
            opening in (x + 2.0, 720.0),
            prior in (0.0, 0.5, 1e308),
            ratio in (15 // 16, 17 // 16)

            opening > x || continue
            y = x - gap
            loss = exp(big(x)) - exp(big(y))
            amount = Float64(ratio * loss / size)
            isfinite(amount) || continue
            @assert 0 < amount
            @assert size * big(amount) < exp(big(opening)) - exp(big(y))
            before = [prior; zeros(size)]
            after = [prior; fill(amount, size)]
            wave = (; lnP = [opening, x, y], dep = hcat(before, before, after))
            valid = size * big(amount) <= loss
            count[1+valid] += 1
            if valid
                @test H._tah_ray_dose_limit(wave, 1, 3) === nothing
            else
                @test_throws "segment tube power loss" H._tah_ray_dose_limit(wave, 1, 3)
            end
        end
        @show count
    end
end
@testset "Independent native conversion and resolution sweep" begin
    retained = rays = chords = 0
    for model in (:cld2x2, :cld3x3),
        theta in (0.001, 0.1, 0.3),
        h in (0.015, 0.02),
        lnE20 in (-740.0, -710.0, -600.0, -0.01, 0.0, 0.01, 601.0, 709.0)

        p = R.cmod_parameters(; model)
        p.t0 .= (1.1, 0.0, 0.0)
        u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7pi, p.cnst.c)
        di = inertial_length(u)
        a = R.trace_rays(
            u,
            p;
            s = 0.4,
            theta,
            kr = -31.5di,
            kz = 0.0,
            sigma_span = h,
            max_conversions = 1,
            amplitude = true,
            lnE20,
        )
        @test all(
            x -> x.status in (:end_of_span, :left_domain, :absorbed, :parent_absorbed),
            a.amplitude,
        )
        @test H._tah_ray_absorption_paths(a, length(p.acharge)) !== nothing
        retained += 1
        rays += length(a.rays)
        chords += sum(length(w.sigma) - 1 for w in a.amplitude) - length(a.conversions)
    end
    @show retained rays chords
end
