using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")

function generate_longitudinal(out)
    W, Family = TPSSurfaceWaves, TPSSurface.MatchedFamily
    publish(out) do stage
        spectra, peaks, poles, controls, bulk = [NamedTuple[] for _ = 1:5]
        axis = range(0.66, 0.95; length = 1200)
        for alpha in (1, 0, -1), sign in (1, -1)
            f, k = Family(; alpha), 0.1sign
            l = W.reflection_spectrum(f, k, axis; nq = 32, nt = 64)
            h = W.reflection_spectrum(f, k, axis; nq = 64, nt = 128)
            for (w, x, y) in zip(axis, l, h)
                push!(spectra, (; alpha, k, omega = w, loss = y, coarse_loss = x))
            end
            r = W.spectral_peak(f, k)
            push!(peaks, (; alpha, k, r...))
        end
        for kabs in logrange(0.001, 0.15; length = 60), sign in (1, -1)
            k = sign * kabs
            r = TPSSurface.surface_pole(Family(), k)
            push!(
                poles,
                (;
                    k,
                    omega_r = real(r.omega),
                    gamma = imag(r.omega),
                    coarse_r = real(r.coarse_omega),
                    coarse_gamma = imag(r.coarse_omega),
                    r.residual,
                    r.refinement,
                ),
            )
        end
        for (series, U, d, alpha) in Iterators.flatten((
            ((1, 0.65, 0.9, a) for a in range(-1, 1; length = 21)),
            (
                (2, u, v, 1.0) for u in (0.25, 0.5, 0.65, 0.7) for
                v in range(0.05, 0.95; length = 19)
            ),
        ))
            f = Family(; U, d, alpha)
            a = W.surface_coefficients(f)
            for k in (0.1, -0.1)
                r = TPSSurface.surface_pole(f, k)
                push!(
                    controls,
                    (;
                        series,
                        U,
                        d,
                        alpha,
                        k,
                        omega_r = real(r.omega),
                        gamma = imag(r.omega),
                        r.residual,
                        r.refinement,
                        A1_r = real(a.A1),
                        A1_i = imag(a.A1),
                        coefficient_change = a.refinement,
                    ),
                )
            end
        end
        for K in logrange(0.008, 0.12; length = 36), angle in (0, 45), sign in (1, -1)
            a, b = sind(angle), cosd(angle)
            f = Family()
            r = W.longitudinal_pole(f, K * a, sign * K * b)
            # Project the full tensor, without assuming the lower odd moments vanish.
            M5 = sum(binomial(5, j) * a^j * b^(5 - j) * W.tensor_moment(f, j, 5 - j, 0) for j = 0:5)
            push!(
                bulk,
                (;
                    K,
                    angle,
                    sign,
                    omega_r = real(r.omega),
                    omega_i = imag(r.omega),
                    r.residual,
                    r.refinement,
                    leading_splitting = 6M5 * K^5,
                ),
            )
        end
        for (name, rs) in (
            ("spectrum", spectra),
            ("peaks", peaks),
            ("dispersion", poles),
            ("controls", controls),
            ("bulk", bulk),
        )
            table(joinpath(stage, name * ".csv"), rs)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_longitudinal(only(ARGS))
end
