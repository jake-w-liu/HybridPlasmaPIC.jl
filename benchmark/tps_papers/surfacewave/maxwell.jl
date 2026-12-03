using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")
include("branch_mesh.jl")

function generate_maxwell(out)
    W, Family = TPSSurfaceWaves, TPSSurface.MatchedFamily
    publish(out) do stage
        tm, ions, tensors = NamedTuple[], NamedTuple[], NamedTuple[]
        for (U, d, ka, cs, alphas) in (
            (0.65, 0.9, principal_tm_mesh(), (400.0,), (1, 0, -1)),
            (0.5, 0.75, (0.015, 0.03, 0.06, 0.1), (400.0, 500.0, 2000.0), (1, 0)),
        )
            for alpha in alphas, a in ka, s in (1, -1)
                f, k = Family(; U, d, alpha), s * a
                es = TPSSurface.surface_pole(f, k)
                for c in cs
                    r = W.maxwell_surface_pole(f, k; c)
                    push!(
                        tm,
                        (;
                            U,
                            d,
                            alpha,
                            k,
                            c,
                            omega_r = real(r.omega),
                            gamma = imag(r.omega),
                            coarse_r = real(r.coarse.omega),
                            coarse_gamma = imag(r.coarse.omega),
                            r.residual,
                            r.refinement,
                            es_r = real(es.omega),
                            es_gamma = imag(es.omega),
                        ),
                    )
                end
            end
        end
        for alpha in (1, 0, -1), k in (0.1, -0.1), mu in (0.0, 1 / 73440.0)
            r = W.mobile_ion_surface_pole(Family(; alpha), k; mu)
            push!(
                ions,
                (;
                    alpha,
                    k,
                    mu,
                    omega_r = real(r.omega),
                    gamma = imag(r.omega),
                    r.residual,
                    r.refinement,
                ),
            )
        end
        # Held-out full complex matrix elements, both Fourier signs and oblique angles.
        for K in (0.001, 0.03, 0.5),
            theta in (0.0, 0.4, 1.2, π / 2),
            omega in (0.75 + 0.03im, 0.003 + 0.0001im, 0.0002 + 0.0003im),
            mu in (0.0, 1 / 73440.0)

            B = W.maxwell_tensor(Family(), K, theta, omega; mu)
            for i = 1:3, j = 1:3
                push!(
                    tensors,
                    (;
                        K,
                        theta,
                        omega_r = real(omega),
                        omega_i = imag(omega),
                        mu,
                        i,
                        j,
                        m_r = real(B[i, j]),
                        m_i = imag(B[i, j]),
                    ),
                )
            end
        end
        table(joinpath(stage, "tm.csv"), tm)
        table(joinpath(stage, "ions.csv"), ions)
        table(joinpath(stage, "tensors.csv"), tensors)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_maxwell(only(ARGS))
end
