using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")

function generate_equilibrium(out)
    Family, W = TPSSurface.MatchedFamily, TPSSurfaceWaves
    v = range(-3.5, 3.5; length = 401)
    f, c = [W.velocity_distribution(Family(; alpha), v, v) for alpha in (1, 0)]
    publish(out) do stage
        # Row i and column j use vx=v[i], vy=v[j], respectively.
        open(joinpath(stage, "joint_difference.csv"), "w") do io
            for row in eachrow(f.joint - c.joint)
                all(isfinite, row) || error("nonfinite distribution")
                println(io, join(row, ','))
            end
        end
        table(
            joinpath(stage, "marginals.csv"),
            [
                (;
                    v = v[i],
                    normal = f.normal[i],
                    parallel = f.parallel[i],
                    current = f.current[i],
                    control_normal = c.normal[i],
                    control_parallel = c.parallel[i],
                    control_current = c.current[i],
                ) for i in eachindex(v)
            ],
        )
        hierarchy, moments = NamedTuple[], NamedTuple[]
        for p = 2:8
            f, c = Family(; p), Family(; p, alpha = 0)
            for (a, b, l) in
                Iterators.flatten((((i, j, n - i - j) for i = 0:n for j = 0:n-i) for n = 0:2p+1))
                push!(
                    moments,
                    (;
                        p,
                        a,
                        b,
                        c = l,
                        correlated = W.tensor_moment(f, a, b, l),
                        control = W.tensor_moment(c, a, b, l),
                    ),
                )
            end
            for z in (complex(inv(sqrt(2.0))), -1.0im)
                r = W.surface_coefficients(f; omega = z)
                push!(
                    hierarchy,
                    (;
                        p,
                        omega_r = real(z),
                        omega_i = imag(z),
                        A0_r = real(r.A0),
                        A0_i = imag(r.A0),
                        A1_r = real(r.A1),
                        A1_i = imag(r.A1),
                        coarse_A0_r = real(r.coarse.A0),
                        coarse_A0_i = imag(r.coarse.A0),
                        coarse_A1_r = real(r.coarse.A1),
                        coarse_A1_i = imag(r.coarse.A1),
                        refinement = r.refinement,
                    ),
                )
            end
        end
        table(joinpath(stage, "hierarchy.csv"), hierarchy)
        table(joinpath(stage, "moments.csv"), moments)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_equilibrium(only(ARGS))
end
