# Fresh post-solve certificate. The stored mode is a probe, never a solver seed.
# Reassemble the physical trace solve and independent packed orbit moments at
# each *final* λ, not the preconditioner frequency. No paper checkpoints here.
include("native.jl")

function dense_pair(K, input, folder, grid, tag)
    grid in ("coarse", "fine") && tag in ("open", "mirror", "delayed") ||
        error("invalid grid or return")
    BLAS.set_num_threads(1)
    bases = network_input(input)
    n, d, eo, panel, nx = grid == "coarse" ? (24, 5, 10, 5.0, 32) : (32, 7, 12, 3.0, 48)
    g = K.orbit_model(;
        n,
        degree = d,
        orbit_degree = d,
        energy_order = eo,
        energy_panel_width = panel,
    )
    ext = K.half_range_exterior()
    checks = Dict{String,Any}()
    for s in (-1, 1)
        path = joinpath(folder, "$(grid)_$(s)_em", tag)
        md = TOML.parsefile(joinpath(path, "mode.toml"))
        r, τ = tag == "open" ? (0.0, 0.0) : tag == "mirror" ? (-0.9, 0.0) : (-0.9, 1.78)
        (md["grid"], md["parity"], md["electrostatic"], md["r_X"], md["tau_X"]) ==
        (grid, s, false, r, τ) || error("wrong returned mode")
        z = complex(md["lambda"]...)
        P = M.current_projection(n, d, s)
        function readvec(key, k)
            open(joinpath(path, key * ".bin")) do io
                loaded = vec(take_matrix(io, (k, 1)))
                eof(io) || error("trailing data: $key")
                loaded
            end
        end
        J = readvec("current", size(P, 1))
        j = P' * J
        abs(norm(J) - 1) < 1e-10 && norm(J - P * j) < 1e-10 || error("bad gauge/parity")
        nets = r == 0.0 ? (nothing, nothing) : map(b -> M.XReturn(b, r, τ), bases)
        full = terminate(z, native_maps(K, ext, g, z, n, d), P, nets)
        f = full.bm.field * j
        a = full.bm.incoming * j
        b = full.bm.outgoing * j
        phys =
            K.orbit_matrix(g, z) * f +
            K.cold_action(K.cold_core(; n, degree = d, nx, parity = s), z, f) +
            full.Q * a
        residual = J + full.contact * f - phys
        row = Dict("lambda" => md["lambda"], "packed_full_residual" => norm(residual))
        for (name, v) in
            [("field", f), ("incoming", a), ("outgoing", b), ("physical_current", phys)]
            expected = readvec(name, length(v))
            err = norm(v - expected) / norm(expected)
            isfinite(err) && err < 2e-9 || error("dense certificate $name mismatch: $err")
            row[name*"_relative_error"] = err
        end
        δ = norm(residual - readvec("residual", length(residual)))
        norm(residual) < 2e-8 && δ < 2e-9 || error("dense residual mismatch")
        row["residual_vector_difference"] = δ
        checks[string(s)] = row
        println(stderr, "Checked final physical packed residual $grid $s $tag: ", norm(residual))
        flush(stderr)
    end
    return checks
end

if abspath(PROGRAM_FILE) == @__FILE__
    using HybridPlasmaPIC: TPSOpenKinetics
    length(ARGS) == 4 ||
        error("usage: certify_dense.jl FROZEN_INPUT NATIVE_DIR coarse|fine open|mirror|delayed")
    TOML.print(stdout, dense_pair(TPSOpenKinetics, ARGS...); sorted = true)
end
