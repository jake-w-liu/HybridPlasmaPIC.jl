# Native model from Table I, including fresh Julia turning-point geometry. The
# package integration supplies TPSOpenKinetics; the only on-disk physics input
# is the prescribed pair of face projectors shared across grids and parities.
include("generate.jl")

function network_input(path)
    digest = bytes2hex(open(sha256, path))
    digest == "649191a0426358950c4c12f77e85e730beb5749e0f56d87f5e764a3460c71588" ||
        error("wrong frozen input; use network_input.py on the pinned release")
    return open(path) do io
        readline(io)
        u = ntuple(_ -> read!(io, Matrix{ComplexF64}(undef, 2, 2)), 2)
        eof(io) || error("extra network input")
        u
    end
end

# The full contour driver's parity sectors share the same per-frequency
# geometry/trace/field maps, but not their cold current or parity projection.
function native_maps(K, ext, g, z, n, deg)
    es = ext.electrostatic
    nf, nh = es ? (1, 2) : (2, 4)
    lift = M.green_maps(z, n, deg, 32.0; es)
    tr = K.passing_traces(g, z)
    faces = ntuple(2) do i
        r = K.scattering(ext, z, i == 1 ? :left : :right)
        (; lift.faces[i]..., ci = r.ci[1:nf, 1:nh], co = r.co[1:nf, 1:nh], medium = r.reflection)
    end
    return (; lift, tr, faces)
end

function terminate(z, maps, P, nets)
    lift, tr, faces = maps.lift, maps.tr, maps.faces
    bm = M.eliminate(z, lift.G, lift.H, tr.T, tr.H, faces, P, nets)
    return (; bm, Q = tr.Q, contact = lift.contact, faces)
end

function native_case(K, input, folder, grid, parity, es; open_predecessor = nothing)
    positive = !isnothing(open_predecessor)
    positive &&
        (es || grid != "fine" || parity != -1) &&
        error("the positive mirror control is fine EM minus")
    BLAS.set_num_threads(1)
    bases = network_input(input)
    n, deg, orbit_degree, energy, panel, nx =
        grid == "coarse" ? (24, 5, 5, 10, 5.0, 32) : (32, 7, 7, 12, 3.0, 48)
    g = @time K.orbit_model(;
        n,
        degree = deg,
        orbit_degree,
        energy_order = energy,
        energy_panel_width = panel,
    )
    c = K.cold_core(; n, degree = deg, nx, parity)
    ext = K.half_range_exterior(; electrostatic = es)
    nf, nh = es ? (1, 2) : (2, 4)
    P = M.current_projection(n, deg, parity)
    weights = ntuple(2) do i
        outward = i == 2 ? 1 : -1
        map((-outward, outward)) do s
            vcat(fill(0.5, nf), 0.5 .* ext.vt .* sqrt.(abs.(filter(v -> s * v > 0, ext.speeds))))
        end
    end
    kernel(z, f) = K.orbit_action(g, z, f) + K.cold_action(c, z, f)
    println(
        "NATIVE grid=$grid n=$n degree=$deg parity=$parity ES=$es trapped=$(length(g.trapped)) passing=$(length(g.passing))",
    )
    flush(stdout)
    if !es
        rows = []
        for ω in (0.85, 0.87, 0.89, 0.91), (side, name) in enumerate((:left, :right))
            inc, out = weights[side]
            rr =
                Diagonal(inc) *
                K.scattering(ext, 1e-7 + im * ω, name).reflection *
                Diagonal(1 ./ out)
            r0, r1 =
                (M.reflection(M.XReturn(bases[side], -0.9, τ), rr, im * ω) for τ in (0.0, 1.78))
            err = opnorm(r0' * r0 - r1' * r1)
            err < 1e-10 && norm(r1 - r0) > 0.1 || error("neutral Gram failure")
            push!(
                rows,
                Dict(
                    "omega" => ω,
                    "side" => side,
                    "gram_error" => err,
                    "map_difference" => norm(r1 - r0),
                ),
            )
        end
        open(p -> TOML.print(p, Dict("rows" => rows)), joinpath(folder, "neutral.toml"), "w")
    end
    build(z, nets) = terminate(z, native_maps(K, ext, g, z, n, deg), P, nets)
    function act(z, v, b)
        f = b.bm.field * v
        return P' * M.closure(P * v, f, b.bm.incoming * v, kernel(z, f), b.contact, b.Q)
    end
    # A frequency-independent solver preconditioner is generated once at the
    # rounded band guess. Its role ends at linear updates, never residuals.
    anchor = 0.025 + im * (parity == -1 ? 0.895 : 0.87)
    open_ports = (nothing, nothing)
    j = nothing
    if positive
        # This optional control is continuation from OUR fresh open solve, not a
        # paper eigenvector, checkpoint or fitted initial condition. Independently
        # reevaluate it before using it. Normal primary runs never read a mode.
        md = TOML.parsefile(joinpath(open_predecessor, "mode.toml"))
        (md["grid"], md["parity"], md["r_X"], md["tau_X"], md["electrostatic"]) ==
        (grid, parity, 0.0, 0.0, false) || error("incorrect predecessor")
        startswith(md["producer"], "Native Julia geometry,") ||
            error("predecessor is not a native solve")
        current_file = joinpath(open_predecessor, "current.bin")
        jf = open(current_file) do io
            a = vec(take_matrix(io, (size(P, 1), 1)))
            eof(io) || error("trailing predecessor data")
            a
        end
        j = P' * jf
        norm(P * j - jf) < 1e-9 && abs(norm(j) - 1) < 1e-8 ||
            error("wrong predecessor gauge/parity")
        anchor = complex(md["lambda"]...)
        open(
            io -> TOML.print(
                io,
                Dict(
                    "input_current_sha256" => bytes2hex(open(sha256, current_file)),
                    "solver" => md["producer"],
                    "lambda" => md["lambda"],
                ),
            ),
            joinpath(folder, "continuation.toml"),
            "w",
        )
    end
    base = build(anchor, open_ports)
    if positive
        old_residual = norm(act(anchor, j, base))
        old_residual < 1e-8 || error("predecessor is not an open physical mode: $old_residual")
        println("NATIVE measured predecessor open residual ", old_residual)
        flush(stdout)
    end
    # This independent packed orbit-moment contraction is faster than sweeping
    # every current column individually. Only the linear preconditioner uses it.
    susceptibility = K.orbit_matrix(g, anchor)
    initial =
        P' * M.closure(
            P,
            base.bm.field,
            base.bm.incoming,
            susceptibility * base.bm.field + K.cold_action(c, anchor, base.bm.field),
            base.contact,
            base.Q,
        )
    v = normalize([cis(0.13j) for j in axes(P, 2)])
    anchor_error = norm(initial * v - act(anchor, v, base)) / max(norm(initial * v), eps())
    anchor_error < 1e-9 || error("dense and action anchor contractions disagree: $anchor_error")
    println("NATIVE independent dense anchor/action relative difference ", anchor_error)
    flush(stdout)
    λ = anchor
    cases =
        positive ? [("positive", 0.3, 0.0)] :
        es ? [("open", 0.0, 0.0)] :
        [("open", 0.0, 0.0), ("mirror", -0.9, 0.0), ("delayed", -0.9, 1.78)]
    for (label, r, τ) in cases
        nets = label == "open" ? open_ports : map(u -> M.XReturn(u, r, τ), bases)
        # At a fixed anchor, changing only the photon boundary changes the
        # field map by at most the number of homogeneous columns. Factor this
        # low-rank *field difference*, apply the exact kinetic tangent, and
        # include all particle feedback. This is NOT an approximation to M(λ)j.
        if label == "open"
            seed = initial
        else
            at = build(anchor, nets)
            df = at.bm.field - base.bm.field
            fact = svd(df; full = false)
            keep = findall(>(max(1e-14, first(fact.S) * 1e-12)), fact.S)
            length(keep) <= nh || error("unexpected network perturbation rank")
            left = fact.U[:, keep] * Diagonal(fact.S[keep])
            orbit_delta = isempty(keep) ? zero(P) : kernel(anchor, left) * fact.Vt[keep, :]
            seed =
                initial -
                P' * (orbit_delta + at.Q * (at.bm.incoming - base.bm.incoming) - at.contact * df)
        end
        live(z, v) = act(z, v, build(z, nets))
        visit(row) = (println("ITER ", label, " ", row); flush(stdout))
        sol = M.solve_pole(live, λ, seed; current = j, visit)
        λ, j = sol.lambda, sol.current
        at = build(λ, nets)
        parts(f) = [
            K.orbit_action(g, λ, f; population = :plateau),
            K.orbit_action(g, λ, f; population = :beam),
            K.orbit_action(g, λ, f; population = :passing),
            K.cold_action(c, λ, f),
        ]
        cert = certify(P, λ, j, at, nets, weights, es, parts, v -> act(λ, v, at), "all_population")
        if !es
            budget = M.electromagnetic_budget(
                λ,
                cert.arrays.current,
                (cert.arrays.left_face, cert.arrays.right_face),
                n,
                deg,
                32.0,
            )
            reldiff = norm(cert.arrays.field - budget.coefficients) / norm(cert.arrays.field)
            reldiff < 2e-10 || error("continuous/modal fields disagree: $reldiff")
            scale = max(abs(budget.represented_work), abs(budget.flux), 2real(λ) * budget.energy)
            abs(budget.balance) < 2e-9 * scale || error("pointwise Maxwell budget")
            merge!(
                cert.summary,
                Dict(
                    "continuous_EM_energy" => budget.energy,
                    "represented_work" => budget.represented_work,
                    "Maxwell_balance_relative" => abs(budget.balance) / scale,
                    "pointwise_modal_relative" => reldiff,
                    "kinetic_balance_relative" =>
                        abs(
                            2real(λ) * budget.energy +
                            budget.flux +
                            sum(values(cert.summary["work"])),
                        ) / scale,
                ),
            )
        end
        save_mode(
            folder,
            label,
            cert,
            sol,
            grid,
            parity,
            es,
            r,
            τ,
            "Native Julia geometry, fields, currents, scattering, elimination and root; frozen O/X physical input only",
        )
        GC.gc()
    end
end

function native_main(K, args)
    length(args) in (5, 6) || error(
        "usage: native.jl FROZEN_INPUT NEW_DIR coarse|fine -1|1 em|es [NATIVE_FINE_MINUS_OPEN_DIR_FOR_POSITIVE_MIRROR]",
    )
    input, folder, grid, parity, kind = args[1:5]
    grid in ("coarse", "fine") && kind in ("em", "es") && parity in ("-1", "1") ||
        error("invalid case")
    Base.ENDIAN_BOM == 0x04030201 || error("expected little-endian host")
    mkdir(folder)
    native_case(
        K,
        input,
        folder,
        grid,
        parse(Int, parity),
        kind == "es";
        open_predecessor = length(args) == 6 ? args[6] : nothing,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    using HybridPlasmaPIC: TPSOpenKinetics
    native_main(TPSOpenKinetics, ARGS)
end
