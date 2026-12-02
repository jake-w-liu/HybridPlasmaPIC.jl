# Usage and units: see README.md. The physical blocks are computed live; no
# target mode file or recompute_mode.py can enter this generator.
using HybridPlasmaPIC: TPSOpenModes as M
using LinearAlgebra, TOML, SHA

function take_matrix(io, shape = nothing)
    dims = parse.(Int, split(readline(io)))
    length(dims) == 2 && all(d -> 0 < d <= 10000, dims) && prod(dims) <= 10_000_000 ||
        error("invalid or missing physics response dimensions $dims")
    isnothing(shape) || Tuple(dims) == shape || error("expected $shape, received $dims")
    a = read!(io, Matrix{ComplexF64}(undef, dims...))
    all(isfinite, a) || error("nonfinite physics block")
    return a
end

function put_matrix(io, a)
    x = reshape(ComplexF64.(a), size(a, 1), :)
    println(io, size(x, 1), " ", size(x, 2))
    write(io, x)
end

function request(io, cmd, a = nothing)
    println(io, cmd)
    isnothing(a) || put_matrix(io, a)
    flush(io)
end

function blocks(io, λ, P, nets, es)
    request(io, "blocks $(real(λ)) $(imag(λ))")
    m = size(P, 1) ÷ 3
    nh = es ? 2 : 4
    G = take_matrix(io, (5m, 3m))
    H = take_matrix(io, (5m, nh))
    contact = take_matrix(io, (3m, 5m))
    Q = take_matrix(io)
    nk = size(Q, 2)
    size(Q, 1) == 3m && iseven(nk) || error("invalid trace response")
    T = take_matrix(io, (nk, nk))
    drive = take_matrix(io, (nk, 5m))
    faces = ntuple(2) do _
        (
            g = take_matrix(io),
            h = take_matrix(io),
            ci = take_matrix(io),
            co = take_matrix(io),
            medium = take_matrix(io),
        )
    end
    bm = M.eliminate(λ, G, H, T, drive, faces, P, nets)
    return (; bm, contact, Q, faces)
end

function matrix_at(io, b, P)
    request(io, "dense", b.bm.field)
    current = take_matrix(io, size(P))
    full = M.closure(P, b.bm.field, b.bm.incoming, current, b.contact, b.Q)
    return P' * full
end

function certify(P, λ, j, b, nets, weights, es, parts, certificate, certificate_name)
    f = b.bm.field * j
    incoming = b.bm.incoming * j
    outgoing = b.bm.outgoing * j
    full = P * j
    currents = parts(f)
    currents[3] += b.Q * incoming
    physical = sum(currents)
    residual = full - physical + b.contact * f
    certified = certificate(j)
    small = norm(certified)
    direct = norm(residual)
    parity = norm(residual - P * (P' * residual))
    work = map(jp -> 0.5 * real(dot(view(f, 1:length(full)), jp)), currents)
    tangents = map(t -> t * j, b.bm.faces)
    summary = Dict{String,Any}(
        "lambda" => [real(λ), imag(λ)],
        "full_action_residual" => direct,
        certificate_name * "_residual" => small,
        "parity_leakage" => parity,
        "elimination_residual" => b.bm.relative,
        certificate_name * "_action_difference" => norm(certified - P' * residual),
        "work" => Dict(zip(["ambient_trapped", "energetic_trapped", "passing", "cold"], work)),
    )
    max(small, direct) <= 2e-8 && summary[certificate_name*"_action_difference"] <= 2e-9 ||
        error("final physical checks failed $summary")
    power = []
    half = length(incoming) ÷ 2
    for (side, t) in enumerate(tangents)
        k = ((side-1)*half+1):(side*half)
        a = vcat(b.faces[side].co * t, outgoing[k])
        ret = vcat(b.faces[side].ci * t, incoming[k])
        r = b.faces[side].medium
        net = nets[side]
        dec = isnothing(net) ? r : M.reflection(net, r, λ)
        mismatch = norm(ret - dec * a) / max(norm(ret), norm(a))
        mismatch < 1e-8 || error("source characteristic mismatch $mismatch")
        if !es
            inc, out = weights[side]
            rf = Diagonal(inc) * r * Diagonal(1 ./ out)
            # Open and controlled states are on the same power normalization.
            if isnothing(net)
                medout = out .* a
                medin = rf * medout
                stored, defect = 0.0, 0.0
            else
                budget = M.network_power(net, rf, λ, out .* a)
                medout, medin = budget.medium_out, budget.medium_in
                stored, defect = budget.stored, budget.defect
            end
            flux = (side == 1 ? -0.5 : 0.5) * real(t[1] * conj(t[4]) - t[2] * conj(t[3]))
            src = abs2.(out .* a) - abs2.(inc .* ret)
            med = abs2.(medout) - abs2.(medin)
            abs(flux - sum(src[1:2])) <= 2e-12 * max(norm(t)^2, eps(0.0)) ||
                error("Poynting port normalization")
            push!(
                power,
                Dict(
                    "source_photon" => flux,
                    "source_particle" => sum(src[3:end]),
                    "medium_photon" => sum(med[1:2]),
                    "medium_particle" => sum(med[3:end]),
                    "line_energy" => stored,
                    "network_balance" => defect,
                    "trace_defect" => mismatch,
                ),
            )
        end
    end
    arrays = (;
        field = f,
        current = full,
        physical_current = physical,
        incoming,
        outgoing,
        left_face = tangents[1],
        right_face = tangents[2],
        residual,
        trapped_ambient = currents[1],
        trapped_energetic = currents[2],
        passing = currents[3],
        cold = currents[4],
    )
    if !es
        summary["faces"] = power
        m = length(f) ÷ 5
        # Orthogonal DG projection. Kept distinct from the continuous energy.
        summary["DG_EM_energy"] = (sum(abs2, f) + abs2(0.35 / λ) * sum(abs2, f[2m+1:3m])) / 4
    end
    return (; summary, arrays)
end

function save_mode(folder, label, cert, sol, grid, parity, es, r, τ, producer)
    λ = sol.lambda
    path = joinpath(folder, label)
    mkdir(path)
    cert.summary["history"] = [
        Dict(
            "lambda" => [real(v.lambda), imag(v.lambda)],
            "relative" => v.relative,
            "damping" => v.damping,
        ) for v in sol.history
    ]
    merge!(
        cert.summary,
        Dict(
            "r_X" => r,
            "tau_X" => τ,
            "grid" => grid,
            "parity" => parity,
            "electrostatic" => es,
            "producer" => producer,
        ),
    )
    for (name, a) in pairs(cert.arrays)
        open(io2 -> put_matrix(io2, a), joinpath(path, "$name.bin"), "w")
    end
    open(io2 -> TOML.print(io2, cert.summary), joinpath(path, "mode.toml"), "w")
    println(
        "POLE $label ",
        λ,
        " full=",
        cert.summary["full_action_residual"],
        " work=",
        cert.summary["work"],
    )
    flush(stdout)
end

function run(io, folder, grid, parity, es)
    bases = ntuple(_ -> take_matrix(io, (2, 2)), 2)
    request(io, "weights")
    weights = ntuple(2) do _
        v = ntuple(_ -> vec(take_matrix(io)), 2)
        all(w -> all(isreal, w) && all(>(0), real.(w)), v) || error("invalid flux weights")
        return map(w -> real.(w), v)
    end
    if !es
        rows = []
        for ω in (0.85, 0.87, 0.89, 0.91)
            request(io, "neutral 1e-7 $ω") # limiting absorption for the bare medium; exact neutral delay
            for side = 1:2
                rr = take_matrix(io)
                r0, r1 =
                    (M.reflection(M.XReturn(bases[side], -0.9, τ), rr, im * ω) for τ in (0.0, 1.78))
                err = opnorm(r0' * r0 - r1' * r1)
                err < 1e-10 && norm(r1 - r0) > 0.1 || error("neutral Gram test failed: $err")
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
        end
        open(p -> TOML.print(p, Dict("rows" => rows)), joinpath(folder, "neutral.toml"), "w")
    end
    n, degree = grid == "coarse" ? (24, 5) : (32, 7)
    P = M.current_projection(n, degree, parity)
    λ = 0.025 + (parity == -1 ? 0.895 : 0.87) * im
    j = nothing
    for (label, r, τ) in (
        es ? [("open", 0.0, 0.0)] :
        [("open", 0.0, 0.0), ("mirror", -0.9, 0.0), ("delayed", -0.9, 1.78)]
    )
        println("MODEL ", grid, " parity=", parity, " es=", es, " ", label, " start=", λ)
        flush(stdout)
        nets = label == "open" ? (nothing, nothing) : map(u -> M.XReturn(u, r, τ), bases)
        build(z) = blocks(io, z, P, nets, es)
        b = build(λ)
        seed = matrix_at(io, b, P)
        function action(z, v)
            c = build(z)
            f = c.bm.field * v
            request(io, "current", f)
            jp = vec(take_matrix(io, (size(P, 1), 1)))
            return P' * M.closure(P * v, f, c.bm.incoming * v, jp, c.contact, c.Q)
        end
        visit(row) = (println("ITER ", label, " ", row); flush(stdout))
        sol = M.solve_pole(action, λ, seed; current = j, visit)
        λ, j = sol.lambda, sol.current
        c = build(λ) # fresh final dense matrix and separate component actions
        function parts(f)
            request(io, "components", f)
            return [vec(take_matrix(io, (size(P, 1), 1))) for _ = 1:4]
        end
        cert = certify(P, λ, j, c, nets, weights, es, parts, j -> matrix_at(io, c, P) * j, "dense")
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
            "Julia joint solve; live pinned Python physical blocks",
        )
        GC.gc()
    end
    request(io, "end")
end

function main(args)
    length(args) == 6 || error("usage: generate.jl ARCHIVE NEW_OUTPUT PYTHON GRID PARITY em|es")
    archive, folder, python, grid, parity, kind = args
    grid in ("coarse", "fine") && kind in ("em", "es") && parity in ("-1", "1") || error("bad case")
    Base.ENDIAN_BOM == 0x04030201 || error("wire format requires a little-endian host")
    src = realpath(archive)
    dest = joinpath(realpath(dirname(abspath(folder))), basename(folder))
    startswith(dest * "/", src * "/") && error("evidence must be outside archive")
    mkdir(dest)
    prefix = Sys.isapple() && Sys.ARCH == :aarch64 ? ["arch", "-x86_64"] : String[]
    child = `$prefix $python -I $(joinpath(@__DIR__, "live_blocks.py")) $src $dest $grid $parity $kind`
    cmd = addenv(
        child,
        "OMP_NUM_THREADS" => "1",
        "MKL_NUM_THREADS" => "1",
        "VECLIB_MAXIMUM_THREADS" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
    )
    BLAS.set_num_threads(1)
    open(cmd, "r+") do io
        run(io, dest, grid, parse(Int, parity), kind == "es")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
