using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")

# Sample both EM mode factors in the strip from the real axis to the continued
# retarded surface pole. This excludes sampled bulk zeros, not all singularities
# for arbitrary complex q. Normalizing factors are real and nonzero.
function strip(f, k, omega, nq, nedge, nt)
    W = TPSSurfaceWaves
    pole = conj(omega)
    c = 400.0
    left, right = real(pole) - 0.025, real(pole) + 0.025
    bottom, top = 1.3imag(pole) - 1e-4, 1e-5
    path = W._rectangle(left, right, bottom, top, nedge)
    trule = TPSSurface._rule(nt)
    min_o, min_h, maxstep, winding = Inf, Inf, 0.0, 0.0
    for q in logrange(1e-7, 1e3; length = nq)
        K = hypot(q, k)
        g = W._geometry(f, q / K, k / K)
        so, sh = 0.0, 0.0
        prev_o, prev_h = 0.0im, 0.0im
        for (i, om) in enumerate(path)
            B = W._blocks(g, K, om, c, 0.0, 1 / 3, trule)
            o, h = B.O / (-(c * K)^2), B.hybrid / (-c^2 * K^4)
            min_o, min_h = min(min_o, abs(o)), min(min_h, abs(h))
            if i > 1
                po, ph = angle(o / prev_o), angle(h / prev_h)
                so += po
                sh += ph
                maxstep = max(maxstep, abs(po), abs(ph))
            end
            prev_o, prev_h = o, h
        end
        winding = max(winding, abs(so) / (2π), abs(sh) / (2π))
    end
    min(min_o, min_h) > 0 && maxstep < 0.15 && winding < 1e-8 ||
        error("bulk obstruction or unresolved continuation strip at $k")
    return (;
        k,
        nq,
        nedge,
        nt,
        omega_r = real(omega),
        gamma = imag(omega),
        left,
        right,
        bottom,
        top,
        min_o,
        min_h,
        maxstep,
        winding,
    )
end

function generate_continuation(out)
    f = TPSSurface.MatchedFamily()
    rows = NamedTuple[]
    publish(out) do stage
        for ka in (0.03, 0.045, 0.06, 0.075, 0.1, 0.12), k in (-ka, ka)
            z = TPSSurfaceWaves.maxwell_surface_pole(f, k).omega
            for (nq, nedge, nt) in ((701, 51, 64), (1401, 101, 96))
                push!(rows, strip(f, k, z, nq, nedge, nt))
            end
            println("continued surface strip checked at k=$k")
            flush(stdout)
        end
        table(joinpath(stage, "strips.csv"), rows)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_continuation(only(ARGS))
end
