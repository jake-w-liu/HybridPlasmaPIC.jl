using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const hd = joinpath(
    pkgdir(HybridPlasmaPIC),
    "benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction",
)
include(joinpath(hd, "split.jl"))

function classify(st)
    T = typeof(st.c)
    w = st.work
    # Reevaluate at the last Newton iterate. For every axial cell the
    # possible E and J in the observed binades are multiples of their
    # respective spacings. Hence E + dt*J is an integer multiple of d.
    H._implicit_em_residual!(w.trial_residual, st, w.z, true)
    E = w.endpoint.E[1]
    J = w.endpoint.J[1]
    bound = Q(w.tolerance) * Q(w.electric_scale)
    lattice = fixed = published = raw = zero(Q)
    for i in eachindex(E)
        e0 = Q(w.old.E[1][i])
        target = e0 - Q(w.h) * Q(J[i])
        d = gcd(Q(eps(E[i])), Q(w.h) * Q(eps(J[i])))
        lattice = max(lattice, abs(e0 - d * round(e0 / d)))
        fixed = max(fixed, abs(target - Q(T(target))))
        published = max(published, abs(target - Q(E[i])))
        raw = max(raw, abs(target - Q(w.z[18+i])))
    end
    @assert max(raw, published) > bound
    reason = lattice > bound ? :binades : fixed > bound ? :current : :projection
    return (reason, Float64.((lattice, fixed, raw, published) ./ bound)...)
end
function analyze()
    counts = Dict{Tuple{DataType,Symbol},Int}()
    cases = readlines(joinpath(hd, "fixed", "wk304split.txt"))
    for row in cases
        occursin(",unresolved_line_search,", row) || continue
        T, pow, k, kind, s, forcing, h, e = split(row, ",")[1:8]
        T = T == "Float32" ? Float32 : Float64
        st, ps, dt = varying(
            T,
            (3,),
            parse(Int, pow),
            1,
            parse(Int, s),
            Symbol(kind),
            parse(Int, h),
            parse(Bool, forcing),
            parse(Int, k),
        )
        step!(st, ps, dt)
        result = advance(st, ps, ldexp(dt, -parse(Int, e)))
        details = result === :ok ? (:ok,) : classify(st)
        key = (T, first(details))
        counts[key] = get(counts, key, 0) + 1
        println(join((T, pow, k, kind, s, forcing, h, e, details...), ","))
    end
    @show counts
end
analyze()
