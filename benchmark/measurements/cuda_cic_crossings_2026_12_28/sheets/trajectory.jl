# Full Cartesian populations and maximum errors against the plane references.
# Shared by the independent host and physical scripts.
using HybridPlasmaPIC
include("sheet.jl")
function load_population(::Val{D}, ::Type{T}, case, m, eta, sign, charge, A) where {D,T}
    n = ntuple(_ -> m, D)
    ps = ParticleSet{D,T}(prod(n); q = T(charge), m = one(T))
    U = stream(D, case)
    for (i, I) in enumerate(CartesianIndices(n))
        phase = 2 * (sum(Tuple(I)) - D + D * eta) / m
        q = sign * A * cospi(phase)
        u = ntuple(d -> U[d] + (d <= D ? q : 0), 3)
        gamma = case === :classical ? 1.0 : sqrt(1 + sum(abs2, u))
        for d = 1:D
            ps.x[d][i] = (I[d] - 1 + eta) * SIDE / m
        end
        for d = 1:3
            ps.v[d][i] = u[d] / gamma
        end
        ps.weight[i] = (SIDE / m)^D
        ps.id[i] = i
        ps.tag[i] = D
    end
    return ps
end
function fullrows(d, T, case, m, eta, pair; A = AMP)
    e = load_population(d, T, case, m, eta, 1, -1, A)
    if pair
        p = load_population(d, T, case, m, eta, -1, 1, A)
        e.weight ./= 2
        p.weight ./= 2
        return [e, p]
    end
    return [e]
end
periodic(x) = x - SIDE * round(x / SIDE)
function metric(ps, u0, m, eta, reference, offset = 0)
    D = length(ps.x)
    xmax = vmax = umax = 0.0
    wraps = 0
    for (i, I) in enumerate(CartesianIndices(ntuple(_ -> m, D)))
        j = mod1(sum(Tuple(I)) - D + 1, m) + offset
        for d = 1:D
            dx = Float64(ps.x[d][i]) - (I[d] - 1 + eta) * SIDE / m
            wraps += abs(dx) > SIDE / 2
            xmax = max(xmax, abs(periodic(dx - reference.x[d, j])))
        end
        for d = 1:3
            vmax = max(vmax, abs(Float64(ps.v[d][i]) - reference.v[d, j]))
            if u0 !== nothing
                umax = max(umax, abs(Float64(u0[d][i]) - reference.u[d, j]))
            end
        end
    end
    return (; wraps, errors = (xmax, vmax, umax) ./ AMP)
end
function measured(rows, proper, m, eta, reference)
    match = map(eachindex(rows)) do i
        metric(rows[i], proper === nothing ? nothing : proper[i], m, eta, reference, (i - 1) * m)
    end
    return (;
        wraps = sum(z -> z.wraps, match),
        errors = reduce((a, b) -> max.(a, b), getproperty.(match, :errors)),
    )
end
