# A second discretization of Maxwell's equations on the Yee grid, in rational numbers. It finds
# every sample by its place, which is counted in half cells.
using Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

nodal(electric, c, d) = electric ? c != d : c == d
place(electric, c, I) = ntuple(d -> 2I[d] - (nodal(electric, c, d) ? 2 : 1), length(I))
function entries(g, electric, c)
    walls(d) = nodal(electric, c, d) && !g.periodic[d]
    return CartesianIndices(ntuple(d -> g.n[d] + walls(d), length(g.n)))
end

"The sample of component `c` at a place, or nothing beyond a wall."
function sample(F, g, electric, c, s)
    I = ntuple(d -> fld(g.periodic[d] ? mod(s[d], 2g.n[d]) : s[d], 2) + 1, length(s))
    return checkbounds(Bool, F[c], I...) ? Q(F[c][I...]) : nothing
end

# With `minus = +` and positive fields, all functions give bounds for the rounding errors.
function slope(F, g, electric, c, s, d, minus = -)
    d > length(s) && return Q(0)
    high = sample(F, g, electric, c, Base.setindex(s, s[d] + 1, d))
    low = sample(F, g, electric, c, Base.setindex(s, s[d] - 1, d))
    return isnothing(high) || isnothing(low) ? Q(0) : minus(high, low) / Q(g.dx[d])
end

"The curl of electric or magnetic fields at the places of the other field."
function curl(F, g, electric, minus = -)
    return ntuple(3) do c
        j, k = mod1(c + 1, 3), mod1(c + 2, 3)
        map(entries(g, !electric, c)) do I
            s = place(!electric, c, I)
            minus(slope(F, g, electric, k, s, j, minus), slope(F, g, electric, j, s, k, minus))
        end
    end
end

"Fields after half a step for B, a step for E and half a step for B."
function leapfrog(g, E, B, c, dt, impulse, minus = -)
    kick(F, factor, change) = map((f, x) -> minus.(Q.(f), factor .* x), F, change)
    half = kick(B, Q(dt) / 2, curl(E, g, true, minus))
    drive = map((x, p) -> minus.(Q(dt) * Q(c)^2 .* x, Q.(p)), curl(half, g, false, minus), impulse)
    next = map((e, x) -> Q.(e) .+ x, E, drive)
    return next, kick(half, Q(dt) / 2, curl(next, g, true, minus))
end
sizes(F) = map(a -> abs.(a), F)

"Whether a number agrees with the exact one, up to rounding of terms of the given size."
function agrees(x::T, exact, bound, ulps = 8) where {T}
    isfinite(x) || return x == T(exact)
    return abs(Q(x) - exact) <= ulps * Q(eps(T)) * bound + Q(nextfloat(zero(T)))
end
agree(F, exact, bound) = all(c -> all(agrees.(F[c], exact[c], bound[c])), eachindex(F))

grid(T, n, dx, boundaries) = YeeGrid(n, T.(n .* dx); boundaries)

"Fill fields with values whose signs alternate, so that most differences are large."
function fill_fields!(fields, electric, magnetic, g)
    rng = Xoshiro(5)
    for (F, amplitude) in ((fields.E, electric), (fields.B, magnetic)), a in F
        for I in CartesianIndices(a)
            a[I] = amplitude * (-1)^sum(Tuple(I)) * (0.8 + rand(rng) / 5)
        end
    end
    return apply_yee_pec!(fields, g)
end

# Grids of one, two and three dimensions with each kind of boundary on the first axis.
const GRIDS = (
    ((3,), (0.75,), (:pec,)),
    ((4,), (1.5,), (:periodic,)),
    ((3, 4), (0.75, 1.5), (:pec, :periodic)),
    ((4, 3), (0.75, 1.5), (:periodic, :pec)),
    ((3, 2, 4), (1.25, 0.75, 1.5), (:pec, :periodic, :pec)),
    ((4, 3, 2), (1.25, 0.75, 1.5), (:periodic, :pec, :periodic)),
)
