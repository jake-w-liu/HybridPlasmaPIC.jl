using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function clock_stress(T)
    tested = 0
    for e in (-120, -36, -3, 0, 87),
        sub in (1, 2, 3, 5, 7, 9, 15, 31, 101),
        a = -3:3,
        b in (1, 2, 3)

        h = nextfloat(T(ldexp(1.25, e)), a)
        h2 = nextfloat(T(ldexp(1.75, e - b)), a)
        f = h / sub
        f2 = h2 / sub
        f >= 2floatmin(T) && f2 >= 2floatmin(T) || continue
        t = foldl(+, fill(f, sub))
        @assert H._radiating_prior_clock(Q(f) * sub, t, 2, sub)
        t = foldl(+, fill(f2, sub); init = t)
        @assert H._radiating_prior_clock((Q(f) + Q(f2)) * sub, t, 3, sub)
        tested += 2
    end
    @show T tested
end
for T in (Float32, Float64)
    clock_stress(T)
end
