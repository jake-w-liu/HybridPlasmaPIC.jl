# Compare a planar diagonal where the exact relative velocity is antiparallel
# or parallel to the emitted direction. A quarter of a quadrant is exactly
# representable as an azimuth draw.
function diagonals(T)
    fast = ldexp(one(T), precision(T) + 4)
    for (s, t) in ((one(T), fast), (fast, one(T))),
        (dx, dy, turn) in ((1, 1, 1 / 8), (-1, 1, 3 / 8), (-1, -1, 5 / 8), (1, -1, 7 / 8))

        along(q) = (-dx * q, -dy * q, zero(T))
        g = FourierGrid((2,), (one(T),))
        p = first(together(g, spread(1); speed = 0))
        foreach(c -> p.v[c][1] = along(s)[c], 1:3)
        rng = Fixtures.Draws(
            fill(:normal => 0, 3)...,
            :uniform => 0.5,
            :uniform => 0.5,
            :uniform => turn,
        )
        collide_neutral_mcc!(p, 1; nσ = 1, T_n = 0, m_n = 1, u_n = along(t), rng)
        println((:diagonal, T, s, t, turn, map(only, p.v), along(one(T))))
        !isempty(ARGS) && last(ARGS) == "strict" && @assert map(only, p.v) == along(one(T))
    end
end
for T in (Float32, Float64)
    diagonals(T)
end
