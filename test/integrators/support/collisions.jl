# What the tests of all models with colliding particles need.
using LinearAlgebra, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const LOGARITHMS = [1.0 0.6; 0.6 2.0]

"Return the exact energy of the particles and the three components of their momentum."
function totals(species)
    moment(ps, f) = Q(ps.m) * sum(Q.(ps.weight) .* f)
    energy = sum(ps -> moment(ps, sum(v -> Q.(v) .^ 2, ps.v)) / 2, species)
    return [energy; [sum(ps -> moment(ps, Q.(ps.v[c])), species) for c = 1:3]]
end
flat(b) = [b.energy; b.momentum...]

"The next number tells whether two generators have the same state."
next(rng) = rand(copy(rng), UInt64)

"Give the particles the velocities after the fields have acted on them for the time `dt`."
function kick!(ps, E, B, g, shape, dt)
    e, b = map(field -> gather_vector!(map(zero, ps.v), field, ps, g, shape), (E, B))
    a = Float64(dt) * ps.q / 2ps.m
    for p in eachindex(ps.weight)
        e_p, b_p, v = (Float64[f[p] for f in F] for F in (e, b, ps.v))
        # The new velocity w solves w = v + 2a*(e + (v + w)/2 x b).
        turn = a * [0 b_p[3] -b_p[2]; -b_p[3] 0 b_p[1]; b_p[2] -b_p[1] 0]
        w = (I - turn) \ ((I + turn) * v + 2a * e_p)
        foreach((f, x) -> f[p] = x, ps.v, w)
    end
end

# Particles collide with the velocities that they have at the time of the fields. `shift!(1)`
# leads to that time and `shift!(-1)` back. Return the energy that the collisions give to these
# velocities and to the stored ones.
function collide_in_phase!(collide!, shift!, species)
    before = totals(species)[1]
    shift!(1)
    synchronous = totals(species)[1]
    collide!()
    gain = totals(species)[1] - synchronous
    shift!(-1)
    return [gain, totals(species)[1] - before]
end
