# Kinetic ions that collide and move with fluid electrons. The files that test this model include
# this fixture. It repeats a step from the hybrid model and the collision operator, which have
# tests of their own, in the order that the guide docs/COLLISIONAL_HYBRID.md describes.
using LinearAlgebra, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const COULOMB = (; epsilon0 = 1 / 2, weight_to_number = 1 / 4, u_floor = 1e-2)
const LOGARITHMS = [1.0 0.6; 0.6 2.0]
const TWO_SIDED = (; split = :coulomb_field_coulomb, variable_intervals = true)

"Return protons and alpha particles at random places, with unequal weights."
function gas(g::FourierGrid{D,T}) where {D,T}
    rng, cells = Xoshiro(1), prod(g.n)
    return map([(1, 1, 8, 0.6), (2, 4, 4, 0.3)]) do (q, m, per_cell, density)
        ps = ParticleSet{D,T}(per_cell * cells; q, m)
        foreach((x, L) -> x .= L .* rand!(rng, x), ps.x, g.L)
        foreach(v -> v .= T(0.4) .* randn!(rng, v), ps.v)
        ps.weight .= density * prod(g.dx) / per_cell .* (0.5 .+ rand!(rng, ps.weight))
        return ps
    end
end

function hybrid(g::FourierGrid{D,T}, closure, shape; physics...) where {D,T}
    inner = HybridStepper(g, HybridModel(closure; nfloor = 0.05, physics...), shape, 0)
    B = inner.fields.B
    foreach(fill!, B, (0.4, -0.3, 0))
    B[3] .= 0.2 .* cospi.(2 .* (0:g.n[1]-1) ./ g.n[1])
    fill!(inner.fields.pe, 0.3)
    return inner
end

# The velocity after fixed fields have acted on the ions for the time `dt`.
function kick!(inner, ps, dt)
    E, B = map((H._particle_electric_field(inner), inner.fields.B)) do field
        return gather_vector!(map(zero, ps.v), field, ps, inner.g, inner.shape)
    end
    a = Float64(dt) * ps.q / 2ps.m
    for p in eachindex(ps.weight)
        e, b, v = (Float64[f[p] for f in F] for F in (E, B, ps.v))
        # The new velocity w solves w = v + 2a*(e + (v + w)/2 x b).
        turn = a * [0 b[3] -b[2]; -b[3] 0 b[1]; b[2] -b[1] 0]
        w = (I - turn) \ ((I + turn) * v + 2a * e)
        foreach((f, x) -> f[p] = x, ps.v, w)
    end
end

function kinetic(species)
    return sum(species) do ps
        squares = sum(v -> big.(v) .^ 2, ps.v)
        return big(ps.m) / 2 * sum(big.(ps.weight) .* squares)
    end
end

# The ions collide with the velocities that they have at the time of the fields. Return the
# energy that this gives to these velocities and to the stored ones, which lag behind.
function collide_in_phase!(collide!, inner, species, lag)
    before = kinetic(species)
    foreach(ps -> kick!(inner, ps, lag), species)
    synchronous = kinetic(species)
    collide!()
    gain = kinetic(species) - synchronous
    foreach(ps -> kick!(inner, ps, -lag), species)
    return [gain, kinetic(species) - before]
end

# The moments and the electric field belong to the new velocities.
function renew!(inner, species, lag)
    H._hybrid_integer_moments!(inner, species)
    H._carried_ohms_law!(inner)
    iszero(lag) || H._recenter_carried_E!(inner, species, lag)
end

"""
Advance the hybrid model and its ions by a step with collisions, and return the work of both
halves. `exchange!(h)` acts after the collisions.
"""
function follow!(
    inner,
    species,
    dt,
    rng,
    logarithm;
    NB = 1,
    split = :field_then_coulomb,
    exchange! = Returns(nothing),
)
    h, previous = eltype(inner.fields.n)(dt), inner.last_dt[]
    collide!(dt) =
        collide_coulomb!(species, inner.g, dt; COULOMB..., coulomb_log = logarithm, rng)
    work = zeros(BigFloat, 4)
    if split === :coulomb_field_coulomb
        half!(lag) = collide_in_phase!(() -> collide!(h / 2), inner, species, lag / 2)
        opening = half!(previous)
        renew!(inner, species, previous)
        step!(inner, species, h; NB)
        work = [opening; half!(h)]
    else
        step!(inner, species, h; NB)
        collide!(h)
        exchange!(h)
    end
    renew!(inner, species, h)
    return work
end

"Return the largest differences between two models and their ions as parts of the allowed ones."
function errors(inner, species, known, ions)
    T = eltype(inner.fields.n)
    difference(a, b) = maximum(map((a, b) -> maximum(abs, a .- b), a, b)) / 256eps(T)
    return (
        x = maximum(i -> difference(species[i].x, ions[i].x), eachindex(ions)),
        v = maximum(i -> difference(species[i].v, ions[i].v), eachindex(ions)),
        B = difference(inner.fields.B, known.fields.B),
        E = difference(inner.fields.E, known.fields.E),
        pe = difference((inner.fields.pe,), (known.fields.pe,)),
    )
end

"The next number tells whether two generators have the same state."
next(rng) = rand(copy(rng), UInt64)
