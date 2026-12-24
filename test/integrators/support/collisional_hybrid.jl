# Kinetic ions that collide and move with fluid electrons. The files that test this model include
# this fixture. It repeats a step from the hybrid model and the collision operator, which have
# tests of their own, in the order that the guide docs/COLLISIONAL_HYBRID.md describes.
include("collisions.jl")

const COULOMB = (; epsilon0 = 1 / 2, weight_to_number = 1 / 4, u_floor = 1e-2)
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
    model = haskey(physics, :resistivity) ? CoulombHybridModel : HybridModel
    inner = HybridStepper(g, model(closure; nfloor = 0.05, physics...), shape, 0)
    B = inner.fields.B
    foreach(fill!, B, (0.4, -0.3, 0))
    B[3] .= 0.2 .* cospi.(2 .* (0:g.n[1]-1) ./ g.n[1])
    fill!(inner.fields.pe, 0.3)
    return inner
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
    angle_law = :takizuka_abe,
    exchange! = Returns(nothing),
)
    h, previous = eltype(inner.fields.n)(dt), inner.last_dt[]
    options = (; COULOMB..., coulomb_log = logarithm, angle_law, rng)
    collide!(dt) = collide_coulomb!(species, inner.g, dt; options...)
    work = zeros(BigFloat, 4)
    if split === :coulomb_field_coulomb
        function half!(lag)
            function shift!(sign)
                electric = H._particle_electric_field(inner)
                for (s, ps) in enumerate(species)
                    # The friction with the electrons differs between the species.
                    field = H._population_field(inner, electric, s)
                    kick!(ps, field, inner.fields.B, inner.g, inner.shape, sign * lag / 2)
                end
            end
            # The way back and the next kick use the electric field of the new velocities.
            function scatter!()
                collide!(h / 2)
                renew!(inner, species, 0)
            end
            return collide_in_phase!(scatter!, shift!, species)
        end
        opening = half!(previous)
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
