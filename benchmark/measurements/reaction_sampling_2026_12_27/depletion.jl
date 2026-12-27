# One ionization is energetically possible. The intact beam and the gas
# always have the same density y. For unit cross section, y' = -v*y^2.
using Test
include("../../../validation/49_reaction_statistics/run.jl")
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC

function depletion(nsteps)
    n, v, dt = 2^15, 1.75, 1 / nsteps
    species = _reaction_species(_beams((v,), n), 302)
    st = _reaction_model(species, 303; neutral_inventory = 1, cross_section = 1, E_iz = 1)
    e, i = species
    active, frozen, largest = n, 1.0, 0.0
    for k = 1:nsteps
        # Condition on the actual opening beam. Each eligible electron takes
        # an independent Bernoulli draw with the same survival probability.
        survival = exp(-dt * v * active / n)
        step!(st, species, dt)
        left = count(==(v), @view(e.v[1][1:n]))
        z = abs(left - active * survival) / sqrt(active * survival * (1 - survival))
        @assert z <= _REACTION_LIMITS.standard_errors
        largest = max(largest, z)
        frozen *= exp(-dt * v * frozen)
        active = left
        @assert nparticles(e) == nparticles(i) == 2n - active
        @assert st.total.events == n - active
        @assert st.total.binding == st.total.neutral == (n - active) // n
        @assert electrostatic_diagnostics(st, species).neutral_remaining == active // n
    end
    @assert allunique([e.id; i.id])
    exact, observed = 1 / (1 + v), active / n
    row = (nsteps, dt, observed, frozen, exact, abs(observed - exact), abs(frozen - exact), largest)
    println(join(row, '\t'))
end

for T in (Float32, Float64)
    v = ldexp(one(T), exponent(floatmax(T)))
    draw = randn(Xoshiro(121), T)
    sample = @inferred H._neutral_sample(-v, v, draw)
    @assert isfinite(sample)
end
println("steps\tdt\tintact\tfrozen\tcontinuous\tsample_error\tfrozen_error\tmax_conditional_z")
foreach(depletion, (1, 2, 4, 8, 16, 32))
