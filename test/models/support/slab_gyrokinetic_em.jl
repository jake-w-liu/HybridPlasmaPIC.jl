# A slab with electromagnetic fields and three populations of gyrocentres. The files that test
# its collisions and its saved states include this fixture.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of these files runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS, L, B0 = (3, 3, 3), (2.0, 2.0, 4.0), 1.5
const FIELDS = (; permittivity = 0.25, permeability = 0.5)

# Two neutral populations of two pairs in two columns, and a third one with a single pair, a
# cold marker and a tracer without weight. The speeds of a pair differ by the height of the
# box, so its markers meet again after a time of one. The rings of a pair have one half and
# three halves of the box as radii, so both cover the same points of the periodic plane. Only
# the coupled law joins different rings, and there the second radius is the whole box.
const CHARGES, MASSES = (2, -1, 1), (3, 0.125, 1)
const MOMENTS = ((1, 9, 1, 9), (6, 54, 6, 54), (0.75, 6.75, 0, 0.75))
const UNLIKE = ((1, 4, 1, 4), (6, 24, 6, 24), (0.75, 3, 0, 0.75))
rings(options) = get(options, :pair_collision_law, 0) === :coupled_ring_parallel ? UNLIKE : MOMENTS
const SPEEDS = ((0.125, -3.875, 1.25, -2.75), (0.25, -3.75, 2.5, -1.5), (0.75, -3.25, 4.75, 0.75))
const EQUAL = ((0.5, 0.5, 0.5, 0.5), (4, 4, 4, 4), (4, 4, 4, 0))
const UNEQUAL = ((0.5, 1.5, 1, 2), (1, 3, 4, 8), (1, 3, 2, 0))
const COLUMNS = ((1, 1, 2, 2), (1, 1, 2, 2), (1, 1, 1, 1))

function build(options; moments = rings(options), columns = COLUMNS)
    species = map(1:3) do k
        p = GyrocentreSet{Float64}(4; q = CHARGES[k], m = MASSES[k])
        for i = 1:4
            place = ((0.75, 0.375, 0.5), (0.25, 0.25, 1.75))[columns[k][i]] .+ k ./ (8, 32, 8)
            foreach(d -> p.X[d][i] = place[d], 1:3)
        end
        p.mu .= moments[k]
        p.vpar .= SPEEDS[k]
        p.weight .= haskey(options, :pair_collision_weighting) ? UNEQUAL[k] : EQUAL[k]
        return p
    end
    active = get(options, :pair_collision_rate, 0) > 0 ? (; collision_rng = Xoshiro(1)) : (;)
    settings = (; B0, nring = 4, FIELDS..., active..., options...)
    return SlabGyrokineticPIC(FourierGrid(CELLS, L), species; settings...), species
end
model(options; keys...) = (run = build(options; keys...); init!(run...); run)

const RATE, WEIGHTED = (; pair_collision_rate = 2.0^90), (; pair_collision_weighting = :weighted)
const POINT = (; electromagnetic_gyroaverage = :zero_larmor)
const HEAT = (; POINT..., RATE...)
const FIXED = (; pair_collision_law = :fixed_ring_parallel, RATE...)
const COUPLED = (; pair_collision_law = :coupled_ring_parallel, RATE...)
const CROSS = (; pair_collision_populations = (2, 1))
const CHANNEL = (; pair_collision_channels = ((populations = (2, 1), rate = 2.0^90),))

const TEMPERATURES, DRIFTS = (8.0, 200.0, 4.0), (0.5, 0.0, -1.0)
const SPEED_CUTS, HEAT_CUTS = (-1.0, 0.5, 2.0), (0.5, 2.0)
const REFERENCE = (
    temperatures = TEMPERATURES,
    drifts = DRIFTS,
    parallel_edges = SPEED_CUTS,
    moment_edges = HEAT_CUTS,
)
const FREE = (; electromagnetic_free_energy = REFERENCE)

state(run...) = contents(H._checkpoint_state(run...))
canonical(st) = Q.(reduce(vcat, st.electromagnetic.canonical))
