module TestSlabGyrokineticPairs
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC

# Two markers share each cell: both of one population, or one of each. The short
# step and huge permittivity keep them in place, so every cell is one isolated pair.
const CELLS = (4, 4, 8)
const COUNT = prod(CELLS)
const MIRROR = (; mirror_amplitude = 0.5)
const LAWS = (
    ("equal", (1.0, 1.0), (;)),
    ("weighted", (1.0, 0.25), (; pair_collision_weighting = :weighted)),
    ("interspecies", (1.0, 0.5), (; pair_collision_populations = (1, 2))),
)

function pairs_fixture(cross, weights; seed = 1, settings...)
    grid = FourierGrid(CELLS, Float64.(CELLS))
    copies = cross ? 1 : 2
    # With one marker of each population per cell, the weights balance the charges.
    function population(q, m, populations_before)
        p = GyrocentreSet{Float64}(copies * COUNT; q, m)
        for layer = 1:copies, (c, I) in enumerate(CartesianIndices(CELLS))
            i, slot = c + (layer - 1) * COUNT, layer + (cross ? populations_before : 0)
            foreach(d -> p.X[d][i] = I[d] - 1 + slot / 4 + d / 16, 1:3)
            p.vpar[i] = (slot == 1 ? 1 / 2 : -1 / 4) + c / 1024
            p.mu[i] = slot / 64
            p.weight[i] = weights[slot]
        end
        return p
    end
    species = [population(1.0, 2.0, 0), population(cross ? -2.0 : -1.0, 0.5, 1)]
    st = SlabGyrokineticPIC(
        grid,
        species;
        B0 = 1.0,
        permittivity = 2.0^60,
        nring = 4,
        collision_rng = Xoshiro(seed),
        settings...,
    )
    init!(st, species)
    return st, species
end

# One row per marker of a pair: weighted mass, magnetic coefficient, velocity, moment.
function cell_pairs(species, cross, amplitude)
    marker(p, i) = (
        mass = p.m * p.weight[i],
        field = p.weight[i] * sqrt(1 + (amplitude * sinpi(2 * p.X[3][i] / CELLS[3]))^2),
        v = p.vpar[i],
        mu = p.mu[i],
    )
    cross && return [(marker(species[1], c), marker(species[2], c)) for c = 1:COUNT]
    return [(marker(p, c), marker(p, c + COUNT)) for p in species for c = 1:COUNT]
end
momentum(pair) = sum(a -> a.mass * a.v, pair)
kinetic(pair) = sum(a -> a.mass * a.v^2 / 2 + a.field * a.mu, pair)
# Fractions of the relative energy: signed parallel root and first perpendicular share.
function shares((a, b))
    parallel = a.mass * b.mass / (a.mass + b.mass) / 2
    perpendicular = a.field * a.mu + b.field * b.mu
    relative = parallel * (a.v - b.v)^2 + perpendicular
    return (a.v - b.v) * sqrt(parallel / relative), a.field * a.mu / perpendicular
end
# The sample mean must lie within five standard errors of the law's mean.
within(values, mean, variance) =
    abs(sum(values) / length(values) - mean) <= 5 * sqrt(variance / length(values))

@testset "$name pairs, mirror amplitude $amplitude" for (name, weights, law) in LAWS,
    amplitude in (0.0, 0.5)

    cross = name == "interspecies"
    st, species = pairs_fixture(
        cross,
        weights;
        mirror_amplitude = amplitude,
        pair_collision_rate = 2.0^50,
        law...,
    )
    opening = cell_pairs(species, cross, amplitude)
    step!(st, species, 2.0^-30)
    closing = cell_pairs(species, cross, amplitude)
    N = length(closing)
    report = slab_gyrokinetic_diagnostics(st, species).last_pair_collision
    @test report.relaxed_pairs == (N, N)
    @test all(isapprox.(momentum.(closing), momentum.(opening); atol = 1e-8))
    @test all(isapprox.(kinetic.(closing), kinetic.(opening); atol = 1e-8))
    @test abs(Float64(report.kinetic_rounding)) <= 1e-12
    roots, splits = first.(shares.(closing)), last.(shares.(closing))
    @test within(splits, 1 / 2, 1 / 12) && within(splits .^ 2, 1 / 3, 4 / 45)
    if iszero(amplitude)
        # The parallel root has density 3(1 - x²)/4.
        @test within(roots, 0, 1 / 5) && within(roots .^ 2, 1 / 5, 3 / 35 - 1 / 25)
    else
        @test iszero(report.parallel_rounding)
        @test all(((a, b),) -> all(i -> abs(a[i].v - b[i].v) <= 1e-8, 1:2), zip(opening, closing))
    end
end

@testset "Pairs relax with probability 1 - exp(-rate dt/2)" begin
    st, species = pairs_fixture(false, (1.0, 1.0); pair_collision_rate = 2.0^30 * log(4 / 3) * 2)
    step!(st, species, 2.0^-30)
    relaxed = slab_gyrokinetic_diagnostics(st, species).last_pair_collision.relaxed_pairs
    draws = 4 * COUNT
    @test abs(sum(relaxed) / draws - 1 / 4) <= 5 * sqrt(3 / 16 / draws)
end

# Receipts are structs with BigInt fields, for which `isequal` compares identity.
same(a::AbstractArray, b::AbstractArray) =
    size(a) == size(b) && all(((x, y),) -> same(x, y), zip(a, b))
function same(a, b)
    isequal(a, b) && return true
    typeof(a) === typeof(b) && !(a isa Number) || return false
    return fieldcount(typeof(a)) > 0 &&
           all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

@testset "Pair restart, schema $schema" for (schema, (name, weights, law), guide) in (
    (9, LAWS[1], (;)),
    (10, LAWS[1], MIRROR),
    (11, LAWS[2], (;)),
    (12, LAWS[3], (;)),
    (13, LAWS[2], MIRROR),
    (14, LAWS[3], MIRROR),
)
    build(seed) = pairs_fixture(
        name == "interspecies",
        weights;
        seed,
        permittivity = 1.0,
        pair_collision_rate = 8.0,
        law...,
        guide...,
    )
    record(st, species) = H._checkpoint_state(st, species)
    st, species = build(7)
    foreach(_ -> step!(st, species, 1 / 16), 1:2)
    saved = deepcopy(record(st, species))
    @test saved.schema == schema && sum(saved.last_pair_collision.relaxed_pairs) > 0
    raw_copy, archive_copy = build(8), build(9)
    mktempdir() do dir
        raw, archive = joinpath(dir, "slab.chk"), joinpath(dir, "slab.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(raw_copy..., raw)
        load_archive!(archive_copy..., archive)
    end
    step!(st, species, 1 / 16)
    for (target, markers) in (raw_copy, archive_copy)
        @test same(record(target, markers), saved)
        step!(target, markers, 1 / 16)
        @test same(record(target, markers), record(st, species))
    end
end
end # module
