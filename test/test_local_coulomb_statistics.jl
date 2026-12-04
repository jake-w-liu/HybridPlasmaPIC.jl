module LocalCoulombStatisticsTests

using Test, Random, HybridPlasmaPIC, Statistics

# Frozen acceptance before first candidate measurements:
# 256 independent cells, 128 seeds, dt=1e-4; all expectation tests use seven
# measured standard errors plus 2.5% (drift) / 5% (diffusion) finite-dt allowance.
# Statistics are accumulated per cell, preserving within-cell correlations.
const CELLS, TRIALS = 256, 128

# Per-cell samples of the drift (metric 1) and diffusion (metric 2) estimates.
function check_expectation(samples, expected, metric)
    se = std(samples) / sqrt(length(samples))
    allowance = 7se + (metric == 1 ? 0.025 : 0.05) * abs(expected)
    @test abs(mean(samples) - expected) <= allowance
end

function collide_trial!(species, grid, dt, logarithm, workspace, seed)
    return collide_coulomb!(
        species,
        grid,
        dt;
        coulomb_log = logarithm,
        epsilon0 = 1,
        weight_to_number = 1,
        workspace,
        rng = MersenneTwister(seed),
    )
end

function cross_generator(::Type{T}, na, nb, weighted, reverse_order, cell_width) where {T}
    grid = FourierGrid((CELLS,), (T(CELLS * cell_width),))
    a = ParticleSet{1,T}(CELLS * na; m = 1, q = -1)
    b = ParticleSet{1,T}(CELLS * nb; m = 4, q = 1)
    for (ps, count) in ((a, na), (b, nb)), cell = 1:CELLS, k = 1:count
        p = (cell - 1) * count + k
        ps.x[1][p] = (T(cell) - T(0.75)) * T(cell_width)
        ps.weight[p] = weighted ? T(2.0^(mod(k, 5) - 2)) : one(T)
    end
    species = reverse_order ? (b, a) : (a, b)
    workspace = CoulombCollisionWorkspace(species, grid)
    dt = T(1e-4)
    logarithm = T[0 8pi; 8pi 0]
    samples = (Float64[], Float64[])
    for trial = 1:TRIALS
        fill!(a.v[1], one(T))
        fill!(b.v[1], -one(T))
        foreach(v -> fill!(v, zero(T)), (a.v[2], a.v[3], b.v[2], b.v[3]))
        collide_trial!(species, grid, dt, logarithm, workspace, 0x521 + trial)
        for cell = 1:CELLS
            slots = ((cell-1)*na+1):(cell*na)
            push!(samples[1], sum(p -> Float64(a.v[1][p]) - 1, slots) / na)
            push!(samples[2], sum(p -> Float64(a.v[2][p])^2, slots) / na)
        end
    end
    mu = Float64(a.m) * Float64(b.m) / (Float64(a.m) + Float64(b.m))
    K = (Float64(a.q) * Float64(b.q))^2 * Float64(logarithm[1, 2]) / (8pi * mu^2)
    fraction = Float64(b.m) / (Float64(a.m) + Float64(b.m))
    wb = sum(Float64, b.weight[1:nb]) / Float64(grid.dx[1])
    expected = (-fraction * K * wb * Float64(dt) / 2, fraction^2 * K * wb * Float64(dt))
    foreach(i -> check_expectation(samples[i], expected[i], i), 1:2)
end

function self_generator(::Type{T}, count, weighted) where {T}
    grid = FourierGrid((CELLS,), (T(CELLS),))
    ps = ParticleSet{1,T}(CELLS * count; m = 1, q = 1)
    positive = count ÷ 2
    for cell = 1:CELLS, k = 1:count
        p = (cell - 1) * count + k
        ps.x[1][p] = T(cell) - T(0.75)
        ps.weight[p] = weighted ? T(2.0^(mod(k, 5) - 2)) : one(T)
    end
    workspace = CoulombCollisionWorkspace((ps,), grid)
    dt = T(1e-4)
    logarithm = T(8pi)
    samples = (Float64[], Float64[])
    for trial = 1:TRIALS
        for cell = 1:CELLS, k = 1:count
            ps.v[1][(cell-1)*count+k] = k <= positive ? one(T) : -one(T)
        end
        fill!(ps.v[2], zero(T))
        fill!(ps.v[3], zero(T))
        collide_trial!((ps,), grid, dt, logarithm, workspace, 0x681 + trial)
        for cell = 1:CELLS
            slots = ((cell-1)*count+1):((cell-1)*count+positive)
            push!(samples[1], sum(p -> Float64(ps.v[1][p]) - 1, slots) / positive)
            push!(samples[2], sum(p -> Float64(ps.v[2][p])^2, slots) / positive)
        end
    end
    K = Float64(logarithm) / (8pi * 0.5^2)
    wb = sum(Float64, ps.weight[(positive+1):count])
    expected = (-K * wb * Float64(dt) / 4, K * wb * Float64(dt) / 4)
    foreach(i -> check_expectation(samples[i], expected[i], i), 1:2)
end

# A coupled four-species ring checks that the public operation sums multiple
# enabled physical channels and honors zero matrix entries. The oracle sums
# the independent first-order Landau generators at the initial velocities;
# it does not use the production pair scheduler or scattering implementation.
function multispecies_generator(::Type{T}, reverse_order) where {T}
    grid = FourierGrid((CELLS,), (T(CELLS),))
    masses, charges = (1, 2, 4, 8), (1, -1, 2, 1)
    weights, initial = (0.5, 2.0, 1.0, 4.0), (-3.0, -1.0, 1.0, 4.0)
    populations = ntuple(s -> ParticleSet{1,T}(CELLS; m = masses[s], q = charges[s]), 4)
    logarithms = zeros(T, 4, 4)
    for (a, b, scale) in ((1, 2, 1.0), (2, 3, 0.5), (3, 4, 2.0), (1, 4, 0.25))
        logarithms[a, b] = logarithms[b, a] = T(8pi * scale)
    end
    for s = 1:4
        fill!(populations[s].weight, T(weights[s]))
        populations[s].x[1] .= T.(1:CELLS) .- T(0.75)
    end
    order = reverse_order ? (4, 3, 2, 1) : (1, 2, 3, 4)
    species = map(s -> populations[s], order)
    channels = logarithms[collect(order), collect(order)]
    workspace = CoulombCollisionWorkspace(species, grid)
    dt = T(1e-4)
    expected = zeros(Float64, 4, 2)
    for a = 1:4, b = 1:4
        iszero(logarithms[a, b]) && continue
        mu = masses[a] * masses[b] / (masses[a] + masses[b])
        K = (charges[a] * charges[b])^2 * Float64(logarithms[a, b]) / (8pi * mu^2)
        fraction = masses[b] / (masses[a] + masses[b])
        relative = initial[a] - initial[b]
        density = weights[b] / Float64(grid.dx[1])
        expected[a, 1] -= 2fraction * K * density * Float64(dt) * relative / abs(relative)^3
        expected[a, 2] += 2fraction^2 * K * density * Float64(dt) / abs(relative)
    end
    samples = [Float64[] for s = 1:4, metric = 1:2]
    for trial = 1:TRIALS
        for s = 1:4
            fill!(populations[s].v[1], T(initial[s]))
            fill!(populations[s].v[2], zero(T))
            fill!(populations[s].v[3], zero(T))
        end
        collide_trial!(species, grid, dt, channels, workspace, 0x781 + trial)
        for s = 1:4
            append!(samples[s, 1], Float64.(populations[s].v[1]) .- initial[s])
            append!(samples[s, 2], Float64.(populations[s].v[2]) .^ 2)
        end
    end
    for s = 1:4, metric = 1:2
        check_expectation(samples[s, metric], expected[s, metric], metric)
    end
end

@testset "Independent empirical Landau generator statistics" begin
    # Singleton, odd/even, weighted, reversed and noncubic-width representatives.
    for (T, na, nb, weighted, reverse_order, cell_width) in (
        (Float64, 1, 1, false, false, 1.0),
        (Float64, 2, 3, true, true, 0.3),
        (Float64, 7, 3, false, true, 1.0),
        (Float32, 3, 7, true, false, 0.3),
    )
        cross_generator(T, na, nb, weighted, reverse_order, cell_width)
    end
    for (T, n, weighted) in ((Float64, 2, false), (Float64, 3, true), (Float32, 7, true))
        self_generator(T, n, weighted)
    end
    for (T, reverse_order) in ((Float64, true), (Float32, false))
        multispecies_generator(T, reverse_order)
    end
end

end
