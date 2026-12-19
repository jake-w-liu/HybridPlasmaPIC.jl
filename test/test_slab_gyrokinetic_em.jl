module TestSlabGyrokineticEM
using HybridPlasmaPIC, LinearAlgebra, Random, Test
const H = HybridPlasmaPIC

# Dense reference for the electromagnetic slab, written from its equations with
# B0 = permittivity = permeability = 1. Markers of all populations share one list.
struct Dense
    n::NTuple{3,Int}
    L::NTuple{3,Float64}
    volume::Float64
    q::Vector{Float64}
    m::Vector{Float64}
    w::Vector{Float64}
    radius::Vector{Float64}
    electrostatic::Matrix{Float64}
    perpendicular::Matrix{Float64}
    projection::Matrix{Float64}
end
inverse(A) = pinv(A; rtol = 1e-11)

function Dense(grid, species; zero_larmor = false)
    n, L = grid.n, Float64.(grid.L)
    list(f) = reduce(vcat, [Float64.(f(p)) for p in species])
    q, m = list(p -> fill(p.q, nparticles(p))), list(p -> fill(p.m, nparticles(p)))
    w, mu = list(p -> p.weight), list(p -> p.mu)
    nodes = reshape(1:prod(n), n)
    unit = Matrix{Float64}(I, prod(n), prod(n))
    stiffness = map(1:3) do d
        next = vec(circshift(nodes, ntuple(a -> a == d ? -1 : 0, 3)))
        difference = (unit[next, :] - unit) * n[d] / L[d]
        difference' * difference
    end
    heights = vec([node[3] for node in CartesianIndices(n)])
    chi = sum(m .* w) / prod(L)
    return Dense(
        n,
        L,
        prod(L) / prod(n),
        q,
        m,
        w,
        zero_larmor ? zero(mu) : sqrt.(2 .* m .* mu ./ q .^ 2),
        (chi + 1) * (stiffness[1] + stiffness[2]) + stiffness[3],
        stiffness[1] + stiffness[2],
        unit - (heights .== heights') / (n[1] * n[2]),
    )
end

# Ring-averaged TSC values and their three derivatives for four gyrophases.
function rings(ref, X)
    rows = [zeros(length(ref.q), prod(ref.n)) for _ = 1:4]
    nodes = LinearIndices(ref.n)
    for p in eachindex(ref.q), (c, s) in ((1, 0), (0, 1), (-1, 0), (0, -1))
        point = (X[p, 1] + c * ref.radius[p], X[p, 2] + s * ref.radius[p], X[p, 3])
        axes = ntuple(3) do d
            dx = ref.L[d] / ref.n[d]
            x = mod(point[d], ref.L[d]) / dx
            center = round(Int, x)
            δ = x - center
            (
                center,
                ((1 / 2 - δ)^2 / 2, 3 / 4 - δ^2, (1 / 2 + δ)^2 / 2),
                (δ - 1 / 2, -2δ, δ + 1 / 2) ./ dx,
            )
        end
        for O in CartesianIndices((3, 3, 3))
            node = nodes[ntuple(d -> mod(axes[d][1] + O[d] - 2, ref.n[d]) + 1, 3)...]
            for part = 0:3
                rows[part+1][p, node] += prod(d -> axes[d][d == part ? 3 : 2][O[d]], 1:3) / 4
            end
        end
    end
    return rows
end

current(ref, G, U) = ref.projection * (G' * (ref.w .* ref.q .* U)) / ref.volume
function ampere(ref, G)
    projected = G * ref.projection
    return ref.perpendicular +
           projected' * Diagonal(ref.w .* ref.q .^ 2 ./ ref.m) * projected / ref.volume
end
function fields(ref, X, U)
    rows = rings(ref, X)
    phi = inverse(ref.electrostatic) * (rows[1]' * (ref.w .* ref.q)) / ref.volume
    apar = inverse(ampere(ref, rows[1])) * current(ref, rows[1], U)
    return rows, phi, apar, U .- ref.q ./ ref.m .* (rows[1] * apar)
end
function canonical_velocity(ref, X, v)
    G = first(rings(ref, X))
    return v .+ ref.q ./ ref.m .* (G * (inverse(ref.perpendicular) * current(ref, G, v)))
end
function rates(ref, X, U)
    rows, phi, apar, v = fields(ref, X, U)
    force = [rows[d+1] * phi .- v .* (rows[d+1] * apar) for d = 1:3]
    return hcat(-force[2], force[1], v), -ref.q ./ ref.m .* force[3]
end
function advance(ref, X, U, h)
    k1 = rates(ref, X, U)
    k2 = rates(ref, X + h / 2 * k1[1], U + h / 2 * k1[2])
    k3 = rates(ref, X + h / 2 * k2[1], U + h / 2 * k2[2])
    k4 = rates(ref, X + h * k3[1], U + h * k3[2])
    return ntuple(i -> (X, U)[i] + h / 6 * (k1[i] + 2k2[i] + 2k3[i] + k4[i]), 2)
end
function energies(ref, X, U, mu)
    _, phi, apar, v = fields(ref, X, U)
    quadratic(A, x) = ref.volume * dot(x, A, x) / 2
    return (
        particle = sum(ref.w .* (ref.m .* v .^ 2 ./ 2 .+ mu)),
        electric = quadratic(ref.electrostatic, phi),
        magnetic = quadratic(ref.perpendicular, apar),
    )
end

positions(species) =
    reduce(vcat, [hcat(Float64.(p.X[1]), Float64.(p.X[2]), Float64.(p.X[3])) for p in species])
joined(values) = reduce(vcat, [Float64.(v) for v in values])
canonical(st) = joined(st.electromagnetic.canonical)
velocity(species) = joined([p.vpar for p in species])

function population(::Type{T}, X, vpar, mu, weight; q, m) where {T}
    p = GyrocentreSet{T}(length(vpar); q = T(q), m = T(m))
    foreach(d -> p.X[d] .= T.(getindex.(X, d)), 1:3)
    p.vpar .= T.(vpar)
    p.mu .= T.(mu)
    p.weight .= T.(weight)
    return p
end
function slab(
    species::Vector{GyrocentreSet{T}};
    n = (4, 5, 3),
    L = (4, 4, 3),
    settings...,
) where {T}
    st = SlabGyrokineticPIC(
        FourierGrid(n, T.(L)),
        species;
        B0 = 1,
        permittivity = 1,
        permeability = 1,
        nring = 4,
        settings...,
    )
    init!(st, species)
    return st, species
end
four_markers(; settings...) = slab(
    [
        population(
            Float64,
            [(0.6, 0.9, 0.4), (0.9, 1.1, 0.6)],
            [0.5, -0.25],
            [1 / 16, 1 / 8],
            1;
            q = 1,
            m = 2,
        ),
        population(
            Float64,
            [(3.1, 3.4, 2.2), (2.9, 3.0, 2.4)],
            [0.375, -0.75],
            [1 / 32, 1 / 64],
            1;
            q = -1,
            m = 1 / 2,
        ),
    ];
    field_rtol = 1e-11,
    settings...,
)

@testset "Canonical step against a dense reference, $gyroaverage" for gyroaverage in
                                                                      (:finite_larmor, :zero_larmor)
    st, species = four_markers(; electromagnetic_gyroaverage = gyroaverage)
    ref = Dense(st.g, species; zero_larmor = gyroaverage === :zero_larmor)
    mu = joined([p.mu for p in species])
    X, v = positions(species), velocity(species)
    U = canonical_velocity(ref, X, v)
    @test maximum(abs, U - v) > 1 / 100
    @test canonical(st) ≈ U atol = 1e-10
    opening = energies(ref, X, U, mu)
    step!(st, species, 1 / 4)
    X, U = advance(ref, X, U, 1 / 4)
    _, phi, apar, v = fields(ref, X, U)
    @test all(abs.(rem.(positions(species) - X, [4.0 4.0 3.0], RoundNearest)) .<= 1e-9)
    @test canonical(st) ≈ U atol = 1e-9
    @test velocity(species) ≈ v atol = 1e-9
    @test vec(st.phi) ≈ phi atol = 1e-9
    @test vec(st.electromagnetic.apar) ≈ apar atol = 1e-9

    d = slab_gyrokinetic_diagnostics(st, species)
    closing = energies(ref, X, U, mu)
    @test closing.magnetic > 1 / 1000
    @test d.energy.magnetic ≈ closing.magnetic atol = 1e-9
    @test d.energy.polarization + d.energy.vacuum_electric ≈ closing.electric atol = 1e-9
    @test Float64(d.energy.last_total_change) ≈ sum(closing) - sum(opening) atol = 1e-9
    nodal = reshape(first(rings(ref, X))' * (ref.w .* ref.q .* v), st.g.n) ./ ref.volume
    omitted = maximum(abs, sum(nodal; dims = (1, 2))) / 20
    @test Float64(d.last_ampere.excluded_current) ≈ omitted atol = 1e-9
end

@testset "Inertial Alfvén wave period" begin
    # Cold markers sit on the nodes. With s = 3/4 the TSC response of a four-cell
    # wave, K = 2 its difference eigenvalue and S = Σ q²n/m, linearizing the
    # discrete equations gives the frequency below. Permeability lowers it by 8%.
    n, permeability, permittivity = (4, 3, 4), 1 / 4, 1 / 2
    nodes = vec([Float64.(Tuple(I) .- 1) for I in CartesianIndices(n)])
    shape = [cospi(x[1] / 2) * cospi(x[3] / 2) for x in nodes]
    amplitude = 2.0^-20
    species = [
        population(Float64, nodes, amplitude * q / m * shape, 0, 1; q, m) for
        (q, m) in ((1, 2), (-1, 1 / 4))
    ]
    st, _ = slab(species; n, L = n, permittivity, permeability)
    s, K, S, chi = 3 / 4, 2.0, 1 / 2 + 4, 2 + 1 / 4
    frequency = sqrt(s^2 * S * K / (K + permeability * S * s^4) / (chi * K + 2 * permittivity * K))
    opening = velocity(species)
    foreach(_ -> step!(st, species, π / frequency / 16), 1:8)
    @test maximum(abs, velocity(species)) <= 1e-4 * maximum(abs, opening)
    foreach(_ -> step!(st, species, π / frequency / 16), 1:8)
    @test maximum(abs, velocity(species) + opening) <= 2e-5 * maximum(abs, opening)
end

@testset "Zero-Larmor perpendicular exchange, $name" for (name, weights, settings) in (
    ("equal", (1, 1), (;)),
    ("weighted", (1, 1 / 2), (; pair_collision_weighting = :weighted)),
    ("interspecies", (1, 1 / 2), (; pair_collision_populations = (1, 2))),
)
    n = (4, 3, 4)
    nodes = vec([Float64.(Tuple(I) .- 1) for I in CartesianIndices(n)])
    cells = length(nodes)
    function build(; pairs...)
        X = vcat([x .+ 1 / 4 for x in nodes], [x .+ 1 / 2 for x in nodes])
        v = [(isodd(i) ? 1 : -1) / 8 + i / 1024 for i = 1:2cells]
        split(a, b) = repeat([a, b]; inner = cells)
        species = [
            population(Float64, X, v, split(1 / 8, 1 / 32), split(weights...); q = 1, m = 2),
            population(Float64, X, -v, split(1 / 64, 1 / 16), split(weights...); q = -1, m = 1 / 2),
        ]
        return slab(species; n, L = n, electromagnetic_gyroaverage = :zero_larmor, pairs...)
    end
    twin, free = build()
    st, species = build(; pair_collision_rate = 2.0^20, collision_rng = Xoshiro(38), settings...)
    opening = [copy(p.mu) for p in species]
    step!(twin, free, 2.0^-10)
    step!(st, species, 2.0^-10)
    # Moments do not enter the orbit or the fields, so both runs stay identical.
    for (a, b) in zip(species, free)
        @test isequal((a.X, a.vpar, a.weight), (b.X, b.vpar, b.weight))
    end
    @test isequal((st.phi, st.electromagnetic.apar), (twin.phi, twin.electromagnetic.apar))
    # Each cell holds one pair per population, or two interspecies pairs.
    shares = Float64[]
    if name == "interspecies"
        before, after = opening[1] .* species[1].weight, species[1].mu .* species[1].weight
        before2, after2 = opening[2] .* species[2].weight, species[2].mu .* species[2].weight
        for c = 1:cells
            rows = [c, c + cells]
            @test sum(after[rows]) + sum(after2[rows]) ≈ sum(before[rows]) + sum(before2[rows])
        end
    else
        for (k, p) in enumerate(species), c = 1:cells
            a, b = p.weight[c] * p.mu[c], p.weight[c+cells] * p.mu[c+cells]
            total = p.weight[c] * opening[k][c] + p.weight[c+cells] * opening[k][c+cells]
            @test a + b ≈ total
            push!(shares, a / total)
        end
        N = length(shares)
        @test abs(sum(shares) / N - 1 / 2) <= 5 * sqrt(1 / 12 / N)
        @test abs(sum(abs2, shares) / N - 1 / 3) <= 5 * sqrt(4 / 45 / N)
    end
    report = slab_gyrokinetic_diagnostics(st, species).last_pair_collision
    @test report.relaxed_pairs == (2cells, 2cells)
    @test iszero(report.field_energy_change) && iszero(report.parallel_rounding)
end

@testset "Equal ring rows swap or reflect canonical velocities" begin
    # Both ions sample the same folded ring points, and their speeds differ by one
    # box length per step. The huge permittivity and tiny permeability remove the fields.
    function stream(weights, seed; settings...)
        species = [
            population(
                Float64,
                [(1 / 8, 1 / 8, 1.0), (5 / 8, 5 / 8, 1.0)],
                [3 / 2, -5 / 2],
                1 / 8,
                weights;
                q = 1,
                m = 1,
            ),
            population(Float64, [(0.0, 0.0, 0.0)], [0.0], 0, sum(weights); q = -1, m = 1),
        ]
        st, _ = slab(
            species;
            n = (4, 4, 4),
            L = (1, 1, 4),
            permittivity = 2.0^80,
            permeability = 2.0^-80,
            pair_collision_law = :fixed_ring_parallel,
            pair_collision_rate = 2.0^20,
            collision_rng = Xoshiro(seed),
            settings...,
        )
        step!(st, species, 1)
        @test species[1].X[3] == [2.5, 2.5]
        return species[1].vpar, slab_gyrokinetic_diagnostics(st, species).last_pair_collision
    end
    equal = [stream([1, 1], seed) for seed = 1:16]
    for (v, report) in equal
        @test v == (report.relaxed_pairs == (0, 1) ? [-5 / 2, 3 / 2] : [3 / 2, -5 / 2])
    end
    @test 0 < count(row -> row[2].relaxed_pairs == (0, 1), equal) < 16
    weighted = [stream([1, 3], seed; pair_collision_weighting = :weighted) for seed = 1:16]
    for (v, report) in weighted
        @test v == (report.sampled_pairs == 1 ? [-9 / 2, -1 / 2] : [3 / 2, -5 / 2])
        @test report.relaxed_pairs == (0, report.sampled_pairs) && iszero(report.kinetic_rounding)
    end
    @test 0 < sum(row -> row[2].sampled_pairs, weighted) < 16
    # A mean of -7/6 has no binary image, so a sampled pair must stay as it was.
    thirds = [stream([1, 2], seed; pair_collision_weighting = :weighted) for seed = 1:16]
    @test all(row -> row[1] == [3 / 2, -5 / 2] && row[2].relaxed_pairs == (0, 0), thirds)
    @test any(row -> row[2].representation_rejected_pairs == 1, thirds)
end

# The energy-conserving exchange root of one marker pair at fixed positions.
function exchange(ref, G, U, a, b)
    masses = ref.m .* ref.w
    d = zero(U)
    d[a], d[b] = masses[b] / (masses[a] + masses[b]), -masses[a] / (masses[a] + masses[b])
    solve = inverse(ampere(ref, G))
    source = current(ref, G, d)
    slope = dot(d, masses .* U) - ref.volume * dot(source, solve * current(ref, G, U))
    curvature = dot(d, masses .* d) - ref.volume * dot(source, solve * source)
    return U - 2 * slope / curvature * d
end

# Pairs (1, 2) and (4, 5) of the marker list share a cell. Marker 3 has no moment, so it
# only balances the charge.
function coupled_case(::Type{T}, kind, trial; pairs...) where {T}
    rng = Xoshiro(trial)
    place(x) = x .+ rand(rng, 3) ./ 8
    speed() = 2 * rand(rng) - 1
    near, far = (0.55, 0.85, 0.4), (3.2, 3.3, 2.2)
    species = if kind === :same
        [
            population(
                T,
                [place(near), place(near)],
                [speed(), speed()],
                [1 / 16, 1 / 8],
                [1, 1 / 2];
                q = 1,
                m = 2,
            ),
            population(T, [place(far)], [speed()], 0, 3 / 2; q = -1, m = 1 / 2),
        ]
    else
        rows = [
            population(T, [place(near)], [speed()], 1 / 16, 1 / 2; q = 1, m = 2),
            population(T, [place(near)], [speed()], 1 / 32, 2; q = -1, m = 1 / 4),
            population(T, [place(far)], [speed()], 0, 3 / 2; q = 1, m = 2),
        ]
        kind === :channels && append!(
            rows,
            [
                population(T, [place(far)], [speed()], 1 / 16, 1 / 2; q = 1, m = 2),
                population(T, [place(far)], [speed()], 1 / 32, 1 / 2; q = -1, m = 2),
            ],
        )
        rows
    end
    return slab(species; pairs...)
end

@testset "Coupled ring exchange root, $kind, $T" for T in (Float64, Float32),
    kind in (:same, :cross, :channels)

    rate = T(2)^20
    selection = if kind === :same
        (; pair_collision_rate = rate, pair_collision_weighting = :weighted)
    elseif kind === :cross
        (; pair_collision_rate = rate, pair_collision_populations = (1, 2))
    else
        (;
            pair_collision_channels = (
                (populations = (1, 2), rate = rate),
                (populations = (4, 5), rate = rate),
            )
        )
    end
    tolerance = 4096 * Float64(eps(T))
    accepted = rejected = unsampled = 0
    for trial = 1:60
        accepted >= 3 && rejected >= 1 && unsampled >= 1 && break
        twin, free = coupled_case(T, kind, trial)
        st, species = coupled_case(
            T,
            kind,
            trial;
            pair_collision_law = :coupled_ring_parallel,
            collision_rng = Xoshiro(1000 + trial),
            selection...,
        )
        step!(twin, free, 1 / 16)
        step!(st, species, 1 / 16)
        @test isequal([p.X for p in species], [p.X for p in free])
        @test isequal(st.phi, twin.phi)
        report = slab_gyrokinetic_diagnostics(st, species).last_pair_collision
        scopes = if kind === :channels
            @test report.same_population.sampled == 0
            [(row.populations, row.work) for row in report.cross_population]
        else
            work = (
                accepted = report.relaxed_pairs[2],
                sampled = report.sampled_pairs,
                rejected = report.rejected_pairs,
                kinetic_energy_change = report.kinetic_energy_change,
                field_energy_change = report.field_energy_change,
                energy_work_bound = report.energy_work_bound,
            )
            [((1, 2), work)]
        end
        before, after = canonical(twin), canonical(st)
        ref = Dense(st.g, species)
        G = first(rings(ref, positions(species)))
        moved = NTuple{2,Int}[]
        for (pair, work) in scopes
            @test work.sampled == work.accepted + work.rejected <= 1
            @test abs(work.kinetic_energy_change + work.field_energy_change) <=
                  work.energy_work_bound
            @test work.energy_work_bound <= tolerance
            accepted += work.accepted
            rejected += work.rejected
            unsampled += 1 - work.sampled
            work.accepted == 1 && push!(moved, pair)
        end
        still = setdiff(eachindex(before), Iterators.flatten(moved))
        @test isequal(after[still], before[still])
        # The two channels are swept in a random order, and each root sees earlier ones.
        orders = length(moved) == 2 ? (moved, reverse(moved)) : (moved,)
        errors = map(orders) do order
            maximum(abs, foldl((U, pair) -> exchange(ref, G, U, pair...), order; init = before) - after)
        end
        @test minimum(errors) <= tolerance
        if !isempty(moved)
            @test maximum(abs, after - before) > tolerance
            masses = big.(ref.m .* ref.w)
            @test all(
                ((a, b),) ->
                    masses[a] * after[a] + masses[b] * after[b] ==
                    masses[a] * before[a] + masses[b] * before[b],
                moved,
            )
        end
    end
    @test accepted >= 3 && rejected >= 1 && unsampled >= 1
end

const REFERENCE = (
    temperatures = (1.0, 0.5),
    drifts = (0.25, 0.0),
    parallel_edges = (-1.0, 0.0, 0.5),
    moment_edges = (0.05, 0.5),
)
@testset "Relative entropy of the binned measure" begin
    st, species = four_markers(; electromagnetic_free_energy = REFERENCE)
    # Midpoint integration of the normal density. The tails beyond 12 are negligible.
    function normal(a, b)
        h = (b - a) / 20_000
        return h / sqrt(2π) * sum(i -> exp(-(a + (i - 1 / 2) * h)^2 / 2), 1:20_000)
    end
    parallel =
        map(normal, (-12.0, REFERENCE.parallel_edges...), (REFERENCE.parallel_edges..., 12.0))
    cuts = (0.0, REFERENCE.moment_edges..., Inf)
    perpendicular = [exp(-cuts[i]) - exp(-cuts[i+1]) for i = 1:3]
    function entropy(k)
        p, θ = species[k], REFERENCE.temperatures[k]
        counts = Dict{NTuple{5,Int},Float64}()
        for i in eachindex(p.weight)
            node = ntuple(d -> floor(Int, p.X[d][i] / st.g.L[d] * st.g.n[d]) + 1, 3)
            ξ = (p.vpar[i] - REFERENCE.drifts[k]) * sqrt(p.m / θ)
            bin = (
                count(<=(ξ), REFERENCE.parallel_edges) + 1,
                count(<=(p.mu[i] / θ), REFERENCE.moment_edges) + 1,
            )
            counts[(node..., bin...)] = get(counts, (node..., bin...), 0.0) + p.weight[i]
        end
        number = sum(p.weight)
        return sum(counts) do (key, N)
            F = number / 60 * parallel[key[4]] * perpendicular[key[5]]
            N * log(N / F)
        end
    end
    totals = Float64[]
    for steps in (0, 1)
        foreach(_ -> step!(st, species, 1 / 4), 1:steps)
        d = slab_gyrokinetic_diagnostics(st, species)
        expected = entropy.(1:2)
        @test collect(Float64.(d.free_energy.relative_entropy)) ≈ expected rtol = 1e-6
        field = d.energy.polarization + d.energy.vacuum_electric + d.energy.magnetic
        push!(totals, sum(expected .* REFERENCE.temperatures) + field)
        @test Float64(d.free_energy.total) ≈ totals[end] rtol = 1e-6
    end
    budget = slab_gyrokinetic_diagnostics(st, species).free_energy
    @test Float64(budget.mover.free_energy) ≈ totals[2] - totals[1] atol = 1e-5
    @test iszero(budget.closing_collision.free_energy) &&
          iszero(budget.opening_collision.free_energy)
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

const ZERO = (; electromagnetic_gyroaverage = :zero_larmor)
const FIXED = (; pair_collision_law = :fixed_ring_parallel, pair_collision_rate = 4.0)
const COUPLED = (; pair_collision_law = :coupled_ring_parallel, pair_collision_rate = 4.0)
const WEIGHTED = (; pair_collision_weighting = :weighted)
const FREE = (; electromagnetic_free_energy = REFERENCE)
@testset "Electromagnetic restart, schema $schema" for (schema, settings) in (
    (8, (;)),
    (15, ZERO),
    (16, (; ZERO..., pair_collision_rate = 4.0)),
    (17, FIXED),
    (18, (; FIXED..., WEIGHTED...)),
    (23, COUPLED),
    (24, (; COUPLED..., pair_collision_populations = (1, 2))),
    (
        25,
        (;
            pair_collision_law = :coupled_ring_parallel,
            pair_collision_channels = ((populations = (1, 2), rate = 4.0),),
        ),
    ),
    (28, FREE),
    (28, (; FREE..., ZERO..., pair_collision_rate = 4.0)),
    (29, (; FREE..., COUPLED...)),
)
    random(seed) = schema in (8, 15) || settings === FREE ? (;) : (; collision_rng = Xoshiro(seed))
    record(st, species) = H._checkpoint_state(st, species)
    st, species = four_markers(; settings..., random(7)...)
    foreach(_ -> step!(st, species, 1 / 8), 1:3)
    saved = deepcopy(record(st, species))
    @test saved.schema == schema
    raw_copy, archive_copy =
        four_markers(; settings..., random(8)...), four_markers(; settings..., random(9)...)
    mktempdir() do dir
        raw, archive = joinpath(dir, "slab.chk"), joinpath(dir, "slab.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(raw_copy..., raw)
        load_archive!(archive_copy..., archive)
    end
    step!(st, species, 1 / 8)
    for (target, markers) in (raw_copy, archive_copy)
        @test same(record(target, markers), saved)
        step!(target, markers, 1 / 8)
        @test same(record(target, markers), record(st, species))
    end
end
end # module
