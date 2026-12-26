# Coulomb collisions of several populations in the cells of a grid.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/collisions.jl")

const CELLS, LENGTHS = (3, 2), (1.5, 0.8)
const SETTINGS = (; epsilon0 = 0.3, weight_to_number = 7, u_floor = 0.2)
# The cells of the electrons, the ions and a neutral species. Cells with 1, 2, 5, 0, 3 and 4
# electrons hold 2, 3, 2, 4, 1 and 0 ions.
const PLACES =
    ([3, 5, 2, 3, 6, 3, 1, 6, 5, 3, 2, 6, 3, 5, 6], [4, 1, 2, 4, 3, 2, 4, 1, 5, 2, 3, 4], [1, 1, 3])
const LOGARITHMS = [0.4 1.3 0.5; 1.3 2.1 0.7; 0.5 0.7 0.9]

@testset "Philox refines the heavy marker's zero draw" begin
    # With a ratio 2^-32, accepting every zero Float32 would overcount
    # the heavy recoil by 256. The next 8 bits select only one subinterval.
    grid = FourierGrid((2,), (2.0f0,))
    heavy = particles(Float32, [0, 0, 0])
    light = particles(Float32, [0, 0, 1]; weight = 2.0f0^-32)
    stream = H._counter_cell_stream(42059341, 1, 0, 1, 1, 1, 2)
    rng, control = H._CounterCellRNG(stream), H._CounterCellRNG(stream)
    draws = [rand(control, Float32) for _ = 1:4]
    @test iszero(draws[3]) && draws[4] >= 1 / 256
    collide_coulomb!(
        [heavy, light],
        grid,
        1;
        rng,
        coulomb_log = [0 4π; 4π 0],
        epsilon0 = 1,
        weight_to_number = 1,
    )
    @test all(iszero, heavy.v)
    @test light.v[3][1] != 1
    @test rng.cursor == control.cursor
end

function population(::Type{T}, cells, seed; q, m, weight = one) where {T}
    rng, ps = Xoshiro(seed), ParticleSet{2,T}(length(cells); q, m)
    for (p, cell) in enumerate(cells)
        node = Tuple(CartesianIndices(CELLS)[cell]) .- 1
        foreach(d -> ps.x[d][p] = (node[d] + rand(rng)) * LENGTHS[d] / CELLS[d], 1:2)
        ps.weight[p] = weight(p)
    end
    foreach(v -> randn!(rng, v), ps.v)
    return ps
end
function plasma(::Type{T} = Float64) where {T}
    electrons = population(T, PLACES[1], 1; q = -1, m = 0.5)
    ions = population(T, PLACES[2], 2; q = 2, m = 3, weight = p -> p / 6)
    # A particle without weight never collides.
    electrons.weight[4] = 0
    return [electrons, ions, population(T, PLACES[3], 3; q = 0, m = 1)]
end

# All pairs of a cell with the variance of the physical rate. A particle of the larger list
# collides once, and one of the smaller list `reuse` times, so that it meets the whole density.
function expected(species, dt, rng, angle_law)
    T = eltype(species[1].weight)
    draw, v = Replay(rng), velocities.(species)
    (; epsilon0, weight_to_number, u_floor) = map(x -> big(T(x)), SETTINGS)
    volume = prod(d -> big(T(LENGTHS[d]) / CELLS[d]), 1:2)
    function collide!((a, i), (b, j), partners)
        pa, pb = species[a], species[b]
        ma, mb = big(pa.m), big(pb.m)
        speed = max(norm(v[a][i] - v[b][j]), u_floor)
        density = partners * max(pa.weight[i], pb.weight[j]) * weight_to_number / volume
        strength = (big(pa.q) * pb.q)^2 * T(LOGARITHMS[a, b]) * density * T(dt)
        variance = strength / (8 * big(pi) * epsilon0^2 * (ma * mb / (ma + mb))^2 * speed^3)
        weights = pa.weight[i], pb.weight[j]
        scatter!((v[a][i], v[b][j]), (ma, mb), weights, variance, draw; angle_law)
    end
    for a in eachindex(species), b = a:length(species), cell = 1:prod(CELLS)
        iszero(species[a].q * species[b].q) && continue
        A, B = map((a, b)) do s
            filter(p -> PLACES[s][p] == cell && species[s].weight[p] > 0, eachindex(PLACES[s]))
        end
        if a == b
            n = length(A)
            n < 2 && continue
            odd = isodd(n) ? [(1, 2), (2, 3), (3, 1)] : []
            foreach(((i, j),) -> collide!((a, A[i]), (a, A[j]), big(n - 1) / 2), odd)
            foreach(i -> collide!((a, A[i]), (a, A[i+1]), big(n - 1)), 1+3isodd(n):2:n)
        elseif !isempty(A) && !isempty(B)
            larger, smaller = minmax(length(A), length(B))[[2, 1]]
            for k = 0:larger-1
                small = k % smaller
                reuse = count(==(small), (0:larger-1) .% smaller)
                i, j = A[k%length(A)+1], B[k%length(B)+1]
                collide!((a, i), (b, j), big(larger) / reuse)
            end
        end
    end
    isempty(draw.left) || error("the source drew more numbers than the formula")
    return v
end

@testset "Every pair of a cell turns by the physical law, $T" for T in (Float32, Float64)
    grid = FourierGrid(CELLS, T.(LENGTHS))
    # The strength ranges from small angles to equally likely directions.
    for (dt, seed) in ((1e-3, 1), (0.02, 2), (3, 3)), angle_law in (:takizuka_abe, :exact_mean)
        species = plasma(T)
        start, rng = deepcopy(species), Draws(; seed)
        workspace = seed == 1 ? nothing : CoulombCollisionWorkspace(species, grid)
        options = (; SETTINGS..., coulomb_log = LOGARITHMS, angle_law, rng, workspace)
        @test collide_coulomb!(species, grid, dt; options...) === species
        exact = wide(() -> expected(start, dt, rng, angle_law))
        @test maximum(map(worst, species, exact)) <= 64
        # Nothing but the velocities changes.
        for (ps, old) in zip(species, start)
            foreach((v, w) -> copyto!(v, w), ps.v, old.v)
        end
        @test contents(species) == contents(start)
    end
end

@testset "Factors far outside the range leave a moderate angle, $T" for T in (Float32, Float64)
    e, grid = (T === Float32 ? 1e15 : 1e125), FourierGrid((1,), (T(1),))
    for (q, m, epsilon0, dt) in
        ((e, 1, e^2, 1), (1 / e, 1, 1 / e^2, 1), (1, e^2, 1 / e, e^2), (1, 1 / e^2, e, 1 / e^2))
        # With this number of real particles the variance is 1/4 at unit speed.
        number = Float64(8 * big(pi) * big(epsilon0)^2 * (big(m) / 2)^2 / big(q)^4 / dt / 4)
        species = [particles(T, [0, 0, 0.5], [0, 0, -0.5]; q, m)]
        rng, tangent = Draws(:normal => 0.7, :uniform => 0.3), 0.7 / 2
        settings = (; epsilon0, weight_to_number = number, coulomb_log = 1, rng)
        collide_coulomb!(species, grid, dt; settings...)
        @test species[1].v[1][1] ≈ tangent / (1 + tangent^2) * cos(0.6pi) rtol = 64eps(T)
    end
end

@testset "The law changes exactly where the variance exceeds one" begin
    @test H._coulomb_above_pi(H._exact_rational(wide(() -> big(pi))) + 1 // big(10)^300)
    @test !H._coulomb_above_pi(H._exact_rational(wide(() -> big(pi))) - 1 // big(10)^300)
    grid, up, down = FourierGrid((1,), (0.7,)), [0, 0, 0.5], [0, 0, -0.5]
    heavy(v...) = particles(Float64, v...; m = 1.7, weight = 3)
    light(v...) = particles(Float64, v...; m = 0.6, weight = 2, q = 2)
    # The rate of the first pair is the product of the density and the squared charges. Three
    # particles share the rate of two partners in pairs of half the strength. The first of two
    # light particles meets two of the three heavy ones.
    for (plasma, partner, rate) in (
        (() -> (heavy(up, down),), 1.7, 3),
        (() -> (heavy(up, up, down),), 1.7, 3),
        (() -> (heavy(up, up, up), light(down, down)), 0.6, 3 // 2 * 3 * 4),
    )
        limit = wide() do
            mass = big(1.7) * big(partner) / (big(1.7) + big(partner))
            8 * big(pi) * big(0.3)^2 * mass^2 * 0.7 / rate
        end
        for dt in (Float64(limit) .+ (-12:12) .* eps(Float64(limit)))
            rng = Draws()
            settings = (; epsilon0 = 0.3, weight_to_number = 1, coulomb_log = 1, rng)
            collide_coulomb!(plasma(), grid, dt; settings...)
            @test first(rng.record[1]) == (dt > limit ? :uniform : :normal)
        end
    end
end

@testset "Long collisions reach one Maxwellian temperature" begin
    # Both populations start with one speed, where <v^4>/<v^2>^2 is 1, and with unequal
    # temperatures. The variance of a pair is 0.2/(mu^2*g^3).
    count, grid = 2000, FourierGrid((1,), (1.0,))
    rng = Xoshiro(5)
    species = map(((-1, 1, 2.0), (1, 4, 0.5))) do (q, m, speed)
        shell = [speed * normalize(randn(rng, 3)) for _ = 1:count]
        particles(Float64, shell; q, m, weight = 1 / count)
    end
    square(ps) = ps.v[1] .^ 2 .+ ps.v[2] .^ 2 .+ ps.v[3] .^ 2
    temperature(ps) = ps.m * sum(square(ps)) / 3count
    flatness(ps) = count * sum(abs2, square(ps)) / sum(square(ps))^2
    momentum(c) = sum(ps -> ps.m * sum(ps.v[c]), species) / count
    conserved() = [sum(temperature, species); momentum.(1:3)]
    start = conserved()
    @test temperature(species[1]) ≈ 4 * temperature(species[2])
    settings = (; epsilon0 = 1, weight_to_number = 1, coulomb_log = 0.2 * 8pi, rng)
    workspace = CoulombCollisionWorkspace(species, grid)
    collide!() = collide_coulomb!(species, grid, 1; settings..., workspace)
    foreach(_ -> collide!(), 1:100)
    samples = map(1:100) do _
        collide!()
        [temperature(species[1]) / temperature(species[2]), flatness.(species)...]
    end
    # Over 24 seeds of another program these averages spread by at most 0.0163.
    @test sum(samples) ./ 100 ≈ [1, 5 / 3, 5 / 3] rtol = 0 atol = 0.08
    @test conserved() ≈ start rtol = 1e-11
end

@testset "Many collisions give the drift and diffusion of the Landau operator" begin
    # Two beams of different number, weight and mass pass each other at unit speed. The logarithm
    # makes the factor (qa*qb)^2*logLambda/(8pi*epsilon0^2*mu^2) one.
    numbers, weights, masses, dt = (60_000, 40_000), (1, 3), (1, 2), 1e-4 / 120_000
    species = map((1, 2)) do s
        beam = fill([0, 0, 1.5 - s], numbers[s])
        particles(Float64, beam; weight = weights[s], m = masses[s])
    end
    settings = (; epsilon0 = 1, weight_to_number = 1, rng = Xoshiro(7))
    coulomb_log = [0 1; 1 0] .* (8pi * (2 / 3)^2)
    collide_coulomb!(species, FourierGrid((1,), (1.0,)), dt; settings..., coulomb_log)
    for (a, b) in ((1, 2), (2, 1))
        share, depth = masses[b] / 3, weights[b] * numbers[b] * dt
        v, count = species[a].v, numbers[a]
        slowed = abs(sum(v[3]) / count - (1.5 - a))
        # The heavier particles accept only a part of the 60,000 pairs. The square of a normal
        # number has the relative second moment 3, and that of its projection on one axis has 4.5.
        accepted = numbers[1] * min(1, weights[b] / weights[a])
        @test slowed ≈ 2 * share * depth rtol = 5sqrt(3 / accepted)
        for c = 1:2
            @test sum(abs2, v[c]) / count ≈ 2 * share^2 * depth rtol = 5sqrt(4.5 / accepted)
        end
    end
end

@testset "Without time, charge or logarithm nothing is drawn" begin
    grid = FourierGrid(CELLS, LENGTHS)
    rng, species = Draws(), plasma()
    start = contents(species)
    collide!(species, dt, coulomb_log) =
        collide_coulomb!(species, grid, dt; SETTINGS..., coulomb_log, rng)
    collide!(species, 0, 1)
    collide!(species, 1, 0)
    collide!(species[3:3], 1, 1)
    @test isempty(collide!((), 1, 1))
    @test contents(species) == start && isempty(rng.record)
end

@testset "Refused collisions change nothing" begin
    grid = FourierGrid(CELLS, LENGTHS)
    usual = (; SETTINGS..., coulomb_log = 1)
    collide(dt = 0.1; rng = Xoshiro(1), options...) =
        species -> collide_coulomb!(species, grid, dt; usual..., rng, options...)
    function changed(change!)
        species = plasma()
        change!(species)
        return species
    end
    work(species = plasma(), g = grid) = CoulombCollisionWorkspace(species, g)
    logarithms = copy(LOGARITHMS)
    logarithms[1, 2] = 2
    M = floatmax()
    single = FourierGrid(CELLS, Float32.(LENGTHS))
    doubled = work()
    doubled.populations[2] = doubled.populations[1]
    short = work()
    pop!(short.populations[1].cursor)
    joint = work()
    (; velocity, index, offset, cursor) = joint.populations[2]
    cells = joint.populations[1].index
    joint.populations[2] = H._CoulombCellWork(velocity, cells, index, offset, cursor)
    shared = work()
    table = reshape(view(fill!(shared.populations[1].velocity[1], 1), 1:9), 3, 3)
    check_unchanged(
        "dt must be finite and non-negative" => (collide(-1), plasma()),
        "epsilon0 must be finite and positive" => (collide(; epsilon0 = 0), plasma()),
        "weight_to_number must be finite and positive" =>
            (collide(; weight_to_number = 0), plasma()),
        "u_floor must be finite and positive" => (collide(; u_floor = 0), plasma()),
        "angle_law must be" => (collide(; angle_law = :nanbu), plasma()),
        "coulomb_log must be finite and non-negative" => (collide(; coulomb_log = -1), plasma()),
        "coulomb_log must be symmetric" => (collide(; coulomb_log = logarithms), plasma()),
        "species-by-species matrix" => (collide(; coulomb_log = ones(2, 2)), plasma()),
        "must be a real scalar or" => (collide(; coulomb_log = "1"), plasma()),
        "species 2 must match grid" => (collide(), [plasma()[1], ParticleSet{1,Float64}(1)]),
        "species mass must be finite and positive" => (collide(), changed(s -> s[1].m = 0)),
        "species charge must be finite" => (collide(), changed(s -> s[1].q = Inf)),
        "positions must contain only finite values" =>
            (collide(), changed(s -> s[1].x[2][3] = NaN)),
        "particle 3 velocity component 2 must be finite" =>
            (collide(), changed(s -> s[2].v[2][3] = Inf)),
        "weights must be finite" => (collide(), changed(s -> s[2].weight[3] = -1)),
        "species must have independent storage" => (collide(), plasma()[[1, 1, 3]][[1, 2]]),
        "sampled scattering angle must be finite" =>
            (collide(1e-9; rng = Draws(:normal => Inf)), plasma()),
        "relative velocity exceeds" => (
            collide(; coulomb_log = [0 1 0; 1 0 0; 0 0 0]),
            changed(s -> (fill!(s[1].v[1], M); fill!(s[2].v[1], -M))),
        ),
        "relative speed exceeds" =>
            (collide(), changed(s -> foreach(c -> fill!(s[2].v[c], 0.9M), 1:3))),
        "workspace precision must match" =>
            (collide(; workspace = work(plasma(Float32), single)), plasma()),
        "workspace species count" => (collide(; workspace = work(plasma()[1:2])), plasma()),
        "workspace grid cell count" =>
            (collide(; workspace = work(plasma(), FourierGrid((3, 3), LENGTHS))), plasma()),
        "workspace cell buffers have wrong lengths" => (collide(; workspace = short), plasma()),
        "workspace arrays must not overlap" => (collide(; workspace = doubled), plasma()),
        "workspace arrays must not overlap" => (collide(; workspace = joint), plasma()),
        "must not alias Coulomb logarithms" =>
            (collide(; workspace = shared, coulomb_log = table), plasma()),
    )
    (; x, v, weight, id, tag, q, m) = plasma()[1]
    stored(v) = [ParticleSet{2,Float64}(x, v, weight, id, tag, q, m)]
    indexed = map(a -> view(a, collect(eachindex(a))), v)
    check_inputs(
        "requires CPU strided vectors" => () -> collide()(stored(indexed)),
        "particle components must not overlap" => () -> collide()(stored(v[[1, 1, 2]])),
        "requires Float32 or Float64" =>
            () -> H._validate_local_coulomb_species([ParticleSet{1,Float16}(1)], Val(1), Float16),
    )
end

@testset "A workspace serves populations of any size and then allocates nothing" begin
    grid = FourierGrid(CELLS, LENGTHS)
    small = map(ps -> population(Float64, [1], 1; ps.q, ps.m), plasma())
    workspace, options = CoulombCollisionWorkspace(small, grid), (; SETTINGS..., coulomb_log = 1)
    species = map((workspace, nothing)) do workspace
        rng = Xoshiro(2)
        contents(collide_coulomb!(plasma(), grid, 0.1; options..., rng, workspace))
    end
    @test species[1] == species[2]
    rng = Xoshiro(2)
    @test allocations(collide_coulomb!, plasma(), grid, 0.1; options..., rng, workspace) == 0
end
