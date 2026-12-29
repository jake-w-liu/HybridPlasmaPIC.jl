using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
include("support/coulomb_history.jl")

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The electrostatic suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)
const DT = 1 / 16
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function population(x, v; q = -1, m = 1, weight = ones(length(x)))
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    for d = 1:3
        ps.v[d] .= v[d]
    end
    ps.weight .= weight
    return ParticleSet{1,Float64}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
end
model(species; n = 8, L = 4.0, options...) =
    init!(cuda_electrostatic_stepper((n,), (L,), species; dt = DT, options...))
snapshot(st) = cuda_electrostatic_host_snapshot(st)
diagnose(st) = cuda_electrostatic_host_diagnostics(st)

# The explicit nonrelativistic charge scatter is atomic. Use disjoint or
# exactly summable deposits when comparing the entire next snapshot bitwise.
function replay(st, fresh)
    mktempdir() do dir
        original = snapshot(st)
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 11)
        @test load_archive(archive).meta.backend == "CUDA"
        step!(st)
        advanced = snapshot(st)
        for (read!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            target = fresh()
            read!(target, path)
            @test isequal(snapshot(target), original)
            step!(target)
            @test isequal(snapshot(target), advanced)
        end
    end
end

# Direct transform and periodic cardinal distances, independent of cuFFT
# and the device cell charts. The centered derivative omits the even Nyquist.
function cloud(shape, x, n, dx)
    r = abs.(mod.((0:(n-1)) .- x / dx .+ n / 2, n) .- n / 2)
    shape isa CIC && return max.(0, 1 .- r)
    return [d <= 0.5 ? 0.75 - d^2 : max(0, 1.5 - d)^2 / 2 for d in r]
end
function field(shape, x, w, n, dx)
    density = 0.125 .- sum(cloud(shape, x[i], n, dx) .* (w[i] / dx) for i in eachindex(x))
    electric = [
        sum(density[j] * sinpi(2k * (i - j) / n) * dx / (π * k) for k = 1:div(n - 1, 2), j = 1:n) for i = 1:n
    ]
    return density, electric
end

@testset "Fourier electrostatics, $shape, proper motion $proper" for shape in (CIC(), TSC()),
    proper in (false, true)

    x, w = [3.99, 0.02, 2.2], [0.375, 0.25, 0.125]
    v = ([0.4, -0.5, 0.1], [0.25, -0.25, 0.125], [0.125, 0.0, -0.125])
    build() = model(
        population([3.99, 0.02, 2.2], v; weight = w);
        shape,
        background_charge = 0.125,
        relativistic_c = proper ? 1.0 : nothing,
    )
    st = build()
    u = proper ? map(a -> a ./ sqrt.(1 .- sum(b -> b .^ 2, v)), v) : map(copy, v)
    rho, E = field(shape, x, w, 8, 0.5)
    kick!(u, x, E) = u[1] .-= (DT / 2) .* [sum(E .* cloud(shape, y, 8, 0.5)) for y in x]
    physical(u) = proper ? map(a -> a ./ sqrt.(1 .+ sum(b -> b .^ 2, u)), u) : u
    for step = 1:3
        kick!(u, x, E)
        x = mod.(x .+ DT .* physical(u)[1], 4.0)
        rho, E = field(shape, x, w, 8, 0.5)
        kick!(u, x, E)
        step!(st)
        a = snapshot(st)
        @test only(a.species[1].x) ≈ x atol = 5e-14
        for d = 1:3
            @test a.species[1].v[d] ≈ physical(u)[d] atol = 5e-14
            proper && @test a.proper[1][d] ≈ u[d] atol = 5e-14
        end
        @test a.fields.rho ≈ rho atol = 5e-14
        @test a.fields.Ex ≈ E atol = 5e-14
        d = diagnose(st)
        @test d.projected_gauss_error <= 5e-14
        @test d.integrated_grid_charge ≈ -0.25 atol = 5e-14
        proper && @test d.total_energy == d.initial_energy + d.evolution_work
    end
    proper && shape isa TSC && replay(st, build)
end

@testset "Line Poisson scaling and rejection across scatter stages" begin
    for n in (255, 256, 257, 65537), proper in (false, true)
        # The final block can be a single value. The ordinary odd
        # nullspace and both parity classes on even lines are constant.
        st = model(
            population([1.0], (0, 0, 0); weight = [0.0]);
            n,
            L = Float64(n),
            background_charge = 2.0^24,
            relativistic_c = proper ? 1.0 : nothing,
        )
        step!(st)
        @test Array(st.fourier.decision) == [1.0, 0.0]
        @test all(iszero, Array(st.fields.Ex))
        @test all(==(2.0^24), Array(st.fields.rho))
        decision = st.fourier.decision
        step!(st)
        @test decision === st.fourier.decision
    end

    # The first species overflows the density assembly. The next
    # deposit and the FFT must not clear the original error.
    ps = [population([0.0], (0, 0, 0); q) for q in (-1, 1)]
    st = model(ps; L = 4.0)
    before = snapshot(st)
    fill!(first(ps).weight, floatmax(Float64))
    @test_throws "category 5" step!(st)
    fill!(first(ps).weight, 1.0)
    @test isequal(snapshot(st), before)
    step!(st)
    @test all(iszero, Array(st.fields.Ex))
    @test st.step == 1
end

@testset "No force from a uniform background, proper motion $proper" for proper in (false, true)
    build() = model(
        population([1.0], (0, 0, 0); weight = [0.0]);
        n = 7,
        L = 7.0,
        background_charge = inv(eps(Float64)),
        relativistic_c = proper ? 1.0 : nothing,
    )
    st = build()
    for _ = 1:3
        saved = snapshot(step!(st))
        @test all(==(inv(eps(Float64))), saved.fields.rho)
        @test all(iszero, saved.fields.Ex)
        @test only(saved.species).x[1] == [1.0]
        @test only(saved.species).v[1] == [0.0]
    end
    replay(st, build)
end

@testset "Proper speed above c, physical speed below c" begin
    st = model(population([0.25], (0.95, 0.125, 0.0); q = 0); relativistic_c = 1.0)
    before = snapshot(st)
    @test before.proper[1][1][1] > 1
    step!(st)
    a = snapshot(st)
    @test a.proper == before.proper
    @test a.species[1].x[1][1] ≈ 0.25 + DT * 0.95 atol = 1e-15
    @test_throws ArgumentError model(population([0.25], (1.0, 0, 0)); relativistic_c = 1.0)
end

@testset "Checkpoint charge and electric field replay, $shape" for shape in (CIC(), TSC())
    build() = model(population([0.125, 2.25], (0.25, 0, 0); weight = [1, 2]); shape)
    st = step!(build())
    before = snapshot(st)
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 11)
        original = read(raw), read(archive)
        for key in (:rho, :Ex)
            bad = deepcopy(before)
            # A constant charge edit is invisible to the Poisson operator.
            changed = getproperty(bad.fields, key)
            changed .+= 1.0
            file = joinpath(dir, "damaged")
            serialize(file, bad)
            @test_throws ArgumentError load_checkpoint!(st, file)
            @test isequal(snapshot(st), before)
            live = getproperty(st.fields, key)
            copyto!(live, changed)
            @test_throws ArgumentError save_checkpoint(raw, st)
            @test_throws ArgumentError archive_run(archive, st; rng_seed = 11)
            @test (read(raw), read(archive)) == original
            copyto!(live, getproperty(before.fields, key))
        end
    end
    replay(st, build)
end

@testset "Atomic order can vary between opposite signed deposits" begin
    # On two cells TSC can touch one node twice. Cancellation between
    # species makes a tolerance relative to the net charge inappropriate.
    x = [mod(i, 256) / 128 for i = 1:513]
    w = [1 / (i + 1) for i in eachindex(x)]
    rows = [population(x, (0, 0, 0); q, weight = w) for q in (-1, 1)]
    st = model(rows; n = 2, L = 2.0, shape = TSC())
    mktempdir() do dir
        path = joinpath(dir, "raw")
        for _ = 1:3
            accepted = snapshot(step!(st))
            save_checkpoint(path, st)
            @test isequal(snapshot(load_checkpoint!(st, path)), accepted)
        end
    end
end

@testset "Philox velocity bath and signed exchange" begin
    n = 2048
    build() = model(
        population(fill(0.5, n), (0, 0, 0); q = 0, m = 2, weight = 0.25);
        velocity_bath = (frequency = 8, temperature = 3 / 8, seed = 7),
    )
    st = build()
    step!(st)
    variance = 3 / 16 * (1 - exp(-16DT))
    a = snapshot(st)
    for d = 1:3
        v = a.species[1].v[d]
        @test abs(sum(v) / n) < 5sqrt(variance / n)
        @test sum(abs2, v) / n ≈ variance rtol = 5sqrt(2 / n)
        @test a.bath_source.last_momentum[d] ≈ 0.5sum(v) atol = 1e-12
    end
    @test a.bath_source.last_work ≈ Float64(diagnose(st).kinetic_energy) atol = 1e-12
    replay(st, build)
    original = snapshot(st)
    b = original.bath_source
    delta = b.last_work + 1.0
    st.bath = (; b..., last_work = delta, total_work = b.previous_work + delta)
    @test_throws "bath receipt" step!(st)
    @test_throws "bath receipt" step!(st; dt = 0)
    @test_throws "bath receipt" init!(st)
    st.bath = b
    @test isequal(snapshot(st), original)
    cold = model(
        population([0.25, 0.25], (1, 2, -1); q = 0, weight = [1, 0]);
        velocity_bath = (frequency = 8, temperature = 0, seed = 7),
    )
    step!(cold)
    @test snapshot(cold).species[1].v[1] ≈ [exp(-8DT), 1] atol = 1e-15
end

const CELLS = 512
function beams(speeds; q = 1 / 8, m = 1, weights = ones(length(speeds)))
    x = repeat((1:CELLS) .- 0.5; inner = length(speeds))
    return population(x, (repeat(speeds, CELLS), 0, 0); m, q, weight = repeat(weights, CELLS))
end
scatter(species, coulomb) = model(species; n = CELLS, L = Float64(CELLS), coulomb)
const LAW = (gcoeff = 1.28, u_floor = 1 / 64, seed = 19)

@testset "Self Coulomb rejects a nonzero kick lost to underflow" begin
    law = (gcoeff = 2.0^-512, u_floor = 1.0, seed = 19)
    function tiny_pair(v)
        ps = population([0.25, 0.25], (0, 0, [v, 0.0]); q = 0)
        return model(ps; coulomb = law)
    end
    # The floor fixes the tangent scale near 2^-258. At speed 2^-675
    # only the axial kick vanishes, and at 2^-900 all components vanish.
    for v in (2.0^-675, 2.0^-900, floatmin(Float64))
        st = tiny_pair(v)
        saved = snapshot(st)
        @test_throws "Coulomb pair scatter" step!(st)
        @test isequal(snapshot(st), saved)
    end
    st = step!(tiny_pair(1.0))
    @test !all(iszero, only(snapshot(st).species).v[1])
    still = step!(tiny_pair(0.0))
    @test all(a -> all(iszero, a), only(snapshot(still).species).v)
end

@testset "D1 longitudinal FMA restart binds the chosen rotation" begin
    tagged = (; LAW..., weight_policy = :stochastic, self_rotation = :longitudinal_fma)
    function build(law = tagged)
        ps = population(
            [0.2, 0.2, 0.2],
            ([0.25, -0.5, 0.75], [0.125, 0.125, -0.25], [-0.25, 0.25, 0.125]);
            q = 0,
            weight = [0.75, 1.0, 1.25],
        )
        return model(ps; coulomb = law)
    end
    st = step!(build())
    s = snapshot(st)
    @test s.configuration.coulomb.self_rotation === :longitudinal_fma
    original = build((; LAW..., weight_policy = :stochastic))
    old = (; s..., configuration = original.configuration)
    mktempdir() do dir
        path = joinpath(dir, "old")
        serialize(path, old)
        target = build()
        load_checkpoint!(target, path)
        @test isequal(snapshot(target), s)
        save_checkpoint(path, target)
        @test_throws "configuration" load_checkpoint!(original, path)
        @test isequal(snapshot(step!(target)), snapshot(step!(st)))
        saved = snapshot(target)
        for corrupt in (:seed, :rotation, :velocity, :receipt)
            bad = deepcopy(old)
            if corrupt in (:seed, :rotation)
                law =
                    corrupt === :seed ? (; bad.configuration.coulomb..., seed = UInt64(77)) :
                    (; tagged..., self_rotation = :unknown)
                bad = (; bad..., configuration = (; bad.configuration..., coulomb = law))
            elseif corrupt === :velocity
                v = only(bad.species).v[2]
                v[1] = nextfloat(v[1])
            else
                src = bad.coulomb_source
                t = src.phase.transfer
                work = nextfloat(t.last_work)
                transfer = (; t..., last_work = work, total_work = work)
                phase = (; src.phase..., transfer)
                bad = (; bad..., coulomb_source = (; src..., phase))
            end
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(target, path)
            @test isequal(snapshot(target), saved)
        end
    end
    replay(st, build)
    @test_throws ArgumentError build((; tagged..., self_rotation = true))
    tiny = population([0.25, 0.25], (0, 0, [2.0^-900, 0.0]); q = 0)
    law = (; tagged..., gcoeff = 2.0^-512, u_floor = 1.0)
    weak = model(tiny; coulomb = law)
    @test_throws "Coulomb pair scatter" step!(weak)
end

@testset "Collision counts respect the bound species" begin
    cross = (species = (1, 2), gcoeff = 1.28)
    species = [population([x], (0, 0, 0); q) for (q, x) in ((1, 0.25), (-1, 2.25))]
    st = model(species; coulomb = (; LAW..., cross))
    for _ = 1:2
        step!(st)
        check_coulomb_history(st, st.coulomb) do phase
            st.coulomb = phase
        end
    end
end

@testset "Cell pairs, sequential triplets and stochastic weights" begin
    build() = scatter([beams([-1, 1]), beams([-1, 1, 0])], LAW)
    st = build()
    step!(st)
    a, b = snapshot(st).species
    # Relative speed 2 gives <tan²(θ/2)> = gcoeff * dt / 8.
    cosines = .-a.v[1][1:2:end]
    @test sum((1 .- cosines) ./ (1 .+ cosines)) / CELLS ≈ 0.01 rtol = 5sqrt(2 / CELLS)
    for (ps, count) in ((a, 2), (b, 3))
        for v in ps.v
            @test maximum(abs, sum(reshape(v, count, :); dims = 1)) < 1e-14
        end
        square = sum(v -> v .^ 2, ps.v)
        @test maximum(abs, sum(reshape(square, count, :); dims = 1) .- 2) < 1e-14
    end
    r = diagnose(st).coulomb_source
    @test (r.pair_events, r.triplets) == (4CELLS, CELLS)
    @test abs(r.last_exact_work) < 1e-12
    @test maximum(abs, r.last_exact_momentum) < 1e-12
    heavy = scatter([beams([-1, 1]; weights = [1, 4])], merge(LAW, (weight_policy = :stochastic,)))
    step!(heavy)
    recoils = count(!=(1), snapshot(heavy).species[1].v[1][2:2:end])
    @test abs(recoils - CELLS / 4) <= 5sqrt(CELLS * 3 / 16)
end

@testset "Matched and cyclic cross collisions" for pairing in (:matched, :reuse)
    cross = (species = (1, 2), gcoeff = 1.28, pairing = pairing)
    build() =
        scatter([beams([-1]), beams([1, 0]; q = -1 / 8, m = 3)], merge(LAW, (; gcoeff = 0, cross)))
    st = build()
    step!(st)
    r = diagnose(st).coulomb_source
    @test r.cross.pair_events == (pairing == :reuse ? 2 : 1) * CELLS
    @test abs(r.last_exact_work) < 1e-12
    @test maximum(abs, r.last_exact_momentum) < 1e-12
    @test r.cross.transfer[1].last_momentum[1] > 0
    if pairing == :reuse
        # Replay the saved scatter, without requiring bitwise atomic sums
        # for the next, spatially nonuniform deposition.
        mktempdir() do dir
            path = joinpath(dir, "raw")
            save_checkpoint(path, st)
            restored = build()
            load_checkpoint!(restored, path)
            @test isequal(snapshot(restored), snapshot(st))
            bad = snapshot(st)
            bad.coulomb_source.before[1][1][1] += 0.125
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(restored, path)
            @test isequal(snapshot(restored), snapshot(st))
        end
    end
end

@testset "Stochastic cross collisions with unequal weights" begin
    cross = (species = (1, 2), gcoeff = 1.28, pairing = :reuse)
    st = scatter(
        [beams([-1]; weights = [4]), beams([1]; q = -1 / 8, m = 3)],
        merge(LAW, (; gcoeff = 0, cross, weight_policy = :stochastic)),
    )
    step!(st)
    p, q = snapshot(st).species
    @test abs(count(!=(-1), p.v[1]) - CELLS / 4) <= 5sqrt(3 * CELLS / 16)
    @test count(!=(1), q.v[1]) == CELLS
    @test diagnose(st).coulomb_source.cross.pair_events == CELLS
end

neutral_pair() = [population(Float64[], (0, 0, 0); q = q, m = m) for (q, m) in ((-1, 1), (1, 3))]

include("support/source_history.jl")
source_history((; settings...) -> model(neutral_pair(); settings...))

@testset "Finite matched pairs at the closing boundary" begin
    supply =
        (rate = 32, capacity = 5, weight = 1 / 8, velocity = (0.25, 0.5, -0.25), seed = 11, tag = 2)
    build() = model(neutral_pair(); pair_supply = supply, shape = TSC())
    st = build()
    step!(st)
    replay(st, build)
    step!(st)
    a = snapshot(st)
    @test (a.pair_source.born, a.pair_source.last_born) == (5, 1)
    @test a.species[1].x == a.species[2].x
    @test a.species[1].id == 1:2:9
    @test a.species[2].id == 2:2:10
    @test all(iszero, a.fields.Ex) && all(iszero, a.fields.rho)
    r = diagnose(st).pair_source
    @test r.remaining == 0
    @test r.total_transfer.kinetic_energy == 5 * (1 / 8) * 4 * sum(abs2, supply.velocity) / 2
    limited = model(neutral_pair(); pair_supply = merge(supply, (birth_limit = 1,)))
    before = snapshot(limited)
    @test_throws ArgumentError step!(limited)
    @test isequal(snapshot(limited), before)
end

@testset "Photoionization recoil, inventory and latest endpoint" begin
    source = (
        hazard = 1024,
        capacity = 11,
        weight = 1 / 8,
        seed = 5,
        photon_energy = 1.25,
        binding_energy = 1,
    )
    build() = model(neutral_pair(); photoionization = source)
    st = build()
    step!(st)
    a = snapshot(st)
    p, q = a.species
    @test p.x == q.x
    @test sort(vcat(p.id, q.id)) == 1:22
    for d = 1:3
        @test p.v[d] + 3q.v[d] ≈ zeros(11) atol = 1e-14
    end
    r = diagnose(st).photoionization
    t = r.total_transfer
    @test (r.born, r.remaining) == (11, 0)
    @test t.photon_energy_absorbed == t.binding_energy + t.kinetic_energy + t.recoil_energy_rounding
    @test t.kinetic_energy == diagnose(st).kinetic_energy
    mktempdir() do dir
        path = joinpath(dir, "archive")
        archive_run(path, st; rng_seed = 5)
        other = build()
        load_archive!(other, path)
        @test isequal(snapshot(other), a)
        step!(other)
        @test diagnose(other).photoionization.last_born == 0
    end
end

@testset "Coulomb cell sorting, offsets and disjoint shuffles" begin
    k = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    cells = 257
    width = 0.5
    for count in (0, 1, 2, 255, 256, 257, 513, 1025)
        # Repeated positions, empty runs, singletons, an odd last cell and
        # positions on either side of the leading and trailing cell faces.
        pool = [
            0.0,
            prevfloat(width),
            width,
            2width,
            2width,
            255width,
            256width,
            nextfloat(256width),
            prevfloat(cells * width),
        ]
        x = Float64[pool[mod1(7i, length(pool))] for i = 1:count]
        owner = [1 + floor(Int, z / width) for z in x]
        rows = sortperm(owner)
        keys = device(zeros(UInt64, count))
        status = device(zeros(Int64, 3))
        offsets = device(zeros(Int64, cells + 1))
        receipt = device(zeros(Int64, 2))
        if count > 0
            coordinates = device(x)
            CUDA.@cuda fastmath = false threads = 256 blocks = cld(count, 256) k._ces_coulomb_keys!(
                status,
                keys,
                coordinates,
                width,
                cells,
                count,
            )
            sort!(keys)
        end
        CUDA.@cuda fastmath = false threads = 256 blocks = 2 k._ces_coulomb_offsets!(
            status,
            offsets,
            keys,
            count,
            cells + 1,
        )
        CUDA.synchronize()
        @test all(iszero, Array(status))
        records = Array(keys)
        @test Int.(records .>> 32) == owner[rows]
        @test Int.(records .& 0xffffffff) == rows
        histogram = [sum(==(j), owner; init = 0) for j = 1:cells]
        @test Array(offsets) == cumsum([1; histogram])
        key = (0x1b455571, 0x7910a314)
        CUDA.@cuda fastmath = false threads = 256 blocks = 2 k._ces_coulomb_shuffle!(
            status,
            keys,
            offsets,
            receipt,
            key,
            0x00010001,
            0x43211234,
            cells,
        )
        CUDA.synchronize()
        @test all(iszero, Array(status))
        permuted = Array(keys)
        @test sort(permuted) == records
        @test permuted .>> 32 == records .>> 32
        counts = filter(>=(2), histogram)
        triples = sum(isodd, counts; init = 0)
        @test Array(receipt) == [sum(div.(counts, 2)) + 2triples, triples]
    end
end

# Independent integer evaluation of the ten published Philox rounds.
# Split the two wide products by division, and form the uniform draw
# as a fraction of 2^53. Include both halves of the marker identifier.
function birth_reference(id, seed, L)
    base = big(1) << 32
    a, b, c, d = mod(id, base), div(id, base), big(1), big(0x50414952)
    for r = 0:9
        left, right = divrem(big(0xd2511f53) * a, base), divrem(big(0xcd9e8d57) * c, base)
        k = mod(big(seed) + r * big(0x9e3779b9), base)
        l = mod(div(seed, base) + r * big(0xbb67ae85), base)
        a, b, c, d = xor(right[1], b, k), right[2], xor(left[1], d, l), left[2]
    end
    return L * Float64(div(a * base + b, 2048) // (big(1) << 53))
end

@testset "Population growth across a 32-bit ID boundary" begin
    seed = 0xc9d6c527abc9ef79
    maximum_id = UInt64(2)^32 - 3
    function load_pairs(count, limit, shape)
        rows =
            [population([0.25], (0, 0, 0); q, m, weight = [0.125]) for (q, m) in ((-1, 1), (1, 3))]
        for (s, p) in enumerate(rows)
            copyto!(p.id, UInt64[maximum_id-2+s])
        end
        pair_supply = (;
            seed,
            rate = 16count,
            capacity = max(count, 1),
            birth_limit = limit,
            weight = 0.125,
            velocity = (0.125, -0.25, 0.5),
            tag = 75,
        )
        return model(rows; shape, pair_supply)
    end
    for count in (0, 1, 255, 256, 257, 513), shape in (CIC(), TSC())
        st = load_pairs(count, max(count, 1), shape)
        ctx = (CUDA.context(), CUDA.stream())
        before = snapshot(st)
        @test step!(st; dt = 0) === st
        @test isequal(snapshot(st), before)
        a = snapshot(step!(st))
        @test (CUDA.context(), CUDA.stream()) == ctx
        @test (a.pair_source.born, a.pair_source.last_born) == (count, count)
        @test all(iszero, a.fields.rho) && all(iszero, a.fields.Ex)
        expected = [birth_reference(maximum_id + 2j - 1, seed, 4.0) for j = 1:count]
        for (s, p) in enumerate(a.species)
            @test p.x[1] == [0.25; expected]
            @test p.id == [maximum_id - 2 + s; [maximum_id + 2j - 2 + s for j = 1:count]]
            @test all(==(0.125), p.weight) && all(==(75), p.tag[2:end])
            for (d, speed) in enumerate((0.125, -0.25, 0.5))
                @test p.v[d] == [0.0; fill(speed, count)]
            end
        end
        @test diagnose(st).pair_source.total_transfer.kinetic_energy ==
              count * (1 / 8) * 2 * (1 / 64 + 1 / 16 + 1 / 4)
        if count == 257
            limited = load_pairs(count, count - 1, shape)
            prior = snapshot(limited)
            @test_throws "birth limit" step!(limited)
            @test isequal(snapshot(limited), prior)
            @test (CUDA.context(), CUDA.stream()) == ctx
        end
    end
end

# Uniform half-cell loading removes the electric force. With |q|=m=1,
# log Λ = 2π, epsilon0 = weight_to_number = 1, the prefactor K is one.
# For N equally weighted self rows the earlier prescribed coefficient
# is then (N-1)*weight/dx, including the original odd-triplet split.
function physical_beam(n, w, q)
    x = repeat(collect(0.25:0.5:3.75); inner = n)
    v = repeat([isodd(i) ? q / 2 : -q / 2 for i = 1:n], 8)
    weights = w isa Number ? fill(w, length(x)) : repeat(w, 8)
    return population(x, (0, 0, v); q, weight = weights)
end

@testset "Physical self rates, rescaling and the variance switch" begin
    common = (seed = 2026122601, u_floor = 1 / 8)
    physical = (; common..., coulomb_log = 2π, epsilon0 = 1.0, weight_to_number = 1.0)
    for (n, w) in ((2, 1 / 8), (3, 1 / 8), (4, 1 / 8), (5, 1 / 8), (2, [1 / 8, 1 / 4])),
        shape in (CIC(), TSC())

        policy = w isa Number ? :equal : :stochastic
        make(c) =
            model([physical_beam(n, w, -1)]; shape, coulomb = (; c..., weight_policy = policy))
        old = make((; common..., gcoeff = 2 * (n - 1) * maximum(w)))
        new = make(physical)
        a, b = snapshot(step!(old)), snapshot(step!(new))
        @test b.schema == (policy == :equal ? 25 : 29) + (shape isa TSC)
        @test isequal(a.species, b.species)
        @test isequal(a.coulomb_source, b.coulomb_source)
        @test a.species[1].v != b.coulomb_source.before[1]
        @test maximum(abs, b.fields.Ex) == 0
        for power in (-600, 600)
            scale = ldexp(1.0, power)
            scaled = make((;
                physical...,
                coulomb_log = scale * 2π,
                epsilon0 = scale,
                weight_to_number = scale,
            ))
            result = snapshot(step!(scaled))
            @test isequal(result.species, b.species)
            @test isequal(result.coulomb_source, b.coulomb_source)
        end
    end
    # v = 1 at the discontinuous TA switch. Native arithmetic cannot
    # certify the side of one. Roll back the whole closing field solve.
    trial(log) = model([physical_beam(2, 8, -1)]; coulomb = (; physical..., coulomb_log = log))
    st = trial(2π)
    before = snapshot(st)
    @test_throws "Coulomb pair scatter" step!(st)
    @test isequal(snapshot(st), before)
    for scale in (1 - 2.0^-30, 1 + 2.0^-30)
        @test snapshot(step!(trial(scale * 2π))).step == 1
    end
end

@testset "A stale fixed clock cannot advance the collision stream" begin
    coulomb = (seed = 23, u_floor = 1 / 8, coulomb_log = 2π, epsilon0 = 1, weight_to_number = 1)
    st = step!(model([physical_beam(2, 1 / 8, -1)]; coulomb))
    saved = snapshot(st)
    st.time = 2DT
    @test_throws "fixed step history" step!(st; dt = 0)
    @test_throws "fixed step history" step!(st)
    @test (st.step, st.time) == (1, 2DT)
    st.time = saved.time
    @test isequal(snapshot(st), saved)
    @test snapshot(step!(st)).step == 2
end

@testset "Physical cross rates with unequal cell occupancies" begin
    common = (seed = 2026122601, u_floor = 1 / 8)
    logs = [0.0 2π; 2π 0.0]
    physical = (; common..., coulomb_log = logs, epsilon0 = 1.0, weight_to_number = 1.0)
    prescribed =
        (; common..., gcoeff = 0.0, cross = (species = (1, 2), gcoeff = 2.0, pairing = :reuse))
    for (a, b, policy) in ((2, 5, :equal), (5, 2, :stochastic)), shape in (CIC(), TSC())
        rows() = [
            physical_beam(a, 1 / 4, -1),
            physical_beam(b, policy == :stochastic ? 1 / 8 : 1 / 4, 1),
        ]
        make(c) = model(rows(); shape, coulomb = (; c..., weight_policy = policy))
        old, st = make(prescribed), make(physical)
        x, y = snapshot(step!(old)), snapshot(step!(st))
        @test y.schema == (policy == :equal ? 27 : 31) + (shape isa TSC)
        @test isequal(x.species, y.species)
        @test isequal(x.coulomb_source, y.coulomb_source)
        @test y.coulomb_source.phase.cross.pair_events == 40
        @test y.species[1].v != y.coulomb_source.before[1]
        mktempdir() do dir
            file = joinpath(dir, "physical")
            save_checkpoint(file, st)
            @test_throws ArgumentError load_checkpoint!(old, file)
            @test isequal(x, snapshot(old))
            c = y.configuration.coulomb
            for changed in
                ((; c..., weight_to_number = nextfloat(1.0)), (; c..., epsilon0 = prevfloat(1.0)))
                serialize(file, (; y..., configuration = (; y.configuration..., coulomb = changed)))
                @test_throws ArgumentError load_checkpoint!(st, file)
                @test isequal(y, snapshot(st))
            end
        end
    end
    invalid_model(c) = model([physical_beam(2, 1 / 4, -1), physical_beam(2, 1 / 4, 1)]; coulomb = c)
    for invalid in (
        (; physical..., gcoeff = 1.0),
        (; physical..., epsilon0 = 0.0),
        (; physical..., weight_to_number = Inf),
        (; physical..., coulomb_log = [0.0 2.0; 3.0 0.0]),
    )
        @test_throws ArgumentError invalid_model(invalid)
    end
    @test_throws DimensionMismatch invalid_model((; physical..., coulomb_log = zeros(3, 3)))
    @test_throws "one active cross channel" model(
        [physical_beam(1, 1.0, q) for q in (-1, 1, 2)];
        coulomb = (; physical..., coulomb_log = 1.0),
    )
end
