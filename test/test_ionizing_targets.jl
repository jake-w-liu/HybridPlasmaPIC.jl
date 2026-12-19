module TestIonizingTargets
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# An optical depth above 2^10 makes each eligible marker ionize.
const CERTAIN = 2.0^20

# Electrons and ions share positions, velocities and weights, so the field is zero
# until a primary cools.
function build(
    n;
    speed = 1.0,
    cells = 8,
    seed = 702,
    positions = (2 .* (1:n) .- 1) ./ 2n,
    weights = 1.0,
    kw...,
)
    electrons = ParticleSet{1,Float64}(n; q = -1, m = 1)
    ions = ParticleSet{1,Float64}(n; q = 1, m = 4)
    for ps in (electrons, ions)
        ps.x[1] .= positions
        ps.v[1] .= speed
        ps.weight .= weights
    end
    electrons.id .= 1:n
    ions.id .= n .+ (1:n)
    species = [electrons, ions]
    grid = FourierGrid((cells,), (1.0,))
    return IonizingElectrostaticPIC(grid, species; rng = Xoshiro(seed), kw...), species
end

plain(x) = x
plain(x::Xoshiro) = rand(copy(x), UInt64, 8)
plain(x::NamedTuple) = map(plain, x)
record(st, species) = plain(deepcopy(H._checkpoint_state(st, species)))
diagnostics(st, species) = electrostatic_diagnostics(st, species)
table(section) = (energy = (0.0, 1.0), cross_section = (section, section), above_table = :hold)
velocity(ps, p) = ntuple(c -> Q(ps.v[c][p]), 3)

# A raw file and an archive written after two steps must both continue the run.
function continues(make, schema, steps = (1 / 16, 1 / 32, 1 / 64))
    st, species = make(702)
    init!(st, species)
    step!(st, species, steps[1])
    step!(st, species, steps[2])
    saved = record(st, species)
    @test saved.schema_version == schema
    targets = [make(705) for _ = 1:2]
    mktempdir() do dir
        raw, archive = joinpath(dir, "state.chk"), joinpath(dir, "state.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 702)
        load_checkpoint!(targets[1]..., raw)
        load_archive!(targets[2]..., archive)
    end
    @test all(target -> isequal(record(target...), saved), targets)
    step!(st, species, steps[3])
    for target in targets
        step!(target..., steps[3])
        @test isequal(record(target...), record(st, species))
    end
    return diagnostics(st, species)
end

# The step throws `message` and changes no stored value, clock or random state.
function rejects(st, species, dt, message)
    before = record(st, species)
    @test_throws ArgumentError(message) step!(st, species, dt)
    @test isequal(record(st, species), before)
end

@testset "Finite-mass recoil follows the collinear example" begin
    settings = (
        speed = 3.0,
        E_iz = 1.0,
        cross_section = CERTAIN,
        impact_recoil = (neutral_mass = 5.0, electron_fraction = 0.5),
    )
    # Speeds 3 and 1 leave 5/3 - 1 of center-of-mass energy. Speed 2 leaves 5/12 < 1.
    streams = map(u -> (fraction = 0.5, velocity = (u, 0.0, 0.0)), (1.0, 2.0))
    for target in ((neutral_velocity = (1.0, 0.0, 0.0),), (neutral_streams = streams,))
        st, (electrons, ions) = build(8; settings..., neutral_inventory = 64.0, target...)
        species = [electrons, ions]
        init!(st, species)
        step!(st, species, 1 / 16)
        report = diagnostics(st, species)
        last = report.impact_recoil.last
        @test report.last_ionization.events == 8 && report.neutral_remaining == 56
        @test last.kinetic_before == 56 && last.momentum_before == (64, 0, 0)
        @test last.available == 16 // 3 && last.binding == 8
        debit = last.neutral_debit
        @test (debit.mass, debit.energy, debit.momentum) == (40, 20, (40, 0, 0))
        if haskey(target, :neutral_streams)
            @test report.neutral_stream_stock.last.debited_weight == (8, 0)
        end

        rounding = last.electron_mode_rounding + last.ion_mode_rounding + last.lab_rounding
        @test last.kinetic_after - last.kinetic_before + last.binding == rounding
        @test abs(rounding) <= 256 * eps() && maximum(abs, last.momentum_rounding) <= 64 * eps()
        kinetic(ps, rows) = Q(ps.m) * sum(p -> sum(abs2, velocity(ps, p)), rows) / 2
        @test kinetic(electrons, 1:16) + kinetic(ions, 9:16) == last.kinetic_after
        for p = 1:8
            @test electrons.x[1][p] == electrons.x[1][p+8] == ions.x[1][p+8]
            primary, secondary, ion =
                velocity(electrons, p), velocity(electrons, p + 8), velocity(ions, p + 8)
            @test sum(abs2, primary .- secondary) / 4 ≈ 1 / 3 atol = 64 * eps()
            @test 2 * sum(abs2, (primary .+ secondary) ./ 2 .- ion) / 3 ≈ 1 / 3 atol = 64 * eps()
        end
    end

    st, species = build(8; settings..., neutral_inventory = 7.5, neutral_velocity = (1.0, 0.0, 0.0))
    init!(st, species)
    rejects(st, species, 1 / 16, "ionization batch exceeds the remaining neutral inventory")
end

const STREAMS = map(u -> (fraction = 0.5, velocity = u), ((1.0, 0.0, 0.0), (0.0, 0.5, 0.0)))

@testset "Finite-mass recoil restart, schema $schema" for (schema, section, target) in (
    (15, 1 / 32, (neutral_velocity = (1.0, 0.0, 0.0),)),
    (16, table(1 / 32), (neutral_velocity = (1.0, 0.0, 0.0),)),
    (17, 1 / 32, (neutral_streams = STREAMS,)),
    (18, table(1 / 32), (neutral_streams = STREAMS,)),
)
    report = continues(schema) do seed
        build(
            16;
            seed,
            speed = 3.0,
            neutral_inventory = 64.0,
            cross_section = section,
            E_iz = 0.125,
            impact_recoil = (neutral_mass = 5.0, electron_fraction = 0.4),
            target...,
        )
    end
    @test report.total_ionization.events > 0
end

@testset "Scheduled feed adds its exact integral over unequal steps" begin
    pulse = (times = (1.0, 2.0, 3.0), rates = (0.0, 2.0, 0.0))
    st, species = build(
        2;
        neutral_inventory = 0.0,
        neutral_thermal_energy = 0.0,
        neutral_feed = (
            rate = pulse,
            velocity = (1.0, 0.0, 0.0),
            thermal_energy_per_neutral = 0.25,
        ),
        cross_section = 0.0,
        E_iz = 0.125,
    )
    init!(st, species)
    # Each neutral has mass 5 and energy 5/2 + 1/4.
    moments(w) = (weight = w, mass = 5w, energy = 11w / 4, momentum = (5w, 0w, 0w))
    total = Q(0)
    for (dt, weight) in ((1.0, Q(0)), (0.5, Q(1 // 4)), (1.0, Q(3 // 2)), (1.5, Q(1 // 4)))
        step!(st, species, dt)
        total += weight
        bath = diagnostics(st, species).neutral_bath
        @test bath.feed.last == moments(weight) && bath.feed.total == moments(total)
        left = bath.remaining
        @test (; left.weight, left.mass, left.energy, left.momentum) == moments(total)
        @test left.thermal_energy == total / 4
    end

    # The first step adds weight 1/4, less than the one marker that ionizes needs.
    st, species = build(
        1;
        neutral_inventory = 0.0,
        neutral_thermal_energy = 0.0,
        neutral_feed = (rate = 2.0, velocity = (0.0, 0.0, 0.0), thermal_energy_per_neutral = 0.25),
        cross_section = CERTAIN,
        E_iz = 0.0,
    )
    init!(st, species)
    rejects(st, species, 1 / 8, "ionization batch exceeds the remaining neutral inventory")
end

@testset "Fed bath restart, schema $schema" for (schema, section, rate) in (
    (21, 1 / 8, 32.0),
    (22, table(1 / 8), 32.0),
    (23, 1 / 8, (times = (1 / 32, 5 / 64, 1 / 8), rates = (0.0, 64.0, 0.0))),
    (24, table(1 / 8), (times = (1 / 32, 5 / 64, 1 / 8), rates = (0.0, 64.0, 0.0))),
)
    report = continues(schema) do seed
        build(
            16;
            seed,
            neutral_inventory = 64.0,
            neutral_velocity = (-0.25, 0.125, 0.0),
            neutral_thermal_energy = 30.0,
            neutral_feed = (; rate, velocity = (0.5, 0.0, 0.0), thermal_energy_per_neutral = 0.25),
            cross_section = section,
            E_iz = 0.125,
        )
    end
    @test report.total_ionization.events > 0
end

const DRIFTS = ((-0.5, 0.0, 0.0), (0.25, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.0))
stock(inventories) = [(inventory = w, velocity = u) for (w, u) in zip(inventories, DRIFTS)]

@testset "Each primary reacts with the cell it occupies" begin
    # After moving by 1/8 the markers sit on the seam, on the face at 1/4 and inside
    # the third cell. A face point belongs to the cell above it.
    settings = (cells = 4, positions = (7 / 8, 1 / 8, 1 / 2), cross_section = CERTAIN, E_iz = 0.125)
    st, species = build(3; settings..., neutral_cells = stock((2.0, 3.0, 4.0, 0.0)))
    init!(st, species)
    step!(st, species, 1 / 8)
    electrons, ions = species
    @test electrons.x[1] == [0, 1 / 4, 5 / 8, 0, 1 / 4, 5 / 8]
    for cell = 1:3
        drift = DRIFTS[cell]
        @test velocity(electrons, cell + 3) == velocity(ions, cell + 3) == Q.(drift)
        relative = (1.0, 0.0, 0.0) .- drift
        kept = sqrt(1 - 0.25 / sum(abs2, relative))
        primary = ntuple(c -> electrons.v[c][cell], 3)
        @test all(abs.(primary .- (drift .+ kept .* relative)) .<= 4 * eps())
    end
    report = diagnostics(st, species)
    cells, loss = report.neutral_cell_stock, report.last_ionization.kinetic_loss
    @test cells.remaining_weight == [1, 2, 3, 0] && cells.cell_volume == 1 // 4
    @test cells.last.debited_weight == [1, 1, 1, 0]
    debit = cells.last.neutral_debit
    @test debit.mass == 15 && debit.momentum == (-5 // 4, 5 // 2, 0)
    given(cell) = (1, 0, 0) .- velocity(electrons, cell)
    work = sum(cell -> sum(Q.(DRIFTS[cell]) .* given(cell)), 1:3)
    @test cells.last.bath_work == work && !iszero(work)
    @test loss ≈ 3 / 8 atol = 64 * eps()
    @test loss + work == sum(cell -> 1 - sum(abs2, velocity(electrons, cell)), 1:3) / 2

    # One short cell rejects the batch, although the total stock would suffice.
    st, species = build(3; settings..., neutral_cells = stock((2.0, 0.5, 4.0, 0.0)))
    init!(st, species)
    rejects(st, species, 1 / 8, "ionization batch exceeds the remaining cold cell stock")
end

@testset "Cell stock restart, schema $schema, births=$births" for (schema, law) in
                                                                  ((25, identity), (26, table)),
    births in (false, true)
    # The smaller section still draws once per marker, with a birth chance below 2^-30.
    section = births ? 1 / 32 : 2.0^-40
    report = continues(schema) do seed
        build(
            16;
            seed,
            cells = 4,
            neutral_cells = stock((64.0, 64.0, 64.0, 64.0)),
            cross_section = law(section),
            E_iz = 0.125,
        )
    end
    @test (report.total_ionization.events > 0) == births
end

# Rows give position, velocity and weight. A charge of 2^-60 leaves velocities of
# order one unchanged, so every path and receipt is known in closed form.
function recombining(electrons, ions; cells = 4, seed = 702, recombination, kw...)
    species = map([(electrons, -1), (ions, 1)]) do (rows, sign)
        ps = ParticleSet{1,Float64}(length(rows); q = sign * 2.0^-60, m = sign < 0 ? 1 : 4)
        for (p, (x, v, w)) in enumerate(rows)
            ps.x[1][p] = x
            foreach(c -> ps.v[c][p] = v[c], 1:3)
            ps.weight[p] = w
        end
        ps.id .= (sign < 0 ? 0 : length(electrons)) .+ (1:length(rows))
        return ps
    end
    st = IonizingElectrostaticPIC(
        FourierGrid((cells,), (1.0,)),
        species;
        neutral_inventory = 0.0,
        E_iz = 0.125,
        rng = Xoshiro(seed),
        recombination,
        kw...,
    )
    return st, species
end

const ELECTRON_V, ION_V = (1 / 2, 1.0, 0.0), (1 / 2, 0.0, 1 / 2)
# Product velocity, and the energy a pair of unit weight radiates.
product_velocity(ve, vi) = (Q.(ve) .+ 4 .* Q.(vi)) ./ 5
pair_energy(ve, vi) = (sum(abs2, Q.(ve)) + 4 * sum(abs2, Q.(vi))) / 2
radiated(ve, vi) = Q(1 // 8) + pair_energy(ve, vi) - 5 * sum(abs2, product_velocity(ve, vi)) / 2

@testset "Recombination rate and radiated energy, $name" for (name, law, light) in (
    ("common weight", (rate = 1 / 128, weight = 2.0, rng = Xoshiro(27)), 2.0),
    ("unequal weight", (rate = 1 / 128, policy = :unequal_weight, rng = Xoshiro(27)), 1.0),
)
    # One pair per cell. The larger weight is always 2, so dt * rate * 2 * 512 = 1/2.
    n = 512
    position(k) = (k - 1 / 2) / n
    electrons = [(position(k), ELECTRON_V, isodd(k) ? 2.0 : light) for k = 1:n]
    ions = [(position(k), ION_V, isodd(k) ? light : 2.0) for k = 1:n]
    st, species = recombining(electrons, ions; cells = n, recombination = law, cross_section = 0.0)
    before = sum(species[1].weight)
    init!(st, species)
    step!(st, species, 1 / 16)
    last = diagnostics(st, species).recombination.last
    chance = -expm1(-1 / 2)
    @test abs(last.events - n * chance) <= 5 * sqrt(n * chance * (1 - chance))
    weight = Q(light) * last.events
    @test last.neutral == weight && all(ps -> sum(ps.weight) == before - weight, species)
    @test last.removed_kinetic == weight * pair_energy(ELECTRON_V, ION_V)
    @test last.neutral_momentum == 5 .* weight .* product_velocity(ELECTRON_V, ION_V)
    @test last.radiation == weight * radiated(ELECTRON_V, ION_V)
    @test abs(last.field_work) <= 2.0^-80
end

const ALWAYS =
    (rate = CERTAIN, policy = :unequal_weight, rng = Xoshiro(27), neutral_transport = :ballistic)

@testset "Unequal pairs leave residuals and free products" begin
    # One electron meets two ions in its cell and reacts with one of them per step.
    ion_velocities, ion_weights = ((1 / 2, 0.0, 0.0), ION_V), (1 / 4, 1 / 2)
    electrons = [(1 / 64, ELECTRON_V, 3 / 4)]
    ions =
        [(1 / 32, ion_velocities[1], ion_weights[1]), (1 / 16, ion_velocities[2], ion_weights[2])]
    st, species = recombining(electrons, ions; recombination = ALWAYS, cross_section = 0.0)
    init!(st, species)
    step!(st, species, 1 / 16)
    electron, ion = species
    product = only(diagnostics(st, species).recombination.products.transport.particles)
    used = Int(product.ids[2]) - 1
    other = 3 - used
    @test product.ids[1] == 1 && product.weight == ion_weights[used]
    @test electron.id == [1] && electron.weight == [3 / 4 - ion_weights[used]]
    @test ion.id == [other + 1] && ion.weight == [ion_weights[other]]
    # All markers moved by 1/32. The product starts at the center of mass.
    center = (Q(3 // 64) + 4 * (Q(1 // 32) + Q(used // 32))) / 5
    @test product.position == (center,)
    @test product.velocity == product_velocity(ELECTRON_V, ion_velocities[used])

    step!(st, species, 1 / 16)
    recombination = diagnostics(st, species).recombination
    @test isempty(electron.id) && isempty(ion.id) && recombination.total.neutral == 3 // 4
    first_product, second_product = recombination.products.transport.particles
    @test first_product.position == (center + 1 // 32,)
    @test (first_product.birth_step, second_product.birth_step) == (1, 2)
    weighted(f) = sum(k -> Q(ion_weights[k]) * f(ELECTRON_V, ion_velocities[k]), 1:2)
    stock = recombination.products
    @test recombination.total.radiation == weighted(radiated)
    @test stock.energy + recombination.total.radiation == weighted(pair_energy) + 3 // 32
    @test stock.momentum == ntuple(c -> 5 * weighted((ve, vi) -> product_velocity(ve, vi)[c]), 3)
end

# A pair of weight `donor` recombines at x = 1/8 in the first step. Its product then
# crosses cells 1, 2 and 3 in the second step and ends in cell 3. A lone electron
# waits in cell `cell`, and its ion in another cell that the first pair never enters.
function reusing(policy, cell; donor = 2.0, budget = 16, seed = 702)
    moving, still = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    place(c) = (2c - 1) / 8
    electrons = [(5 / 8, moving, donor), (place(cell), still, 1.0)]
    ions = [(5 / 8, moving, donor), (place(cell == 4 ? 2 : 4), (0.0, 0.0, 0.0), 1.0)]
    extra = policy === :ballistic_residence ? (residence_budget = budget,) : (;)
    return recombining(
        electrons,
        ions;
        seed,
        recombination = ALWAYS,
        cross_section = CERTAIN,
        reuse_products = policy,
        extra...,
    )
end

@testset "Product reuse $policy selects its donors" for (policy, cells) in (
    (true, (2, 3, 4)),
    (:cell_local, (3,)),
    (:ballistic_residence, (2, 3)),
)
    for cell = 2:4
        st, species = reusing(policy, cell)
        init!(st, species)
        step!(st, species, 1 / 2)
        report = diagnostics(st, species)
        @test report.recombination.last.events == 1 && report.neutral_remaining == 2
        @test iszero(report.total_ionization.events)
        step!(st, species, 1 / 2)
        report = diagnostics(st, species)
        hit = cell in cells
        @test report.last_ionization.events == Int(hit)
        @test report.neutral_remaining == 2 - hit
        hit || continue
        electrons, ions = species
        @test velocity(electrons, 2) == velocity(ions, 2) == (1, 0, 0)
        @test electrons.x[1][2] == ions.x[1][2] == (2cell - 1) / 8
        # The primary lost binding energy in the product frame, where it had energy one.
        @test sum(abs2, velocity(electrons, 1) .- (1, 0, 0)) / 2 ≈ 7 / 8 atol = 8 * eps()
        reuse = report.neutral_product_reuse
        @test reuse.ionized_weight == 1
        @test abs(reuse.last_bath_work + velocity(electrons, 1)[1]) <= eps()
    end
    st, species = reusing(policy, 3; donor = 1 / 2)
    init!(st, species)
    step!(st, species, 1 / 2)
    rejects(st, species, 1 / 2, "ionization batch exceeds the remaining neutral inventory")
end

@testset "Residence stops at its interval budget" begin
    st, species = reusing(:ballistic_residence, 3; budget = 2)
    init!(st, species)
    step!(st, species, 1 / 2)
    rejects(st, species, 1 / 2, "ballistic residence segment budget exhausted")
end

@testset "Recombination restart, schema $schema" for (schema, law, weights) in (
    (9, rng -> (; rate = 1 / 2, weight = 1.0, rng), 1.0),
    (10, rng -> (; rate = 1 / 2, policy = :unequal_weight, rng), 1 .+ (1:16) ./ 16),
    (
        11,
        rng -> (; rate = 1 / 2, policy = :unequal_weight, rng, neutral_transport = :ballistic),
        1 .+ (1:16) ./ 16,
    ),
)
    report = continues(schema) do seed
        build(
            16;
            seed,
            weights,
            neutral_inventory = 64.0,
            cross_section = 1 / 8,
            E_iz = 0.125,
            recombination = law(Xoshiro(seed + 1)),
        )
    end
    @test report.recombination.total.events > 0 && report.total_ionization.events > 0
end

@testset "Product reuse restart, schema $schema" for (schema, policy) in (
    (12, true),
    (13, :cell_local),
    (14, :ballistic_residence),
)
    report = continues(seed -> reusing(policy, 3; seed), schema, (1 / 2, 1 / 2, 1 / 4))
    @test report.recombination.total.events > 0 && report.total_ionization.events > 0
end
end # module
