module TestIonizingNeutralStockGrowth
using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const DT = 0.01
const INVENTORIES = (1.0, 2.0, 0.5, 3.0)
const DRIFT = (0.3, -0.2, 0.1)

# Co-located pairs with equal weights. The zero cross section leaves only the
# neutral stages to change the stock.
function build(; seed = 702, kw...)
    e = ParticleSet{1,Float64}(2; q = -1, m = 1)
    i = ParticleSet{1,Float64}(2; q = 1, m = 4)
    e.x[1] .= i.x[1] .= [1 / 8, 5 / 8]
    e.weight .= i.weight .= 1.0
    e.id .= UInt64[1, 2]
    i.id .= UInt64[3, 4]
    species = [e, i]
    st = IonizingElectrostaticPIC(
        FourierGrid((4,), (1.0,)),
        species;
        cross_section = 0.0,
        E_iz = 0.125,
        rng = Xoshiro(seed),
        kw...,
    )
    return st, species
end

function state(st, species)
    packet = H._checkpoint_state(st, species)
    return merge(deepcopy(packet), (rng = rand(copy(packet.rng), UInt64, 8),))
end

stored_bits(q::Q) = ndigits(numerator(q); base = 2) + ndigits(denominator(q); base = 2)
moment_values(row) = (row.mass, row.energy, row.momentum...)
moment_sum(rows) = foldl((a, b) -> H._ionizing_es_maxwell_combine(+, a, b), rows)
internal_energy(row) =
    H._ionizing_es_maxwell_realizable(row.mass, row.momentum, row.energy).thermal_energy

# A dyadic value below 2^a that is a multiple of 2^-s has at most a+s
# numerator and s+1 denominator bits.
cap(a, s) = a + 2s + 1

cells() = [(inventory = w, velocity = DRIFT) for w in INVENTORIES]
warm_cells() = [
    (inventory = 1.0, velocity = (0.3, 0.1, 0.0), thermal_energy = 1.0),
    (inventory = 2.0, velocity = (0.3, -0.05, 0.0), thermal_energy = 2.0),
    (inventory = 0.5, velocity = (-0.2, 0.0, 0.0), thermal_energy = 0.5),
    (inventory = 3.0, velocity = (0.0, 0.0, 0.0), thermal_energy = 1.5),
]
cold_cells() = [(inventory = w, velocity = DRIFT, thermal_energy = 0.0) for w in INVENTORIES]

# Each check returns every stored value after testing the exact balance.
function cold_stock(st)
    reservoir = st.neutral_streams.reservoir
    phase = reservoir.phase
    remaining = phase.opening .- phase.last
    @test all(>(0), remaining)
    @test sum(remaining) + sum(phase.total) == sum(Q, INVENTORIES)
    if reservoir.transport === nothing
        @test remaining .+ phase.total == collect(Q.(INVENTORIES))
        return vcat(phase.opening, phase.last, phase.total)
    end
    return vcat(phase.opening, phase.last, phase.total, reservoir.transport.opening)
end

function bath_stock(st)
    bath = st.thermal_bath
    left = H._ionizing_es_maxwell_state(st, bath, bath.total_debit, st.time)
    @test left.mass > 0 && left.thermal_energy >= 0
    @test iszero(left.thermal_energy) == iszero(bath.thermal_energy)
    @test left.mass + bath.total_exhaust.mass == 5 * sum(Q, INVENTORIES)
    return Q[
        moment_values(left)...,
        moment_values(bath.last_exhaust)...,
        moment_values(bath.total_exhaust)...,
    ]
end

function cell_bath_stock(st)
    bath = st.thermal_bath
    rows = map(row -> row.moments, bath.remaining)
    @test moment_sum(rows) == moment_sum(bath.initial)
    internal = map(internal_energy, rows)
    @test all(row -> row.mass > 0, rows) && all(>=(0), internal)
    @test all(iszero, internal) == all(row -> iszero(row.thermal_energy), bath.rows)
    return Q[q for row in vcat(rows, bath.transport.before) for q in moment_values(row)]
end

# The energy caps use s = 127 - floor(log2(mass)) + 2s_u + 1 for the smallest
# mass transferred and velocities that are multiples of 2^-s_u. `DRIFT` is a
# multiple of 2^-56. Warm cells round velocity to a spacing of at least 2^-129
# for the rms speeds here (between 1/4 and 1).
const CASES = (
    # Each face weight exceeds 0.5 * 0.012 > 2^-8, and cells stay below 2^3.
    (
        name = "cold cell transport",
        settings = () ->
            (neutral_cells = cells(), neutral_cell_transport = :ballistic_periodic),
        check = cold_stock,
        cap = cap(3, 127 + 8),
        schema = 49,
        old = :cold_cell_stock_periodic_overlap_before_sources_v1,
    ),
    # Each removal exceeds 0.5 * 0.999^129 * 0.000999 > 2^-12.
    (
        name = "cold cell exhaust",
        settings = () -> (neutral_cells = cells(), neutral_cell_exhaust = fill(0.1, 4)),
        check = cold_stock,
        cap = cap(3, 127 + 12),
        schema = 41,
        old = :cold_cell_stock_post_reaction_residence_exhaust_v1,
    ),
    # Each removed mass exceeds 32.5 * 0.999^129 * 0.000999 > 2^-6.
    (
        name = "warm bath exhaust",
        settings = () -> (
            neutral_inventory = sum(INVENTORIES),
            neutral_velocity = DRIFT,
            neutral_thermal_energy = 1.5,
            neutral_exhaust = 0.1,
        ),
        check = bath_stock,
        cap = cap(6, 127 + 6 + 2 * 56 + 1),
        schema = 35,
        old = :maxwellian_bath_post_reaction_residence_exhaust_v1,
    ),
    (
        name = "exactly cold bath exhaust",
        settings = () -> (
            neutral_inventory = sum(INVENTORIES),
            neutral_velocity = DRIFT,
            neutral_thermal_energy = 0.0,
            neutral_exhaust = 0.1,
        ),
        check = bath_stock,
        cap = cap(6, 127 + 6 + 2 * 56 + 1),
        schema = 35,
        old = :maxwellian_bath_post_reaction_residence_exhaust_v1,
    ),
    # The lightest cell starts with mass 2.5 and stays above 1.
    (
        name = "warm cell bath transport",
        settings = () -> (
            neutral_cell_baths = warm_cells(),
            neutral_cell_bath_transport = :ballistic_moments,
        ),
        check = cell_bath_stock,
        cap = cap(6, 127 + 2 * 129 + 1),
        schema = 57,
        old = :ballistic_moment_cell_maxwellian_transport_before_reaction_v1,
    ),
    (
        name = "exactly cold cell bath transport",
        settings = () -> (
            neutral_cell_baths = cold_cells(),
            neutral_cell_bath_transport = :ballistic_moments,
        ),
        check = cell_bath_stock,
        cap = cap(6, 127 + 2 * 56 + 1),
        schema = 57,
        old = :ballistic_moment_cell_maxwellian_transport_before_reaction_v1,
    ),
)

@testset "Bounded stock and restart: $(case.name)" for case in CASES
    st, species = build(; case.settings()...)
    init!(st, species)
    for mark in (32, 128)
        while st.step < mark
            step!(st, species, DT)
        end
        @test maximum(stored_bits, case.check(st)) <= case.cap
    end
    mktempdir() do dir
        path = joinpath(dir, "stock.chk")
        save_checkpoint(path, st, species)
        saved = state(st, species)
        payload = deserialize(path)
        @test payload.schema_version == case.schema

        target, outgoing = build(; seed = 705, case.settings()...)
        @test load_checkpoint!(target, outgoing, path) === target
        @test isequal(state(target, outgoing), saved)
        step!(st, species, DT)
        step!(target, outgoing, DT)
        advanced = state(target, outgoing)
        @test isequal(advanced, state(st, species)) && !isequal(advanced, saved)

        # A file written before the rounded transfers must not be replayed.
        old = merge(payload, (source_policy = case.old,))
        open(io -> serialize(io, old), path, "w")
        failure = try
            load_checkpoint!(target, outgoing, path)
            nothing
        catch err
            err
        end
        @test failure isa ArgumentError &&
              occursin(repr(case.old), failure.msg) &&
              occursin(repr(payload.source_policy), failure.msg)
        @test isequal(state(target, outgoing), advanced)
    end
end

@testset "Supply rounds only together with exhaust" begin
    supply = (neutral_cells = cells(), neutral_cell_supply = fill(0.25, 4))
    for (extra, policy) in (
        ((;), :cold_cell_stock_supplied_before_post_drift_ionization_v1),
        (
            (neutral_cell_exhaust = fill(0.1, 4),),
            :cold_cell_stock_supplied_before_post_drift_ionization_v2,
        ),
    )
        st, species = build(; supply..., extra...)
        init!(st, species)
        foreach(_ -> step!(st, species, DT), 1:3)
        phase = st.neutral_streams.reservoir.phase
        added = 3 * Q(0.25) * Q(DT)
        @test phase.opening .- phase.last .+ phase.total == [Q(w) + added for w in INVENTORIES]
        packet = state(st, species)
        @test packet.schema_version == 45 && packet.source_policy === policy
        mktempdir() do dir
            path = joinpath(dir, "supply.chk")
            save_checkpoint(path, st, species)
            target, outgoing = build(; seed = 705, supply..., extra...)
            load_checkpoint!(target, outgoing, path)
            @test isequal(state(target, outgoing), packet)
        end
    end
end

# Cold feed holds the mass steady while 2.5^-220 < 2^-280 of the first internal
# energy remains. Rounding the lab energy, or leaving the slip against the
# rounded velocity in the bath, would lose that remainder and force the
# unrounded split, whose denominators are not powers of two.
@testset "Cold feed keeps a drifting bath on rounded transfers" begin
    for feed_velocity in (DRIFT, (0.25, 0.0, 0.0))
        st, species = build(;
            neutral_inventory = sum(INVENTORIES),
            neutral_velocity = DRIFT,
            neutral_thermal_energy = 1.5,
            neutral_exhaust = 150.0,
            neutral_feed = (
                rate = 25.0,
                velocity = feed_velocity,
                thermal_energy_per_neutral = 0.0,
            ),
        )
        init!(st, species)
        foreach(_ -> step!(st, species, DT), 1:220)
        bath = st.thermal_bath
        left = H._ionizing_es_maxwell_state(st, bath, bath.total_debit, st.time)
        @test 0 < left.thermal_energy < left.energy / big(2)^280
        @test all(q -> ispow2(denominator(q)), moment_values(bath.total_exhaust))
    end
end

@testset "Exact split and unrounded fallback" begin
    split(stock) = H._ionizing_es_maxwell_split(Q(1), zero(Q), Q(1 // 2), stock)
    bath(mass, velocity, internal) = H._ionizing_es_maxwell_realizable(
        Q(mass),
        map(u -> Q(mass) * u, velocity),
        Q(mass) * sum(abs2, velocity) / 2 + internal,
    )
    total(parts) = moment_sum((parts.removed, parts.remaining))
    moments(stock) = (mass = stock.mass, energy = stock.energy, momentum = stock.momentum)
    thirds = (Q(1 // 3), Q(-2 // 7), Q(0))

    warm = bath(5, thirds, Q(1 // 9))
    parts = split(warm)
    @test total(parts) == moments(warm)
    @test all(q -> ispow2(denominator(q)), moment_values(parts.removed))
    @test internal_energy(parts.removed) > 0 && internal_energy(parts.remaining) > 0

    cold = bath(5, thirds, Q(0))
    parts = split(cold)
    @test total(parts) == moments(cold)
    @test iszero(internal_energy(parts.removed)) && iszero(internal_energy(parts.remaining))

    # Unrepresented velocity and an internal energy far below its rounding.
    nearly = bath(5, thirds, 1 // big(2)^400)
    parts = split(nearly)
    @test total(parts) == moments(nearly)
    @test parts.removed.mass == nearly.mass / 3 && parts.removed.energy == nearly.energy / 3
    @test internal_energy(parts.removed) > 0 && internal_energy(parts.remaining) > 0

    empty = H._ionizing_es_maxwell_realizable(Q(0), (Q(0), Q(0), Q(0)), Q(0))
    @test split(empty).removed == H._ionizing_es_maxwell_zero_debit()

    values = (
        Q(1 // 3),
        Q(-1 // 3),
        Q(7),
        big(2)^300 // big(3),
        big(5) // big(3)^200,
        Q(1) - 1 // big(2)^129,
    )
    for value in values
        rounded = H._ionizing_es_round_down(value)
        odd = numerator(rounded) >> trailing_zeros(numerator(rounded))
        @test ispow2(denominator(rounded)) && ndigits(odd; base = 2) <= 128
        @test sign(rounded) == sign(value)
        @test 0 <= abs(value) - abs(rounded) < abs(value) / big(2)^127
    end
    @test iszero(H._ionizing_es_round_down(Q(0)))
end
end # module
