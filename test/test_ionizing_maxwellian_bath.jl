module TestIonizingMaxwellianBath
using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Electrons and ions start co-located and co-moving with equal weights, so the
# charge source cancels and the carried primary speed stays at `speed`.
function populations(::Type{T}, n; speed = one(T)) where {T}
    e = ParticleSet{1,T}(n; q = -1, m = 1)
    i = ParticleSet{1,T}(n; q = 1, m = 4)
    positions = T[(2k - 1) / (2n) for k = 1:n]
    e.x[1] .= positions
    i.x[1] .= positions
    e.v[1] .= speed
    i.v[1] .= speed
    e.weight .= one(T)
    i.weight .= one(T)
    e.id .= UInt64.(1:n)
    i.id .= UInt64.(n+1:2n)
    return [e, i]
end

function warm_bath(
    ::Type{T},
    n;
    inventory,
    section,
    E_iz,
    thermal,
    velocity = (zero(T), zero(T), zero(T)),
    seed = 702,
    extra...,
) where {T}
    species = populations(T, n)
    st = IonizingElectrostaticPIC(
        FourierGrid((8,), (one(T),)),
        species;
        neutral_inventory = inventory,
        cross_section = section,
        E_iz = E_iz,
        rng = Xoshiro(seed),
        neutral_velocity = velocity,
        neutral_thermal_energy = thermal,
        extra...,
    )
    return st, species
end

function bath_state(st, species)
    packet = deepcopy(H._checkpoint_state(st, species))
    before = packet.bath_batch_rng_before
    return merge(
        packet,
        (
            rng = rand(copy(packet.rng), UInt64, 8),
            bath_batch_rng_before = before === nothing ? nothing :
                                    rand(copy(before), UInt64, 8),
        ),
    )
end

same_particles(a, b) = all(
    k -> isequal(
        (a[k].x, a[k].v, a[k].weight, a[k].id),
        (b[k].x, b[k].v, b[k].weight, b[k].id),
    ),
    1:2,
)

# Radial density of g = |v-u| for |v| = s and u ~ N(0, vt^2 I) in three dimensions.
function relative_speed_density(g, s, vt)
    near = exp(-(g - s)^2 / (2vt^2))
    far = exp(-(g + s)^2 / (2vt^2))
    return g / (s * vt * sqrt(2π)) * (near - far)
end

# Mean cosine of a von Mises-Fisher direction with concentration κ.
langevin(κ) = κ < 1e-3 ? κ / 3 - κ^3 / 45 : coth(κ) - 1 / κ

function trapezoid(f, a, b, m)
    h = (b - a) / m
    return h * ((f(a) + f(b)) / 2 + sum(k -> f(a + k * h), 1:m-1))
end

@testset "Maxwellian bath admission and schema" begin
    g = FourierGrid((8,), (1.0,))
    base = (neutral_inventory = 4.0, cross_section = 1.0, E_iz = 0.125, rng = Xoshiro(1))
    species = populations(Float64, 2)
    @test_throws ArgumentError IonizingElectrostaticPIC(
        g,
        species;
        base...,
        neutral_thermal_energy = -1.0,
    )
    @test_throws ArgumentError IonizingElectrostaticPIC(
        g,
        species;
        base...,
        neutral_thermal_energy = "1",
    )
    @test_throws ArgumentError IonizingElectrostaticPIC(
        g,
        species;
        base...,
        neutral_inventory = 0.0,
        neutral_thermal_energy = 1.0,
    )
    @test_throws ArgumentError(
        "a Maxwellian ionization bath requires its own reaction source",
    ) IonizingElectrostaticPIC(
        g,
        species;
        base...,
        neutral_thermal_energy = 1.0,
        neutral_streams = ((fraction = 1, velocity = (0.5, 0.0, 0.0)),),
    )
    @test_throws ArgumentError(
        "a Maxwellian ionization bath requires its own reaction source",
    ) IonizingElectrostaticPIC(
        g,
        species;
        base...,
        neutral_thermal_energy = 1.0,
        impact_recoil = (neutral_mass = 5.0, electron_fraction = 0.5),
    )
    narrow = populations(Float32, 2)
    @test_throws ArgumentError IonizingElectrostaticPIC(
        FourierGrid((8,), (1.0f0,)),
        narrow;
        neutral_inventory = 4.0f0,
        cross_section = 1.0f0,
        E_iz = 0.125f0,
        rng = Xoshiro(1),
        neutral_thermal_energy = 1e-60,
    )

    st, species =
        warm_bath(Float64, 2; inventory = 4.0, section = 1.0, E_iz = 0.125, thermal = 15 / 32)
    init!(st, species)
    packet = H._checkpoint_state(st, species)
    @test packet.schema_version == 19
    @test packet.source_policy === :maxwellian_bath_post_drift_backprime
    table = (energy = (0.0, 1.0), cross_section = (0.5, 0.5), above_table = :hold)
    st, species =
        warm_bath(Float64, 2; inventory = 4.0, section = table, E_iz = 0.125, thermal = 15 / 32)
    init!(st, species)
    packet = H._checkpoint_state(st, species)
    @test packet.schema_version == 20
    @test packet.source_policy === :tabulated_maxwellian_bath_post_drift_backprime
    d = electrostatic_diagnostics(st, species).neutral_bath
    # M0 = (1 + 4) * 4, vt^2 = 2 * (15/32) / (3 * M0) = 1/64 and kT = 2Θ/(3W0).
    @test d.remaining.mass == 20 && d.remaining.thermal_energy == 15 // 32
    @test d.remaining.thermal_speed == 0.125 && d.remaining.temperature_energy == 5 // 64
    @test d.remaining.bulk_velocity == (0.0, 0.0, 0.0) && iszero(d.total.bath_work)
end

@testset "Cold Maxwellian bath equals one neutral stream exactly" begin
    for T in (Float32, Float64)
        U0 = (T(1 / 4), T(1 / 8), zero(T))
        settings = (
            neutral_inventory = T(64),
            cross_section = T(1 / 8),
            E_iz = T(1 / 8),
            rng = Xoshiro(702),
        )
        a, b = populations(T, 16), populations(T, 16)
        st = IonizingElectrostaticPIC(
            FourierGrid((8,), (one(T),)),
            a;
            settings...,
            neutral_velocity = U0,
            neutral_thermal_energy = 0,
        )
        twin = IonizingElectrostaticPIC(
            FourierGrid((8,), (one(T),)),
            b;
            settings...,
            neutral_streams = ((fraction = 1, velocity = U0),),
        )
        init!(st, a)
        init!(twin, b)
        for _ = 1:4
            step!(st, a, T(1 / 16))
            step!(twin, b, T(1 / 16))
            d, t = electrostatic_diagnostics(st, a), electrostatic_diagnostics(twin, b)
            @test same_particles(a, b) && isequal(st.inner.E, twin.inner.E)
            @test isequal(d.last_ionization, t.last_ionization)
            @test isequal(d.total_ionization, t.total_ionization)
            @test d.nextid == t.nextid
            @test rand(copy(st.rng), UInt64, 8) == rand(copy(twin.rng), UInt64, 8)
            stock = t.neutral_stream_stock
            @test d.neutral_bath.last.bath_work == stock.last.bath_work
            @test d.neutral_bath.total.bath_work == stock.total.bath_work
            @test d.neutral_bath.total.debit == stock.total.neutral_debit
            @test iszero(d.neutral_bath.remaining.thermal_energy)
            @test d.neutral_bath.remaining.bulk_velocity == U0
        end
        @test electrostatic_diagnostics(st, a).total_ionization.events > 0
    end
end

@testset "One removal follows the exact parallel-axis identity" begin
    U0 = (-0.25, 0.125, 0.0)
    st, species = warm_bath(
        Float64,
        1;
        inventory = 1024.0,
        section = 2.0^20,
        E_iz = 0.125,
        thermal = 96.0,
        velocity = U0,
    )
    init!(st, species)
    step!(st, species, 1 / 64)
    d = electrostatic_diagnostics(st, species)
    @test d.last_ionization.events == 1
    u = map(Q, only(st.thermal_bath.targets))
    U = map(Q, U0)
    M0 = Q(5) * 1024
    δ = Q(5) * Q(species[1].weight[end])
    remaining = d.neutral_bath.remaining
    @test remaining.mass == M0 - δ
    @test remaining.momentum == map((a, b) -> M0 * a - δ * b, U, u)
    @test remaining.thermal_energy == 96 - δ * M0 / (2 * (M0 - δ)) * sum(abs2, map(-, u, U))
    @test 0 < remaining.thermal_energy < 96
    @test d.neutral_bath.last.debit ==
          (mass = δ, energy = δ * sum(abs2, u) / 2, momentum = map(c -> δ * c, u))
    @test d.neutral_bath.last.bath_work ==
          sum(c -> u[c] * d.last_ionization.recoil[c], 1:3)
    witness = only(st.thermal_bath.witnesses)
    @test witness.primary_id == species[1].id[1] && witness.incoming[1] != species[1].v[1][1]
end

@testset "Sampled-target rate and selective depletion statistics" begin
    n, s, vt, c = 4096, 1.0, 0.5, 1 / 8
    # vt^2 = 2 * Θ0 / (3 * 5 * W0) = 1/4 and n*sigma = 1 in a unit box.
    st, species = warm_bath(
        Float64,
        n;
        inventory = 2.0^20,
        section = 2.0^-20,
        E_iz = 0.0,
        thermal = 15.0 * 2^17,
    )
    init!(st, species)
    @test electrostatic_diagnostics(st, species).neutral_bath.remaining.thermal_speed == vt
    step!(st, species, c)
    events = electrostatic_diagnostics(st, species).last_ionization.events
    f(g) = relative_speed_density(g, s, vt)
    hazard(g) = -expm1(-c * g)
    upper, m = s + 12vt, 20_000
    @test isapprox(trapezoid(f, 0.0, upper, m), 1; atol = 1e-8)
    mean_probability = trapezoid(g -> f(g) * hazard(g), 0.0, upper, m)
    spread = sqrt(n * mean_probability * (1 - mean_probability))
    @test abs(events - n * mean_probability) <= 5spread

    # E[u_x | event] = s - E[h(g) g L(s g/vt^2)] / E[h(g)] for target u = v - w.
    selected = [u[1] for u in st.thermal_bath.targets]
    @test length(selected) == events > 1
    pulled = trapezoid(g -> f(g) * hazard(g) * g * langevin(s * g / vt^2), 0.0, upper, m)
    expected = s - pulled / mean_probability
    observed = sum(selected) / events
    standard_error = sqrt(sum(x -> (x - observed)^2, selected) / (events - 1) / events)
    @test abs(observed - expected) <= 5standard_error
    @test expected < 0 && observed < 0
end

@testset "Exhausting a warm bath rejects before publication" begin
    # One unit weight: any accepted event leaves M = 0 with K = Θ0 + 5|U0|²/2 - 5|u|²/2
    # and P = -5u, which cannot both vanish when Θ0 > 0.
    st, species =
        warm_bath(Float64, 1; inventory = 1.0, section = 2.0^20, E_iz = 0.0, thermal = 1.0)
    init!(st, species)
    original = bath_state(st, species)
    @test_throws ArgumentError(
        "exhausting the Maxwellian ionization bath leaves unbalanced momentum or energy",
    ) step!(st, species, 1 / 64)
    @test isequal(bath_state(st, species), original)
    d = electrostatic_diagnostics(st, species)
    @test d.step == 0 && d.neutral_remaining == 1 && isempty(st.thermal_bath.targets)
end

function continuation_source(seed = 702; extra...)
    return warm_bath(
        Float64,
        16;
        inventory = 64.0,
        section = 0.125,
        E_iz = 0.125,
        thermal = 30.0,
        velocity = (-0.25, 0.125, 0.0),
        seed = seed,
        extra...,
    )
end

@testset "Maxwellian bath raw and archive continuation" begin
    source, incoming = continuation_source()
    init!(source, incoming)
    step!(source, incoming, 1 / 16)
    step!(source, incoming, 1 / 16)
    entry = bath_state(source, incoming)
    @test entry.schema_version == 19 && entry.last.events > 0
    @test entry.bath_batch_rng_before !== nothing
    mktempdir() do dir
        raw, archive = joinpath(dir, "bath.chk"), joinpath(dir, "bath.run")
        save_checkpoint(raw, source, incoming)
        archive_run(archive, source, incoming; rng_seed = 702)
        target, outgoing = continuation_source(705)
        @test load_checkpoint!(target, outgoing, raw) === target
        @test isequal(bath_state(target, outgoing), entry)
        step!(source, incoming, 1 / 32)
        step!(target, outgoing, 1 / 32)
        @test isequal(bath_state(target, outgoing), bath_state(source, incoming))
        @test isequal(
            electrostatic_diagnostics(target, outgoing).neutral_bath,
            electrostatic_diagnostics(source, incoming).neutral_bath,
        )
        @test load_archive!(target, outgoing, archive) === target
        @test isequal(bath_state(target, outgoing), entry)

        payload = deserialize(raw)
        targets = copy(payload.birth_target_velocities)
        u = targets[end]
        targets[end] = (nextfloat(u[1]), u[2], u[3])
        witnesses = copy(payload.bath_witnesses)
        w = witnesses[1]
        witnesses[1] = (
            primary_id = w.primary_id,
            incoming = (nextfloat(w.incoming[1]), w.incoming[2], w.incoming[3]),
        )
        forgeries = (
            (birth_target_velocities = targets,),
            (bath_witnesses = witnesses,),
            (bath_batch_rng_before = Xoshiro(1),),
            (bath_batch_rng_before = nothing,),
            (neutral_thermal_energy = payload.neutral_thermal_energy + 1,),
        )
        for change in forgeries
            open(io -> serialize(io, merge(payload, change)), raw, "w")
            @test_throws ArgumentError load_checkpoint!(target, outgoing, raw)
            @test isequal(bath_state(target, outgoing), entry)
        end

        # A cold moving destination uses schema 2 and rejects the bath payload.
        open(io -> serialize(io, payload), raw, "w")
        cold = populations(Float64, 16)
        moving = IonizingElectrostaticPIC(
            FourierGrid((8,), (1.0,)),
            cold;
            neutral_inventory = 64.0,
            cross_section = 0.125,
            E_iz = 0.125,
            rng = Xoshiro(705),
            neutral_velocity = (-0.25, 0.125, 0.0),
        )
        @test_throws ArgumentError load_checkpoint!(moving, cold, raw)
    end
end

@testset "Maxwellian bath nested in the elastic schema" begin
    elastic() = (nσ = 0.5, mass = 4.0, velocity = (0.0, 0.0, 0.0), rng = Xoshiro(18))
    source, incoming = continuation_source(; elastic_neutral = elastic())
    init!(source, incoming)
    step!(source, incoming, 1 / 16)
    step!(source, incoming, 1 / 16)
    packet = H._checkpoint_state(source, incoming)
    @test packet.schema_version == 4 && packet.ionization.schema_version == 19
    mktempdir() do dir
        raw = joinpath(dir, "elastic_bath.chk")
        save_checkpoint(raw, source, incoming)
        target, outgoing = continuation_source(705; elastic_neutral = elastic())
        @test load_checkpoint!(target, outgoing, raw) === target
        restored = electrostatic_diagnostics(target, outgoing)
        original = electrostatic_diagnostics(source, incoming)
        for key in (:nextid, :last_ionization, :total_ionization, :neutral_elastic, :neutral_bath)
            @test isequal(getproperty(restored, key), getproperty(original, key))
        end
        @test same_particles(outgoing, incoming)
        step!(source, incoming, 1 / 32)
        step!(target, outgoing, 1 / 32)
        @test same_particles(outgoing, incoming)
        @test rand(copy(target.rng), UInt64, 8) == rand(copy(source.rng), UInt64, 8)
        @test isequal(
            electrostatic_diagnostics(target, outgoing).neutral_bath,
            electrostatic_diagnostics(source, incoming).neutral_bath,
        )
    end
end
end # module
