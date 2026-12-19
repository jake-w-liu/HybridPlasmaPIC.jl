module TestAntennaHybrid
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function fixture(
    ::Type{T},
    amplitude;
    mixed = true,
    guide = zero(T),
    mass = 1,
    model = HybridModel(EvolvingElectrons(T(5 / 3))),
    options...,
) where {T}
    g = FourierGrid((4,), (T(2π),))
    ions = ParticleSet{1,T}(4; m = T(mass))
    load_lattice!(ions, (zero(T),), g.L, g.n)
    set_density_weight!(ions, one(T), g)
    shape = mixed ? T[-1, 1, 1, -1] : T[0, 1, 0, -1]
    profile = (zeros(T, 4), T(amplitude) .* shape, zeros(T, 4))
    st = AntennaHybridStepper(g, model, profile; options...)
    fill!(st.inner.fields.B[1], guide)
    return st, ions, profile
end

state(st, ions) = deepcopy(H._checkpoint_state(st, ions))

@testset "Accounted antenna production split" begin
    for T in (Float32, Float64)
        h = T(1 / 64)
        st, ions, profile = fixture(T, 1 / 8)
        # Changing caller storage cannot alter the bound spatial profile.
        fill!(profile[2], zero(T))
        init!(st, ions)
        @test step!(st, ions, h; NB = 2) === st
        expected = -h * T(1 / 8) .* T[1, 1, -1, -1]
        @test st.inner.fields.B[3] == expected
        @test all(a -> all(iszero, a), ions.v)
        @test any(!iszero, st.inner.fields.E[1])
        work = antenna_work(st)
        @test work.last == Q(st.inner.g.dx[1]) * sum(x -> Q(x)^2, expected) / 2
        @test work.last == work.total == -work.reservoir_change
        @test (work.time, work.steps) == (h, 1)

        absorber, rest, _ = fixture(T, 1 / 8; mixed = false)
        final = h * T(1 / 8) .* T[1, 0, -1, 0]
        absorber.inner.fields.B[3] .= 2 .* final
        init!(absorber, rest)
        step!(absorber, rest, h)
        @test absorber.inner.fields.B[3] == final
        extracted = antenna_work(absorber)
        @test extracted.last == -3 * Q(absorber.inner.g.dx[1]) * Q(final[1])^2
        @test extracted.reservoir_change == -extracted.total > 0
    end
end

@testset "Exact magnetic work with overrange absolute energies" begin
    h, amplitude = 1 / 64, ldexp(1.0, -535)
    st, ions, _ = fixture(Float64, amplitude; guide = ldexp(1.0, 540))
    init!(st, ions)
    step!(st, ions, h)
    @test isinf(magnetic_energy(st.inner.fields.B, st.inner.g))
    delta = 2 * Q(st.inner.g.dx[1]) * Q(h)^2 * Q(amplitude)^2
    work = antenna_work(st)
    @test work.last == delta && work.reservoir_change == -delta
end

@testset "Antenna rollback after the source and continued use" begin
    st, ions, _ = fixture(Float64, ldexp(1.0, 600))
    init!(st, ions)
    before = state(st, ions)
    @test_throws ArgumentError step!(st, ions, 1 / 64)
    @test st._pending[].total > 0 # The source completed before the carried E failed.
    @test isequal(state(st, ions), before)
    @test iszero(antenna_work(st).total)
    step!(st, ions, ldexp(1.0, -602))
    @test antenna_work(st).steps == 1 && antenna_work(st).last > 0
end

@testset "Antenna disabled, raw and archive continuation" begin
    h = 1 / 64
    disabled, ions, _ = fixture(Float64, 0)
    init!(disabled, ions)
    reference, particles = deepcopy((disabled.inner, ions))
    step!(disabled, ions, h)
    step!(reference, particles, h)
    @test isequal(
        H._checkpoint_state(disabled.inner, ions),
        H._checkpoint_state(reference, particles),
    )
    @test iszero(antenna_work(disabled).total)
    step!(disabled.inner, ions, h)
    @test_throws ArgumentError step!(disabled, ions, h)
    @test_throws ArgumentError antenna_work(disabled)

    source, source_ions, _ = fixture(Float64, 1 / 8)
    populations = [source_ions]
    init!(source, populations)
    step!(source, populations, h)
    entry = state(source, populations)
    @test step!(source, populations, 0.0) === source
    @test isequal(state(source, populations), entry)
    mktempdir() do dir
        raw = joinpath(dir, "antenna.chk")
        archive = joinpath(dir, "antenna.run")
        save_checkpoint(raw, source, populations)
        archive_run(archive, source, populations; rng_seed = 1)
        target, _, _ = fixture(Float64, 1 / 8)
        destination = [ParticleSet{1,Float64}(1)]
        id = destination[1].x[1]
        @test load_checkpoint!(target, destination, raw) === target
        @test destination[1].x[1] === id && isequal(state(target, destination), entry)
        step!(source, populations, h / 2)
        step!(target, destination, h / 2)
        @test isequal(state(target, destination), state(source, populations))
        @test load_archive!(target, destination, archive) === target
        @test isequal(state(target, destination), entry)
        edit = merge(entry, (work = merge(entry.work, (total = entry.work.total + 1,)),))
        open(io -> serialize(io, edit), raw, "w")
        @test_throws ArgumentError load_checkpoint!(target, destination, raw)
        @test isequal(state(target, destination), entry)
    end
end

# Exact integral of a piecewise-linear profile that is zero outside its knots.
function area(profile, from, to)
    times, values = map(knots -> Q.(collect(knots)), Tuple(profile))
    function at(t)
        i = clamp(searchsortedlast(times, t), 1, length(times) - 1)
        return values[i] + (values[i+1] - values[i]) * (t - times[i]) / (times[i+1] - times[i])
    end
    ends = clamp.((from, to), first(times), last(times))
    points = sort!(unique!([ends...; filter(t -> from < t < to, times)]))
    pieces = zip(points, points[2:end])
    return sum(((a, b),) -> (b - a) * (at(a) + at(b)) / 2, pieces; init = zero(Q))
end

# The source curl is PATTERN/8 and the magnetic field starts as `initial` times PATTERN.
# Ions of mass 2^60 stay at rest and the Hall field is curl-free, so only the source
# changes the magnetic field.
const PATTERN = (1, 1, -1, -1)
const PULSE = (times = [0.0, 2.0, 6.0], gains = [0.0, 1.0, -1.0])
const RESERVOIRS = (
    isolated = (initial = 0, schema = 5, options = (reservoir = (energy = 1 // 8, polarity = 1),)),
    powered = (
        initial = 1 / 8,
        schema = 7,
        options = (reservoir = (energy = 0, polarity = 1), reservoir_power = 1 // 32),
    ),
    scheduled = (
        initial = 0,
        schema = 9,
        options = (
            reservoir = (energy = 1 // 64, polarity = 1),
            reservoir_power = (times = (0, 1, 3), powers = (0, 1 // 4, 0)),
            envelope = PULSE,
        ),
    ),
)

function heavy_fixture(::Type{T}, initial; options...) where {T}
    st, ions, _ = fixture(T, 1 / 8; mass = 2.0^60, options...)
    st.inner.fields.B[3] .= T(initial) .* PATTERN
    init!(st, ions)
    return st, ions
end

# The oracle solves the implicit midpoint equations b' = -s*a/8, a' = s*<C, B> as a linear
# system. A prototype in both precisions stayed within 9 eps of it over these 16 steps.
@testset "Reservoir exchange solves the midpoint equations, $name $T" for T in (Float32, Float64),
    name in keys(RESERVOIRS)

    (; initial, options) = RESERVOIRS[name]
    st, ions = heavy_fixture(T, initial; options...)
    start, power = Q(options.reservoir.energy), get(options, :reservoir_power, nothing)
    dx = st.inner.g.dx[1]
    curl, weight, h = 1 / 8, 4 * Float64(dx), 1 // 2
    b, stored, polarity, supplied = Float64(initial), Float64(start), 1, zero(Q)
    for count = 1:16
        step!(st, ions, T(h))
        from, to = (count - 1) * h, count * h
        supply = power isa NamedTuple ? area(power, from, to) : power === nothing ? 0 : power * h
        s = Float64(haskey(options, :envelope) ? area(options.envelope, from, to) : h)
        supplied += supply
        stored += Float64(supply)
        a = polarity * sqrt(2 * stored)
        next, amplitude = [1 s*curl/2; -s*weight*curl/2 1] \
                          [b - s * curl * a / 2, a + s * weight * curl * b / 2]
        stored -= weight * (next^2 - b^2) / 2
        b, polarity = next, amplitude < 0 ? -1 : 1

        B, work = st.inner.fields.B[3], antenna_work(st)
        @test maximum(abs, B .- b .* PATTERN) <= 64eps(T)
        @test abs(work.reservoir_energy - stored) <= 64eps(T)
        @test work.reservoir_polarity == polarity
        @test work.total == Q(dx) * (sum(x -> Q(x)^2, B) - 4 * Q(initial)^2) / 2
        @test work.reservoir_energy == start + supplied - work.total
        @test work.reservoir_change == supplied - work.total
        if power !== nothing
            @test work.last_reservoir_supply == supply
            @test work.cumulative_reservoir_supply == supplied
        end
    end
    # The isolated source passes through zero amplitude and reverses.
    @test polarity == (name === :isolated ? -1 : 1)
end

@testset "An enveloped drive applies its signed area $T" for T in (Float32, Float64)
    st, ions = heavy_fixture(T, 0; envelope = PULSE)
    for count = 1:14
        step!(st, ions, T(1 / 2))
        @test antenna_work(st).last_envelope_integral == area(PULSE, (count - 1) // 2, count // 2)
        expected = -Float64(area(PULSE, 0 // 1, count // 2)) / 8
        @test maximum(abs, st.inner.fields.B[3] .- expected .* PATTERN) <= 8eps(T)
    end
end

# The exact exchange moves the unit field outward by 3/4 of an eps. The nearest field would
# spend 5/4 of the stored energy, so the update rounds toward zero and spends none.
@testset "A nearly empty reservoir never overspends $T" for T in (Float32, Float64)
    weight = T(2π)
    energy = T(4 / 5) * weight * eps(T)
    st, ions = heavy_fixture(T, -1; reservoir = (; energy, polarity = 1))
    step!(st, ions, T(3 / 4) * sqrt(2 * energy) / (weight / 8))
    work = antenna_work(st)
    @test work.bounded_rounding && iszero(work.last)
    @test st.inner.fields.B[3] == -collect(PATTERN)
    @test work.reservoir_energy == Q(energy) && work.reservoir_polarity == 1
    @test Float64(work.last_rounding_work) ≈ -15 / 16 * Float64(energy) rtol = 1e-2
end

@testset "A failed step supplies no reservoir energy" begin
    power = big(2)^1100
    reservoir = (energy = 0, polarity = 1)
    st, ions, _ = fixture(Float64, 1 / 8; reservoir, reservoir_power = power)
    init!(st, ions)
    before = state(st, ions)
    @test_throws ArgumentError step!(st, ions, 1 / 64)
    @test st._pending[].total > 0 # The exchange completed before the carried E failed.
    @test isequal(state(st, ions), before)
    @test iszero(antenna_work(st).cumulative_reservoir_supply)
    step!(st, ions, 2.0^-600)
    work = antenna_work(st)
    @test work.cumulative_reservoir_supply == big(2)^500 && work.total > 0
    @test_throws ArgumentError fixture(Float64, 1 / 8; reservoir_power = 1)
end

@testset "Timed sources replay from checkpoint and archive, $name" for (name, schema, options) in (
    ((name, case.schema, case.options) for (name, case) in pairs(RESERVOIRS))...,
    (:enveloped, 2, (; envelope = PULSE)),
    (
        :transport,
        10,
        (;
            RESERVOIRS.scheduled.options...,
            model = HybridModel(TransportElectrons(5 / 3); η = 1 / 64),
        ),
    ),
)
    h = 1 / 4
    source, ions = heavy_fixture(Float64, 1 / 16; options...)
    foreach(_ -> step!(source, ions, h), 1:3)
    entry = state(source, ions)
    @test entry.schema_version == schema
    mktempdir() do dir
        raw, archive = joinpath(dir, "timed.chk"), joinpath(dir, "timed.run")
        save_checkpoint(raw, source, ions)
        archive_run(archive, source, ions; rng_seed = 1)
        step!(source, ions, h)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            target, destination = heavy_fixture(Float64, 0; options...)
            load!(target, destination, path)
            @test isequal(state(target, destination), entry)
            step!(target, destination, h)
            @test isequal(state(target, destination), state(source, ions))
            @test isequal(antenna_work(target), antenna_work(source))
        end
        constant, others = heavy_fixture(Float64, 0)
        @test_throws ArgumentError load_checkpoint!(constant, others, raw)
    end
end
end # module
