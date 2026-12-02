module TestAntennaHybrid
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function fixture(::Type{T}, amplitude; mixed = true, guide = zero(T)) where {T}
    g = FourierGrid((4,), (T(2π),))
    ions = ParticleSet{1,T}(4)
    load_lattice!(ions, (zero(T),), g.L, g.n)
    set_density_weight!(ions, one(T), g)
    shape = mixed ? T[-1, 1, 1, -1] : T[0, 1, 0, -1]
    profile = (zeros(T, 4), T(amplitude) .* shape, zeros(T, 4))
    model = HybridModel(EvolvingElectrons(T(5 / 3)))
    st = AntennaHybridStepper(g, model, profile)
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
end # module
