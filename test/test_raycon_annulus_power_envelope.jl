module RayconAnnulusPowerEnvelopeTests
using Test
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The coupled annulus fixture of test_toroidal_annulus_hybrid.jl, with an
# optional RF source built from the owned mesh.
function fixture(::Type{T}, source = mesh -> nothing) where {T}
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = T)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    species = [
        ParticleSet{3,T}(count; q = 1, m = 1),
        ParticleSet{3,T}(count; q = 2, m = 3),
        ParticleSet{3,T}(0; q = 3, m = 5),
    ]
    for (index, p) in enumerate(species[1:2])
        load_toroidal_annulus_cold!(
            p,
            mesh;
            number_density = T(index == 1 ? 3 / 4 : 1 / 4),
            velocity = (T(1 / 64), -T(1 / 128), T(1 / 32)),
        )
        p.id .= UInt64.(index * count .+ (1:count))
        p.tag .= UInt32(index)
    end
    beta = toroidal_annulus_vacuum_flux(mesh; strength = T(1 / 2))
    pressure = zeros(T, mesh.n)
    for I in CartesianIndices(pressure)
        u, v = mesh.op.coordinates[2][I[2]], mesh.op.coordinates[3][I[3]]
        beta[3][I] *= one(T) + cospi(T(2) * u) / T(16)
        pressure[I] = T(1 / 8) * (one(T) + sinpi(T(2) * u) / T(8) + cospi(T(2) * v) / T(8))
    end
    st = ToroidalAnnulusHybridPIC(
        mesh,
        species;
        beta0 = beta,
        pe0 = pressure,
        pressure_reservoir = (T(1 / 4), T(1 / 32)),
        rf_heating = source(mesh),
    )
    return mesh, st, species
end

# Radially and poloidally varying exact power density. Every power, including
# the part reported outside the annulus, is multiplied by `scale`.
function heat(mesh, ::Type{T}; scale = one(Q), envelope = nothing) where {T}
    density = Q[Q(i + j, 64) * scale for i = 1:mesh.n[1], j = 1:mesh.n[2]]
    annulus =
        mesh.n[3] * sum(
            density[I] * H._tah_volume(mesh, CartesianIndex(I[1], I[2], 1)) for
            I in CartesianIndices(density)
        )
    return H._AnnulusRFHeat{T}(
        H._tah_rf_geometry(mesh),
        density,
        1,
        annulus + Q(1, 128) * scale,
        annulus,
        H._tah_rf_envelope(envelope, T),
        nothing,
    )
end

function advance!(st, species, h, steps)
    for _ = 1:steps
        step!(st, species, h)
    end
    return st
end

same_state(a, sa, b, sb) =
    isequal((a.time, a.step, a.last_dt), (b.time, b.step, b.last_dt)) &&
    isequal(a.beta, b.beta) &&
    isequal(a.fields, b.fields) &&
    all(isequal((p.x, p.v), (q.x, q.v)) for (p, q) in zip(sa, sb))

# Closed-form exposure and gain of the knots (0, 3h/2, 5h/2) with gains
# (0, 2, 1/2): g = 4t/(3h) on the first segment, g = 2 - 3s/(2h) with
# s = t - 3h/2 on the second, and zero after the last knot.
function closed_exposure(t::Q, h::Q)
    t <= 0 && return zero(Q)
    t <= 3h / 2 && return 2t^2 / (3h)
    s = min(t, 5h / 2) - 3h / 2
    return 3h / 2 + 2s - 3s^2 / (4h)
end

function closed_gain(t::Q, h::Q)
    t <= 3h / 2 && return 4t / (3h)
    t <= 5h / 2 && return 2 - 3(t - 3h / 2) / (2h)
    return zero(Q)
end

function analytic_envelope(h::T) where {T}
    return (times = (zero(T), 3h / 2, 5h / 2), gains = (zero(T), T(2), T(1) / 2))
end

@testset "Raycon annulus power envelope admission" begin
    T = Float64
    @test H._tah_rf_envelope(nothing, T) === nothing
    @test_throws ArgumentError H._tah_rf_envelope((times = (0, 1), gains = (1, -1)), T)
    @test_throws ArgumentError H._tah_rf_envelope((times = (1, 0), gains = (1, 1)), T)
    @test_throws ArgumentError H._tah_rf_envelope((times = (0,), gains = (1,)), T)
    @test_throws ArgumentError H._tah_rf_envelope((times = (-1, 1), gains = (1, 1)), T)
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = T)
    good = heat(mesh, T; envelope = (times = (0, 1), gains = (1, 3)))
    @test good.envelope.prefix == Q[0, 2]
    bound = H._tah_rf_bind(mesh, good)
    @test bound isa H._AnnulusRFHeat{T} && bound.envelope.prefix == Q[0, 2]
    @test bound.envelope.times !== good.envelope.times
    # Bound envelopes must re-derive their prefix and keep nonnegative gains.
    rebuilt(times, gains, prefix) = H._AnnulusRFHeat{T}(
        good.geometry,
        good.density,
        good.electron_species,
        good.electron_power,
        good.annulus_power,
        H._AntennaLinearEnvelope(times, gains, prefix),
        good.exposure_limit,
    )
    @test_throws ArgumentError H._tah_rf_bind(mesh, rebuilt(Q[0, 1], Q[1, 3], Q[0, 1]))
    @test_throws ArgumentError H._tah_rf_bind(mesh, rebuilt(Q[0, 1], Q[1, -1], Q[0, 0]))
end

@testset "Raycon annulus power envelope reductions" begin
    # Advance two F fixtures by `steps` steps of h and require bitwise-equal states.
    function twins(F, h, x_source, y_source, steps)
        _, x, sx = fixture(F, x_source)
        _, y, sy = fixture(F, y_source)
        init!(x, sx)
        init!(y, sy)
        advance!(x, sx, h, steps)
        advance!(y, sy, h, steps)
        @test same_state(x, sx, y, sy)
        @test y.stage_defect == x.stage_defect
        return x, y, toroidal_annulus_diagnostics(x, sx), toroidal_annulus_diagnostics(y, sy)
    end
    scheduled(F, envelope; scale = one(Q)) = mesh -> heat(mesh, F; scale, envelope)
    T = Float64
    h = T(1) / 1024

    # Zero gain is bitwise the unheated evolution and its raw ledger.
    _, _, plain, silent =
        twins(T, h, mesh -> nothing, scheduled(T, (times = (0, 1), gains = (0, 0))), 2)
    d = silent.rf_heating
    @test iszero(d.cumulative_work) && iszero(d.last_work)
    @test iszero(d.cumulative_exposure) && iszero(d.power_gain)
    @test d.cumulative_stage_defect == plain.cumulative_stage_defect

    # Unit gain over an exact dyadic clock is the unscheduled source.
    unit_gain = scheduled(T, (times = (0, 1), gains = (1, 1)))
    constant, unit, da, db = twins(T, h, scheduled(T, nothing), unit_gain, 2)
    @test unit.rf_opening == h && iszero(constant.rf_opening)
    a, b = da.rf_heating, db.rf_heating
    @test b.cumulative_work == a.cumulative_work == 2 * Q(h) * a.annulus_power
    @test b.last_work == a.last_work
    @test b.cumulative_stage_defect == a.cumulative_stage_defect
    @test b.cumulative_outside_energy == a.cumulative_outside_energy
    @test b.power_gain == 1 && b.cumulative_exposure == 2 * Q(h)

    # A knot-crossing step equals an unscheduled source scaled by the
    # closed-form mean gain: knots (0, h/2, 2h), gains (1, 2, 0) give
    # (3h/4 + 5h/6)/h = 19/12 over [0, h], and g(h) = 4/3.
    mean = Q(19, 12)
    envelope = (times = (zero(T), h / 2, 2h), gains = (one(T), T(2), zero(T)))
    _, _, da, db = twins(T, h, scheduled(T, nothing; scale = mean), scheduled(T, envelope), 1)
    a, b = da.rf_heating, db.rf_heating
    @test b.cumulative_work == a.cumulative_work
    @test b.cumulative_stage_defect == a.cumulative_stage_defect
    @test b.cumulative_exposure == mean * Q(h)
    @test b.power_gain == Q(4, 3)

    # Applied power after a nonzero opening: knots (0, h, 2h) with gains
    # (1, 2, 1) give the same closed-form mean 3/2 over [0, h] and
    # [h, 2h], so two scheduled steps equal two steps of an unscheduled
    # source scaled by 3/2, and g(2h) = 1 at the closed last knot. The
    # dyadic h and knots are exact in Float32, so this twin also runs the
    # Float32 envelope conversion and clock-rounding bound.
    ramp = Q(3, 2)
    @testset "tent twin $F" for F in (Float32, Float64)
        hF = F(1) / 1024
        envelope = (times = (zero(F), hF, 2hF), gains = (one(F), F(2), one(F)))
        scaled, tent, da, db =
            twins(F, hF, scheduled(F, nothing; scale = ramp), scheduled(F, envelope), 2)
        @test tent.rf_opening == hF
        @test tent.last_report.stage_defect == scaled.last_report.stage_defect
        a, b = da.rf_heating, db.rf_heating
        @test b.cumulative_work == a.cumulative_work
        @test b.last_work == a.last_work
        @test b.cumulative_stage_defect == a.cumulative_stage_defect
        @test b.last_exposure == ramp * Q(hF)
        @test b.cumulative_exposure == 2 * ramp * Q(hF)
        @test b.power_gain == 1
    end
end

@testset "Raycon annulus power envelope analytic transfer" begin
    T = Float64
    h = T(1) / 1024
    exact = Q(h)
    _, st, species = fixture(T, mesh -> heat(mesh, T; envelope = analytic_envelope(h)))
    init!(st, species)
    d = toroidal_annulus_diagnostics(st, species)
    @test iszero(d.rf_heating.cumulative_work) && iszero(d.rf_heating.power_gain)
    power = d.rf_heating.annulus_power
    outside = d.rf_heating.outside_power
    @test outside == Q(1, 128)
    for k = 1:4
        step!(st, species, h)
        d = toroidal_annulus_diagnostics(st, species)
        rf = d.rf_heating
        exposure = closed_exposure(k * exact, exact)
        previous = closed_exposure((k - 1) * exact, exact)
        @test st.rf_opening == (k - 1) * h
        @test rf.cumulative_exposure == exposure
        @test rf.last_exposure == exposure - previous
        @test rf.cumulative_work == power * exposure
        @test rf.last_work == power * (exposure - previous)
        @test rf.cumulative_outside_energy == outside * exposure
        @test rf.power_gain == closed_gain(k * exact, exact)
        @test iszero(d.accounting_defect)
    end
    # The exposure is constant after the last knot at 5h/2.
    @test closed_exposure(4exact, exact) == 11exact / 4
    @test iszero(toroidal_annulus_diagnostics(st, species).rf_heating.last_work)
end

@testset "Raycon annulus power envelope restart and rejection" begin
    T = Float64
    h = T(1) / 1024
    source = mesh -> heat(mesh, T; envelope = analytic_envelope(h))
    _, st, species = fixture(T, source)
    init!(st, species)
    advance!(st, species, h, 2)
    saved = H._checkpoint_state(st, species)
    _, plain, plain_species = fixture(T, mesh -> heat(mesh, T))
    init!(plain, plain_species)
    unscheduled = H._checkpoint_state(plain, plain_species)
    @test !haskey(unscheduled, :rf_opening)
    @test saved.schema == unscheduled.schema + 56 == 58
    @test saved.rf_opening == h
    mktempdir() do directory
        raw, archive = joinpath(directory, "envelope.bin"), joinpath(directory, "envelope.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        advance!(st, species, h, 2)
        future = H._checkpoint_state(st, species)
        for format in (:raw, :archive)
            _, restored, populations = fixture(T, source)
            init!(restored, populations)
            result =
                format === :raw ? load_checkpoint!(restored, populations, raw) :
                load_archive!(restored, populations, archive)
            @test result === restored
            @test isequal(H._checkpoint_state(restored, populations), saved)
            advance!(restored, populations, h, 2)
            @test isequal(H._checkpoint_state(restored, populations), future)
        end
        other_envelope = (times = analytic_envelope(h).times, gains = (zero(T), T(2), one(T)))
        _, other, other_species = fixture(T, mesh -> heat(mesh, T; envelope = other_envelope))
        init!(other, other_species)
        untouched = H._checkpoint_state(other, other_species)
        @test_throws ArgumentError load_checkpoint!(other, other_species, raw)
        @test isequal(H._checkpoint_state(other, other_species), untouched)
        # A wrong opening time and a wrong opening precision both reject.
        for forged in (future.time, Float32(future.rf_opening))
            @test_throws ArgumentError H._restore_checkpoint_state!(
                st,
                species,
                merge(future, (rf_opening = forged,)),
            )
            @test isequal(H._checkpoint_state(st, species), future)
        end
    end
    # A rejected step leaves the RF opening and work diagnostics unchanged.
    before = H._checkpoint_state(st, species)
    rf = toroidal_annulus_diagnostics(st, species).rf_heating
    opening = st.rf_opening
    frequency = maximum(st.last_endpoint.nu)
    @test frequency > 0
    @test_throws ArgumentError step!(st, species, T(4 / frequency))
    @test isequal(H._checkpoint_state(st, species), before)
    @test st.rf_opening === opening
    @test isequal(toroidal_annulus_diagnostics(st, species).rf_heating, rf)
end
end
