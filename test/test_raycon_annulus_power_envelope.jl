module RayconAnnulusPowerEnvelopeTests
using Test
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The coupled annulus fixture of test_toroidal_annulus_hybrid.jl, with an
# optional RF source built from the owned mesh. `minor` fills the third population.
function fixture(
    ::Type{T},
    source = mesh -> nothing;
    ion_source = mesh -> nothing,
    minor = mesh -> ParticleSet{3,T}(0; q = 3, m = 5),
) where {T}
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = T)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    species =
        [ParticleSet{3,T}(count; q = 1, m = 1), ParticleSet{3,T}(count; q = 2, m = 3), minor(mesh)]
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
        ion_rf_heating = ion_source(mesh),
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

# Velocities of one site after its thermal part gains the energy `work`.
function warmed(velocities, weights, mass, work)
    m = mass .* big.(weights)
    bulk = map(v -> sum(m .* v) / sum(m), velocities)
    thermal = sum(map((v, u) -> sum(m .* (v .- u) .^ 2), velocities, bulk)) / 2
    factor = sqrt(1 + BigFloat(work) / thermal)
    return map((v, u) -> u .+ factor .* (v .- u), velocities, bulk)
end

@testset "Ion receiver heats warm and cold sites and keeps the rest $T" for T in (Float32, Float64)
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = T)
    drift = (1 / 4, -1 / 8, 1 / 2)
    # Node, offset in cells, weight and velocity of each marker.
    rows = (
        # Warm site (2, 1, 1): a tie goes to the first node and the seam wraps.
        ((2, 1, 1), (0, 0, 0), 1 / 2, (1 / 4, 0, 1 / 8)),
        ((2, 1, 1), (1 / 2, 1 / 4, 0), 1 / 4, (-1 / 2, 3 / 8, 0)),
        ((1, 1, 3), (3 / 4, 0, 3 / 4), 1, (1 / 8, -1 / 4, 1)),
        # Cold site (2, 2, 2): groups {4, 6} and {5, 7} by falling weight.
        ((2, 2, 2), (0, 0, 0), 1 / 2, drift),
        ((2, 2, 2), (1 / 8, 0, 0), 1 / 2, drift),
        ((2, 2, 2), (0, 1 / 8, 0), 1 / 4, drift),
        ((2, 2, 2), (0, 0, 1 / 8), 1 / 8, drift),
        # One marker alone at (2, 3, 3), and one beside a weightless marker at (3, 2, 1).
        ((2, 3, 3), (0, 0, 0), 1, drift),
        ((2, 2, 1), (3 / 4, 0, 0), 1, drift),
        ((2, 2, 1), (3 / 4, 0, 0), 0, (0, 0, 0)),
        # Two markers on the inner wall at (1, 1, 2).
        ((1, 1, 2), (0, 0, 0), 1, drift),
        ((1, 1, 2), (0, 0, 0), 1, (0, 0, 0)),
        # Two markers at (1, 3, 1), whose energy is too small to change a velocity.
        ((1, 3, 1), (1 / 4, 0, 0), 1, drift),
        ((1, 3, 1), (1 / 4, 0, 0), 1, (1, 1, 1)),
    )
    ions = ParticleSet{3,T}(length(rows); q = 1, m = 3)
    for (p, (node, offset, weight, velocity)) in enumerate(rows), d = 1:3
        ions.x[d][p] = mesh.op.coordinates[d][node[d]] + T(offset[d]) * mesh.dx[d]
        ions.v[d][p] = velocity[d]
        ions.weight[p] = weight
    end
    before = map(copy, ions.v)
    tiny = Q(1 // big(2)^200)
    power = Q[0 0 0; 1//4 1//2 1//8; 0 1//16 0]
    pending = zeros(Q, mesh.n)
    pending[2, 1, 1], pending[1, 1, 2], pending[1, 3, 1] = Q(1 // 32), Q(1 // 64), tiny
    opening, exposure = copy(pending), Q(1 // 8)
    available = [pending[I] + exposure * power[I[1], I[2]] for I in CartesianIndices(pending)]

    left, opened, work = H._tah_ion_rf_apply!(ions, mesh, power, pending, exposure)
    @test pending == opening && isequal(opened, before)
    released = (CartesianIndex(2, 1, 1), CartesianIndex(2, 2, 2))
    @test all(I -> left[I] == (I in released ? 0 : available[I]), CartesianIndices(left))
    @test work.ideal == sum(I -> available[I], released)
    @test all(d -> ions.v[d][8:end] == before[d][8:end], 1:3)

    hot = warmed(map(v -> v[1:3], before), ions.weight[1:3], 3, available[2, 1, 1])
    @test all(d -> ions.v[d][1:3] == T.(hot[d]), 1:3)
    # Groups of mass 9/4 and 15/8 part along the axis with relative speed sqrt(2W/mu).
    first_mass, second_mass = big(9 / 4), big(15 / 8)
    total = first_mass + second_mass
    speed = sqrt(2 * BigFloat(available[2, 2, 2]) * total / (first_mass * second_mass))
    expected = drift[3] .+ speed / total .* [second_mass, -first_mass, second_mass, -first_mass]
    @test ions.v[3][4:7] == T.(expected)
    @test all(d -> ions.v[d][4:7] == before[d][4:7], 1:2)

    # The receipt holds the represented changes, close to the ideal ones.
    masses = 3 .* Q.(ions.weight)
    change(f) = sum(masses .* (f(map(a -> Q.(a), ions.v)) .- f(map(a -> Q.(a), before))))
    @test work.stored == change(v -> sum(a -> a .^ 2, v)) / 2
    @test work.momentum == ntuple(d -> change(v -> v[d]), 3)
    @test abs(work.stored - work.ideal) <= 32 * eps(T)
    @test maximum(abs, work.momentum) <= 32 * eps(T)
end

@testset "A spent launch still heats a site that fills later" begin
    T = Float64
    h, site = 1 / 1024, (2, 2, 2)
    # One marker waits at the site. The other crosses into it toroidally in the third step.
    function pair(mesh)
        markers = ParticleSet{3,T}(2; q = 3, m = 5)
        node = ntuple(d -> mesh.op.coordinates[d][site[d]], 3)
        foreach(d -> markers.x[d] .= node[d] + mesh.dx[d] / 8, 1:3)
        edge = (markers.x[1][1], markers.x[2][1], node[3] + mesh.dx[3] / 2)
        reach = mesh.dx[3] / 1024
        chord = to_cartesian(mesh, (edge[1], edge[2], edge[3] + reach)) .- to_cartesian(mesh, edge)
        speed = 1 / 4
        markers.x[3][2] = edge[3] + 5 / 2 * h * speed * reach / hypot(chord...)
        foreach((v, c) -> v .= (0, -speed * c / hypot(chord...)), markers.v, chord)
        markers.weight .= (2.0^-10, 2.0^-9)
        markers.id .= UInt64.(1:2)
        return markers
    end
    # The launch lasts one and a half steps.
    rate, limit = Q(1 // 16), 3 * Q(h) / 2
    function source(mesh)
        power = zeros(Q, 3, 3)
        power[2, 2] = rate
        return H._TAHIonRFHeating{T}(
            H._tah_rf_geometry(mesh),
            3,
            2,
            T(3),
            T(5),
            power,
            Q(1 // 4),
            3 * rate,
            Q(1 // 64),
            Q(1),
            nothing,
            limit,
        )
    end
    function model(ion_source = source)
        _, plasma, populations = fixture(T; minor = pair, ion_source)
        init!(plasma, populations)
        return plasma, populations
    end
    report(st, species) = toroidal_annulus_diagnostics(st, species).ion_rf_heating
    function resumed(st, species)
        return mktempdir() do dir
            raw, archive = joinpath(dir, "receiver.chk"), joinpath(dir, "receiver.run")
            save_checkpoint(raw, st, species)
            archive_run(archive, st, species; rng_seed = 0)
            map(((load_checkpoint!, raw), (load_archive!, archive))) do (load!, path)
                copied = model()
                load!(copied..., path)
                copied
            end
        end
    end
    matches(copied, st, species) =
        same_state(copied..., st, species) && isequal(report(copied...), report(st, species))

    st, species = model()
    cold, others = model(mesh -> nothing)
    for k = 1:2
        step!(st, species, h)
        step!(cold, others, h)
        # A single marker cannot take heat, so the motion is that of the unheated twin.
        result = report(st, species)
        @test same_state(st, species, cold, others)
        exposure = min(k * Q(h), limit)
        expected = [exposure * rate * (i == j == 2) for i = 1:3, j = 1:3, _ = 1:3]
        @test result.pending_energy == expected
        @test iszero(result.cumulative_work.ideal)
        @test result.launch_reservoir.remaining_energy == (limit - exposure) / 4
        partition = result.cumulative_partition
        @test partition.mapped_absorption == 3 * rate * exposure
        @test partition.outside_absorption == exposure / 64
        @test partition.launched == exposure / 4
    end
    @test H._checkpoint_state(st, species).schema == H._checkpoint_state(cold, others).schema + 2688
    copies = resumed(st, species)
    @test all(copied -> matches(copied, st, species), copies)

    # No launch energy arrives in the third step, which releases the waiting share.
    foreach(run -> step!(run..., h), ((st, species), (cold, others), copies...))
    result = report(st, species)
    @test iszero(result.last_exposure)
    @test result.last_work.ideal == result.cumulative_work.ideal == rate * limit
    @test iszero(result.pending_energy[site...]) && result.total_pending == 2 * rate * limit
    ions, twin = species[3], others[3]
    @test isequal(ions.x, twin.x)
    @test all(s -> isequal(species[s].v, others[s].v), 1:2)
    hot = warmed(twin.v, twin.weight, 5, rate * limit)
    @test all(d -> ions.v[d] == T.(hot[d]), 1:3)
    @test iszero(toroidal_annulus_diagnostics(st, species).accounting_defect)
    @test all(copied -> matches(copied, st, species), copies)

    # Restart after the release replays the kick.
    later = resumed(st, species)
    foreach(run -> step!(run..., h), ((st, species), later...))
    @test iszero(report(st, species).last_work.ideal)
    @test all(copied -> matches(copied, st, species), later)
end

# One deuterium and one electron species with equal densities in the C-Mod field.
# The wave is resonant with the ions on the magnetic axis.
# The deuterium can be split into `parts` identical species of equal density, and
# other ions can be given by their masses, charges and shares of the electron density.
function feedback_case(
    parts = 1;
    T = Float64,
    masses = fill(2.0, parts),
    charges = fill(1.0, parts),
    fractions = fill(1 / parts, parts),
    shaping...,
)
    count = length(masses) + 1
    prob = H.Raycon.RayconProblem(;
        eq = H.Raycon.cmod_parameters().eq,
        amass = [1 / 1836; masses],
        acharge = [-1.0; charges],
        n0 = [1e20; 1e20 .* fractions],
        na = fill(0.9, count),
        nb = fill(1.0, count),
        t0 = fill(3.0, count),
        ta = fill(0.9, count),
        tb = fill(1.0, count),
        freq = 60e6,
        kphi = -10.0,
    )
    # The reference density is the prescribed one on the sampled surface.
    base = H.Raycon.plasma_profiles(prob, 0.4)
    units = PlasmaUnits(base.n[1], 1.0, 2prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    di = inertial_length(units)
    shape = (R0 = 0.67 / di, r_inner = 0.04 / di, r_outer = 0.14 / di, elongation = 1.6)
    mesh = ToroidalAnnulusGrid((3, 3, 3); shape..., shaping..., T)
    surface = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
    direction = (s = 0.4, theta = 0.001, kr = -31.5 * di, kz = 0.0)
    launch = (; direction..., sigma_span = 8e-3, max_conversions = 0)
    return (; prob, units, mesh, surface, launch, base)
end

@testset "Raycon feedback follows the sampled plasma profiles" begin
    (; prob, units, mesh, surface, launch, base) = feedback_case()
    feedback = (; surface..., deposition_scale = 1)
    power = (electron_species = 1, electron_power = 1 / 4)
    electrons = raycon_annulus_heating(mesh, units, prob; power..., feedback, launch...)
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4, deposition_scale = 1)
    ions = raycon_annulus_ion_heating(mesh, units, prob; receiver..., feedback = surface, launch...)

    # Linear weights reproduce the radial label, so the surface weights must give its
    # volume average over the Solovev surface. The values are from separate mpmath
    # quadrature of the enclosed volume, and their 64-point sums agree to 1e-14.
    shifted = (radial_shift = 1 / 16, vertical_shift = 1 / 8)
    for (shaping, reference) in (
        ((;), 0.0890929191921823724),
        (shifted, 0.0903292951016078349),
        ((; shifted..., triangularity = 1 / 8), 0.0911041011266728807),
    )
        shaped = feedback_case(; shaping...).mesh
        for source in (
            raycon_annulus_heating(shaped, units, prob; power..., feedback, launch...),
            raycon_annulus_ion_heating(
                shaped,
                units,
                prob;
                receiver...,
                feedback = surface,
                launch...,
            ),
        )
            average = sum(w * (5I[1] - 1) for (I, w) in only(source.projection)) / 100
            @test isapprox(Float64(average), reference; rtol = 1e-12)
        end
    end
    outside = (; surface..., flux_surfaces = (0.11,))
    @test_throws ArgumentError raycon_annulus_ion_heating(
        mesh,
        units,
        prob;
        receiver...,
        feedback = outside,
        launch...,
    )

    # Samples equal to the prescribed profiles leave no correction, so both traces
    # must repeat the prescribed sources to the integrator's tolerance of 1e-6.
    electron_trace(T) = H._tah_rf_trace_feedback(mesh, electrons, [(base.n[1], T)])
    density, shares = electron_trace(base.T[1])
    fixed = raycon_annulus_heating(mesh, units, prob; power..., launch...)
    absorbed = shares[1] + shares[2]
    @test sum(shares) == Q(1 // 4) && all(>(0), shares)
    @test isapprox(shares[1] / absorbed, fixed.annulus_power / fixed.electron_power; rtol = 1e-6)
    shape, reference = density ./ absorbed, fixed.density ./ fixed.electron_power
    @test isapprox(Float64.(shape), Float64.(reference); rtol = 1e-6)
    pressure(T) = Q(T) / ions.ray.temperature
    ion_trace(T) =
        H._tah_ion_rf_trace_feedback(mesh, ions, [(Q(1), pressure(T), pressure(base.T[1]))])
    nodes, partition = ion_trace(base.T[2])
    prescribed = raycon_annulus_ion_heating(mesh, units, prob; receiver..., launch...)
    @test sum(partition) == Q(1 // 4) && all(>(0), partition)
    @test isapprox(partition[1], prescribed.annulus_power; rtol = 1e-6)
    @test isapprox(Float64.(nodes), Float64.(prescribed.node_power); rtol = 1e-6)

    # Launch fractions lost by the tube power in a Python port with tolerance 1e-9,
    # at the prescribed temperature and with it doubled on the sampled surface.
    fraction(parts) = Float64(4 * (parts[1] + parts[2]))
    @test isapprox(fraction(shares), 0.6661846; atol = 1e-5)
    @test isapprox(fraction(last(electron_trace(2base.T[1]))), 0.9228238; atol = 1e-5)
    @test isapprox(fraction(partition), 0.3338154; atol = 1e-5)
    @test isapprox(fraction(last(ion_trace(2base.T[2]))), 0.3486897; atol = 1e-5)

    # Two identical half-density species are the same plasma, so each absorbs half of
    # the ion share and the electrons keep theirs. The absorbed power of each species
    # enters the step control, so only totals are comparable and not node maps.
    halves = feedback_case(2).prob
    pairs = (2 => 1, 3 => 2)
    live = (; surface..., ion_populations = pairs)
    options = (; receiver..., feedback = live, launch...)
    single = raycon_annulus_ion_heating(mesh, units, halves; options...)
    joint = raycon_annulus_ion_heating(
        mesh,
        units,
        halves,
        pairs;
        receiver.ion_power,
        receiver.deposition_scale,
        feedback = live,
        launch...,
    )
    row = [1 // 2, pressure(base.T[2]) / 2]
    moments = reshape(Q[pressure(base.T[1]); row; row], 5, 1)
    half_nodes, half, other = H._tah_ion_rf_trace_feedback(mesh, single, moments)
    @test sum(half) == Q(1 // 4) && half[3] > other
    share = half[1] + half[2]
    @test isapprox(2share, partition[1] + partition[2]; rtol = 1e-5)
    @test isapprox(other - share, absorbed; rtol = 1e-5)
    # Both receivers share that trace and its ledger.
    maps, ledger = H._tah_joint_ion_rf_trace(mesh, joint, moments)
    @test maps[1] == half_nodes && ledger.receivers[1] == (half[1], half[2])
    @test isapprox(Float64.(maps[2]), Float64.(maps[1]); rtol = 1e-9)
    @test sum(sum, ledger.receivers) + ledger.other + ledger.unallocated == Q(1 // 4)
end

@testset "Ions of unequal charge share one launch by their own absorption" begin
    ions = (masses = [2.0, 4.0], charges = [1.0, 2.0], fractions = [1 / 2, 1 / 4])
    (; prob, units, mesh, surface, launch, base) = feedback_case(; ions...)
    # Deuterium is the second population and helium-4 the first.
    pairs = (2 => 2, 3 => 1)
    feedback = (; surface..., ion_populations = pairs)
    source(deposition_scale) = raycon_annulus_ion_heating(
        mesh,
        units,
        prob,
        pairs;
        ion_power = 1 / 4,
        deposition_scale,
        feedback,
        launch...,
    )
    heat = source(1 / 2)
    # Relative to the prescribed profiles the sampled surface has temperatures
    # 5/4, 3/2 and 3/4 (electrons, D, He) and ion densities 5/4 and 1/2.
    unit = Q(base.T[1]) / heat.ray.temperature
    electron_pressure = 7 // 8 * 5 // 4 * unit
    row = [electron_pressure, 5 // 8, 5 // 8 * 3 // 2 * unit, 1 // 8, 1 // 8 * 3 // 4 * unit]
    moments = reshape(Q.(row), 5, 1)

    # Electron density and its logarithmic derivatives on both sides of the surface.
    # The values are mpmath derivatives of the charge-weighted sum of the ion profiles.
    problem, _ = H._tah_multi_ion_rf_trace(heat, moments)
    for (s, density, slope, curvature) in (
        (0.2, 0.92185285060604349, -1.3170715602172593, -6.3713279101270622),
        (0.55, 0.66412309766062297, -0.53628727818191244, 3.459532772050051),
    )
        profiles = H.Raycon.plasma_profiles(problem, s)
        @test isapprox(profiles.n[1], 1e20 * density; rtol = 1e-12)
        @test isapprox(profiles.dLNnds[1], slope; rtol = 1e-12)
        @test isapprox(profiles.dLNnds2[1], curvature; rtol = 1e-12)
    end

    # Launch fractions of the Python port with tolerance 1e-9. Its electrons absorb
    # 0.812 when their density ignores the ions.
    _, ledger = H._tah_joint_ion_rf_trace(mesh, heat, moments)
    fraction(power) = Float64(8 * power)
    @test isapprox(fraction(ledger.other), 0.6730101; atol = 1e-5)
    @test isapprox(fraction(sum(ledger.receivers[1])), 0.3269607; atol = 1e-5)
    @test isapprox(fraction(sum(ledger.receivers[2])), 2.927e-5; rtol = 1e-2)
    @test sum(sum, ledger.receivers) + ledger.other + ledger.unallocated == Q(1 // 4)

    function plasma(options)
        helium, deuterium = ParticleSet{3,Float64}(144; q = 2, m = 2), ParticleSet{3,Float64}(144)
        for (p, density, temperature) in ((helium, 1 / 8, 3 / 4), (deuterium, 5 / 8, 3 / 2))
            load_toroidal_annulus_cold!(
                p,
                mesh;
                number_density = density,
                particles_per_cell = (2, 2, 2),
            )
            speed = sqrt(temperature * Float64(unit) / p.m)
            foreach(v -> v .= speed .* (-1) .^ (1:144), p.v)
        end
        # No helium is left around the first toroidal node.
        half = mesh.dx[3] / 2
        helium.weight[.!(half .< helium.x[3] .< mesh.L[3] - half)] .= 0
        populations = [helium, deuterium]
        pe = Float64(electron_pressure)
        st = ToroidalAnnulusHybridPIC(
            mesh,
            populations;
            beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0),
            pe0 = fill(pe, mesh.n),
            pressure_reservoir = (pe, pe),
            options...,
        )
        init!(st, populations)
        return st, populations
    end
    report(st, species) = toroidal_annulus_diagnostics(st, species).ion_rf_heating
    h = 1 / 1024
    heated, species = plasma((; ion_rf_heating = heat))
    cold, others = plasma((;))
    step!(heated, species, h)
    step!(cold, others, h)
    result = report(heated, species)
    @test result.last_debit == Q(h) / 4
    function nearest(p, slot)
        return CartesianIndex(
            ntuple(3) do d
                distance = abs.(Q(p.x[d][slot]) .- Q.(mesh.op.coordinates[d]))
                return argmin(d == 1 ? distance : min.(distance, Q(mesh.L[d]) .- distance))
            end,
        )
    end
    # Every site of each receiver turns its own share into heat of its own markers.
    for receiver in result.receivers
        opening = others[receiver.population]
        power = receiver.gain_one_node_power
        available = [Q(h) * power[I[1], I[2]] for I in CartesianIndices(mesh.n)]
        pending, velocity = copy(available), map(copy, opening.v)
        sites = [nearest(opening, slot) for slot = 1:144]
        for site in unique(sites)
            slots = findall(slot -> sites[slot] == site && opening.weight[slot] > 0, 1:144)
            length(slots) >= 2 && available[site] > 0 || continue
            weights, before = opening.weight[slots], map(v -> v[slots], opening.v)
            after = map(v -> Float64.(v), warmed(before, weights, opening.m, available[site]))
            square(v) = sum(Q.(weights) .* sum(map(c -> Q.(c) .^ 2, v)))
            # A site keeps energy that its rounded velocities cannot show.
            square(after) > square(before) || continue
            foreach((v, c) -> v[slots] .= c, velocity, after)
            pending[site] = 0
        end
        @test isequal(species[receiver.population].x, opening.x)
        @test isequal(species[receiver.population].v, velocity)
        @test receiver.pending_energy == pending
        @test receiver.last_work.ideal == sum(available) - sum(pending) > 0
    end
    waiting = result.receivers[2].pending_energy
    @test result.receivers[2].population == 1 && sum(waiting[:, :, 1]) > 0

    # A calibration that spends more than the launch rejects the step and changes nothing.
    greedy, held = plasma((; ion_rf_heating = source(2.0)))
    untouched, copies = plasma((; ion_rf_heating = source(2.0)))
    @test_throws ArgumentError step!(greedy, held, h)
    @test same_state(greedy, held, untouched, copies)
    @test isequal(report(greedy, held), report(untouched, copies))
end

const FEEDBACK_WALLS = (
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 1 / 2),
        outer = (law = :thermal, temperature = 1 / 32, seed = 9),
    ),
)

@testset "Raycon feedback keeps its launch budget through depletion and restart $T $name" for (
    T,
    name,
    walls,
) in (
    (Float64, "without contacts", (;)),
    (Float64, "with walls", FEEDBACK_WALLS),
    (Float32, "with walls", FEEDBACK_WALLS),
)
    (; prob, units, mesh, surface, launch, base) = feedback_case(; T)
    h, rate, launched = T(1 / 1024), Q(1 // 1024), Q(1 // 4)
    # The launch holds energy for one and a half steps.
    budget = (launch_energy = 3h / 8, deposition_scale = 1)
    heated = raycon_annulus_heating(
        mesh,
        units,
        prob;
        electron_species = 1,
        electron_power = 1 / 4,
        budget.launch_energy,
        feedback = (; surface..., budget.deposition_scale),
        launch...,
    )
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4)
    driven = raycon_annulus_ion_heating(
        mesh,
        units,
        prob;
        receiver...,
        budget...,
        feedback = surface,
        launch...,
    )
    # One launch heats two identical half-density populations.
    pairs = (2 => 1, 3 => 2)
    joint = raycon_annulus_ion_heating(
        mesh,
        units,
        feedback_case(2).prob,
        pairs;
        receiver.ion_power,
        budget...,
        feedback = (; surface..., ion_populations = pairs),
        launch...,
    )
    # Two opposed beams per cell give the ions the prescribed temperature.
    pe = T(Q(base.T[1]) / driven.ray.temperature)
    function plasma(source, parts)
        populations = [ParticleSet{3,T}(144; q = 1, m = 1) for _ = 1:parts]
        loading = (number_density = 1 / parts, particles_per_cell = (2, 2, 2))
        for ions in populations
            load_toroidal_annulus_cold!(ions, mesh; loading...)
            foreach(v -> v .= sqrt(pe) .* (-1) .^ (1:144), ions.v)
            isempty(walls) && continue
            # One marker of each population reaches each wall during the first step.
            gap = T(2)^-16
            for (slot, xi, wall, far) in
                ((1, gap, zero(T), mesh.L[1]), (144, mesh.L[1] - gap, mesh.L[1], zero(T)))
                ions.x[1][slot] = xi
                angles = (ions.x[2][slot], ions.x[3][slot])
                ray = to_cartesian(mesh, (wall, angles...)) .- to_cartesian(mesh, (far, angles...))
                foreach((v, c) -> v[slot] = c / (4 * hypot(ray...)), ions.v, ray)
            end
        end
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
        options = (; beta0, pe0 = fill(pe, mesh.n), pressure_reservoir = (pe, pe), walls...)
        return ToroidalAnnulusHybridPIC(mesh, populations; options..., source...), populations
    end
    electron_samples(r) = r.opening_density_and_temperature
    ion_samples(r) = map(Tuple, r.opening_density_and_temperatures)
    joint_samples(r) = map(s -> Tuple(s.electrons), r.opening_density_and_temperatures)
    for (source, parts, samples, debit) in (
        ((rf_heating = heated,), 1, electron_samples, r -> r.last_launch_energy),
        ((ion_rf_heating = driven,), 1, ion_samples, r -> r.last_partition.launched),
        ((ion_rf_heating = joint,), 2, joint_samples, r -> r.last_debit),
    )
        st, species = plasma(source, parts)
        init!(st, species)
        report() = getproperty(toroidal_annulus_diagnostics(st, species), only(keys(source)))
        step!(st, species, h)
        first_report = report()
        @test debit(first_report) == rate * launched
        isempty(walls) ||
            @test toroidal_annulus_diagnostics(st, species).material.last_wall.count ==
                  (parts, parts)
        # Uniform electron pressure makes density times temperature the same everywhere.
        sample = only(samples(first_report))
        rtol = T === Float64 ? 1e-14 : eps(T)
        @test isapprox(sample[1] * last(sample), base.n[1] * base.T[1]; rtol)

        mktempdir() do dir
            path = joinpath(dir, "feedback.chk")
            save_checkpoint(path, st, species)
            restored, particles = plasma(source, parts)
            init!(restored, particles)
            load_checkpoint!(restored, particles, path)
            step!(st, species, h)
            step!(restored, particles, h)
            @test same_state(restored, particles, st, species)
            a = getproperty(toroidal_annulus_diagnostics(restored, particles), only(keys(source)))
            @test isequal(samples(a), samples(report())) && debit(a) == debit(report())
        end
        @test debit(report()) == rate * launched / 2
        @test iszero(report().launch_reservoir.remaining_energy)
        # An empty launch traces nothing.
        step!(st, species, h)
        @test iszero(debit(report())) && isempty(samples(report()))
    end
end
end
