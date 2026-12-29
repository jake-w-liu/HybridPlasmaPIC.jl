# Power that rays lose inside an annulus, and its arrival at the electrons and ions there.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/schedule_damage.jl")
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

annulus(; shape...) =
    ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64, shape...)
const MESH = annulus()
const PROBLEM = H.Raycon.cmod_parameters()
const UNITS = PlasmaUnits(1e20, 1.0, PROBLEM.cnst.mp, PROBLEM.cnst.e, 4e-7 * pi, PROBLEM.cnst.c)

# One ray with the places (R, Z) and the energy that each species has taken before each place.
function path(places, dep; sigma = float.(0:(length(places)-1)), status = :end_of_span)
    y = reduce(hcat, [[place..., 0.0, 0.0] for place in places])
    return (; sigma, y, dep, status)
end
trace(paths...) = (rays = [(; p.status) for p in paths], amplitude = collect(paths))
# The first segment has its middle at r = 0.35 in the outer midplane. The second one lies outside.
const PLACES = [(2.3, 0.0), (2.4, 0.0), (2.9, 0.0)]
const TAKEN = [0.0 0.1 0.15; 0.0 0.2 0.3; 0.0 0.05 0.05]
const ORDINARY = trace(path(PLACES, TAKEN), (; status = :parent_absorbed))

electrons(mesh, traced = ORDINARY; electron_species = 1, electron_power = 3, options...) =
    raycon_annulus_heating(mesh, PROBLEM, traced; electron_species, electron_power, options...)
function ions(mesh, traced = ORDINARY; options...)
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4, deposition_scale = 1)
    return raycon_annulus_ion_heating(mesh, UNITS, PROBLEM, traced; receiver..., options...)
end
# One launch with two receivers.
const RECEIVERS = ((ray_species = 2,), (ray_species = 3,))

@testset "Cumulative deposits share a finite loss across scales" begin
    # exp(710) and both sums overflow Float64. The first sum fits the
    # physical loss, while the second exceeds it by more than 7%.
    function recorded(a)
        base = path(PLACES[1:2], [0.0 a; 0.0 a; 0.0 0.0])
        rays = [(; base.sigma, base.y, base.status, parent = 0)]
        return (; rays, amplitude = [(; base..., lnP = [710.0, 0.0])], conversions = [])
    end
    @test 2big(1.0e308) < exp(big(710)) - 1 < 2big(1.2e308)
    for deposition in (:midpoint, :resolved)
        @test electrons(MESH, recorded(1.0e308); deposition).annulus_power == 3
        @test_throws "segment tube power loss" electrons(MESH, recorded(1.2e308); deposition)
    end
    # The old half unit belongs entirely to the first species and
    # cannot hide absorption in the second after conversion.
    for first in (0.0, 0.5, 1.0e200)
        wave(a) = (; dep = [first first; 0.0 a], lnP = log.([2.0e-20, 1.0e-20]))
        @test H._tah_ray_dose_limit(wave(0.99e-20), 1, 2) === nothing
        @test_throws "segment tube power loss" H._tah_ray_dose_limit(wave(1.01e-20), 1, 2)
    end
end
const JOINT = (receivers = RECEIVERS, launch_power = Q(1 // 4), calibration = 1)
joint(traced) = H._tah_joint_ion_ray_maps(MESH, PROBLEM, traced, JOINT)

@testset "Earlier unobserved losses cannot heat a later chord" begin
    # Half a unit is lost on the first chord, entirely inside the mesh.
    # The final chord lies outside. Shifting 7/16 there still passes a
    # cumulative launch test, even when that chord loses no power.
    function pulse(column, tail = 0.0)
        dose = zeros(3, 4)
        dose[:, column:end] .= [1 / 16, 1 / 8, 1 / 4]
        base = path([PLACES; (2.93, 0.0)], dose)
        rays = [(; base.sigma, base.y, base.status, parent = 0)]
        lnP = [0.0, -log(2), -log(2), -log(2) - tail]
        return (; rays, amplitude = [(; base..., lnP)], conversions = [])
    end
    for deposition in (:midpoint, :resolved)
        @test electrons(MESH, pulse(2); deposition).annulus_power == 3
        @test ions(MESH, pulse(2); deposition).annulus_power == 1 // 32
        for prepare in (
                t -> electrons(MESH, t; deposition),
                t -> ions(MESH, t; deposition),
                t -> H._tah_joint_ion_ray_maps(MESH, PROBLEM, t, JOINT, deposition),
            ),
            tail in (0.0, 0.04)

            @test_throws "segment tube power loss" prepare(pulse(4, tail))
        end
    end
    # The cumulative bookkeeping subtracts near-unit totals. At a change
    # of species the entire subtraction error can go to the new channel.
    x, y = -36.5, -37.5
    first = H.Raycon._book_deposition!([-expm1(x), 0.0, x], zeros(3), 1:2, 0.0)
    loss = exp(x) * -expm1(y - x)
    second = H.Raycon._book_deposition!([first[1], loss, y], first, 1:2, 0.0)
    @test second[2] > loss
    for launch in (0.0, -0.827, -41.0, 709.5)
        dep = hcat(zeros(2), first[1:2], second[1:2]) .* exp(launch)
        dep[1, :] .+= 0.5
        wave = (; lnP = launch .+ [0.0, x, y], dep)
        @test H._tah_ray_dose_limit(wave, 1, 3) === nothing
    end
    # The same slight excess is inadmissible if the earlier total is
    # actually missing. A large unobserved loss cannot pay for this chord.
    absent = (; lnP = [0.0, x, y], dep = [0.0 0.0 second[2]])
    @test_throws "segment tube power loss" H._tah_ray_dose_limit(absent, 1, 3)
    # A launch too weak to supply even one represented tick cannot
    # leave a nonzero cumulative deposit in any channel.
    dark = (; lnP = [-800.0, -801.0], dep = [0.0 nextfloat(0.0)])
    @test_throws "segment tube power loss" H._tah_ray_dose_limit(dark, 1, 2)
end

@testset "Weak launches cannot spend the tolerance as heat" begin
    unit = nextfloat(0.0)
    @test exp(-745.0) == unit
    function weak(lnP, taken)
        base = path(PLACES, [0.0 taken taken; 0.0 0.0 0.0; 0.0 0.0 0.0])
        return (; base..., lnP)
    end
    zero_loss = weak(fill(-745.0, 3), unit)
    overspent = weak([-745.0, -800.0, -800.0], 32unit)
    spent = weak([-745.0, -800.0, -800.0], unit)
    for wave in (zero_loss, overspent, spent)
        rays = [(; wave.sigma, wave.y, wave.status, parent = 0)]
        t = (; rays, amplitude = [wave], conversions = [])
        for deposition in (:midpoint, :resolved)
            for prepare in (
                t -> electrons(MESH, t; deposition),
                t -> ions(MESH, t; deposition),
                t -> H._tah_joint_ion_ray_maps(MESH, PROBLEM, t, JOINT, deposition),
            )
                if wave === spent
                    @test prepare(t) !== nothing
                else
                    @test_throws "segment tube power loss" prepare(t)
                end
            end
        end
    end
    @test H._tah_ray_unlogged_remainder(spent, 1, 3, -745.0) < -745
    @test_throws "inherited split power" H._tah_ray_unlogged_remainder(overspent, 1, 3, -745.0)
    # The first chord loses a hundred ticks but omits the dose. A
    # later chord cannot deposit those ticks without any further loss.
    moved = (; lnP = [-739.0, -741.0, -741.0], dep = [0.0 0.0 8unit])
    @test_throws "segment tube power loss" H._tah_ray_dose_limit(moved, 1, 3)
    # One spacing of a preceding balance can exceed a new launch.
    previous = (; lnP = [-80.0, -81.0], dep = [1.0 nextfloat(1.0)])
    @test_throws "segment tube power loss" H._tah_ray_dose_limit(previous, 1, 2)
    @test_throws "inherited split power" H._tah_ray_unlogged_remainder(previous, 1, 2, -80.0)
end

@testset "Each species takes its part of the launch" begin
    source = electrons(MESH)
    @test source.annulus_power == 3 * Q(0.1) / Q(0.15)
    heating = ions(MESH)
    power = heating.node_power
    @test heating.annulus_power == Q(0.2) / 4 == 3 * sum(power)
    @test heating.outside_power == (Q(0.3) - Q(0.2)) / 4
    powers, shares = joint(ORDINARY)
    @test powers[1] == power && 3 * sum(powers[2]) == Q(0.05) / 4
    @test shares.receivers == [(heating.annulus_power, heating.outside_power), (Q(0.05) / 4, 0)]
    @test shares.other == Q(0.15) / 4
    @test shares.unallocated == (1 - Q(0.3) - Q(0.05) - Q(0.15)) / 4
end

@testset "The nodes around a segment share its power, $name" for (name, shape) in (
    ("circular", (;)),
    ("elongated", (; elongation = 1.5)),
    ("shifted", (; elongation = 1.5, Z0 = 1 / 8, vertical_shift = 1 / 16, radial_shift = 1 / 32)),
    ("triangular", (; radial_shift = 1 / 32, triangularity = 1 / 8)),
)
    # Linear weights reproduce the coordinates of the middle of the segment.
    mesh, (xi, turn) = annulus(; shape...), (0.1, 0.3)
    R, _, Z = to_cartesian(mesh, (xi, turn, 0.0))
    power = ions(mesh, trace(path([(R, Z), (R, Z)], [0 0.1; 0 0.2; 0 0]))).node_power
    @test 3 * sum(power) == Q(0.2) / 4
    middle = [sum(power .* node) for node in (0:2, (0:4)')] ./ sum(power) .* mesh.dx[1:2]
    @test Float64.(middle) ≈ [xi, turn] atol = 1e-14
end

@testset "The plasma takes the power of the rays" begin
    # The plasma rests in equilibrium, so its kinetic energy is the work on the ions.
    h, rate = 1 / 1024, Q(1 // 1024)
    function prepare(; source...)
        p = ParticleSet{3,Float64}(2^3 * 2 * 5 * 3; q = 1, m = 2)
        load_toroidal_annulus_cold!(p, MESH; number_density = 1, particles_per_cell = (2, 2, 2))
        beta0 = toroidal_annulus_vacuum_flux(MESH; strength = 1.0)
        plasma = (; beta0, pe0 = fill(1 / 8, MESH.n), pressure_reservoir = (1 / 8, 1 / 8))
        return init!(ToroidalAnnulusHybridPIC(MESH, [p]; plasma..., source...), [p])
    end
    function heated(; source...)
        st = prepare(; source...)
        p = only(st.owners)
        step!(st, [p], h)
        return p, toroidal_annulus_diagnostics(st, [p])
    end
    source, heating = electrons(MESH), ions(MESH)
    _, d = heated(; rf_heating = source)
    @test d.rf_heating.cumulative_work == rate * source.annulus_power
    p, d = heated(; ion_rf_heating = heating)
    mapped, receipt = rate * heating.annulus_power, d.ion_rf_heating
    @test iszero(receipt.total_pending) && receipt.cumulative_work.ideal == mapped
    @test receipt.cumulative_partition.mapped_absorption == mapped
    energy = sum(i -> p.weight[i] * sum(v -> v[i]^2, p.v), eachindex(p.weight))
    @test energy ≈ Float64(mapped) rtol = 1e-10
    # Equilibrium velocities near 1e-14 times the mass 15 bound the momentum.
    @test maximum(v -> abs(sum(p.weight .* v)), p.v) <= 1e-12

    # Neither launch can heat a zero pulse. A damaged interior integral can
    # still change the first step while leaving the final integral intact.
    envelope = (times = (0, h, 2h), gains = (0, 0, 0))
    rf_heating = electrons(MESH; power_envelope = envelope, deposition = :resolved)
    ion_rf_heating = ions(MESH; power_envelope = envelope)
    fresh() = prepare(; rf_heating, ion_rf_heating)
    st = fresh()
    check_schedule_damage(
        (st,),
        () -> step!(st, st.owners, h),
        () -> toroidal_annulus_diagnostics(st),
        SCHEDULE_ERROR => (st.rf_heating.envelope.prefix, 2, rate),
        SCHEDULE_ERROR => (st.ion_rf_heating.envelope.prefix, 2, rate),
        SCHEDULE_ERROR => (st.rf_heating.envelope.prefix, 3, rate);
        idle = () -> step!(st, st.owners, 0),
    )
    clean = fresh()
    for sim in (st, clean)
        step!(sim, sim.owners, h)
    end
    @test isempty(differences(saved_state(st), saved_state(clean)))
end

@testset "Ray and mesh errors in the radial heat moments, $T" for T in (Float32, Float64)
    # Along the outer midplane the normalized radius x = 4r - 1 runs from
    # zero to one. Half the launch goes to each species. The electron power
    # per unit x is constant and the ion power is proportional to x.
    # Hold one resolution fixed while doubling the other.
    for (cells, segments) in ((4, 32), (8, 32), (16, 32), (8, 8), (8, 16))
        mesh = ToroidalAnnulusGrid(
            (cells + 1, 5, 3);
            R0 = 2,
            r_inner = 1 / 4,
            r_outer = 1 / 2,
            elongation = 3 / 2,
            T,
        )
        sigma = collect(0:segments) ./ segments
        places = [(2.25 + t / 4, 0.0) for t in sigma]
        dep = [sigma'; (sigma .^ 2)'; zeros(1, length(sigma))] ./ 2
        rays = trace(path(places, dep; sigma))
        source = electrons(mesh, rays; electron_power = 1)
        ionsource = ions(mesh, rays; ion_power = 1)
        @test source.annulus_power == 1 && ionsource.annulus_power == 1 // 2
        @test all(iszero, source.density[:, 2:end])
        @test all(iszero, ionsource.node_power[:, 2:end])

        # Integrate the density independently. At the midplane the Jacobian
        # is (2pi)^2 kappa r R. Wall nodes have half the radial width.
        x = Q.(0:cells) ./ cells
        electron = map(x) do t
            r = (1 + t) / 4
            J = Q(T(2pi))^2 * (3 // 2) * r * (2 + r)
            width = Q(1) / (4cells) / (t in (0, 1) ? 2 : 1)
            3 * J * width * Q(T(1 / 5)) * Q(T(1 / 3))
        end
        electron .*= source.density[:, 1]
        ion = 2 * 3 .* ionsource.node_power[:, 1]
        @test sum(electron) == sum(ion) == 1
        # Midpoint quadrature integrates the piecewise linear interpolant
        # of x² exactly on aligned subintervals. Its integral is the
        # trapezoidal rule for x². For ions CIC integrates x exactly and
        # midpoint placement instead gives the midpoint rule for 2x².
        @test sum(x .^ 2 .* electron) == 1 // 3 + 1 // (6cells^2)
        @test sum(x .* ion) == 2 // 3 - 1 // (6segments^2)
    end
end

@testset "Resolved chords integrate both sides of the hole" begin
    history = [0.0 0.5; 0.0 0.25; 0.0 0.125]
    line(a, b) = trace(path([a, b], history))
    function delivered(a, b)
        heat = ions(MESH, line(a, b); deposition = :resolved)
        @test 3sum(heat.node_power) == heat.annulus_power
        @test heat.annulus_power + heat.outside_power == 1 // 16
        return 48 .* heat.node_power
    end
    a, b = (1.0, 0.0), (3.0, 0.0)
    power = delivered(a, b)
    @test power == delivered(b, a)
    @test vec(sum(power; dims = 2)) == [1 // 16, 1 // 8, 1 // 16]
    @test sum(power[:, 1]) == 1 // 8
    @test iszero(ions(MESH, line(a, b)).annulus_power)
    @test electrons(MESH, line(a, b); deposition = :resolved).annulus_power == 3 // 4
    # The two transits each occupy just 2^-104 of the flight. Rounding
    # crossings to a fixed 96 bits would silently merge adjacent rings.
    far = ToroidalAnnulusGrid((3, 5, 3); R0 = 2.0^60, r_inner = 0.25, r_outer = 0.25 + 2.0^-44)
    long = line((2.0^59, 0.0), (3 * 2.0^59, 0.0))
    @test 16 * ions(far, long; deposition = :resolved).annulus_power == Q(2.0^-103)
    @test iszero(sum(delivered((2.5, -0.5), (2.5, 0.5))))
    @test sum(delivered((2.25, -0.25), (2.25, 0.25))) == 1
    @test delivered((2.5, 0.0), (2.5, 0.0))[end, 1] == 1
    seam = delivered((2.375, -0.125), (2.375, 0.125))
    @test sum(seam) == 1 && sum(seam[:, 2]) > 0
    @test sum(seam[:, 2]) ≈ sum(seam[:, end]) atol = 1e-14
    # A duplicate conversion time has a new position and an independent
    # absorption rate. The jump itself carries no energy.
    places = [(2.25, 0.0), (2.5, 0.0), (2.75, 0.0), b]
    taken = history[:, 2] * [0.0 0.5 0.5 0.625]
    rays = trace(path(places, taken; sigma = [0.0, 1.0, 1.0, 2.0]))
    converted = ions(MESH, rays; deposition = :resolved)
    @test 96 .* converted.node_power[:, 1] == [1 // 4, 1 // 2, 1 // 4]
    @test converted.outside_power == 1 // 128
    @test_throws "deposition must be" electrons(MESH; deposition = :other)
    @test_throws "unshifted" ions(annulus(; radial_shift = 1 / 8); deposition = :resolved)
end

@testset "Resolved absorption in $T" for T in (Float32, Float64)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 2,
        r_inner = 1 / 4,
        r_outer = 1 / 2,
        elongation = 3 / 2,
        T,
    )
    for sigma in ([0.0, 0.5, 1.0], [0.0, 0.25, 1.0])
        # Integrate the hat functions against 2x on [0,1]. The second
        # sampling spans the middle ring inside one accepted chord.
        places = [(2.25 + t / 4, 0.0) for t in sigma]
        dep = [sigma'; (sigma .^ 2)'; sigma'] ./ 4
        rays = trace(path(places, dep; sigma))
        heat = ions(mesh, rays; deposition = :resolved)
        power = 48 .* heat.node_power
        expected = [1 // 12, 1 // 2, 5 // 12]
        @test sum(power) == 1
        @test power[:, 1] ≈ expected atol = 8eps(T)
        sigma[2] == 0.5 && @test power[:, 1] == expected
        maps, ledger = H._tah_joint_ion_ray_maps(mesh, PROBLEM, rays, JOINT, :resolved)
        @test maps[1] == heat.node_power
        @test 48 .* maps[2][:, 1] ≈ [1 // 4, 1 // 2, 1 // 4] atol = 8eps(T)
        @test ledger.receivers == [(1 // 16, 0), (1 // 16, 0)]
    end
end

@testset "Check both sampling grids of a supplied trace" begin
    history = path(PLACES, TAKEN)
    ray = (; status = :end_of_span, sigma = [0.0, 2.0], y = history.y[:, [1, 3]])
    wave = (;
        history...,
        phase = zeros(3),
        W = zeros(3, 3),
        lnE2 = [0.0, -1.0, -Inf],
        lnP = [0.0, -1.0, -Inf],
    )
    data = (rays = [ray], amplitude = [wave])
    @test electrons(MESH, data).annulus_power == electrons(MESH).annulus_power
    @test ions(MESH, data).node_power == ions(MESH).node_power
    # Standalone geometric and amplitude integrations have no parent
    # or conversion list. Each must describe the same initial-value problem.
    displaced = deepcopy(data)
    only(displaced.amplitude).y[1, 1] += 1
    short = deepcopy(data)
    only(short.amplitude).sigma[end] = 1.5
    rising = deepcopy(data)
    only(rising.amplitude).lnP[2] = 0.25
    # A repeated parameter starts a new segment. The remaining power
    # is below eps() of the launch but still appreciable after the split.
    idx = [1, 2, 2, 3]
    split = (;
        wave...,
        sigma = wave.sigma[idx],
        y = wave.y[:, idx],
        dep = wave.dep[:, idx],
        phase = wave.phase[idx],
        W = wave.W[:, idx],
        lnE2 = wave.lnE2[idx],
        lnP = [0.0, -39.0, -40.0, -41.0],
    )
    active = (rays = [ray], amplitude = [split])
    stopped = (rays = [ray], amplitude = [(; split..., status = :absorbed)])
    function unlogged(n)
        stub = (;
            sigma = split.sigma[1:n],
            y = split.y[:, 1:n],
            dep = split.dep[:, 1:n],
            status = :absorbed,
        )
        return (rays = [ray], amplitude = [stub])
    end
    for prepare in (t -> electrons(MESH, t), t -> ions(MESH, t), joint)
        @test prepare(active) !== nothing
        @test_throws "amplitude launch" prepare(displaced)
        @test_throws "amplitude span" prepare(short)
        @test_throws "tube power increased" prepare(rising)
        @test_throws "absorbed branch" prepare(stopped)
        @test prepare(unlogged(4)) !== nothing
        @test_throws "absorbed branch" prepare(unlogged(3))
    end
    for key in (:sigma, :y, :phase, :W, :lnE2, :lnP)
        damaged = deepcopy(data)
        geometry = key in (:sigma, :y)
        sample = only(geometry ? damaged.rays : damaged.amplitude)
        getproperty(sample, key)[1] = NaN
        message = geometry ? "invalid Raycon geometric samples" : "invalid Raycon amplitude samples"
        @test_throws message electrons(MESH, damaged)
        @test_throws message ions(MESH, damaged)
        @test_throws message joint(damaged)
    end
end

@testset "A supplied split keeps the transmitted ray and its own absorption" begin
    # With cold ions the transmitted branch still has power to deposit.
    problem = H.Raycon.cmod_parameters(; model = :cld3x3)
    problem.t0 .= (1.1, 0.0, 0.0)
    di = inertial_length(UNITS)
    shape = (R0 = 0.67 / di, r_inner = 0.04 / di, r_outer = 0.14 / di)
    mesh = ToroidalAnnulusGrid((3, 5, 3); shape..., T = Float64)
    data = H.Raycon.trace_rays(
        UNITS,
        problem;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        amplitude = true,
        sigma_span = 0.02,
        max_conversions = 1,
    )
    @test length(data.rays) == 2 && only(data.conversions).ray == 1
    @test data.amplitude[2].dep[1, end] > 0
    # Removing both histories passes a check of their lengths alone.
    lost = (; data..., rays = data.rays[1:1], amplitude = data.amplitude[1:1])
    reversed = (; data..., amplitude = reverse(data.amplitude))
    orphan = deepcopy(data)
    orphan.rays[2] = (; orphan.rays[2]..., parent = 2)
    displaced = deepcopy(data)
    displaced.rays[2].y[1, 1] += 1
    displaced.amplitude[2].y[1, 1] += 1
    changed = deepcopy(data)
    incident = first(changed.rays)
    event = searchsortedfirst(incident.sigma, only(changed.conversions).sigma)
    incident.y[1, event] += 1
    # Keep a complete geometric child and the matching launch, but lose
    # every later amplitude sample. Every array still has the right shape.
    short = deepcopy(data)
    child = short.amplitude[2]
    short.amplitude[2] = (;
        child...,
        sigma = child.sigma[1:1],
        y = child.y[:, 1:1],
        W = child.W[:, 1:1],
        lnE2 = child.lnE2[1:1],
        lnP = child.lnP[1:1],
        phase = child.phase[1:1],
        dep = child.dep[:, 1:1],
        inkspace = [false],
        nmaslov = 0,
    )
    # Removing the same tail from the geometry makes its endpoint
    # match the child amplitude but loses its whole dose.
    both = deepcopy(short)
    geometric = both.rays[2]
    both.rays[2] = (; geometric..., sigma = geometric.sigma[1:1], y = geometric.y[:, 1:1])
    false_stop = deepcopy(short)
    false_stop.amplitude[2] = (; false_stop.amplitude[2]..., status = :absorbed)
    # Removing the optional power history cannot turn the launch sample
    # into a completed absorption and silently discard the child's dose.
    root, stub = false_stop.amplitude
    partial_stop = (; stub.sigma, stub.y, stub.dep, stub.status)
    unlogged_stop = (; false_stop..., amplitude = Any[root, partial_stop])
    active = deepcopy(data)
    active.amplitude[2] = (; active.amplitude[2]..., status = :absorbed)
    rising = deepcopy(data)
    rising.amplitude[2].lnP[end] = nextfloat(first(child.lnP))
    # Losing the event as well leaves the parent's restart in the history.
    erased = (; lost..., conversions = empty(data.conversions))
    stronger = deepcopy(data)
    stronger.amplitude[2].lnP[1] += 1
    extinguished = deepcopy(data)
    parent = first(extinguished.amplitude)
    split = searchsortedfirst(parent.sigma, only(data.conversions).sigma)
    parent.lnP[split:end] .= -Inf
    parent.dep[:, split:end] .= parent.dep[:, split]
    # A child may report only its deposited history. The parent's
    # converted power must still match the incident wave at the split.
    outgoing = data.amplitude[2]
    deposit = (; outgoing.sigma, outgoing.y, outgoing.dep, outgoing.status)
    partial = (; data..., amplitude = Any[first(data.amplitude), deposit])
    # Omitting the child power cannot let a zero incident wave heat the plasma.
    revived = (; data..., amplitude = Any[parent, deposit])
    dark = deepcopy(revived)
    fill!(dark.amplitude[2].dep, 0)
    boosted = deepcopy(partial)
    restart = searchsortedlast(first(data.amplitude).sigma, only(data.conversions).sigma)
    first(boosted.amplitude).lnP[restart] += 2
    # Alter the conversion and the corresponding powers together. The local
    # checks of each segment and the solver's success flags still agree.
    function changed_split(; eta2, tau, beta, converted = nothing, transmitted = nothing)
        e = only(data.conversions)
        c = e.conversion
        cv = H.Raycon.RayconConversion(
            c.saddle,
            c.incoming,
            something(converted, c.converted),
            something(transmitted, c.transmitted),
            eta2,
            tau,
            beta,
            c.eta2_estimate,
            c.converged,
            c.hyperbola_ok,
            c.transmitted_ok,
            c.gdalf,
            c.gdlam,
        )
        result = deepcopy(data)
        result.conversions[1] = (; e..., conversion = cv)
        incoming = result.amplitude[1].lnP[restart-1]
        result.amplitude[1].lnP[restart] = incoming + log(abs2(beta))
        result.amplitude[2].lnP[1] = incoming - 2π * eta2
        return result
    end
    c = only(data.conversions).conversion
    # Match each edited point in the transport and conversion record.
    # The converted launch must still coincide with the incident point.
    # The transmitted branch has to cross the saddle.
    shifted = Base.setindex(c.converted, first(c.converted) + 10, 1)
    moved = changed_split(; c.eta2, c.tau, c.beta, converted = shifted)
    first(moved.amplitude).y[:, restart] .= shifted
    duplicate = deepcopy(data)
    row = searchsortedlast(first(data.rays).sigma, only(data.conversions).sigma)
    @test row > event
    first(duplicate.rays).y[1, row] += 10
    same_side = changed_split(; c.eta2, c.tau, c.beta, transmitted = c.incoming)
    same_side.rays[2].y[:, 1] .= c.incoming
    same_side.amplitude[2].y[:, 1] .= c.incoming
    # A deposition-only child can transmit at most the power it
    # received. Use the same coefficients at a second split.
    function descendant(extra)
        a, b = data.rays
        first_split = only(data.conversions)
        t = (first_split.sigma + last(b.sigma)) / 2
        sigma = [first_split.sigma, t, t, last(b.sigma)]
        y = hcat(collect(c.transmitted), collect(c.incoming), collect(c.converted), b.y[:, end])
        mid = (; b..., sigma, y)
        wave = (; sigma, y, dep = zeros(3, 4), status = :end_of_span)
        later(x) = t .+ (x .- first_split.sigma) ./ 2
        grandchild = (; b..., parent = 2, sigma = later(b.sigma))
        launch = first(outgoing.lnP) - 2π * c.eta2 + extra
        last_wave = (;
            sigma = later(outgoing.sigma),
            outgoing.y,
            dep = zero(outgoing.dep),
            lnP = fill(launch, length(outgoing.sigma)),
            outgoing.status,
        )
        return (
            rays = [a, mid, grandchild],
            conversions = [first_split, (; first_split..., ray = 2, sigma = t)],
            amplitude = Any[first(data.amplitude), wave, last_wave],
        )
    end
    doubled = changed_split(; c.eta2, c.tau, beta = 2c.beta)
    negative = changed_split(; eta2 = -c.eta2, c.tau, c.beta)
    nonfinite = changed_split(; c.eta2, tau = NaN, c.beta)
    # tau underflows for both cases. Only the second has an infinite
    # log decrement with no power samples on either side.
    function prescribed(eta2)
        r = changed_split(; eta2, tau = 0.0, beta = 1.0 + 0.0im)
        a = first(r.amplitude)
        return (; r..., amplitude = Any[(; a.sigma, a.y, a.dep, a.status), deposit])
    end
    # An absorbed parent still supplied every earlier split.
    late = deepcopy(data)
    late.amplitude[1] = (; late.amplitude[1]..., status = :absorbed)
    late.amplitude[2] = (;
        sigma = Float64[],
        y = zeros(4, 0),
        W = zeros(3, 0),
        lnE2 = Float64[],
        lnP = Float64[],
        phase = Float64[],
        dep = zeros(3, 0),
        inkspace = Bool[],
        nmaslov = 0,
        status = :parent_absorbed,
    )
    source(t) = raycon_annulus_heating(mesh, problem, t; electron_species = 1, electron_power = 1)
    target = (ion_species = 2, population = 1, ion_power = 1, deposition_scale = 1)
    receiver(t) = raycon_annulus_ion_heating(mesh, UNITS, problem, t; target...)
    pair(t) = H._tah_joint_ion_ray_maps(mesh, problem, t, JOINT)
    independent(t) = (; t.rays, t.amplitude)
    without_geometry(t, missing) = (
        rays = Any[j in missing ? (; r.status, r.parent) : r for (j, r) in enumerate(t.rays)],
        amplitude = t.amplitude,
    )
    too_strong = deepcopy(data)
    too_strong.amplitude[2].lnP[1] = first(data.amplitude).lnP[restart-1] + log(3.0)
    premature = deepcopy(data)
    premature.rays[2].sigma[1] = premature.amplitude[2].sigma[1] = -1e-5
    # Retain the split and log powers, but let a child deposit more
    # energy than its entire launch. The incident branch is unaffected.
    overdrawn = deepcopy(data)
    overdrawn.amplitude[2].dep[1, end] += 2exp(first(outgoing.lnP))
    # Even without a child log, each channel can look admissible while
    # their combined deposit exceeds the known transmitted power.
    available = exp(first(outgoing.lnP))
    empty_log = deepcopy(partial)
    fill!(empty_log.amplitude[2].dep, 0)
    empty_log.amplitude[2].dep[1:2, end] .= 5available / 8
    # Spend half the transmitted power before a second conversion.
    # The earlier dose remains in the converted branch's ledger.
    function remaining(post, next)
        r = descendant(log(next))
        d = r.amplitude[2].dep
        d[1, 2:4] .= available / 2
        d[1, 4] += post * available * abs2(c.beta)
        return r
    end
    unlogged = remaining(1 / 2, 1 / 2)
    leaf = last(unlogged.amplitude)
    unlogged.amplitude[3] = (; leaf.sigma, leaf.y, leaf.dep, leaf.status)
    leaf.dep[1, end] = available * c.tau^2 * 3 / 4
    @test 0 < source(data).annulus_power < 1
    for prepare in (source, receiver, pair)
        @test_throws "segment tube power loss" prepare(overdrawn)
        @test_throws "inherited split power" prepare(empty_log)
        @test prepare(independent(empty_log)) !== nothing
        @test prepare(remaining(1 / 2, 1 / 2)) !== nothing
        @test_throws "inherited split power" prepare(remaining(3 / 4, 1 / 2))
        @test_throws "split power" prepare(remaining(1 / 2, 3 / 4))
        @test_throws "inherited split power" prepare(unlogged)
        @test prepare(data) !== nothing
        @test_throws "one transmitted ray per conversion" prepare(lost)
        @test_throws "amplitude launch" prepare(reversed)
        @test_throws "parent index" prepare(orphan)
        @test_throws "transmitted ray differs" prepare(displaced)
        @test_throws "incident ray differs" prepare(changed)
        @test_throws "incident point" prepare(moved)
        @test_throws "incident point" prepare(duplicate)
        @test_throws "before its saddle" prepare(same_side)
        @test_throws "amplitude span" prepare(short)
        @test_throws "end of span" prepare(both)
        @test_throws "end of span" prepare(independent(both))
        for missing in ((1,), (2,), (1, 2))
            @test prepare(without_geometry(data, missing)) !== nothing
            @test_throws "end of span" prepare(without_geometry(both, missing))
        end
        @test_throws "absorbed branch" prepare(false_stop)
        @test_throws "absorbed branch" prepare(unlogged_stop)
        @test_throws "absorbed branch" prepare(independent(unlogged_stop))
        @test_throws "absorbed branch" prepare(active)
        @test_throws "tube power increased" prepare(rising)
        @test_throws "unmatched amplitude restart" prepare(erased)
        @test_throws "split power" prepare(stronger)
        @test_throws "split power" prepare(extinguished)
        @test prepare(dark) !== nothing
        @test_throws "split power" prepare(revived)
        @test prepare(prescribed(300.0)) !== nothing
        @test_throws "split power" prepare(prescribed(floatmax(Float64)))
        @test prepare(partial) !== nothing
        @test prepare(descendant(0.0)) !== nothing
        @test prepare(descendant(-1.0)) !== nothing
        @test_throws "split power" prepare(descendant(log(3.0)))
        @test prepare(independent(data)) !== nothing
        @test prepare(independent(descendant(0.0))) !== nothing
        @test_throws "split power" prepare(independent(too_strong))
        @test_throws "split power" prepare(independent(descendant(log(4.0))))
        @test_throws "born before its parent" prepare(independent(premature))
        @test_throws "split power" prepare(boosted)
        @test_throws "split power" prepare(doubled)
        @test_throws "split power" prepare(negative)
        @test_throws "split power" prepare(nonfinite)
        @test_throws "before parent absorption" prepare(late)
    end
end

@testset "Each sample respects the power lost since the last conversion" begin
    function sample(logpower, amount)
        dep = [0.0 1.0 1.0+amount; 0.0 2.0 2.0+amount]
        wave = (; lnP = [logpower, logpower, logpower], dep)
        H._tah_ray_dose_limit(wave, 2, 3)
    end
    @test sample(0.0, 0.0) === nothing
    @test_throws "segment tube power loss" sample(0.0, 1 / 1024)
    @test_throws "segment tube power loss" sample(710.0, 1e305)
    # Two finite channels can straddle an unrepresentable launch.
    function bounded(launch, dose)
        wave = (; dep = [0.0 dose; 0.0 dose])
        return H._tah_ray_unlogged_remainder(wave, 1, 2, launch)
    end
    @test bounded(710.0, 1e308) < 710
    @test_throws "inherited split power" bounded(710.0, 1.2e308)
    @test_throws "inherited split power" bounded(-800.0, nextfloat(0.0))
end

@testset "The incident and converted waves meet at the same parameter" begin
    record = H._tah_rf_ray_record(PROBLEM)
    problem = H._tah_rf_ray_problem((; record..., freq = 62e6, kphi = 0.0))
    problem.t0[1] = 10.0
    di = inertial_length(UNITS)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.005 / di,
        r_outer = 0.18 / di,
        T = Float64,
    )
    # The short first segment finishes in wavevector space. Rounding
    # the final interval and then adding it used to miss the conversion
    # by one spacing below and above, respectively.
    for s in (0.48983856024558947, 0.4898407602455894)
        data = H.Raycon.trace_rays(
            UNITS,
            problem;
            s,
            theta = 0.0,
            kr = -31.5di,
            kz = 0.0,
            m = 0.5,
            W0 = di^2 .* [5000.0 0.0; 0.0 5000.0],
            amplitude = true,
            sigma_span = 0.016,
            max_conversions = 1,
        )
        split = only(data.conversions).sigma
        parent = first(data.amplitude)
        @test issorted(parent.sigma) && count(==(split), parent.sigma) == 2
        k = searchsortedlast(parent.sigma, split)
        @test parent.inkspace[k-1] && !parent.inkspace[k]
        @test parent.dep[:, k-1] == parent.dep[:, k]
        absorbed = sum(a -> Q(a.dep[2, end]), data.amplitude)
        @test 0.23 < absorbed < 0.25
        @test sum(a -> exp(last(a.lnP)) + sum(a.dep[:, end]), data.amplitude) ≈ 1 atol = 1e-12
        for deposition in (:midpoint, :resolved)
            heat = raycon_annulus_ion_heating(
                mesh,
                UNITS,
                problem,
                data;
                ion_species = 2,
                population = 1,
                ion_power = 1 / 4,
                deposition_scale = 1,
                deposition,
            )
            @test heat.annulus_power + heat.outside_power == absorbed / 4
            @test 3 * sum(heat.node_power) == heat.annulus_power > 0
            @test raycon_annulus_heating(
                mesh,
                problem,
                data;
                electron_species = 1,
                electron_power = 1,
                deposition,
            ).annulus_power > 0
        end
    end
end

@testset "An extinct tube can neither recover nor deposit more energy" begin
    wave = path(PLACES, TAKEN)
    held = copy(TAKEN)
    held[:, end] .= held[:, 2]
    zero_tail = (; wave..., lnP = [0.0, -Inf, -Inf], dep = held)
    recovering = (; zero_tail..., lnP = [0.0, -Inf, 0.0])
    # A parent index alone identifies a child launched after extinction.
    root = (; wave.sigma, wave.y, wave.status, parent = 0)
    child = (; wave.y, wave.status, sigma = [1.5, 1.75, 2.0], parent = 1)
    pair(dep) = (rays = [root, child], amplitude = Any[zero_tail, (; child..., dep)])
    for prepare in (t -> electrons(MESH, t), t -> ions(MESH, t), joint)
        @test prepare(trace(zero_tail)) !== nothing
        @test prepare(pair(zero(TAKEN))) !== nothing
        @test_throws "split power" prepare(pair(TAKEN))
        @test_throws "zero-power Raycon wave" prepare(trace(recovering))
        @test_throws "zero-power Raycon wave" prepare(trace((; zero_tail..., dep = TAKEN)))
    end
end

@testset "A supplied trace must be complete even on an unheated branch" begin
    history = path(PLACES, TAKEN)
    ray = (; status = :end_of_span, history.sigma, history.y)
    child = (; ray..., parent = 1)
    root = (; history..., status = :absorbed)
    unpowered = (; status = :parent_absorbed)
    pair(r, w) = (rays = [ray, r], amplitude = [w, unpowered])
    missing = pair((; child..., status = :max_steps), root)
    backwards = copy(TAKEN)
    backwards[3, end] = 0.0
    stopped = (; child..., sigma = child.sigma[end:end], y = child.y[:, end:end])
    descendant(r) = (
        rays = Any[ray, (; child.status, child.parent), (; r..., parent = 2)],
        amplitude = Any[root, unpowered, unpowered],
    )
    for prepare in (t -> electrons(MESH, t), t -> ions(MESH, t), joint)
        @test prepare(pair(stopped, root)) !== nothing
        @test prepare(pair((; child.status, child.parent), root)) !== nothing
        @test_throws "before parent absorption" prepare(pair(child, root))
        @test prepare(descendant(stopped)) !== nothing
        @test_throws "before parent absorption" prepare(descendant(child))
        late = (; child..., sigma = history.sigma .+ 3)
        @test_throws "outside its parent span" prepare(pair(late, root))
        wave = (; history..., sigma = late.sigma)
        born_late = (rays = [ray, late], amplitude = [root, wave])
        @test_throws "after parent absorption" prepare(born_late)
        bare = [(; ray.status), (; child.status, child.parent)]
        @test_throws "after parent absorption" prepare((; born_late..., rays = bare))
        # A completed parent with finite power cannot supply a new
        # conversion beyond its span, even without the event list.
        ended = (rays = [ray, late], amplitude = [history, wave])
        @test_throws "after its parent ended" prepare(ended)
        @test_throws "after its parent ended" prepare((; ended..., rays = bare))
        early = (; history..., sigma = history.sigma ./ 2 .+ 0.5)
        # The amplitude can exit the plasma before the geometric ray.
        exited = (; history..., status = :left_domain, sigma = history.sigma ./ 8)
        edge = (rays = [ray, (; child..., sigma = early.sigma)], amplitude = [exited, early])
        @test_throws "after its parent ended" prepare(edge)
        @test_throws "end of span" prepare((rays = bare, amplitude = [root, early]))
        complete = (; early..., sigma = [0.5, 1.25, 2.0])
        @test prepare((rays = bare, amplitude = [root, complete])) !== nothing
        @test_throws "complete geometric ray" prepare(missing)
        @test_throws "parent that was not absorbed" prepare(pair(child, history))
        @test_throws "representation flags" prepare(trace((; history..., inkspace = [false])))
        @test_throws "representation flags" prepare(trace((; history..., inkspace = fill(NaN, 3))))
        @test_throws "Maslov switch count" prepare(trace((; history..., nmaslov = -1)))
        for (flags, count) in (([false, true, true], 0), ([false, false, false], 1))
            bad = (; history..., inkspace = flags, nmaslov = count)
            @test_throws "Maslov switch count" prepare(trace(bad))
        end
        empty_child = (; unpowered..., nmaslov = 1)
        impossible = (rays = [ray, child], amplitude = [root, empty_child])
        @test_throws "Maslov switch count" prepare(impossible)
        # A conversion resets the representation without another step.
        indices = [1, 2, 2, 3]
        split = (;
            history...,
            sigma = history.sigma[indices],
            y = history.y[:, indices],
            dep = history.dep[:, indices],
            inkspace = [false, true, false, false],
            nmaslov = 1,
        )
        @test prepare(trace(split)) !== nothing
        wrong_reset = (; split..., inkspace = [false, true, true, true])
        @test_throws "representation flags" prepare(trace(wrong_reset))
        @test_throws "Maslov switch count" prepare(trace((; split..., nmaslov = 2)))
    end
    damaged = trace((; history..., dep = backwards))
    @test_throws "every species" electrons(MESH, damaged)
    @test_throws "every species" ions(MESH, damaged)
end

@testset "Refused traces and options" begin
    absent = trace(path(PLACES, zero(TAKEN)))
    along(dep; places = PLACES, options...) = trace(path(places, dep; options...))
    falling, early = [0 0.2 0.1; 0 0 0; 0 0 0], [0.1 0.2 0.3; 0 0 0; 0 0 0]
    instant = (; sigma = [0.0, 0.0, 1.0])
    inverse = [(-0.1, 0.0), (2.4, 0.0), (2.9, 0.0)]
    hidden = trace(path(PLACES, TAKEN), path(PLACES, TAKEN; status = :parent_absorbed))
    root = trace((; status = :parent_absorbed))
    source(traced; options...) = () -> electrons(MESH, traced; options...)
    receiver(traced = ORDINARY; options...) = () -> ions(MESH, traced; options...)
    check_inputs(
        "with amplitude transport" => source((; rays = [])),
        "one amplitude trajectory per ray" => source((rays = [], amplitude = [])),
        "complete ray and amplitude result" => source(along(TAKEN; status = :max_steps)),
        "launch ray cannot have an absorbed parent" => receiver(root),
        "absorbed parent must have no history" => source(hidden),
        "absorbed parent must have no history" => receiver(hidden),
        "absorbed parent must have no history" => () -> joint(hidden),
        "invalid Raycon trajectory" => source(along(TAKEN .* NaN)),
        "invalid Raycon trajectory" => source(along(TAKEN[1:2, :])),
        "no positive deposited history" => source(absent),
        "invalid Raycon selected deposition" => source(along(early)),
        "ordered, nondecreasing absorption" => source(along(falling)),
        "ordered, nondecreasing absorption" => source(along(TAKEN; instant...)),
        "nonpositive major radius" => source(along(TAKEN; places = inverse)),
        "select a negative-charge channel" => source(ORDINARY; electron_species = 2),
        "electron_power must be positive" => source(ORDINARY; electron_power = 0),
        "one-based species and population" => receiver(; ion_species = 0),
        "one-based species and population" => receiver(; population = 0),
        "positive finite species charge" => receiver(; ion_species = 1),
        "exceeds the managed launch" => receiver(; deposition_scale = 4),
        "absorption must start at zero" => () -> joint(along(early)),
        "time must be ordered" => () -> joint(along(TAKEN; sigma = [0.0, 2.0, 1.0])),
        "absorption must be nondecreasing" => () -> joint(along(falling)),
        "inadmissible trajectory segment" => () -> joint(along(TAKEN; instant...)),
        "exceeds the calibrated launch" => () -> joint(along(4 .* TAKEN)),
    )
end
