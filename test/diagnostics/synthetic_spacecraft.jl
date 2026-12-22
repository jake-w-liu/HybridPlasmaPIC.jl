# Virtual probes, frame changes, reflected ions and four-spacecraft timing.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC

@testset "A probe interpolates linearly between the periodic nodes and moves" begin
    g, field = FourierGrid((4,), (2.0,)), [1.0, 2.0, 4.0, 8.0]
    for (x, value) in (1 => 4, 0.75 => 3, 0.125 => 1.25, 1.75 => 4.5, -0.25 => 4.5, 2.25 => 1.5)
        @test gather_at(field, g, x) == value
    end
    probe = SyntheticProbe(1)
    @test sample!(probe, field, g, 10) == 4
    @test advance!(probe, -2, 1 / 8) == probe.x == 0.75
    @test sample!(probe, field, g, 11) == 3
    @test (probe.t, probe.val) == ([10, 11], [4, 3])
    @test SyntheticProbe(0; T = Float32).val isa Vector{Float32}
    check_inputs(
        "field length must match" => () -> gather_at(ones(3), g, 0),
        "xpos must be finite" => () -> gather_at(field, g, Inf),
        "x0 must be finite" => () -> SyntheticProbe(NaN),
        "t must be finite" => () -> sample!(probe, field, g, NaN),
        "vx must be finite" => () -> advance!(probe, Inf, 1),
        "dt must be finite" => () -> advance!(probe, 1, NaN),
        "position must remain finite" => () -> advance!(probe, floatmax(), 2),
    )
    @test (probe.x, length(probe.t)) == (0.75, 2)
end

@testset "The frame velocities remove the shock speed and the electric field" begin
    @test shock_frame(3.0, 1.0) == 2
    # The de Hoffmann-Teller velocity is u - (u.B)B/B^2, here u + 7B/9.
    u, B = (3.0, -6.0, 1.0), (1.0, 2.0, 2.0)
    @test all(isapprox.(dehoffmann_teller_velocity(u, B), u .+ 7 / 9 .* B; rtol = 4eps()))
    @test dehoffmann_teller_velocity(u, (0, 0, 0)) == (0, 0, 0)
    check_inputs(
        "u[2] must be finite" => () -> dehoffmann_teller_velocity((0.0, NaN, 0.0), B),
        "B[3] must be finite" => () -> dehoffmann_teller_velocity(u, (0.0, 0.0, Inf)),
    )
end

@testset "Reflected ions run ahead of the shock" begin
    # The front is at x = 5 and moves at speed 1 into the plasma at larger x.
    ions = ParticleSet{1,Float64}(7)
    ions.x[1] .= [4.9, 5, 6, 6, 7, 7.5, 8.5]
    ions.v[1] .= [3, 3, 0.5, 1, 2, 1.5, 9]
    ions.weight .= [1, 1, 1, 1, 3, 2, 1]
    @test classify_reflected(ions, 5, 1) == [false, false, false, false, true, true, true]
    # The flux ahead of the front counts sum(w*(v - 1)) over the ions within the window.
    @test reflected_flux_fraction(ions, 5, 1, -4; window = 2, n1 = 2) == (2 + 3) / 2 / (2 * 4)
    @test reflected_flux_fraction(ions, 5, 1, 4) ≈ (2 + 3 + 1) / 3 / 4
    @test reflected_flux_fraction(ions, 5, 1, 0) == 0
    wrong_x, wrong_v = deepcopy(ions), deepcopy(ions)
    wrong_x.x[1][2], wrong_v.v[1][2] = NaN, Inf
    check_inputs(
        "positions must contain only finite" => () -> classify_reflected(wrong_x, 5, 1),
        "velocities must contain only finite" => () -> classify_reflected(wrong_v, 5, 1),
        "x_shock must be finite" => () -> classify_reflected(ions, NaN, 1),
        "frame_Vs must be finite" => () -> classify_reflected(ions, 5, Inf),
        "x_shock must be finite" => () -> reflected_flux_fraction(ions, NaN, 1, 4),
        "Vs must be finite" => () -> reflected_flux_fraction(ions, 5, NaN, 4),
        "V1 must be finite" => () -> reflected_flux_fraction(ions, 5, 1, Inf),
        "window must be finite and positive" =>
            () -> reflected_flux_fraction(ions, 5, 1, 4; window = 0),
        "n1 must be finite and non-negative" =>
            () -> reflected_flux_fraction(ions, 5, 1, 4; n1 = -1),
    )
end

@testset "The crossing time is the first one of the linear interpolation" begin
    times = [0.0, 1.0, 3.0]
    @test crossing_time(times, [0, 1, 5], 2) == 1.5
    @test crossing_time(times, [5, 1, 9], 3) == 0.5
    @test crossing_time(times, [0, 2, 3], 2) == 1
    @test crossing_time(times, [0, 1, 2], 2) == 3
    @test isnan(crossing_time(times, [0, 1, 2], 5))
    # The product or the difference of these values leaves the range of Float64.
    @test crossing_time(times, [-1e-200, 1e-200, 0], 0) == 0.5
    @test crossing_time(times, [-1e308, 1e308, 0], 0) == 0.5
    @test isnan(crossing_time(Float64[], Float64[], 0))
    check_inputs(
        "same length" => () -> crossing_time(times, [0, 1], 0),
        "ts must contain only finite" => () -> crossing_time([0, NaN], [0, 1], 0),
        "vals must contain only finite" => () -> crossing_time([0, 1], [0, Inf], 0),
        "vals must contain real" => () -> crossing_time([0, 1], [0im, 1im], 0),
        "level must be finite" => () -> crossing_time([0, 1], [0, 1], NaN),
    )
end

@testset "Four crossing times give the normal and the speed of a plane" begin
    # The matrix of the distances has the determinant one, so the slowness has no rounding error.
    probes, slowness = ((1, 2, 3), (2, 3, 4), (2, 4, 5), (2, 4, 6)), (0.5, -0.25, 0.5)
    times = map(r -> 1 + sum(slowness .* r), probes)
    timing = four_spacecraft_timing(probes, times)
    @test timing.slowness == slowness
    @test timing.speed ≈ 4 / 3 rtol = 4eps()
    @test all(isapprox.(timing.normal, (2 / 3, -1 / 3, 2 / 3); rtol = 4eps()))
    # Probes in one plane or a plane that meets all of them at once do not fix the motion.
    flat = (probes[1:3]..., probes[1])
    for (r, t) in ((flat, times), (probes, (1.0, 1.0, 1.0, 1.0)))
        undefined = four_spacecraft_timing(r, t)
        @test isnan(undefined.speed)
        @test all(isnan, undefined.normal) && all(isnan, undefined.slowness)
    end
    lost = (probes[1:3]..., (NaN, 0.0, 0.0))
    check_inputs(
        "positions[4][1] must be finite" => () -> four_spacecraft_timing(lost, times),
        "times[1] must be finite" => () -> four_spacecraft_timing(probes, (Inf, 0.0, 0.0, 0.0)),
    )
end

@testset "Four probes in a shock record its field and time its motion" begin
    # The nodes are 2 apart along x and 1 apart along y and z. The compression starts at the
    # wall x = 0, so the field soon rises through a common level at all four probes.
    box = (; nx = 8, ny = 4, nz = 4, Lx = 14.0, Ly = 4.0, Lz = 4.0, nppc = 4)
    plasma = (; MA = 3, seed = 2, Te = 0.2, γe = 1.6, vthi = 0.25, η = 0.01, db_turb = 0.001)
    probes = ((0.0, 0.0, 0.0), (2.0, 1.0, 0.0), (1.0, 3.0, 1.0), (2.0, 2.0, 3.0))
    settings = (; box..., plasma..., probes, nsteps = 10, dt = 0.05)
    record(; options...) = four_spacecraft_traces(; settings..., options...)
    result = record()
    shock, ions = H._load_shock3d(; box..., plasma...)
    for step = 1:10
        step_shock3d!(shock, ions, 0.05; NB = 2)
        Bz = shock.B[3]
        samples = (Bz[1, 1, 1], Bz[2, 2, 1], (Bz[1, 4, 2] + Bz[2, 4, 2]) / 2, Bz[2, 3, 4])
        @test all(isapprox.(getindex.(result.traces, step), samples; rtol = 4eps()))
    end
    @test result.times ≈ 0.05:0.05:0.5
    # The default level is halfway between the initial field and the largest sample.
    halfway = (1 + maximum(maximum, result.traces)) / 2
    crossings = map(trace -> crossing_time(result.times, trace, halfway), result.traces)
    @test isequal(result.crossings, crossings)
    lowest, highest = maximum(minimum, result.traces), minimum(maximum, result.traces)
    @test lowest < highest
    crossed = record(; level = (lowest + highest) / 2)
    @test crossed.traces == result.traces
    @test sum(abs2, crossed.normal) ≈ 1
    for q = 2:4
        delay = sum(crossed.normal .* (probes[q] .- probes[1])) / crossed.speed
        @test delay ≈ crossed.crossings[q] - crossed.crossings[1] atol = 1e-12
    end
    check_inputs(
        "nsteps must be positive" => () -> record(; nsteps = 0),
        "MA must be finite and positive" => () -> record(; MA = 0),
        "probes[4][1] must be finite" =>
            () -> record(; probes = (probes[1:3]..., (Inf, 0.0, 0.0))),
        "level must be finite" => () -> record(; level = NaN, nsteps = 1),
        "field_method must be" => () -> record(; field_method = :euler),
    )
end
