# The drag between whole ion populations and one reservoir of electrons.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/drag.jl")

ions(T, m, weight, v) = drifting(T, m, weight, zeros(length(weight)), v)
exchange!(electrons, species, dt, rates) =
    electron_ion_drift_exchange!(electrons, species, dt; relaxation_rates = rates)

function budget(electrons, species)
    ion_momentum, ion_kinetic = totals(species)
    mass, u = Q(electrons.mass), Q.(electrons.velocity)
    electron_momentum, electron_bulk = mass .* u, mass * sum(abs2, u) / 2
    electron_thermal = Q(electrons.thermal_energy)
    momentum = ion_momentum .+ electron_momentum
    energy = ion_kinetic + electron_bulk + electron_thermal
    return (;
        ion_kinetic,
        ion_momentum,
        electron_bulk,
        electron_momentum,
        electron_thermal,
        momentum,
        energy,
    )
end

@testset "Four populations in $T" for T in (Float32, Float64)
    # The third population has no rate. The fourth one and one particle have no weight.
    species = [
        ions(T, 2, [1, 2, 0], [3 1 -1; 0 1 -1; 9 -8 7]),
        ions(T, 5, [1.5], [2 -1 0.5]),
        ions(T, 3, [1], [1 2 3]),
        ions(T, 1, [0], [9 9 9]),
    ]
    electrons = ElectronDriftReservoir(T(2), T.((-3, -3, 3)), T(1.5))
    old, before = deepcopy(species), budget(electrons, species)
    report = exchange!(electrons, species, 1 / 2, (2, 1, 0, 3))

    means = [big.(u) for u in ([1, 1, -1], [2, -1, 0.5], [1, 2, 3], [9, 9, 9])]
    ue, ui, heat, _ = drag([-3, -3, 3], 2, means, [6, 7.5, 3, 1], [1, 1 / 2, 0, 0])
    shifts = ui .- means
    errors = map(species, old, shifts) do ps, was, shift
        moved = stack(was.v) .+ (was.weight .> 0) .* shift'
        return maximum(abs, stack(ps.v) .- moved) / 4eps(T)
    end
    @test all(<=(1), errors)
    @test maximum(abs, electrons.velocity .- ue) <= 4eps(T)
    @test electrons.thermal_energy ≈ 1.5 + sum(heat) rtol = 4eps(T)

    after = budget(electrons, species)
    @test (report.dt, report.before, report.after) == (1 / 2, before, after)
    @test BigFloat.(report.heating_by_species) ≈ heat rtol = 1e-40
    @test report.drift_heating == sum(report.heating_by_species)
    @test report.momentum_defect == after.momentum .- before.momentum
    @test report.energy_defect == after.energy - before.energy
    @test report.energy_defect == report.kinetic_rounding + report.thermal_rounding
    gain = after.electron_thermal - before.electron_thermal
    @test report.thermal_rounding == gain - report.drift_heating
    @test abs(report.energy_defect) <= 16eps(T) * before.energy
    @test maximum(abs, report.momentum_defect) <= 64eps(T)

    still = exchange!(electrons, species, 0, (2, 1, 0, 3))
    @test still.before == still.after == after
    @test iszero(still.drift_heating)
end

@testset "Weak, stiff and complete drag" begin
    # The drift of the lightest bodies decays by exp(-500) and still has all its digits.
    least, fast = floatmin(Float64), floatmax(Float64) / 8
    species = [ions(Float64, least, [1], [fast 0 0])]
    electrons = ElectronDriftReservoir(least, (-fast, 0.0, 0.0), 0.0)
    exchange!(electrons, species, 1, [500])
    @test species[1].v[1][1] ≈ fast * exp(big(-500)) rtol = 2eps()
    @test electrons.velocity[1] == -species[1].v[1][1]

    for depth in (2.0^-70, 2.0^13)
        species = [ions(Float64, 3, [2], [1 -1 0.5])]
        electrons = ElectronDriftReservoir(2.0, (-1.0, 1.0, 0.5), 1.0)
        report = exchange!(electrons, species, depth, (1,))
        ue, ui, heat, _ = drag([-1, 1, 0.5], 2, [big.([1, -1, 0.5])], [6], [depth])
        @test collect(electrons.velocity) ≈ ue rtol = 2eps()
        @test first.(collect(species[1].v)) ≈ ui[1] rtol = 2eps()
        @test BigFloat(report.drift_heating) ≈ heat[1] rtol = 1e-30
    end
end

@testset "Refused input changes nothing" begin
    species = [ions(Float32, 2, [1, 3], [1 0 0; 2 0 0]), ions(Float32, 1, [1], [0 1 0])]
    electrons = ElectronDriftReservoir(1.0f0, (0.0f0, 1.0f0, 0.0f0), 1.0f0)
    before = contents(electrons, species)
    move(dt = 1, rates = (1, 1); on = species, by = electrons) = exchange!(by, on, dt, rates)
    broken = ElectronDriftReservoir(1.0f0, (0.0f0, 0.0f0, 0.0f0), 1.0f0)
    broken.velocity = (NaN32, 0.0f0, 0.0f0)
    check_inputs(
        "mass must be finite and positive" =>
            () -> ElectronDriftReservoir(0.0, (0.0, 0.0, 0.0), 0.0),
        "velocity must be finite" => () -> ElectronDriftReservoir(1.0, (0.0, 0.0, Inf), 0.0),
        "finite and nonnegative" => () -> ElectronDriftReservoir(1.0, (0.0, 0.0, 0.0), -1.0),
        "velocity must be finite" => () -> move(; by = broken),
        "gradual underflow" => () -> without_subnormals(move),
        "Vector-backed ion storage" => () -> move(; on = map(viewed, species)),
        "duration must be finite and nonnegative" => () -> move(-1),
        "nonzero electron drift duration" => () -> move(1e-60),
        "one rate per ion population" => () -> move(1, (1,)),
        "rates must be real" => () -> move(1, (1, 1im)),
        "rate must be finite and nonnegative" => () -> move(1, (1, NaN)),
    )
    @test isempty(differences(contents(electrons, species), before))

    # The electrons drag one fast ion past the largest number, or their heat becomes too large.
    top = floatmax(Float64)
    light = ions(Float64, floatmin(Float64), [1 / 64, 3 / 64], [top 0 0; -top/3 0 0])
    for (message, ps, electrons) in (
        ("ion velocity is outside", light, ElectronDriftReservoir(1.0, (top / 2, 0.0, 0.0), 0.0)),
        (
            "thermal energy is outside",
            ions(Float64, 1, [1], [2.0^500 0 0]),
            ElectronDriftReservoir(1.0, (0.0, 0.0, 0.0), top),
        ),
    )
        before = contents(electrons, ps)
        @test_throws message exchange!(electrons, [ps], 1, (100,))
        @test isempty(differences(contents(electrons, ps), before))
    end
end
