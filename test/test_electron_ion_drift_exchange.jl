module ElectronIonDriftExchangeTests
using HybridPlasmaPIC, Test

const Q = Rational{BigInt}

function population(::Type{T}, mass, weights, velocities) where {T}
    ps = ParticleSet{1,T}(length(weights); m = T(mass))
    fill!(ps.x[1], zero(T))
    ps.weight .= weights
    for c = 1:3, p in eachindex(ps.weight)
        ps.v[c][p] = velocities[p][c]
    end
    return ps
end

function exact_totals(e, species)
    momentum = map(v -> Q(e.mass) * Q(v), e.velocity)
    energy = Q(e.thermal_energy) + Q(e.mass) * sum(v -> Q(v)^2, e.velocity) / 2
    for ps in species, p in eachindex(ps.weight)
        mass = Q(ps.weight[p]) * Q(ps.m)
        velocity = ntuple(c -> Q(ps.v[c][p]), 3)
        momentum = map((P, v) -> P + mass * v, momentum, velocity)
        energy += mass * sum(abs2, velocity) / 2
    end
    return (; momentum, energy)
end

@testset "Pair drag, recoil, spread, and represented heat" begin
    for T in (Float32, Float64)
        ps = population(T, 2, (1, 2, 0), ((3, 1, -1), (0, 1, -1), (9, -8, 7)))
        e = ElectronDriftReservoir(T(2), (T(-3), T(-3), T(3)), T(1.5))
        before = exact_totals(e, [ps])
        leaves, x, ids = ps.v, copy(ps.x[1]), copy(ps.id)
        report = electron_ion_drift_exchange!(e, [ps], T(0.5); relaxation_rates = (T(2),))
        after = exact_totals(e, [ps])
        r = exp(-1.0)
        @test all(isapprox.(e.velocity, (-3r, -3r, 3r); rtol = 8eps(T)))
        @test isapprox(ps.v[1][1], 2 + r; rtol = 8eps(T))
        @test isapprox(ps.v[1][2], -1 + r; rtol = 8eps(T))
        @test isapprox(ps.v[1][1] - ps.v[1][2], 3; rtol = 8eps(T))
        @test Tuple(v[3] for v in ps.v) == (9, -8, 7)
        @test ps.v === leaves && ps.x[1] == x && ps.id == ids
        @test report.before.momentum == before.momentum && report.before.energy == before.energy
        @test report.after.momentum == after.momentum && report.after.energy == after.energy
        @test report.momentum_defect == map(-, after.momentum, before.momentum)
        @test isapprox(Float64(report.drift_heating), 36 * (1 - r^2); rtol = 8eps(T))
        @test report.heating_by_species == [report.drift_heating]
        @test Q(e.thermal_energy) - Q(1.5) == report.drift_heating + report.thermal_rounding
        @test report.energy_defect == after.energy - before.energy
        @test report.energy_defect == report.kinetic_rounding + report.thermal_rounding
    end
end

@testset "Symmetric active-population sequence and validation" begin
    me, ma, mb = 3.0, 2.0, 5.0
    e = ElectronDriftReservoir(me, (1.0, 0.0, 0.0), 0.0)
    a = population(Float64, ma, (1,), ((-4, 0, 0),))
    dormant = population(Float64, 1, (0,), ((9, 0, 0),))
    b = population(Float64, mb, (1,), ((2, 0, 0),))
    # Independent center-of-mass solve for half A, full B, half A.
    function pair(ve, vi, mi, depth)
        center = (me * ve + mi * vi) / (me + mi)
        return (center + (ve - center) * exp(-depth), center + (vi - center) * exp(-depth))
    end
    e1, a1 = pair(1.0, -4.0, ma, 0.25)
    e2, b2 = pair(e1, 2.0, mb, 1.0)
    e3, a3 = pair(e2, a1, ma, 0.25)
    species = [a, dormant, b]
    report = electron_ion_drift_exchange!(e, species, 0.5; relaxation_rates = (1.0, 3.0, 2.0))
    @test all(isapprox.((e.velocity[1], a.v[1][1], b.v[1][1]), (e3, a3, b2); atol = 8eps()))
    @test dormant.v[1][1] == 9 && iszero(report.heating_by_species[2])
    @test all(>(0), report.heating_by_species[[1, 3]])
    after = exact_totals(e, species)
    noop = electron_ion_drift_exchange!(e, species, 0.0; relaxation_rates = (1, 3, 2))
    @test noop.before == noop.after && iszero(noop.drift_heating)
    @test_throws ArgumentError ElectronDriftReservoir(-1.0, (0.0, 0.0, 0.0), 0.0)
    @test_throws ArgumentError ElectronDriftReservoir(1.0, (0.0, 0.0, Inf), 0.0)
    @test_throws ArgumentError ElectronDriftReservoir(1.0, (0.0, 0.0, 0.0), -1.0)
    @test_throws ArgumentError electron_ion_drift_exchange!(
        e, species, 0.0; relaxation_rates = (1.0, -1.0, 2.0),
    )
    @test exact_totals(e, species) == after
end

@testset "A resolvable stiff tail and late materialization rollback" begin
    T = Float64
    mass, speed = floatmin(T), floatmax(T) / 8
    ps = population(T, mass, (1,), ((speed, 0, 0),))
    e = ElectronDriftReservoir(mass, (-speed, 0.0, 0.0), 0.0)
    electron_ion_drift_exchange!(e, [ps], 1.0; relaxation_rates = (500.0,))
    @test isapprox(ps.v[1][1], speed * exp(-500.0); rtol = 8eps())
    @test e.velocity[1] == -ps.v[1][1]

    for T in (Float32, Float64)
        vmax, m = floatmax(T), floatmin(T)
        first = population(T, m, (1 / 16,), ((0, 0, 0),))
        second = population(T, m, (1 / 64, 3 / 64), ((vmax, 0, 0), (-vmax, 0, 0)))
        reservoir = ElectronDriftReservoir(one(T), (vmax / 2, zero(T), zero(T)), zero(T))
        original = (
            deepcopy(first.v),
            deepcopy(second.v),
            reservoir.velocity,
            reservoir.thermal_energy,
        )
        err = try
            electron_ion_drift_exchange!(
                reservoir,
                [first, second],
                one(T);
                relaxation_rates = (100, 100),
            )
        catch caught
            caught
        end
        @test err isa ArgumentError && occursin("ion velocity", sprint(showerror, err))
        @test isequal((first.v, second.v, reservoir.velocity, reservoir.thermal_energy), original)
    end
end

end
