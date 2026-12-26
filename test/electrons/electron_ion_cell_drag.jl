# The drag between ions and the electrons of their own cell.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/drag.jl")
include("../models/support/saved_states.jl")

# The second cell holds no electrons. The last population has no rate, and one particle has no
# weight. In the last cell, both particles of the second population have the same velocity.
const RATES = (2, 1, 0)
function build(T = Float64; share = 0, rates = RATES, options...)
    species = [
        drifting(
            T,
            2,
            [1, 3, 2, 1, 0, 0.5],
            [0.2 0.1; 0.7 0.3; 1.5 0.2; 2.5 0.7; 0.4 0.4; 2.2 0.8],
            [3 1 -1; -1 0 1; 2 2 2; 1 -2 0.5; 7 7 7; 0 2 1],
        ),
        drifting(
            T,
            5,
            [1.5, 0.5, 1, 2],
            [0.4 0.2; 0.6 0.4; 2.1 0.9; 2.9 0.6],
            [-2 1 0; 0 1 1; 1 1 -1; 1 1 -1],
        ),
        drifting(T, 1, [1, 1], [0.5 0.4; 1.5 0.6], [4 0 0; 0 4 0]),
    ]
    velocity = map(a -> T.(a), ([1 2; 0 3; -1 1], [0.5 0; 0 1; 2 -1], [0 1; 0 -1; 1 0.25]))
    source = ElectronIonCellDrag(
        FourierGrid((3, 2), T.((3, 1))),
        species;
        mass = T[2 1; 0 4; 3 2.5],
        velocity,
        thermal_energy = T[1 2; 0 0; 3 0.5],
        dt = 1 / 4,
        relaxation_rates = rates,
        ion_heat_fraction = share,
        options...,
    )
    return source, species
end
cell(ps, p) = floor(Int, ps.x[1][p]) + 3floor(Int, 2ps.x[2][p]) + 1

# Repeat a step in every cell. A share of the heat widens the velocities of the ions about their
# mean. If all are equal, the heaviest particle and the others move apart along the first drift.
function reference(source, species, share)
    big_stack(arrays) = BigFloat.(stack(vec, arrays))
    u, v = big_stack(source.velocity), [big_stack(ps.v) for ps in species]
    thermal, heat = BigFloat.(vec(source.thermal_energy)), zeros(BigFloat, length(species))
    for j in findall(>(0), vec(source.mass))
        inside(ps) = findall(p -> ps.weight[p] > 0 && cell(ps, p) == j, eachindex(ps.weight))
        members = map(inside, species)
        active = findall(!isempty, members)
        isempty(active) && continue
        masses = [big(species[i].m) .* species[i].weight[members[i]] for i in active]
        means = [vec(m' * v[i][members[i], :]) ./ sum(m) for (m, i) in zip(masses, active)]
        depths = [RATES[i] / 4 for i in active]
        ue, ui, gains, drifts = drag(u[j, :], source.mass[j], means, map(sum, masses), depths)
        for (k, i) in enumerate(active)
            m, d, shared = masses[k], drifts[k], share * gains[k]
            around = v[i][members[i], :] .- means[k]'
            spread = sum(m .* around .^ 2) / 2
            if spread > 0
                around .*= sqrt(1 + shared / spread)
            elseif shared > 0
                r = maximum(m) / sum(m)
                scale = sqrt(2shared / (sum(m) * r * (1 - r) * sum(abs2, d)))
                around = scale .* ((eachindex(m) .== argmax(m)) .- r) .* d'
            end
            v[i][members[i], :] .= ui[k]' .+ around
            thermal[j] += gains[k] - shared
            heat[i] += gains[k]
        end
        u[j, :] .= ue
    end
    return u, v, thermal, heat
end

function budget(source, species)
    momentum, energy = totals(species)
    mass, u = Q.(source.mass), map(a -> Q.(a), source.velocity)
    energy += sum(a -> sum(mass .* a .^ 2), u) / 2 + sum(Q, source.thermal_energy)
    return momentum .+ map(a -> sum(mass .* a), u), energy
end

@testset "Two steps in $T with the share $share for the ions" for (T, share) in (
    (Float64, 0),
    (Float32, 3 / 8),
    (Float64, 1),
)
    source, species = build(T; share)
    fixed = contents(map(ps -> (ps.x, ps.weight, ps.id, ps.tag), species), source.mass)
    reports = map(1:2) do _
        u, v, thermal, heat = reference(source, species, share)
        momentum, energy = budget(source, species)
        @test step!(source, species) === source
        errors = (
            u = maximum(abs, stack(vec, source.velocity) .- u),
            v = maximum(i -> maximum(abs, stack(species[i].v) .- v[i]), 1:3),
            thermal = maximum(abs, vec(source.thermal_energy) .- thermal),
        )
        @test all(<=(1), map(e -> e / 16eps(T), errors))

        report = electron_cell_drag_diagnostics(source).last
        now = budget(source, species)
        @test BigFloat.(report.heating_by_species) ≈ heat rtol = 1e-40
        @test report.drift_heating == sum(report.heating_by_species)
        @test report.momentum_defect == now[1] .- momentum
        @test report.energy_defect == now[2] - energy
        @test report.energy_defect == report.kinetic_rounding + report.thermal_rounding
        if share > 0
            @test report.ion_heating_by_species == Q(share) .* report.heating_by_species
            @test report.ion_heating == Q(share) * report.drift_heating
            @test report.ion_heating + report.electron_heating == report.drift_heating
        end
        return report
    end
    (; time, step, cumulative) = electron_cell_drag_diagnostics(source)
    @test (time, step) == (1 / 2, 2)
    @test values(cumulative) == map((a, b) -> a .+ b, values(reports[1]), values(reports[2]))
    @test isempty(
        differences(
            contents(map(ps -> (ps.x, ps.weight, ps.id, ps.tag), species), source.mass),
            fixed,
        ),
    )
end

@testset "Restart" begin
    advance!(source, species) = step!(source, species, 1 / 4)
    refused = [
        "keys or schema differ" => put(1, :schema_version),
        "configuration differs" => put(2.0, :configuration, :interval),
        "precision or mass differs" => put(a -> 2a, :mass),
        "finite velocity, mass and thermal" => put(a -> NaN * a, :thermal_energy),
        "empty electron cell" => put(a -> a .+ 1, :thermal_energy),
        "clock or step is inconsistent" => put(-1, :step),
        "differs from fixed-step replay" => put(raise, :time),
        "invalid heating" => put(-, :last, :heating),
        "cumulative heating is inconsistent" => put(a -> a ./ 2, :total, :heating),
        "match its first boundary" => put(raise, :total, :kinetic_rounding),
        "population layout differs" => put(rows -> rows[1:2], :species),
        "fixed q/m" => put(raise, :species, 1, :m),
        "arrays must be independent" => put(v -> v[[1, 1, 3]], :velocity),
    ]
    check_restart(() -> build(; share = 3 / 8), advance!; refused)
    source, species = build()
    step!(source, species)
    saved = H._checkpoint_state(source, species)
    shared = H._checkpoint_state(build(; share = 1)...)
    @test (saved.schema_version, shared.schema_version) == (1, 2)

    # The number of ions may change between two steps, so a file can hold more or fewer of them.
    other, few = build()
    foreach(a -> resize!(a, 1), H._sce_particle_arrays(few[1]))
    H._restore_checkpoint_state!(other, few, saved)
    @test isempty(differences(saved_state(other, few), saved_state(source, species)))
end

@testset "Live and saved clocks follow the same sequence in $T" for T in (Float32, Float64)
    source, species = build(T; dt = T(0.1))
    # The represented sum of ten intervals differs from ten times one interval.
    for _ = 1:10
        step!(source, species)
    end
    saved = H._checkpoint_state(source, species)
    @test saved.time == foldl(+, fill(source.dt, 10)) != T(1)
    source.time = T(1)
    before = contents(source, species)
    @test_throws "differs from fixed-step replay" electron_cell_drag_diagnostics(source)
    @test_throws "differs from fixed-step replay" step!(source, species)
    @test isempty(differences(contents(source, species), before))
    H._restore_checkpoint_state!(source, species, saved)
    @test electron_cell_drag_diagnostics(source).time == saved.time
end

@testset "Refused input" begin
    check_inputs(
        "gradual underflow" => () -> without_subnormals(build),
        "match the grid shape" => () -> build(; mass = ones(2, 2)),
        "finite velocity, mass and thermal" => () -> build(; mass = fill(-1.0, 3, 2)),
        "empty electron cell" => () -> build(; mass = zeros(3, 2)),
        "dt must be positive" => () -> build(; dt = 0),
        "nonzero electron cell drag dt" => () -> build(Float32; dt = 1e-60),
        "one rate per ion population" => () -> build(; rates = (1, 1)),
        "rates must be real" => () -> build(; rates = (1, 1, 1im)),
        "rate must be finite" => () -> build(; rates = (1, 1, -1)),
        "value class in [0,1]" => () -> build(; share = 2),
        "value class in [0,1]" => () -> build(; share = 1 - big(2.0)^-90),
    )
    source, species = build()
    lonely, one_ion = build(; share = 1 / 2)
    one_ion[2].weight[2] = 0
    hot, hot_ions = build()
    hot.thermal_energy[1] = floatmax(Float64)
    hot_ions[1].v[1][1] = 1e150
    for (message, run, options) in (
        ("requires its fixed duration", (source, species), (1 / 8,)),
        ("duration must be finite", (source, species), (NaN,)),
        ("population count differs", (source, species[1:2]), ()),
        ("Vector-backed ion populations", (source, map(viewed, species)), ()),
        ("at least two contributing markers", (lonely, one_ion), ()),
        ("cell electron heat is outside", (hot, hot_ions), ()),
    )
        before = contents(source, lonely, hot, species, one_ion, hot_ions)
        @test_throws message step!(run..., options...)
        after = contents(source, lonely, hot, species, one_ion, hot_ions)
        @test isempty(differences(after, before))
    end
    before = saved_state(source, species)
    @test step!(source, species, 0) === source
    @test isempty(differences(saved_state(source, species), before))

    source._busy[] = true
    @test_throws "concurrent or reentrant" step!(source, species)
    source._busy[] = false
    source.mass[1] += 1
    @test_throws "mass is fixed" step!(source, species)
    source.mass[1] -= 1
    species[1].m = 3
    @test_throws "charges and masses are fixed" step!(source, species)
end
