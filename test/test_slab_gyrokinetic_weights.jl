module TestSlabGyrokineticWeights
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

const QUANTUM = 2.0^-20
const ROWS = (
    (
        rate = 1.0,
        temperature = 0.5,
        drift = 0.25,
        quantum = QUANTUM,
        phase_volumes = 1 .+ (1:8) ./ 8,
    ),
    (rate = 0.5, temperature = 0.2, drift = 0.0, quantum = QUANTUM, phase_volumes = ones(8)),
)

function slab(species, L; permittivity = 1.0, rows = ROWS)
    bath = rows === nothing ? (;) : (; weight_bath = rows)
    st = SlabGyrokineticPIC(
        FourierGrid((4, 4, 3), L),
        species;
        B0 = 1.0,
        permittivity,
        nring = 4,
        field_rtol = 1e-11,
        polarization = :local_perpendicular,
        bath...,
    )
    init!(st, species)
    return st, species
end
function loaded(; settings...)
    ions = GyrocentreSet{Float64}(8; q = 1.0, m = 1.0)
    electrons = GyrocentreSet{Float64}(8; q = -1.0, m = 0.25)
    for i = 1:8
        foreach((x, value, L) -> x[i] = mod(value, L), ions.X, (0.37i, 0.91i, 0.53i), (4, 4, 3))
        foreach(
            (x, value, L) -> x[i] = mod(value, L),
            electrons.X,
            (0.61i + 1, 0.29i + 2, 0.83i),
            (4, 4, 3),
        )
        ions.vpar[i] = (iseven(i) ? 1 : -1) * (0.1 + 0.1i)
        electrons.vpar[i] = 0.05i - 0.2
        ions.mu[i] = i / 64
    end
    return slab([ions, electrons], (4.0, 4.0, 3.0); settings...)
end

# The documented law in extended precision: blend toward the sampled Maxwellian, then
# round the cumulative weight to whole quanta.
function relaxed(p, row, weights, h)
    energy = @. p.m * (big(p.vpar) - row.drift)^2 / 2 + big(p.mu)
    target = row.phase_volumes .* exp.(-(energy .- minimum(energy)) ./ row.temperature)
    fraction = -expm1(-big(row.rate) * h)
    blended =
        (1 - fraction) .* big.(weights) .+ fraction * sum(big, weights) .* target ./ sum(target)
    counts = round.(BigInt, cumsum(blended) ./ row.quantum)
    return Float64.(diff([big(0); counts]) .* row.quantum)
end

@testset "Bath weights, field and work after one step" begin
    twin, free = loaded(; rows = nothing)
    st, species = loaded()
    opening = [copy(p.weight) for p in species]
    step!(twin, free, 1 / 4)
    step!(st, species, 1 / 4)
    for (p, f, row, weights) in zip(species, free, ROWS, opening)
        @test isequal((p.X, p.vpar, p.mu), (f.X, f.vpar, f.mu))
        @test p.weight == relaxed(p, row, weights, 1 / 4)
        @test p.weight != weights && all(>=(0), p.weight)
        @test sum(Rational{BigInt}, p.weight) == sum(Rational{BigInt}, weights)
    end
    # The accepted field is the solution for the relaxed charge.
    fresh, _ = slab([deepcopy(p) for p in species], (4.0, 4.0, 3.0); rows = nothing)
    @test isequal(st.rho_gc, fresh.rho_gc)
    @test st.phi ≈ fresh.phi rtol = 1e-9
    @test !isapprox(st.phi, twin.phi; rtol = 1e-3)

    after, before =
        slab_gyrokinetic_diagnostics(st, species), slab_gyrokinetic_diagnostics(twin, free)
    transfer = after.weight_bath.last_transfer
    field(d) = d.energy.polarization + d.energy.vacuum_electric
    changes = (
        after.energy.parallel - before.energy.parallel,
        after.energy.magnetic_moment - before.energy.magnetic_moment,
        field(after) - field(before),
        after.parallel_momentum - before.parallel_momentum,
    )
    @test all(isapprox.(Float64.(Tuple(transfer)), changes; atol = 1e-12))
    @test keys(transfer) ==
          (:parallel_energy, :perpendicular_energy, :field_energy, :parallel_momentum)
    @test after.weight_bath.total_transfer == transfer
    step!(st, species, 1 / 4)
    bath = slab_gyrokinetic_diagnostics(st, species).weight_bath
    @test bath.total_transfer == map(+, transfer, bath.last_transfer)
end

@testset "Endpoint splitting converges at first order" begin
    results = map((4, 8, 16, 32)) do steps
        st, species = loaded()
        foreach(_ -> step!(st, species, 1 / 2 / steps), 1:steps)
        vcat((p.vpar for p in species)..., (p.weight for p in species)...)
    end
    changes = [maximum(abs, results[i] - results[i+1]) for i = 1:3]
    @test all(i -> 1.8 <= changes[i] / changes[i+1] <= 2.3, 1:2)
end

@testset "Free relaxation composes and reaches the sampled Maxwellian" begin
    # A huge permittivity keeps the velocities fixed, so the exact law is a semigroup.
    single, one_step = loaded(; permittivity = 2.0^80)
    split, four_steps = loaded(; permittivity = 2.0^80)
    start = copy(one_step[1].weight)
    step!(single, one_step, 1.0)
    foreach(_ -> step!(split, four_steps, 1 / 4), 1:4)
    for (a, b) in zip(one_step, four_steps)
        @test maximum(abs, a.weight - b.weight) <= 8 * QUANTUM
    end
    step!(single, one_step, 2.0^10)
    ions, row = one_step[1], ROWS[1]
    target =
        @. row.phase_volumes * exp(-((ions.vpar - row.drift)^2 / 2 + ions.mu) / row.temperature)
    @test maximum(abs, ions.weight - 8 * target / sum(target)) <= 2 * QUANTUM
    @test ions.weight != start
end

@testset "Large phase volumes keep cold tails" begin
    # The second marker is 597 temperatures up. Its bare exponential rounds away, but
    # its phase volume brings it back to a comparable weight.
    ions = GyrocentreSet{Float64}(2; q = 1.0, m = 1.0)
    ions.vpar .= (0.0, 1.08)
    electron = GyrocentreSet{Float64}(1; q = -1.0, m = 1.0)
    electron.weight[1] = 2.0
    row = (
        rate = 1.0,
        temperature = 2.0^-10,
        drift = 0.0,
        quantum = 2.0^-16,
        phase_volumes = [1.0, 2.0^861],
    )
    st, species =
        slab([ions, electron], (4.0, 4.0, 3.0); permittivity = 2.0^80, rows = (row, nothing))
    step!(st, species, 1.0)
    @test ions.weight == relaxed(ions, row, ones(2), 1.0)
    @test all(w -> 0.1 < abs(w - 1) < 0.9, ions.weight) && electron.weight == [2.0]
end

@testset "Weight-bath restart and rejected edits" begin
    st, species = loaded()
    foreach(_ -> step!(st, species, 1 / 8), 1:3)
    record(st, species) = H._checkpoint_state(st, species)
    saved = deepcopy(record(st, species))
    @test saved.schema == 27
    raw_copy, archive_copy = loaded(), loaded()
    untouched = deepcopy(record(raw_copy...))
    # Move one quantum between two markers, or alter the recorded field work.
    moved = deepcopy(saved)
    moved.populations[1].weight[1:2] .+= (QUANTUM, -QUANTUM)
    history = saved.weight_history
    last = merge(history.last, (; field_energy = history.last.field_energy + 1))
    total = merge(history.total, (; field_energy = history.total.field_energy + 1))
    work = merge(deepcopy(saved), (; weight_history = merge(history, (; last, total))))
    for altered in (moved, work)
        @test_throws ArgumentError H._restore_checkpoint_state!(raw_copy..., altered)
        @test isequal(record(raw_copy...), untouched)
    end
    mktempdir() do dir
        raw, archive = joinpath(dir, "slab.chk"), joinpath(dir, "slab.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(raw_copy..., raw)
        load_archive!(archive_copy..., archive)
    end
    step!(st, species, 1 / 8)
    for (target, markers) in (raw_copy, archive_copy)
        @test isequal(record(target, markers), saved)
        step!(target, markers, 1 / 8)
        @test isequal(record(target, markers), record(st, species))
    end
    species[1].weight[1] += QUANTUM
    @test_throws ArgumentError step!(st, species, 1 / 8)
    # A weight that is no whole number of quanta cannot enter the bath.
    ions = GyrocentreSet{Float64}(8; q = 1.0, m = 1.0)
    electrons = GyrocentreSet{Float64}(8; q = -1.0, m = 1.0)
    ions.weight[1] = electrons.weight[1] = 1 + QUANTUM / 2
    @test_throws ArgumentError slab([ions, electrons], (4.0, 4.0, 3.0))
end
end # module
