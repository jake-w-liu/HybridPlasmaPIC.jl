# Kinetic ions with fluid electrons on 4 ranks: the motion, the heat and their energies. The
# other file, pencil_hybrid_state.jl, tests what the model refuses.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_hybrid.jl")
include("../models/support/fourier_modes.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const Q = Rational{BigInt}

# The same antenna for the serial model.
const PROFILE = map(WAVE.cosine, WAVE.sine) do a, b
    turns = [2 * sum(WAVE.mode .* (Tuple(I) .- 1) .// N) for I in CartesianIndices(N)]
    a .* cospi.(turns) .+ b .* sinpi.(turns)
end

"Return the serial model for `divided`. Its hybrid part is another object if it has an antenna."
function undivided(species, closure; shape, antenna, physics...)
    model = HybridModel(closure; physics...)
    serial =
        antenna === nothing ? HybridStepper(CELLS, model, shape, 0) :
        AntennaHybridStepper(CELLS, model, PROFILE; shape, antenna...)
    hybrid = antenna === nothing ? serial : serial.inner
    foreach(copyto!, hybrid.fields.B, FIELD)
    foreach(copyto!, pressures(hybrid, closure), PRESSURE)
    init!(serial, species)
    return serial, hybrid
end

# The largest differences as parts of the largest values.
function errors(model, hybrid, species)
    f, mine, closure = hybrid.fields, model.fields, hybrid.model.closure
    vectors = map(name -> field_error(getproperty(f, name), mine[name]), (:B, :E, :J, :ui))
    density = field_error((f.n,), (mine.n,))
    pressure = field_error(pressures(hybrid, closure), pressures(model, closure))
    return (vectors..., density, pressure, particle_error(model.owners, species))
end
small(errors) = all(<=(256eps()), errors)

energy(c::IsothermalElectrons, f) = c.Te * sum(n -> n * log(n), f.n)
energy(::EvolvingCGLElectrons, f) = sum(f.pe) + sum(f.cgl_dp) / 2
energy(closure, f) = sum(f.pe) / (closure.γ - 1)

# The first step is so short that the electrons gain energy and entropy at the initial rates.
const STEPS = ((2.0^-24, 1), (1 / 16, 3), (1 / 32, 2), (1 / 16, 3)) # (dt, NB)
function initial_rates(hybrid, species)
    (; n, ui, J, pe) = hybrid.fields
    flow = ntuple(c -> ui[c] .- J[c] ./ n, 3)
    limited = hybrid.model.closure isa FieldAlignedFluxLimitedConductingElectrons
    return (
        compression_work = -prod(CELLS.dx) * sum(pe .* divergence!(zeros(N), flow, CELLS)),
        joule_heating = prod(CELLS.dx) * hybrid.model.η * sum(j -> sum(abs2, j), J),
        conductive_entropy = limited ?
                             electron_conduction_diagnostics(hybrid, species).entropy_rate : 0,
    )
end

# The entries that must vanish: differences between two ways to compute the same energy.
const DEFECTS = (
    :rk_defect,
    :spatial_defect,
    :induction_defect,
    :pressure_rate_rounding,
    :conduction_work,
    :conduction_projection_removed,
)

# The gain of the antenna changes within the second step, and the power within the third one.
const PULSE = (times = (0, 1 / 32, 1), gains = (1, -1 / 2, 2))
const SCHEDULE = (times = (0, 5 / 64, 1 / 8), powers = (0, 1, 1 / 2))
const TANK = (energy = 1 / 8, polarity = -1)

# The first grid belongs to the run, and the other one to the ranks that take it over.
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
along(parallel, across) = (κ_parallel = parallel, κ_perpendicular = across)
const RUNS = (
    (IsothermalElectrons(0.3), CIC(), WIDE, SLICES, (;), nothing),
    (EvolvingElectrons(5 / 3), TSC(), ROWS, WIDE, (;), (;)),
    (TransportElectrons(7 / 5), PCS(), SLICES, ROWS, (; η = 0.02), (; envelope = PULSE)),
    (
        ConductingElectrons(5 / 3; κ = 0.1),
        CIC(),
        WIDE,
        ROWS,
        (; η = 0.01),
        (; envelope = PULSE, reservoir = TANK, reservoir_power = 1),
    ),
    (
        FieldAlignedConductingElectrons(5 / 3; along(0.1, 0.02)...),
        TSC(),
        SLICES,
        WIDE,
        (;),
        (; reservoir = TANK, reservoir_power = SCHEDULE),
    ),
    (
        FieldAlignedFluxLimitedConductingElectrons(5 / 3; along(0.1, 0.02)..., electron_mass = 0.1),
        PCS(),
        ROWS,
        SLICES,
        (; η = 0.02),
        (; reservoir = TANK),
    ),
    (EvolvingCGLElectrons(0.1), CIC(), WIDE, SLICES, (;), nothing),
)
@testset "Four ranks repeat the run of $(nameof(typeof(case[1])))" for case in RUNS
    closure, shape, process_grid, other, resistance, antenna = case
    # The floor of the density sets the recommended step for conducting electrons.
    options = (; shape, antenna, resistance..., nfloor = 0.05)
    species = plasma()
    mine = share(species)
    serial, hybrid = undivided(species, closure; options...)
    model = divided(mine, closure; grid = pencils(; process_grid), options...)
    @test init!(model, mine) === model
    @test small(errors(model, hybrid, species))
    @test recommended_dt(model; NB = 2) ≈ recommended_dt(serial; NB = 2) rtol = 8eps()
    diagnose(model) = hybrid_diagnostics(model, model.owners)
    start = diagnose(model)
    @test (start.velocity_time_offset, start.time, start.step) == (0, 0, 0)
    rates, receipts = initial_rates(hybrid, species), []
    collect!(d) = haskey(d, :electron_thermal) && push!(receipts, d.electron_thermal.last)
    for (dt, NB) in STEPS[1:3]
        step!(serial, species, dt; NB)
        @test step!(model, mine, dt; NB) === model
        @test small(errors(model, hybrid, species))
        collect!(diagnose(model))
    end

    # Ranks with other cells take over the run from its files, and from the model itself.
    grid = pencils(; process_grid = other)
    loaded, moved = [divided(without_particles(species), closure; grid, options...) for _ = 1:2]
    in_directory() do directory
        save_mpi_checkpoint(directory, model)
        @test load_mpi_checkpoint!(loaded, directory; repartition = true) === loaded
    end
    @test repartition_hybrid!(moved, model) === moved
    dt, NB = STEPS[4]
    step!(serial, species, dt; NB)
    for next in (loaded, moved)
        step!(next, next.owners, dt; NB)
        @test small(errors(next, hybrid, species))
    end
    d, f = diagnose(moved), hybrid.fields
    @test isequal(diagnose(loaded), d)
    collect!(d)

    @test (d.time, d.step, d.particle_count) == (sum(first, STEPS), 4, 129)
    @test (d.velocity_time_offset, d.field_time_offset) == (-1 / 32, 0)
    charge = sum(ps -> Q(ps.q) * sum(Q, ps.weight), species)
    @test d.particle_charge == charge
    @test d.represented_electron_charge ≈ -charge rtol = 64eps()
    @test d.particle_grid_charge_residual == charge + d.represented_electron_charge
    @test d.deposition_discrepancy == -d.particle_grid_charge_residual
    @test d.declared_volume == prod(Q, LENGTHS)
    @test d.stored_grid_volume == prod(N) * prod(Q, CELLS.dx)
    @test d.volume_discrepancy == d.stored_grid_volume - d.declared_volume
    @test collect(d.momentum) ≈ collect(total_momentum(species)) rtol = 256eps()
    electrons = prod(CELLS.dx) * energy(closure, f)
    parts = [kinetic_energy(species), magnetic_energy(f.B, CELLS), electrons]
    internal = closure isa IsothermalElectrons ? d.electron_free : d.electron_internal
    @test [d.kinetic, d.magnetic, internal] ≈ parts rtol = 256eps()
    @test d.total ≈ sum(parts) rtol = 256eps()
    @test [d.density_min, d.density_max] ≈ collect(extrema(f.n)) rtol = 256eps()
    @test d.max_divB ≈ maximum(abs, divergence!(zeros(N), f.B, CELLS)) rtol = 1e-12

    # The balance of the electrons is exact, and its defects are rounding errors.
    if !isempty(receipts)
        thermal, rounding = d.electron_thermal, 64eps() * internal
        @test thermal.initial_energy ≈ start.electron_internal rtol = eps()
        @test Tuple(thermal.cumulative) == map(+, Tuple.(receipts)...)
        for name in intersect(DEFECTS, keys(thermal.last))
            @test all(<=(rounding), [abs(receipt[name]) for receipt in receipts])
        end
        for name in intersect(keys(rates), keys(thermal.last))
            @test receipts[1][name] ≈ STEPS[1][1] * rates[name] rtol = 1e-3
        end
    end
    if closure isa EvolvingCGLElectrons
        balance, known = gyrotropic_electron_diagnostics.((moved, hybrid))
        @test isequal(balance.history, d.electron_thermal)
        @test balance.internal_energy ≈ known.internal_energy rtol = 256eps()
        for part in (:last, :cumulative), name in keys(balance.history.last)
            entry(source) = getproperty(getproperty(source.history, part), name)
            @test entry(balance) ≈ entry(known) atol = rounding
        end
        for defect in (:stress_rounding, :force_duality, :pressure_spatial)
            @test abs(balance[Symbol(:last_, defect, :_defect)]) <= rounding
        end
    end
    if antenna !== nothing
        work, known = antenna_work(moved), antenna_work(serial)
        @test isequal(antenna_work(loaded), work)
        for name in keys(known)
            @test work[name] ≈ known[name] atol = 64eps() * d.magnetic
        end
        @test work.time_before == sum(first, STEPS[1:3])
    end
end

# Heavy ions rest in the centers of all cells. Their density is one up to rounding.
function resting(closure; mass = 2.0^60, velocity = (0, 0, 0), field = GUIDE, options...)
    ps = ParticleSet{3,Float64}(prod(N); q = 1, m = mass)
    load_lattice!(ps, (0.0, 0.0, 0.0), LENGTHS, N)
    ps.weight .= prod(CELLS.dx)
    foreach(fill!, ps.v, velocity)
    model = divided(share([ps]), closure; options...)
    foreach((B, value) -> fill!(parent(B), value), model.fields.B, field)
    return init!(model, model.owners)
end

# A uniform field has no current, so nothing but heat moves. Each wave exp(ikx) of the pressure
# then decays at the rate (γ - 1)k'Kk. A Runge-Kutta step multiplies it by the first five terms
# of the exponential. Products of two axes contain first derivatives, which are zero for the
# shortest wave of an axis with an even number of cells.
@testset "Heat follows the axes, a tensor or the field" begin
    waves = map((n, L) -> 2pi / L .* [2j < n ? j : j - n for j = 0:n-1], N, LENGTHS)
    function decay(K, m)
        k = [waves[d][m[d]] for d = 1:3]
        derivative = [2(m[d] - 1) == N[d] ? 0.0 : k[d] for d = 1:3]
        return dot(derivative, K, derivative) + dot(diag(K), k .^ 2 - derivative .^ 2)
    end
    tensor, b = [0.3 0.1 -0.1; 0.1 0.4 0.05; -0.1 0.05 0.2], normalize(collect(GUIDE))
    plain = ConductingElectrons(7 / 5; κ = 0)
    aligned(κ...) = FieldAlignedConductingElectrons(7 / 5; along(κ...)...)
    for (K, closure, heat) in (
        (Diagonal([0.3, 0.1, 0.2]), plain, (; electron_conductivity_axes = (0.3, 0.1, 0.2))),
        (tensor, plain, (; electron_conductivity_tensor = tensor)),
        (tensor, plain, (; electron_conductivity_tensor = Tuple(Tuple.(eachrow(tensor))))),
        (0.1I + 0.3b * b', aligned(0.4, 0.1), (;)),
        (Diagonal(fill(0.3, 3)), aligned(0.3, 0.3), (;)),
    )
        model = resting(closure; heat)
        step!(model, model.owners, 1 / 4; NB = 2)
        next = resting(closure; heat, grid = pencils(; process_grid = SLICES))
        in_directory() do directory
            save_mpi_checkpoint(directory, model)
            load_mpi_checkpoint!(next, directory; repartition = true)
        end
        step!(next, next.owners, 1 / 8)
        factors = map(CartesianIndices(N)) do I
            z = -1 / 8 * 2 / 5 * decay(K, Tuple(I))
            evalpoly(z, (1, 1, 1 / 2, 1 / 6, 1 / 24))^3
        end
        expected = inverse(factors .* transform(PRESSURE[1], -1))
        @test field_error((expected,), (next.fields.pe,)) <= 64eps()
        thermal = hybrid_diagnostics(next, next.owners).electron_thermal
        @test abs(thermal.cumulative.internal_change) <= 64eps() * thermal.initial_energy
    end
end

# A Runge-Kutta step damps a decaying wave as long as the product of the rate and the substep
# stays below the real root of x^3 - 4x^2 + 12x - 24.
@testset "A substep above the limit of diffusion is refused" begin
    derivative, all_waves = 2pi .* (2, 2, 1) ./ LENGTHS, 2pi .* (3, 2, 2) ./ LENGTHS
    for (message, closure, options, rate) in (
        ("resistive substep", TransportElectrons(7 / 5), (; η = 2), 2 * sum(abs2, derivative)),
        ("conduction substep", ConductingElectrons(3; κ = 3), (;), 2 * 3 * sum(abs2, all_waves)),
    )
        model, substep = resting(closure; options...), 2.785293563405282 / rate
        @test_throws message step!(model, model.owners, 2.001substep; NB = 2)
        @test step!(model, model.owners, 1.999substep; NB = 2) === model
    end
end

@testset "Products below the smallest number count only beside larger ones" begin
    tiny, cold = sqrt(floatmin()) / 1024, IsothermalElectrons(0.0)
    model = resting(cold; mass = 1, velocity = (tiny, 0, 0), field = (0, 0, tiny))
    @test_throws "underflows as a whole" step!(model, model.owners, 1 / 32)
    model = resting(cold; mass = 1, velocity = (tiny, 0, 1 / 8), field = (1, 0, tiny))
    step!(model, model.owners, 1 / 32)
    @test largest_error(Returns(-1 / 8), model.fields.E[2]) <= 64eps()
    @test largest_error(Returns(1), model.fields.B[1]) <= 64eps()
end

# The curl of this wave is parallel to it, so such a field has no Hall force. The four cells of
# the third axis make this exact, and the antenna removes the field completely.
@testset "Heat along the field stops an antenna that removes the field" begin
    antenna = (mode = (0, 0, 1), cosine = (0.5, 0.0, 0.0), sine = (0.0, -0.5, 0.0))
    closure = FieldAlignedConductingElectrons(7 / 5; along(0.4, 0.1)...)
    model = resting(closure; antenna)
    foreach((B, curl) -> parent(B) .= parent(curl) ./ 16, model.fields.B, model._antenna.curl)
    fill!(parent(model.fields.pe), 0)
    init!(model, model.owners)
    @test_throws "nonzero magnetic direction" step!(model, model.owners, 1 / 16)
    @test step!(model, model.owners, 1 / 32) === model
end
