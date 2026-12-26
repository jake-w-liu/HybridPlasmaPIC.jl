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

small(errors) = all(<=(256eps()), errors)

@testset "The stencil maps only the owned axes and their halo" begin
    # Compare wrapped or folded support with an independent enumeration.
    # Singleton axes and pencils narrower than the stencil have aliases.
    function valid(n, cells, shape, boundary, drift)
        window = EXT._pencil_stencil_window((n,), (cells,), shape, boundary, drift)
        left, right = shape isa CIC ? (0, 1) : (1, 2)
        support = (first(cells)-left-drift):(last(cells)+right+drift)
        expected = Set(boundary == Val(:fold_x) ? clamp(i, 1, n) : mod1(i, n) for i in support)
        nodes = [EXT._pencil_axis_node(only(window.start), n, j) for j = 1:only(window.size)]
        length(nodes) == length(expected) && Set(nodes) == expected || return false
        nodes[only(window.inside)] == cells || return false
        for i = 1:n
            j = only(EXT._pencil_window_index(window, (i,)))
            if i in expected
                nodes[j] == i || return false
            else
                j > length(nodes) || return false
            end
        end
        return true
    end
    boxes = ((1, 1:1), (2, 2:2), (5, 2:4), (17, 1:3), (17, 8:11), (17, 14:17))
    for shape in (CIC(), TSC(), PCS()),
        boundary in (Val(:periodic), Val(:fold_x)),
        drift in (false, true)

        @test all(b -> valid(b..., shape, boundary, drift), boxes)
    end

    # A direct implicit trial may touch one cell below the local pencil.
    # Its requests should omit the unoccupied gap between the two ions.
    n = (8, 64, 8)
    g = distributed_fourier_grid(n, Float64.(n); process_grid = (4, 1))
    box = EXT._pencil_particle_layout(g).by_rank[RANK+1]
    ps = ParticleSet{3,Float64}(2; q = 1, m = 1)
    first_y, last_y = first(box[2]), last(box[2])
    ps.x[2] .= (mod(first_y - 2, n[2]) + 0.5, last_y - 0.5)
    block = EXT._pencil_stencil_block([ps], g, CIC(), Val(:periodic), box; anchored = nothing)
    expected = mod1.((first_y - 1, first_y, last_y, last_y + 1), n[2])
    @test length(block.slots[2]) <= length(box[2]) + 3
    @test Set(block.coordinates[2]) == Set(expected)
    for i in expected
        j = EXT._pencil_block_index(block, (1, i, 1))
        @test block.coordinates[2][j[2]] == i
    end
end

@testset "Long ion drifts reach every pencil before the endpoint predictor" begin
    # Pressure and magnetic field vanish. Stationary ions hold n = 1 and a
    # second species leaves rank zero in the negative y direction. Exactly
    # one arrives on each y node of the x = z = 0 line after crossing the seam.
    n = (4, 16, 4)
    grid = distributed_fourier_grid(n, Float64.(n); process_grid = (4, 1))
    y = (4RANK+1):(4RANK+4)
    background = ParticleSet{3,Float64}(64; q = 1, m = 1)
    load_lattice!(background, (0, first(y) - 1, 0), (4, last(y), 4), (4, 4, 4))
    assign_global_particle_ids!(background, 64RANK + 1; species = 1)
    beam = ParticleSet{3,Float64}(RANK == 0 ? n[2] : 0; q = 1, m = 1)
    for i in eachindex(beam.weight)
        beam.weight[i] = 1 / 4
        beam.id[i] = i
        beam.v[2][i] = i - 17
    end
    species = [background, beam]
    model = distributed_hybrid(grid, species, HybridModel(IsothermalElectrons(0.0)))
    foreach(a -> fill!(parent(a), 0), model.fields.B)
    init!(model, species)
    step!(model, species, 1.0)
    @test beam.id == collect(y)
    @test beam.x[2] == y .- 1
    @test beam.v[2] == y .- 17
    @test model._vpred[2] == beam.v
    density_error = largest_error(model.fields.n) do cell
        cell[1] == cell[3] == 0 ? 5 / 4 : 1
    end
    velocity_error = largest_error(model.fields.ui[2]) do cell
        cell[1] == cell[3] == 0 ? (cell[2] - 16) / 5 : 0
    end
    @test iszero(density_error)
    @test velocity_error <= 4eps()

    # Distant midpoints are still deposited from the opening rank. Rank zero
    # hits all y nodes and sends two full blocks of extra, opposed currents
    # to one of them. Neither the blocks nor the final term may be lost.
    cloud = ParticleSet{3,Float64}(RANK == 0 ? 16 + 1024 : 0; q = 1, m = 1)
    for i in eachindex(cloud.weight)
        cloud.x[2][i] = i <= 16 ? i - 1 : 8
        cloud.v[2][i] = i <= 16 + 512 ? 1 : -1
    end
    out = ntuple(_ -> distributed_field(grid), 4)
    EXT._pencil_deposit_moments!(
        out,
        [cloud],
        grid,
        model._layout,
        (0.0, 0.0, 0.0, 0.0),
        (0, 1, 2, 3),
        CIC(),
        "distant moment blocks",
    )
    line(cell) = cell[1] == cell[3] == 0
    expected_count(cell) = line(cell) ? (cell[2] == 8 ? 1025 : 1) : 0
    @test iszero(largest_error(expected_count, out[1]))
    @test iszero(largest_error(line, out[3]))
end

@testset "Crowded CIC nodes across four ranks" begin
    grid = distributed_fourier_grid((4, 4, 4), (4.0, 4.0, 4.0); process_grid = (2, 2))
    layout = EXT._pencil_particle_layout(grid)
    out = ntuple(_ -> HybridPlasmaPIC.distributed_field(grid), 4)
    components, background = (0, 1, 2, 3), (0.0, 0.0, 0.0, 0.0)
    context = "crowded nodes"
    # Opposite beams on ranks 0 and 3 cancel. Rank 2 has no ions. Rank 1
    # supplies the remainder. Every ion contributes to the same eight nodes,
    # with CIC weight 1/8 and unit volume, including the periodic corner.
    for n in (511, 512, 513, 1024, 4096), tail in (0.0, 2.0^-110)
        extra = iszero(tail) ? 1 : 3
        count_here = (n, extra, 0, n)[RANK+1]
        ps = ParticleSet{3,Float64}(count_here; q = 1, m = 1)
        fill!(ps.weight, 1.0)
        foreach(x -> fill!(x, 3.5), ps.x)
        remnant = (2.0^-14, -2.0^-14, 2.0^-13)
        if RANK == 1
            if iszero(tail)
                foreach((v, u) -> fill!(v, u), ps.v, remnant)
            else
                # The small term tips the two midpoints in opposite
                # directions relative to zero. The third current vanishes.
                ps.v[1] .= (1.0, 2.0^-53, tail)
                ps.v[2] .= (-1.0, -2.0^-53, tail)
                fill!(ps.v[3], 0.0)
            end
        else
            foreach(v -> fill!(v, RANK == 0 ? 1.0 : -1.0), ps.v)
        end
        pending = similar(first(out), Bool)
        fill!(parent(pending), false)
        resolved = EXT._pencil_certified_moments!(
            out,
            Returns(1),
            [ps],
            grid,
            layout,
            components,
            background,
            (Q(1),),
            CIC(),
            Val(:periodic),
            MPI.COMM_WORLD,
            context;
            pending,
        )
        @test resolved == iszero(tail)
        @test MPI.Allreduce(count(parent(pending)), +, MPI.COMM_WORLD) == (resolved ? 0 : 8)
        foreach(a -> fill!(parent(a), NaN), out)
        EXT._pencil_deposit_moments!(
            out,
            [ps],
            grid,
            layout,
            background,
            components,
            CIC(),
            context,
        )
        currents = iszero(tail) ? remnant : (nextfloat(1.0), -1.0, 0.0)
        for (a, total) in zip(out, (2n + extra, currents...))
            error = largest_error(a) do cell
                all(i -> i in (0, 3), cell) ? total / 8 : 0.0
            end
            @test iszero(error)
        end
    end
end

energy(c::IsothermalElectrons, f) = c.Te * sum(n -> n * log(n), f.n)
energy(::EvolvingCGLElectrons, f) = sum(f.pe) + sum(f.cgl_dp) / 2
energy(closure, f) = sum(f.pe) / (closure.γ - 1)

# The first step is so short that the electrons gain energy and entropy at the initial rates.
const STEPS = ((2.0^-24, 1), (1 / 16, 3), (1 / 32, 2), (1 / 16, 3)) # (dt, NB)
function initial_rates(hybrid, species)
    (; n, ui, J, pe) = hybrid.fields
    flow = ntuple(c -> ui[c] .- J[c] ./ n, 3)
    # The electrons pull on a species with the density r and the flux F of its charge q. The force
    # is -k*q*(F - r*flow), where k = eta*n^2/sum(q*r). E gives back the sum of these forces.
    deposit(ps, values) = deposit_scalar!(zeros(N), ps, values, CELLS, hybrid.shape)
    charges = [ps.q / prod(CELLS.dx) .* ps.weight for ps in species]
    r = map(deposit, species, charges)
    F = [map(v -> deposit(ps, charge .* v), ps.v) for (ps, charge) in zip(species, charges)]
    k = hybrid.model.η .* n .^ 2 ./ sum(ps.q .* r for (ps, r) in zip(species, r))
    slips = [map((F, u) -> F .- r .* u, F, flow) for (r, F) in zip(r, F)]
    drags = [map(slip -> k .* ps.q .* slip, slips) for (ps, slips) in zip(species, slips)]
    field = [sum(drag -> drag[c], drags) ./ n for c = 1:3]
    heat = drawn = 0.0
    for I in CartesianIndices(N)
        drawn += sum(c -> J[c][I] * field[c][I], 1:3)
        for (r, drag, slip) in zip(r, drags, slips)
            r[I] > 0 && (heat += sum(c -> drag[c][I] * slip[c][I], 1:3) / r[I])
        end
    end
    limited = hybrid.model.closure isa FieldAlignedFluxLimitedConductingElectrons
    return (
        compression_work = -prod(CELLS.dx) * sum(pe .* divergence!(zeros(N), flow, CELLS)),
        joule_heating = prod(CELLS.dx) * heat,
        magnetic_joule_work = -prod(CELLS.dx) * drawn,
        ion_friction_work = prod(CELLS.dx) * (drawn - heat),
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

# The first grid belongs to the run, and the other one to the ranks that take it over. The number
# at the end identifies the format of the files in the guide.
const WIDE, SLICES, ROWS = (2, 2), (1, 4), (4, 1)
along(parallel, across) = (κ_parallel = parallel, κ_perpendicular = across)
const RUNS = (
    (IsothermalElectrons(0.3), CIC(), WIDE, SLICES, (;), nothing, 1),
    (EvolvingElectrons(5 / 3), TSC(), ROWS, WIDE, (;), (;), 6),
    (TransportElectrons(7 / 5), PCS(), SLICES, ROWS, (; η = 0.02), (; envelope = PULSE), 49),
    (
        ConductingElectrons(5 / 3; κ = 0.1),
        CIC(),
        WIDE,
        ROWS,
        (; η = 0.01),
        (; envelope = PULSE, reservoir = TANK, reservoir_power = 1),
        9,
    ),
    (
        FieldAlignedConductingElectrons(5 / 3; along(0.1, 0.02)...),
        TSC(),
        SLICES,
        WIDE,
        (;),
        (; reservoir = TANK, reservoir_power = SCHEDULE),
        44,
    ),
    (
        FieldAlignedFluxLimitedConductingElectrons(5 / 3; along(0.1, 0.02)..., electron_mass = 0.1),
        PCS(),
        ROWS,
        SLICES,
        (; η = 0.02),
        (; reservoir = (energy = 1 / 8, polarity = 1)),
        140,
    ),
    (EvolvingCGLElectrons(0.1), CIC(), WIDE, SLICES, (;), nothing, 7),
)
@testset "Four ranks repeat the run of $(nameof(typeof(case[1])))" for case in RUNS
    closure, shape, process_grid, other, resistance, antenna, schema = case
    # The floor of the density sets the recommended step for conducting electrons.
    options = (; shape, antenna, resistance..., nfloor = 0.05)
    species = ions()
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
        @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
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
        # A receipt holds the entries that its electrons need.
        adiabatic = closure isa Union{EvolvingElectrons,EvolvingCGLElectrons}
        limited = closure isa FieldAlignedFluxLimitedConductingElectrons
        @test haskey(thermal.last, :conduction_work) == !adiabatic
        @test haskey(thermal.last, :joule_heating) == (hybrid.model.η > 0)
        @test haskey(thermal.last, :conductive_entropy) == limited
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
        @test ndigits(denominator(balance.history.cumulative.strain_work); base = 2) < 1000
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

# Heavy ions rest in the centers of all cells.
function resting(
    closure;
    counts = N,
    grid = distributed_fourier_grid(counts, LENGTHS),
    density = 1,
    mass = 2.0^60,
    velocity = (0, 0, 0),
    field = GUIDE,
    options...,
)
    ps = ParticleSet{3,Float64}(prod(counts); q = 1, m = mass)
    load_lattice!(ps, (0.0, 0.0, 0.0), LENGTHS, counts)
    ps.weight .= density * prod(LENGTHS ./ counts)
    foreach(fill!, ps.v, velocity)
    model = divided(share([ps]), closure; grid, options...)
    foreach((B, value) -> fill!(parent(B), value), model.fields.B, field)
    return init!(model, model.owners)
end

# A uniform field has no current, so nothing but heat moves. Each wave exp(ikx) of the pressure
# then decays at the rate (γ - 1)k'Kk. A Runge-Kutta step multiplies it by the first five terms
# of the exponential. Products of two axes contain first derivatives, which are zero for the
# shortest wave of an axis with an even number of cells. An axis of two cells has no other wave.
@testset "Heat follows the axes, a tensor or the field" begin
    function decay(K, waves, counts)
        k = 2pi ./ LENGTHS .* map((j, n) -> 2j < n ? j : j - n, waves, counts)
        derivative = map((k, j, n) -> 2j == n ? 0.0 : k, k, waves, counts)
        return dot(derivative, K * collect(derivative)) + dot(diag(K), k .^ 2 .- derivative .^ 2)
    end
    tensor, b = [0.3 0.1 -0.1; 0.1 0.4 0.05; -0.1 0.05 0.2], normalize(collect(GUIDE))
    plain = ConductingElectrons(7 / 5; κ = 0)
    aligned(κ...) = FieldAlignedConductingElectrons(7 / 5; along(κ...)...)
    # Electrons with such a small mass have no limit for their heat flux.
    light =
        FieldAlignedFluxLimitedConductingElectrons(7 / 5; along(0.4, 0.1)..., electron_mass = 1e-40)
    for (K, closure, heat, counts, schema) in (
        (Diagonal([0.3, 0.1, 0.2]), plain, (; electron_conductivity_axes = (0.3, 0.1, 0.2)), N, 14),
        (tensor, plain, (; electron_conductivity_tensor = tensor), N, 25),
        (tensor, plain, (; electron_conductivity_tensor = Tuple(Tuple.(eachrow(tensor)))), N, 25),
        (Diagonal(fill(0.3, 3)), aligned(0.3, 0.3), (;), N, 36),
        (0.1I + 0.3b * b', aligned(0.4, 0.1), (;), N, 36),
        (0.1I + 0.3b * b', aligned(0.4, 0.1), (;), (6, 4, 2), 36),
        (0.1I + 0.3b * b', light, (;), (6, 4, 2), 91),
    )
        model = resting(closure; heat, counts)
        step!(model, model.owners, 1 / 4; NB = 2)
        grid = distributed_fourier_grid(counts, LENGTHS; process_grid = ROWS)
        next = resting(closure; heat, counts, grid)
        in_directory() do directory
            @test saved_manifest(save_mpi_checkpoint(directory, model)).schema == schema
            load_mpi_checkpoint!(next, directory; repartition = true)
        end
        step!(next, next.owners, 1 / 8)
        factors = map(CartesianIndices(counts)) do I
            z = -1 / 8 * 2 / 5 * decay(K, Tuple(I) .- 1, counts)
            evalpoly(z, (1, 1, 1 / 2, 1 / 6, 1 / 24))^3
        end
        start = PRESSURE[1][Base.OneTo.(counts)...]
        expected = inverse(factors .* transform(start, -1))
        @test field_error((expected,), (next.fields.pe,)) <= 64eps()
        thermal = hybrid_diagnostics(next, next.owners).electron_thermal
        @test abs(thermal.cumulative.internal_change) <= 64eps() * thermal.initial_energy
    end
end

# On four cells, the wave p = 1 + a cos(kz) has a gradient g only where the pressure is one. The
# flux there is κg/(1 + κ|g|√m/α), because it cannot exceed α/√m.
@testset "The largest heat flux slows the decay of a wave" begin
    κ, m, α, k, h = 0.3, 0.1, 0.02, 2pi / LENGTHS[3], 1 / 4
    limit = (electron_mass = m, alpha = α)
    closure = FieldAlignedFluxLimitedConductingElectrons(7 / 5; along(κ, κ)..., limit...)
    model, wave = resting(closure), a -> cell -> 1 + a * cospi(cell[3] / 2)
    fill_cells!(wave(1 / 4), model.fields.pe)
    step!(init!(model, model.owners), model.owners, h)
    rate(a) = -2 / 5 * κ * k^2 * a / (1 + κ * k * a * sqrt(m) / α)
    r1 = rate(1 / 4)
    r2 = rate(1 / 4 + h / 2 * r1)
    r3 = rate(1 / 4 + h / 2 * r2)
    r4 = rate(1 / 4 + h * r3)
    expected = 1 / 4 + h / 6 * (r1 + 2r2 + 2r3 + r4)
    @test largest_error(wave(expected), model.fields.pe) <= 64eps()

    # No heat flows at one temperature.
    pressure, density = parent(model.fields.pe), parent(model.fields.n)
    copyto!(pressure, density)
    step!(init!(model, model.owners), model.owners, h)
    @test maximum(abs, pressure .- density) <= 64eps()
end

# If all densities are almost one, their terms n log(n) almost vanish. Their sum must keep all
# digits.
@testset "The free energy is rounded once" begin
    model = resting(IsothermalElectrons(0.3); density = 1 + 2.0^-40)
    parts = MPI.gather(sum(n -> n * log(big(n)), parent(model.fields.n)), MPI.COMM_WORLD)
    d = hybrid_diagnostics(model, model.owners)
    RANK == 0 && @test d.electron_free == Float64(0.3 * prod(big, CELLS.dx) * sum(parts))
    # The logarithm of an odd number does not contain that of two.
    fill!(parent(model.fields.n), 3)
    d = hybrid_diagnostics(model, model.owners)
    @test d.electron_free == Float64(0.3 * prod(big, CELLS.dx) * 120 * 3 * log(big(3)))
    cold = resting(IsothermalElectrons(0.0))
    d = hybrid_diagnostics(cold, cold.owners)
    @test (d.electron_free, d.kinetic, d.total) == (0, 0, d.magnetic)
end

# The exact exchange moves the unit field of 60 cells outward by 3/4 of an eps and delivers 15/16
# of the energy. The nearest field would cost 5/4 of it, so the field is rounded toward zero.
@testset "A nearly empty reservoir never delivers more than it has" begin
    energy = 4 / 5 * 60 * prod(CELLS.dx) * eps()
    # The curl of this electric field is a wave of amplitude one.
    unit = (mode = (0, 0, 1), cosine = (LENGTHS[3] / 2pi, 0.0, 0.0), sine = (0.0, 0.0, 0.0))
    antenna = (; unit..., reservoir = (; energy, polarity = 1))
    model = resting(EvolvingElectrons(5 / 3); field = (0, 0, 0), antenna)
    wave = cell -> sinpi(cell[3] / 2)
    fill_cells!(wave, model.fields.B[2])
    step!(init!(model, model.owners), model.owners, 6 / 5 * eps() / sqrt(2 * energy))
    work = antenna_work(model)
    @test work.bounded_rounding && abs(work.last) <= eps() * energy
    @test work.last_rounding_work ≈ -15 / 16 * energy rtol = 0.01
    @test largest_error(wave, model.fields.B[2]) <= eps() / 4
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
