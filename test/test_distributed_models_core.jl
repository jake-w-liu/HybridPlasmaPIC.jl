using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

include("distributed_model_helpers.jl")

# Actual physical-pencil models (not the replicated MPI reference). A dyadic
# charged CIC load gives an exact initial density oracle; vacuum Maxwell has an
# analytic single-mode KDK oracle.
function _pencil_charged_species(comm)
    ps = ParticleSet{3,Float64}(MPI.Comm_rank(comm) == 0 ? 64 : 0; q = 1, m = 1)
    pattern = (1, 0, -1, 0)
    if MPI.Comm_rank(comm) == 0
        p = 0
        for k = 0:3, j = 0:3, i = 0:3
            p += 1
            ps.x[1][p], ps.x[2][p], ps.x[3][p] = ((i + 7 / 8) / 4, (j + 7 / 8) / 4, (k + 7 / 8) / 4)
            for c = 1:3
                ps.v[c][p] = 2
            end
            ps.weight[p] = (1 + pattern[i+1] / 8) / 64
            ps.id[p], ps.tag[p] = UInt64(p), UInt32(17 + p)
        end
    end
    return [ps]
end

function _pencil_initial_density(density, background)
    pattern = (1, 0, -1, 0)
    values = PencilArrays.global_view(density)
    for I in CartesianIndices(values)
        # CIC weights are 1/8 and 7/8 on each axis. Uniform y/z sums are one;
        # x receives its own marker and the preceding cell's marker.
        expected = background + (pattern[I[1]] + 7 * pattern[mod1(I[1] - 1, 4)]) / 64
        @test values[I] == expected
    end
end

Base.@nospecializeinfer function _pencil_inventory(@nospecialize(species), field, comm)
    counts = zeros(Int, 64)
    owned = PencilArrays.range_local(field, PencilArrays.LogicalOrder())
    pattern = (1, 0, -1, 0)
    for ps in species
        @test ps.q == ps.m == 1
        for p in eachindex(ps.weight)
            valid_id = 1 <= ps.id[p] <= 64
            @test valid_id
            if valid_id
                id = Int(ps.id[p])
                counts[id] += 1
                @test ps.tag[p] == UInt32(17 + id)
                @test ps.weight[p] == (1 + pattern[mod1(id, 4)] / 8) / 64
            end
            for d = 1:3
                @test 0 <= ps.x[d][p] < 1
                @test floor(Int, 4 * ps.x[d][p]) + 1 in owned[d]
                @test isfinite(ps.v[d][p])
            end
        end
    end
    @test MPI.Allreduce(counts, +, comm) == ones(Int, 64)
    return nothing
end

_pencil_magnitude(fields, comm) =
    MPI.Allreduce(maximum(a -> maximum(abs, parent(a)), fields), MPI.MAX, comm)

# Only the deliberately injected validation boundary captures expected errors;
# unexpected runtime failures propagate instead of becoming a successful check.
function _pencil_caught(f)
    try
        f()
        return nothing
    catch err
        err isa Union{ArgumentError,ErrorException} || rethrow()
        return err
    end
end

Base.@nospecializeinfer function _pencil_reject_step(
    @nospecialize(advance),
    @nospecialize(fields),
    @nospecialize(species),
    @nospecialize(phase),
    @nospecialize(caches),
    comm,
)
    before = _pencil_boundary(fields, species, phase, caches)
    origin = MPI.Comm_rank(comm) == 1
    caught = _pencil_caught(() -> advance(origin ? -1 / 32 : 1 / 32))
    @test caught isa (origin ? ArgumentError : ErrorException)
    if !origin && caught isa ErrorException
        @test occursin("failed on another rank", sprint(showerror, caught))
    end
    @test isequal(_pencil_boundary(fields, species, phase, caches), before)
    @test MPI.Allreduce(1, +, comm) == MPI.Comm_size(comm)
    return nothing
end

# Corrupt only the final rank file after a successful save: failure occurs in
# late rank preparation, after the other ranks reached a ready restore state.
Base.@nospecializeinfer function _pencil_reject_rank_restore(
    @nospecialize(model),
    @nospecialize(fields),
    @nospecialize(species),
    @nospecialize(phase),
    @nospecialize(caches),
    directory,
    comm,
)
    origin = MPI.Comm_rank(comm) == MPI.Comm_size(comm) - 1
    damage =
        HybridPlasmaPIC._mpi_collective_stage(comm, "rank corruption control", "damage file") do
            origin || return nothing
            generation = only(filter(isdir, readdir(directory; join = true)))
            path = joinpath(
                generation,
                HybridPlasmaPIC._mpi_checkpoint_rank_filename(MPI.Comm_rank(comm) + 1),
            )
            size = filesize(path)
            open(path, "a") do file
                write(file, UInt8(0))
            end
            return (path, size)
        end
    try
        before = _pencil_boundary(fields, species, phase, caches)
        caught = _pencil_caught(() -> load_mpi_checkpoint!(model, directory))
        @test caught isa (origin ? ArgumentError : ErrorException)
        if caught isa Exception
            marker = origin ? "rank checksum mismatch" : "failed on another rank"
            @test occursin(marker, sprint(showerror, caught))
        end
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)
        # The damage also blocks a replacement, which keeps the old generation.
        root = MPI.Comm_rank(comm) == 0
        blocked = _pencil_caught(() -> save_mpi_checkpoint(directory, model))
        @test blocked isa (root ? ArgumentError : ErrorException)
        if blocked isa Exception
            marker = root ? "superseded" : "failed on another rank"
            @test occursin(marker, sprint(showerror, blocked))
        end
        @test count(isdir, readdir(directory; join = true)) == 1
        @test MPI.Allreduce(1, +, comm) == MPI.Comm_size(comm)
    finally
        MPI.Barrier(comm)
        HybridPlasmaPIC._mpi_collective_stage(comm, "rank corruption control", "repair file") do
            damage === nothing && return nothing
            path, size = damage
            open(path, "r+") do file
                truncate(file, size)
            end
        end
    end
    return nothing
end

Base.@nospecializeinfer function _pencil_checkpoint_continuation(
    @nospecialize(advance),
    @nospecialize(model),
    @nospecialize(fields),
    @nospecialize(species),
    @nospecialize(phase),
    @nospecialize(caches),
    comm,
)
    saved = _pencil_boundary(fields, species, phase, caches)
    owners, parents = collect(species), map(parent, fields)
    directory = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : "", 0, comm)
    try
        manifest = save_mpi_checkpoint(directory, model)
        @test isfile(manifest)
        @test advance(3 / 128) === model
        expected = _pencil_boundary(fields, species, phase, caches)
        _pencil_reject_rank_restore(model, fields, species, phase, caches, directory, comm)
        # Poison replaceable values, local lengths and cached counts; restore
        # must rebuild them inside the same destination objects.
        foreach(a -> fill!(parent(a), NaN), fields)
        model.time[], model.step[] = NaN, -1
        for ps in species
            foreach(empty!, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
            ps.q, ps.m = NaN, NaN
        end
        if !isempty(species)
            model.initialized[], model.primed[], model.last_dt[] = false, true, NaN
            hasproperty(model, :_population_counts) && fill!(model._population_counts, -1)
        end
        @test load_mpi_checkpoint!(model, directory) === model
        @test isequal(_pencil_boundary(fields, species, phase, caches), saved)
        @test all(i -> parent(fields[i]) === parents[i], eachindex(fields))
        @test model.time === phase[end-1] && model.step === phase[end]
        if !isempty(species)
            @test all(
                s -> model.owners[s] === owners[s] && species[s] === owners[s],
                eachindex(species),
            )
            @test model.initialized === phase[1] && model.primed === phase[2]
            @test model.last_dt === phase[3] && model._species_scalars === caches[1]
            if hasproperty(model, :_population_counts)
                @test model._population_counts === caches[2]
            end
        end
        @test advance(3 / 128) === model
        @test isequal(_pencil_boundary(fields, species, phase, caches), expected)
        @test model.time[] == 7 / 128 && model.step[] == 2
        @test all(a -> all(isfinite, parent(a)), fields)
        # A replacement leaves one generation and an unchanged live state.
        @test save_mpi_checkpoint(directory, model) == manifest
        @test count(isdir, readdir(directory; join = true)) == 1
        @test isequal(_pencil_boundary(fields, species, phase, caches), expected)
        @test load_mpi_checkpoint!(model, directory) === model
        @test isequal(_pencil_boundary(fields, species, phase, caches), expected)
    finally
        MPI.Barrier(comm)
        MPI.Comm_rank(comm) == 0 && rm(directory; recursive = true)
    end
    return nothing
end

Base.@nospecializeinfer function _pencil_particle_lifecycle(
    @nospecialize(advance),
    @nospecialize(diagnose),
    @nospecialize(model),
    @nospecialize(fields),
    @nospecialize(species),
    @nospecialize(caches),
    comm,
)
    phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
    @test model.initialized[] && !model.primed[]
    @test model.time[] == model.last_dt[] == model.step[] == 0
    @test MPI.Allreduce(Int(!isempty(species[1].weight)), +, comm) == MPI.Comm_size(comm)
    _pencil_inventory(species, fields[1], comm)
    owners = copy(species)
    before = _pencil_boundary(fields, species, phase, caches)
    @test advance(0.0) === model
    @test isequal(_pencil_boundary(fields, species, phase, caches), before)
    _pencil_reject_step(advance, fields, species, phase, caches, comm)
    identifiers = Set(species[1].id)
    @test advance(1 / 32) === model
    @test model.primed[] && model.last_dt[] == model.time[] == 1 / 32
    @test model.step[] == 1
    @test !isequal(_pencil_boundary(fields, species, phase, caches), before)
    @test all(s -> species[s] === owners[s] && model.owners[s] === owners[s], eachindex(species))
    changed_fields = any(i -> !isequal(parent(fields[i]), before[1][i]), eachindex(fields))
    accelerated = any(ps -> any(a -> any(!=(2), a), ps.v), species)
    @test MPI.Allreduce(Int(changed_fields), MPI.MAX, comm) == 1
    @test MPI.Allreduce(Int(accelerated), MPI.MAX, comm) == 1
    @test all(a -> all(isfinite, parent(a)), fields)
    @test MPI.Allreduce(Int(Set(species[1].id) != identifiers), MPI.MAX, comm) == 1
    _pencil_inventory(species, fields[1], comm)
    diagnostics = diagnose()
    @test diagnostics.particle_count == 64 && diagnostics.particle_charge == 1
    @test diagnostics.time == 1 / 32 && diagnostics.step == 1
    @test diagnostics.velocity_time_offset == -1 / 64
    @test isfinite(diagnostics.kinetic) && isfinite(diagnostics.total)
    if hasproperty(diagnostics, :physical_neutrality_residual)
        @test diagnostics.physical_neutrality_residual == 0
    end
    _pencil_checkpoint_continuation(advance, model, fields, species, phase, caches, comm)
    _pencil_inventory(species, fields[1], comm)
    @test all(s -> species[s] === owners[s] && model.owners[s] === owners[s], eachindex(species))
    return nothing
end

@testset "Actual-pencil charged model lifecycles" begin
    ensure_mpi_initialized!()
    comm = MPI.COMM_WORLD
    @test MPI.Comm_size(comm) in (2, 4, 8)
    @testset "Electrostatic" begin
        g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
        species = _pencil_charged_species(comm)
        owner = species[1]
        model = distributed_electrostatic_pic(
            g,
            species;
            grid_dc = :project,
            background_charge = -1.0,
            charge_rtol = 0.0,
        )
        @test init_espic!(model, species) === model
        @test species[1] === owner && model.owners[1] === owner
        _pencil_initial_density(model.rho, 0.0)
        @test _pencil_magnitude(model.E, comm) > 0
        _pencil_particle_lifecycle(
            h -> step_espic!(model, species, h),
            () -> electrostatic_diagnostics(model, species),
            model,
            (model.E..., model.rho),
            species,
            (model._species_scalars,),
            comm,
        )
    end
    @testset "Electromagnetic" begin
        g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
        species = _pencil_charged_species(comm)
        owner = species[1]
        model = distributed_empic(
            g,
            species;
            grid_dc = :project,
            c = 1.0,
            background_charge = -1.0,
            charge_rtol = 0.0,
        )
        _pencil_fill_mode!(model.E[2], i -> cospi(i[1] / 2) / 64)
        _pencil_fill_mode!(model.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
        @test init_empic!(model, species) === model
        @test species[1] === owner && model.owners[1] === owner
        _pencil_initial_density(model.rho_n, 0.0)
        _pencil_initial_density(model.rho_np1, 0.0)
        @test _pencil_magnitude(model.J, comm) == 0
        @test 1 / 32 < maxwell_cfl(model)
        fields = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
        _pencil_particle_lifecycle(
            h -> step_empic!(model, species, h),
            () -> electromagnetic_diagnostics(model, species),
            model,
            fields,
            species,
            (model._species_scalars, model._population_counts),
            comm,
        )
        @test _pencil_magnitude(model.J, comm) > 0
    end
    @testset "Isothermal hybrid" begin
        g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
        species = _pencil_charged_species(comm)
        owner = species[1]
        physics = HybridModel(IsothermalElectrons(1 / 8); nfloor = 1 / 16)
        model = distributed_hybrid(g, species, physics)
        f = model.fields
        _pencil_fill_mode!(f.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 64)
        @test init!(model, species) === model
        @test species[1] === owner && model.owners[1] === owner
        _pencil_initial_density(f.n, 1.0)
        @test parent(f.pe) == parent(f.n) ./ 8
        @test _pencil_magnitude(f.gradp, comm) > 0
        fields = (f.B..., f.E..., f.n, f.ui..., f.pe, f.J..., f.gradp..., f.ninv)
        _pencil_particle_lifecycle(
            h -> step!(model, species, h; NB = 2),
            () -> hybrid_diagnostics(model, species),
            model,
            fields,
            species,
            (model._species_scalars, model._population_counts),
            comm,
        )
        @test all(value -> value >= model.nfloor, parent(f.n))
    end
end

@testset "Actual-pencil hybrid Ohm products outside the normal range" begin
    comm = MPI.COMM_WORLD
    tiny = sqrt(floatmin(Float64)) / 1024
    function uniform_model(B, velocity)
        g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
        ions = _pencil_charged_species(comm)
        ps = only(ions)
        fill!(ps.weight, 1 / 64)
        for c = 1:3
            fill!(ps.v[c], velocity[c])
        end
        hybrid = distributed_hybrid(g, ions, HybridModel(IsothermalElectrons(0.0)))
        for c = 1:3
            fill!(parent(hybrid.fields.B[c]), B[c])
        end
        return init!(hybrid, ions), ions
    end
    model, species = uniform_model((0.0, 0.0, tiny), (tiny, 0.0, 0.0))
    @test_throws "underflows" step!(model, species, 1 / 32)
    # One product underflows beside a normal one, so the uniform state is stationary.
    model, species = uniform_model((1.0, 0.0, tiny), (tiny, 0.0, 1 / 8))
    step!(model, species, 1 / 32)
    @test all(value -> abs(value + 1 / 8) <= 128eps(), parent(model.fields.E[2]))
    @test all(value -> abs(value - 1) <= 128eps(), parent(model.fields.B[1]))
end

@testset "Actual-pencil vacuum Maxwell mode and continuation" begin
    comm = MPI.COMM_WORLD
    g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
    model = distributed_maxwell_vacuum(g; c = 1.0)
    e, b, h, k = 1 / 16, 1 / 32, 1 / 32, 2pi
    _pencil_fill_mode!(model.fields.E[2], i -> e * cospi(i[1] / 2))
    _pencil_fill_mode!(model.fields.B[3], i -> b * sinpi(i[1] / 2))
    fields, phase = (model.fields.E..., model.fields.B...), (model.time, model.step)
    advance(dt) = step_maxwell!(model, dt)
    _pencil_reject_step(advance, fields, (), phase, (), comm)
    @test h < maxwell_cfl(model)
    @test advance(h) === model
    # For E_y=e*cos(kx), B_z=b*sin(kx), curls close on these two
    # amplitudes. Allow FFT/three-stage normwise roundoff, not time error.
    bhalf = b + h * k * e / 2
    enew = e - h * k * bhalf
    bnew = bhalf + h * k * enew / 2
    tolerance = 128 * eps(Float64) * (abs(e) + abs(b) + abs(h * k * e))
    E = map(PencilArrays.global_view, model.fields.E)
    B = map(PencilArrays.global_view, model.fields.B)
    for I in CartesianIndices(E[1])
        @test abs(E[2][I] - enew * cospi((I[1] - 1) / 2)) <= tolerance
        @test abs(B[3][I] - bnew * sinpi((I[1] - 1) / 2)) <= tolerance
        @test abs(E[1][I]) <= tolerance && abs(E[3][I]) <= tolerance
        @test abs(B[1][I]) <= tolerance && abs(B[2][I]) <= tolerance
    end
    diagnostics = distributed_maxwell_diagnostics(model)
    @test diagnostics.time == h && diagnostics.step == 1
    @test isfinite(diagnostics.energy) && diagnostics.energy > 0
    @test diagnostics.max_divE <= tolerance && diagnostics.max_divB <= tolerance
    _pencil_checkpoint_continuation(advance, model, fields, (), phase, (), comm)
end

# Independent inverse-DFT sample at the origin. The density puts 7/8 on the
# origin plane and 1/8 on its previous or next neighbor along each axis. Its
# box-volume particle weight cancels the inverse transform normalization.
function _pencil_corner_poisson(n, neighbor)
    field = zeros(3)
    for I in CartesianIndices(n)
        m = ntuple(d -> I[d] - 1, 3)
        theta = ntuple(d -> 2π * (m[d] <= n[d] ÷ 2 ? m[d] : m[d] - n[d]) / n[d], 3)
        k = ntuple(d -> 2m[d] == n[d] ? 0.0 : theta[d], 3)
        k2 = sum(abs2, k)
        iszero(k2) && continue
        source = prod(angle -> 7 / 8 + cis(-neighbor * angle) / 8, theta)
        for d = 1:3
            field[d] += real(-im * k[d] * source / k2)
        end
    end
    return field
end

@testset "Actual-pencil thin unequal partitions and periodic corner migration" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    py, pz = Int.(MPI.Dims_create(MPI.Comm_size(comm), (Cint(0), Cint(0))))
    n = (4, py + 1, pz + 1)
    g = distributed_fourier_grid(n, Float64.(n); comm)
    species = [ParticleSet{3,Float64}(rank == 0 ? 1 : 0; q = 1, m = 1)]
    ps = only(species)
    if rank == 0
        for d = 1:3
            ps.x[d][1] = n[d] - 1 / 8
            ps.v[d][1] = 2
        end
        ps.weight[1] = prod(n)
        ps.id[1], ps.tag[1] = UInt64(19), UInt32(7)
    end
    model = distributed_electrostatic_pic(g, species; grid_dc = :project, background_charge = -1.0)
    @test init_espic!(model, species) === model
    owned = PencilArrays.range_local(model.rho, PencilArrays.LogicalOrder())
    @test owned[1] == 1:n[1]
    for (d, split) in ((2, py), (3, pz))
        width = length(owned[d])
        if split > 1
            @test MPI.Allreduce(width, min, comm) == 1
            @test MPI.Allreduce(width, max, comm) == 2
        else
            @test width == n[d]
        end
    end

    rho = PencilArrays.global_view(model.rho)
    E = map(PencilArrays.global_view, model.E)
    volume = prod(n)
    tolerance = 256eps(Float64) * volume
    for neighbor in (-1, 1)
        if neighbor == 1
            # Periodic Poisson with adjoint CIC exerts zero self-force in exact
            # arithmetic: the real-space odd field kernel cancels pairwise over
            # the common scatter/gather weights. The drift is +1/4 in every axis.
            @test step_espic!(model, species, 1 / 8) === model
        end
        tail = neighbor == -1 ? n : (2, 2, 2)
        for I in CartesianIndices(rho)
            expected = volume * prod(d -> I[d] == 1 ? 7 / 8 : I[d] == tail[d] ? 1 / 8 : 0, 1:3) - 1
            @test abs(rho[I] - expected) <= (neighbor == -1 ? 0 : tolerance)
        end
        if all(r -> 1 in r, owned)
            expected = _pencil_corner_poisson(n, neighbor)
            @test all(d -> abs(E[d][1, 1, 1] - expected[d]) <= tolerance, 1:3)
            @test any(d -> abs(expected[d]) > tolerance, 1:3)
        end
        anchor = neighbor == -1 ? n : (1, 1, 1)
        owner = all(d -> anchor[d] in owned[d], 1:3)
        @test length(ps.weight) == Int(owner)
        if owner
            for d = 1:3
                # Initially exact dyadic coordinates; after the crossed seam,
                # allow only roundoff in the vanishing discrete self-force.
                position = neighbor == -1 ? n[d] - 1 / 8 : 1 / 8
                @test abs(ps.x[d][1] - position) <= tolerance
                @test abs(ps.v[d][1] - 2) <= tolerance
            end
            @test only(ps.id) == 19 && only(ps.tag) == 7 && only(ps.weight) == volume
        end
        report = electrostatic_diagnostics(model, species)
        @test report.particle_count == 1
        @test report.particle_charge == volume && report.background_charge == -volume
        @test iszero(report.physical_neutrality_residual)
    end
end

# Global bitwise oracle on the 4^3 fixture: each rank contributes only its
# disjoint field cells and marker-ID columns, so an unsigned sum keeps raw bits.
Base.@nospecializeinfer function _pencil_global_es_snapshot(
    @nospecialize(model),
    @nospecialize(species),
    comm,
)
    fields = zeros(UInt64, 4, 4, 4, 4)
    particles = zeros(UInt64, 9, 64)
    if model !== nothing
        for (c, field) in enumerate((model.E..., model.rho))
            view = PencilArrays.global_view(field)
            for I in CartesianIndices(view)
                fields[Tuple(I)..., c] = reinterpret(UInt64, view[I])
            end
        end
        ps = only(species)
        for (p, id) in enumerate(ps.id)
            for d = 1:3
                particles[d, id] = reinterpret(UInt64, ps.x[d][p])
                particles[d+3, id] = reinterpret(UInt64, ps.v[d][p])
            end
            particles[7, id] = reinterpret(UInt64, ps.weight[p])
            particles[8, id] = UInt64(ps.tag[p])
            particles[9, id] += 1
        end
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

@testset "Actual-pencil electrostatic restart on more ranks" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    half = MPI.Comm_size(comm) ÷ 2
    source_comm = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
    directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
    source, source_species = nothing, nothing
    try
        if rank < half
            g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm = source_comm)
            source_species = _pencil_charged_species(source_comm)
            source = distributed_electrostatic_pic(
                g,
                source_species;
                grid_dc = :project,
                background_charge = -1.0,
            )
            init_espic!(source, source_species)
            step_espic!(source, source_species, 1 / 32)
            save_mpi_checkpoint(directory, source)
        end
        MPI.Barrier(comm)
        expected = _pencil_global_es_snapshot(source, source_species, comm)
        g = distributed_fourier_grid((4, 4, 4), (1.0, 1.0, 1.0); comm)
        species = [ParticleSet{3,Float64}(0; q = 1, m = 1)]
        model =
            distributed_electrostatic_pic(g, species; grid_dc = :project, background_charge = -1.0)
        fields = (model.E..., model.rho)
        phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
        caches = (model._species_scalars,)
        before = _pencil_boundary(fields, species, phase, caches)
        @test_throws ArgumentError load_mpi_checkpoint!(model, directory)
        # Ranks that disagree on `repartition` fail collectively.
        inconsistent =
            _pencil_caught(() -> load_mpi_checkpoint!(model, directory; repartition = rank != 0))
        @test inconsistent isa (rank == 0 ? ErrorException : ArgumentError)
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)

        # Rewrite the first source file with cyclically permuted parent arrays
        # and real digests (same physical checkpoint), then corrupt it by one byte.
        legacy_box = if rank == 0
            ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
            manifest_path = joinpath(directory, ext._PENCIL_ES_POLICY.manifest)
            manifest = ext._pencil_es_manifest(manifest_path, source, half)
            path = joinpath(directory, manifest.generation, manifest.rank_files[1])
            state = ext._pencil_checkpoint_rank_state(path, manifest.rank_sha256[1], ext._PENCIL_ES_POLICY.label)
            inverse_order = ntuple(d -> findfirst(==(d), state.permutation)::Int, 3)
            order = (2, 3, 1)
            reorder(array) = permutedims(permutedims(array, inverse_order), order)
            data = (E = map(reorder, state.fields.E), rho = reorder(state.fields.rho))
            permuted =
                merge(state, (permutation = order, parent_size = size(data.rho), fields = data))
            HybridPlasmaPIC._atomic_serialize(path, permuted)
            digests = Base.setindex(manifest.rank_sha256, ext._pencil_checkpoint_file_digest(path, ext._PENCIL_ES_POLICY.label), 1)
            HybridPlasmaPIC._atomic_serialize(
                manifest_path,
                ext._pencil_checkpoint_envelope(merge(manifest, (rank_sha256 = digests,)), ext._PENCIL_ES_POLICY),
            )
            saved_length = filesize(path)
            open(path, "a") do file
                write(file, UInt8(0))
            end
            (manifest.owned_ranges[1], path, saved_length)
        else
            nothing
        end
        box, path, saved_length = MPI.bcast(legacy_box, 0, comm)
        own = PencilArrays.range_local(model.rho, PencilArrays.LogicalOrder())
        overlaps = all(d -> !isdisjoint(own[d], box[d]), 1:3)
        corrupt = _pencil_caught(() -> load_mpi_checkpoint!(model, directory; repartition = true))
        @test corrupt isa (overlaps ? ArgumentError : ErrorException)
        @test isequal(_pencil_boundary(fields, species, phase, caches), before)
        MPI.Barrier(comm)
        if rank == 0
            open(path, "r+") do file
                truncate(file, saved_length)
            end
        end
        MPI.Barrier(comm)
        @test load_mpi_checkpoint!(model, directory; repartition = true) === model
        @test model.initialized[] && model.primed[]
        @test model.step[] == 1 && model.time[] == model.last_dt[] == 1 / 32
        @test _pencil_global_es_snapshot(model, species, comm) == expected
        _pencil_inventory(species, model.rho, comm)

        # Continue both layouts; FFT/gather rounding may differ across pencils.
        if source !== nothing
            step_espic!(source, source_species, 3 / 128)
        end
        next_source = _pencil_global_es_snapshot(source, source_species, comm)
        step_espic!(model, species, 3 / 128)
        next_dest = _pencil_global_es_snapshot(model, species, comm)
        @test model.step[] == 2 && model.time[] == 7 / 128 && model.last_dt[] == 3 / 128
        @test next_dest[2][7:9, :] == next_source[2][7:9, :]
        for (dest, reference) in
            ((next_dest[1], next_source[1]), (next_dest[2][1:6, :], next_source[2][1:6, :]))
            values, oracle = reinterpret(Float64, dest), reinterpret(Float64, reference)
            @test maximum(abs, values .- oracle) <= 2048eps(Float64) * max(1, maximum(abs, oracle))
        end
        _pencil_inventory(species, model.rho, comm)
    finally
        MPI.Barrier(comm)
        rank == 0 && rm(directory; recursive = true)
        rank < half && MPI.free(source_comm)
    end
end

include("test_distributed_maxwell_repartition.jl")
include("test_distributed_empic_repartition.jl")
include("test_distributed_hybrid_repartition.jl")
include("test_distributed_live_repartition.jl")
