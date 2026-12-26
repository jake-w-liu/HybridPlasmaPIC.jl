# ES and EM carried collisions after every occupied cell crosses the rank seam.
using HybridPlasmaPIC, Test, Random, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_collisions.jl")
include("../support/pencil_collision_statistics.jl")

const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
const MESH = (8, 8, 16)
const BOX = (2.0, 4.0, 32.0)
const DT = 1 / 64
const FAMILIES = (:electrostatic, :electromagnetic)
const GRID = distributed_fourier_grid(MESH, BOX; process_grid = (2, RANKS ÷ 2))

function particles()
    # Two light particles and one heavy particle in each odd z cell.
    # Their common drift in y changes their collision owner. Initially
    # even the two partners of each heavy particle start on different ranks.
    return map(enumerate(((-1, 1, 2), (2, 2, 1)))) do (s, (q, m, count))
        rows = RANK+1:RANKS:8count
        ps = ParticleSet{3,Float64}(length(rows); q, m)
        ps.x[1] .= 1 / 8
        ps.x[2] .= 4 - DT / 4
        ps.x[3] .= 4 .* fld.(rows .- 1, count) .+ 1
        ps.v[2] .= 1 / 2
        ps.v[3] .= s == 1 ? 1 / 2 : -1 / 2
        ps.weight .= 1
        ps.tag .= rows
        assign_global_particle_ids!(ps, rows; species = s)
    end
end

function collision_model(name, species; particles_per_cell = 1, larger_weight = 1, options...)
    a, b = species
    # For a larger list of length two and a reuse count of two the effective
    # density multiplier is one. The second beam case has no reuse.
    coefficient = (a.q * b.q)^2 * larger_weight * particles_per_cell
    logarithm = log(2) / 2 * 8pi * (2 / 3)^2 * (1 / 4) / (coefficient * DT)
    policy = (;
        dt = DT,
        coulomb_log = [0.0 logarithm; logarithm 0.0],
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        angle_law = :exact_mean,
        step_policy = :variable,
    )
    if name === :electrostatic
        inner = distributed_electrostatic_pic(GRID, species; grid_dc = :project)
        return distributed_collisional_electrostatic_pic(inner, species; policy..., options...)
    end
    inner = distributed_empic(GRID, species; grid_dc = :project, c = 2)
    return distributed_collisional_empic(inner, species; policy..., options...)
end

function published(m)
    field = m.inner
    fields, history = if hasproperty(field, :B)
        (
            (field.E..., field.B..., field.J..., field.rho_n, field.rho_np1),
            (m.source_previous_time, m.endpoint_work),
        )
    else
        ((field.E..., field.rho), (m.source_last_dt, m.last_work))
    end
    return contents(
        map(parent, fields),
        m.species,
        m.rng,
        m.busy[],
        field.time[],
        field.step[],
        field.last_dt[],
        field.primed[],
        m.source_time,
        m.source_count,
        m.source_elapsed,
        m.collision_epoch,
        m.phase,
        history,
    )
end

# Counting charge or accepted pairs would miss a lost rejected marker.
function check_markers(species, totals, weights)
    for (s, ps) in enumerate(species)
        counts = zeros(Int, totals[s])
        for tag in ps.tag
            counts[tag] += 1
        end
        @test all(isone, MPI.Allreduce(counts, +, COMM))
        @test ps.id == global_particle_id.(ps.tag; species = s)
        @test all(==(weights[s]), ps.weight)
    end
end

# The first light kick fixes the intermediate heavy velocity by momentum.
# Reconstruct both relative deflections without calling the scattering kernel.
function check_pairs(model, family, stream)
    light, heavy = model.species
    owned = axes(PencilArrays.global_view(model.inner.E[1]))
    cells = map(length, owned)
    @test model.workspace.ncells == prod(cells)
    for (ps, work) in zip(model.species, model.workspace.populations)
        @test length(work.cell) == nparticles(ps)
        @test all(==(DT / 4), ps.x[2])
        for p in eachindex(ps.weight)
            cell = (1, 1, 1 + floor(Int, ps.x[3][p] / 2))
            @test all(map(in, cell, owned))
            coords = cell .- first.(owned) .+ 1
            @test work.cell[p] == LinearIndices(cells)[coords...]
        end
    end
    @test MPI.Allreduce(Int(iszero(nparticles(heavy))), +, COMM) == RANKS ÷ 2
    @test nparticles(light) == 2nparticles(heavy)
    count, worst = 0, 0.0
    a0, b0 = (0.0, 0.5, 0.5), (0.0, 0.5, -0.5)
    for p in eachindex(heavy.tag)
        row = Int(heavy.tag[p])
        cell = LinearIndices(MESH)[1, 1, 2row-1]
        rng = H._coulomb_cell_rng(nothing, random_numbers((family, 0, 1), stream), cell, 1, 2)
        order = rand(rng, 1:2) == 1 ? (2row, 2row - 1) : (2row - 1, 2row)
        b = b0
        for tag in order
            i = only(findall(==(tag), light.tag))
            v = getindex.(light.v, i)
            incoming = a0 .- b
            b = b .- (v .- a0) ./ 2
            outgoing = v .- b
            speed = sqrt(sum(abs2, incoming))
            variance = log(2) / (2speed^3)
            reference = 2(1 - rand(rng, Float64))^tanh(variance) - 1
            rand(rng, Float64) # azimuth
            observed = sum(incoming .* outgoing) / speed^2
            worst = max(worst, abs(reference - observed), abs(sum(abs2, outgoing) - speed^2))
            count += 1
        end
        worst = max(worst, 2maximum(abs, b .- getindex.(heavy.v, p)))
    end
    @test MPI.Allreduce(count, +, COMM) == 16
    defect = MPI.Allreduce(worst, max, COMM)
    @test defect <= 256eps()
    return defect
end

function replay!(source, destination)
    in_directory() do directory
        first = published(source)
        path = save_mpi_checkpoint(directory, source)
        load_mpi_checkpoint!(destination, directory)
        @test isempty(differences(first, published(destination)))
        for model in (source, destination)
            step!(model, model.species, DT / 2)
            @test (model.source_time, model.source_elapsed, model.source_count) ==
                  (3DT / 2, 3 // 128, 2)
        end
        @test isempty(differences(published(source), published(destination)))
        # A bad rank file must leave the newly advanced physical state and
        # every live generator intact, including on peers with good files.
        before = published(destination)
        if RANK == 1
            record = saved_manifest(path)
            file = joinpath(directory, record.generation, record.rank_files[2])
            open(io -> write(io, UInt8(1)), file, "a")
        end
        MPI.Barrier(COMM)
        @test_throws on_rank(1, "checksum") load_mpi_checkpoint!(destination, directory)
        @test isempty(differences(before, published(destination)))
    end
end

@testset "Seam migration, reuse and late rollback in $name" for (family, name) in
                                                                enumerate(FAMILIES)
    stream = name === :electrostatic ? PHILOX : SHA
    model() = collision_model(name, particles(); collision_seed = SEED, collision_stream = stream)
    source = model()
    init!(source, source.species)
    @test all(a -> all(iszero, parent(a)), source.inner.E)
    field = PencilArrays.global_view(source.inner.E[1])
    owns_first = all(map(in, (1, 1, 1), axes(field)))
    receiver = MPI.Allreduce(owns_first ? RANK : -1, max, COMM)
    # Damage the ID of one pair on its *opening* rank. Only the receiving
    # rank sees the duplicate in the collision after drift and migration.
    light = first(source.species)
    ids = copy(light.id)
    second = findfirst(==(2), light.tag)
    if second !== nothing
        @test RANK != receiver
        light.id[second] = light.id[only(findall(==(1), light.tag))]
    end
    damaged = published(source)
    @test_throws on_rank(receiver, "distinct particle IDs") step!(source, source.species, DT)
    @test isempty(differences(damaged, published(source)))
    copyto!(light.id, ids)
    step!(source, source.species, DT)
    check_markers(source.species, (16, 8), (1, 1))
    check_pairs(source, family, stream)
    replay!(source, model())

    # The live generator advances only on ranks receiving at least one cell.
    generator(seed) = name === :electrostatic ? Xoshiro(seed) : MersenneTwister(seed)
    stock(seed) = collision_model(name, particles(); rng = generator(seed + RANK))
    local_stream = stock(17)
    init!(local_stream, local_stream.species)
    draws(m) = rand(deepcopy(m.rng), UInt64, 16)
    original = draws(local_stream)
    step!(local_stream, local_stream.species, DT)
    check_markers(local_stream.species, (16, 8), (1, 1))
    @test (draws(local_stream) != original) == !isempty(first(local_stream.species).weight)
    replay!(local_stream, stock(93))
end

@testset "Unequal weights and independent seeds in $name" for name in FAMILIES
    seeds, count_per_cell = (20261219, 20261223, 20261226), 128
    local_totals = zeros(6)
    for seed in seeds
        species = pencil_beams(COMM, count_per_cell)
        model = collision_model(
            name,
            species;
            particles_per_cell = count_per_cell,
            larger_weight = 3,
            collision_seed = seed,
        )
        init!(model, species)
        step!(model, species, DT)
        check_markers(species, (8count_per_cell, 8count_per_cell), (1, 3))
        light, heavy = species
        @test pencil_beam_recoils(light, heavy)
        n = nparticles(light)
        # The light and heavy masses including weights are 1 and 6.
        squares(ps) = sum(v -> sum(abs2, v), ps.v)
        local_totals .+= (
            sum(light.v[3]) - n / 2,
            count(<(-1 / 6), light.v[3]),
            count(!=(-0.5), heavy.v[3]),
            count(>(-1 / 6), heavy.v[3]),
            sum(light.v[3]) + 6sum(heavy.v[3]) + 5n / 2,
            (squares(light) + 6squares(heavy)) / 2 - 7n / 8,
        )
    end
    total = 8count_per_cell * length(seeds)
    means = MPI.Allreduce(local_totals, +, COMM) ./ total
    # cos(theta) < 0 has probability 1/8. A third of the heavy markers
    # accept independently. Its joint probability with a recoil is 1/24.
    expected = (-1 / 3, 1 / 8, 1 / 3, 1 / 24, 0, 0)
    variances = (1 / 15, 7 / 64, 2 / 9, 23 / 576, 16 / 45, 16 / 45 / 36)
    for (sample, target, variance) in zip(means, expected, variances)
        @test abs(sample - target) <= 6sqrt(variance / total)
    end
end
