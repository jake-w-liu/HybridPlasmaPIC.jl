# Three charges cancel at each cell centre. Each species has a counterpropagating
# pair along its own axis and a zero-weight spectator. The first drift stays in
# one cell. Linear CIC weights of opposite displacements add to twice the opening
# weights, so both the first and second electrostatic kicks vanish exactly.
const CHANNEL_BOX = ((8, 8, 8), (2.0, 4.0, 16.0))
const CHANNEL_PLANES = 1:2:8
const CHANNEL_DT = 1 / 32

function channel_particles()
    factors = [(-3, 1), (1, 2), (2, 4)]
    return map(enumerate(factors)) do (s, (q, m))
        ps = ParticleSet{3,Float64}(3length(CHANNEL_PLANES); q, m)
        for (j, z) in enumerate(CHANNEL_PLANES), k = 1:3
            i = 3(j - 1) + k
            ps.x[1][i], ps.x[2][i], ps.x[3][i] = 1 / 8, 1 / 4, 2z - 1
            ps.v[s][i] = (0.5, -0.5, 0.25)[k]
            ps.weight[i] = k == 3 ? 0.0 : 1.0
            ps.tag[i] = i
        end
        assign_global_particle_ids!(ps; species = s)
    end
end

# Set each channel's isolated angular variance to log(2)/2. The relative speed
# is 1 for self pairs and sqrt(1/2) for unlike pairs. Every cell has volume 1/4.
function channel_logs(species)
    logs = zeros(3, 3)
    for a = 1:3, b = a:3
        p, q = species[a], species[b]
        reduced = p.m * q.m / (p.m + q.m)
        speed, partners = a == b ? (1.0, 1) : (sqrt(0.5), 2)
        numerator = log(2) / 2 * 8π * RATES.epsilon0^2 * reduced^2 * speed^3 / 4
        denominator = (p.q * q.q)^2 * partners * CHANNEL_DT * RATES.weight_to_number
        logs[a, b] = logs[b, a] = numerator / denominator
    end
    return logs
end

function channel_model(grid, species, logs)
    inner = distributed_electrostatic_pic(grid, species; grid_dc = :project)
    return distributed_collisional_electrostatic_pic(
        inner,
        species;
        RATES...,
        dt = CHANNEL_DT,
        angle_law = :exact_mean,
        coulomb_log = logs,
        collision_seed = SEED,
    )
end

function channel_first(grid, original, logs)
    # Split each pair across initial ranks. A second initialization selects epoch 1.
    model = channel_model(grid, share(original, Int(MPI.Comm_size(grid.fft.comm))), logs)
    init!(model, model.species)
    init!(model, model.species)
    @test all(f -> all(iszero, parent(f)), model.inner.E)
    step!(model, model.species, CHANNEL_DT)
    @test all(f -> all(iszero, parent(f)), model.inner.E)
    return model
end

function channel_save(comm, directory)
    grid = distributed_fourier_grid(CHANNEL_BOX...; comm, process_grid = (1, 2))
    original = channel_particles()
    model = channel_first(grid, original, channel_logs(original))
    save_mpi_checkpoint(directory, model)
end

# Identify the expected rows from the rank's field axes. All six positive
# markers in a cell have combined kinetic energy 7/4. Even if one acquired
# it all, two drifts would keep it within the narrowest cell (half-width 1/8).
function channel_rows(model, expected, step)
    @test (model.collision_epoch, model.source_count, model.source_time) ==
          (1, step, step * CHANNEL_DT)
    field = PencilArrays.global_view(model.inner.rho)
    indices = Int[]
    for (j, z) in enumerate(CHANNEL_PLANES)
        1 in axes(field, 2) && z in axes(field, 3) && append!(indices, (3j-2):3j)
    end
    return map(model.species, expected) do actual, all_rows
        rows = H._subset_particles(actual, sortperm(actual.id))
        reference = H._subset_particles(all_rows, indices)
        @test (rows.q, rows.m) == (reference.q, reference.m)
        @test (rows.id, rows.tag, rows.weight) == (reference.id, reference.tag, reference.weight)
        (rows, reference)
    end
end

# For each predicted pair check its own momentum, kinetic energy and deflection.
# A global sum could hide a partner exchange between two cells or species.
function channel_pairs(model, original, a, b)
    rows = channel_rows(model, original, 1)
    for (s, (after, before)) in enumerate(rows)
        for c = 1:3
            @test after.x[c] == before.x[c] .+ CHANNEL_DT .* before.v[c]
        end
        changed = [getindex.(after.v, i) != getindex.(before.v, i) for i in eachindex(after.id)]
        @test changed == ((s == a || s == b) .& (before.weight .> 0))
    end
    incoming(s, i) = getindex.(rows[s][2].v, i)
    outgoing(s, i) = getindex.(rows[s][1].v, i)
    ma, mb = original[a].m, original[b].m
    count, worst = 0, 0.0
    for start = 1:3:nparticles(rows[a][1])
        plane = CHANNEL_PLANES[cld(Int(rows[a][1].tag[start]), 3)]
        cell = LinearIndices(model.g.n)[1, 1, plane]
        # Carried ES, epoch 1, first source step. A two-row Fisher–Yates
        # shuffle consumes one integer per species, followed by two draws per pair.
        rng = H._coulomb_cell_rng(nothing, random_numbers((1, 1, 1)), cell, a, b)
        order() = rand(rng, 1:2) == 1 ? (start + 1, start) : (start, start + 1)
        x = order()
        pairs = a == b ? (x,) : zip(x, order())
        for (i, j) in pairs
            p, q = incoming(a, i), incoming(b, j)
            u, v = outgoing(a, i), outgoing(b, j)
            momentum = ma .* (u .- p) .+ mb .* (v .- q)
            energy = ma * (sum(abs2, u) - sum(abs2, p)) + mb * (sum(abs2, v) - sum(abs2, q))
            # tanh(log(2)/2) = 1/3, so the half-angle cosine squared is a cube root.
            cosine = sum((u .- v) .* (p .- q)) / sum(abs2, p .- q)
            predicted = 2cbrt(1 - rand(rng, Float64)) - 1
            rand(rng, Float64) # azimuth
            worst = max(worst, maximum(abs, momentum), abs(energy), abs(cosine - predicted))
            count += 1
        end
    end
    comm = model.g.fft.comm
    total = MPI.Allreduce(count, +, comm)
    @test total == length(CHANNEL_PLANES) * (a == b ? 1 : 2)
    return total, MPI.Allreduce(worst, max, comm)
end

function pencil_channels(comm, directory)
    ranks = Int(MPI.Comm_size(comm))
    grid = distributed_fourier_grid(CHANNEL_BOX...; comm, process_grid = (2, ranks ÷ 2))
    original = channel_particles()
    logs = channel_logs(original)
    counts, worst = Int[], 0.0
    for a = 1:3, b = a:3
        isolated = zeros(3, 3)
        isolated[a, b] = isolated[b, a] = logs[a, b]
        model = channel_first(grid, original, isolated)
        pairs, defect = channel_pairs(model, original, a, b)
        push!(counts, pairs)
        worst = max(worst, defect)
    end
    # Relative speeds are at least sqrt(1/2), masses at most 4. Allow rounding
    # of the angle, the rotation, two mass updates and the three-component sums.
    @test worst <= 64eps()

    # All six channels in one step. Replay the saved and following stages with
    # the serial cell operator, ordered by ID, on the exact free-flight orbits.
    model = channel_model(grid, without_particles(original), logs)
    load_mpi_checkpoint!(model, directory; repartition = true)
    loads = MPI.Allgather(nparticles(first(model.species)), comm)
    @test count(iszero, loads) == ranks ÷ 2
    @test all(f -> all(iszero, parent(f)), model.inner.E)
    cells = FourierGrid(CHANNEL_BOX...)
    for k = 1:2
        k == 2 && step!(model, model.species, CHANNEL_DT)
        for ps in original, c = 1:3
            ps.x[c] .+= CHANNEL_DT .* ps.v[c]
        end
        collide_coulomb!(
            original,
            cells,
            CHANNEL_DT;
            RATES...,
            coulomb_log = logs,
            angle_law = :exact_mean,
            rng = random_numbers((1, 1, k)),
        )
        for (actual, expected) in channel_rows(model, original, k)
            @test actual.x == expected.x
            @test actual.v == expected.v
        end
    end
    return (; ranks, loads, counts, worst, continued_step = model.source_count)
end
