# Each beam fills eight alternate z cells in the first y pencil. Give every rank some of
# every cell, then let the field solver migrate them. Half of the ranks end up empty.
function pencil_beams(comm, per_cell)
    ids = (MPI.Comm_rank(comm)+1):MPI.Comm_size(comm):(8per_cell)
    return map(enumerate(((-3.0, 1.0, 1.0, 0.5), (1.0, 2.0, 3.0, -0.5)))) do (s, beam)
        q, m, weight, speed = beam
        ps = ParticleSet{3,Float64}(length(ids); q, m)
        ps.x[1] .= 1 / 8
        ps.x[2] .= 1 / 4
        ps.x[3] .= 4 .* fld.(ids .- 1, per_cell) .+ 1
        ps.v[3] .= speed
        ps.weight .= weight
        ps.tag .= ids
        assign_global_particle_ids!(ps, ids; species = s)
    end
end

# Every light marker scatters. Each accepted heavy recoil must have a different partner
# in its own cell. Match in order of outgoing axial velocity, reversed for the heavy beam.
function pencil_beam_recoils(light, heavy)
    order = sortperm(light.v[3])
    slot = 1
    tolerance = 32eps() # Absolute rounding in the two mass fractions and velocity updates.
    for j in sortperm(heavy.v[3]; rev = true)
        heavy.v[3][j] == -0.5 && continue
        target = -0.5 - 2 * heavy.v[3][j]
        while slot <= length(order) && light.v[3][order[slot]] < target - tolerance
            slot += 1
        end
        slot <= length(order) || return false
        i = order[slot]
        floor(light.x[3][i] / 2) == floor(heavy.x[3][j] / 2) || return false
        for c = 1:3
            before = c == 3 ? -0.5 : 0.0
            abs(light.v[c][i] + 2 * heavy.v[c][j] - before) <= tolerance || return false
        end
        slot += 1
    end
    return true
end

function pencil_beam_statistics(comm, name)
    ranks = Int(MPI.Comm_size(comm))
    grid = distributed_fourier_grid(
        (8, 8, 16),
        (2.0, 4.0, 32.0);
        comm,
        process_grid = (2, ranks ÷ 2),
    )
    per_cell, dt = 512, 1 / 128
    pairs = 8per_cell
    species = pencil_beams(comm, per_cell)
    # Unit relative speed, reduced mass 2/3, volume 1/4, squared charge product 9,
    # larger weight 3. Set the angular variance to log(2)/2, hence tanh(variance) = 1/3.
    logarithm = log(2) / 2 * 8π * (2 / 3)^2 / 4 / (9 * 3 * per_cell * dt)
    options = (;
        dt,
        coulomb_log = [0.0 logarithm; logarithm 0.0],
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        collision_seed = 20261202,
        angle_law = :exact_mean,
    )
    if name === :electrostatic
        inner = distributed_electrostatic_pic(grid, species; grid_dc = :project)
        model = distributed_collisional_electrostatic_pic(inner, species; options...)
    elseif name === :electromagnetic
        inner = distributed_empic(grid, species; grid_dc = :project, c = 2.0)
        foreach(a -> fill!(parent(a), 0.0), (inner.E..., inner.B...))
        model = distributed_collisional_empic(
            inner,
            species;
            options...,
            collision_stream = :sha256_cell_channel_counter_v1,
        )
    else
        error("unknown beam model $name")
    end

    # Opposite charges cancel pointwise at the opening kick. The drift separates them
    # without crossing cell boundaries. The closing field acts only on the next step.
    peak() = MPI.Allreduce(maximum(f -> maximum(abs, parent(f)), inner.E), max, comm)
    init!(model, species)
    @test iszero(peak())
    step!(model, species, dt)
    @test peak() > 0
    light, heavy = species
    n = nparticles(light)
    empty_ranks = MPI.Allreduce(Int(iszero(n)), +, comm)
    @test empty_ranks == ranks ÷ 2
    @test MPI.Allreduce(Int(n == nparticles(heavy)), min, comm) == 1
    for ps in species
        counts = zeros(Int, pairs)
        for index in ps.tag
            counts[index] += 1
        end
        @test all(isone, MPI.Allreduce(counts, +, comm))
    end
    @test MPI.Allreduce(count(!=(0.5), light.v[3]), +, comm) == pairs
    @test MPI.Allreduce(Int(pencil_beam_recoils(light, heavy)), min, comm) == 1

    # Weighted masses per pair are 1 and 6. Initial momentum is -5/2 along z and
    # energy is 7/8. Measure signed changes before reducing across the occupied ranks.
    momentum(c) = sum(light.v[c]) + 6 * sum(heavy.v[c])
    squared(ps) = sum(v -> sum(abs2, v), ps.v)
    totals = [
        count(!=(-0.5), heavy.v[3]),
        sum(light.v[3]) - n / 2,
        sum(abs2, light.v[1]),
        sum(abs2, light.v[2]),
        momentum(1),
        momentum(2),
        momentum(3) + 5n / 2,
        (squared(light) + 6 * squared(heavy)) / 2 - 7n / 8,
    ]
    accepted, drift, xx, yy, px, py, pz, energy = MPI.Allreduce(totals, +, comm) ./ pairs

    # With U uniform, the outgoing relative velocity has z = 2U^(1/3) - 1 and
    # uniform azimuth. E[z] = 1/2, E[z²] = 2/5, E[x²] = 3/10, E[x⁴] = 6/35.
    # Heavy acceptance I is independent, P(I=1) = 1/3. The total change in momentum
    # is (1-3I) times the light kick. The energy change equals -1/6 of its z component.
    bound(variance) = 6sqrt(variance / pairs)
    @test abs(accepted - 1 / 3) <= bound(2 / 9)
    @test abs(drift + 1 / 3) <= bound(1 / 15)
    @test abs(xx - 2 / 15) <= bound((2 / 3)^4 * (6 / 35 - (3 / 10)^2))
    @test abs(yy - 2 / 15) <= bound((2 / 3)^4 * (6 / 35 - (3 / 10)^2))
    @test max(abs(px), abs(py)) <= bound(4 / 15)
    @test abs(pz) <= bound(16 / 45)
    @test abs(energy) <= bound(16 / 45 / 36)
    return (; pairs, empty_ranks, accepted, drift, xx, yy, px, py, pz, energy)
end
