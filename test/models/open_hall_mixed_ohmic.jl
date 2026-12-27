# Ohmic induction across the magnetic field and along the open direction.
include("support/open_hall.jl")
using Serialization

const η, k, Bx = 1 / 8, 2π / 10, 3 / 4
wave(y) = sin(k * y) / 8
current(y) = k * cos(k * y) / 8
drift(y) = (cos(k * y) / 4, 1 / 8, -1 / 16)

# One particle of each species per node, weighted by the dual volume. In the pair the two
# charge densities are 1/2 each and their drifts cancel exactly. Thus n = 1 and Γ = 0.
function harmonic(pair; max_levels = 4)
    op = MixedShockOperators((5, 8), (2.0, 10.0))
    species = ParticleSet{2,Float64}[]
    for s = 1:(pair ? 2 : 1)
        ps = ParticleSet{2,Float64}(prod(op.n); q = s, m = s^2)
        for (p, I) in enumerate(CartesianIndices(op.n))
            y = 5 / 4 * (I[2] - 1)
            ps.x[1][p], ps.x[2][p] = (I[1] - 1) / 2, y
            ps.weight[p] = Float64(volume(op, I)) / (pair ? 2s : 1)
            for d = 1:3
                ps.v[d][p] = pair ? (s == 1 ? 1 : -1) * drift(y)[d] : 0.0
            end
        end
        push!(species, assign_global_particle_ids!(ps; species = s - 1))
    end
    B = (fill(Bx, op.n), zeros(op.n), [wave(5y / 4) for i = 1:5, y = 0:7])
    closure = pair ? PolytropicElectrons(1 / 4, 1.0, 5 / 3) : IsothermalElectrons(1 / 4)
    st = OpenHallHybrid(
        op,
        HybridModel(closure; η),
        species,
        [(CLOSED, CLOSED) for _ in species];
        rng = Xoshiro(5),
        B,
        normal_field = Bx,
        ion_boundary = (:specular, :specular),
        max_levels,
        max_births = 0,
        max_particles = prod(op.n) * length(species),
        max_draws = 0,
    )
    init!(st, species)
    return st, species
end

@testset "Transverse harmonic with longitudinal current, paired = $pair" for pair in (false, true)
    st, _ = harmonic(pair)
    f, rate = st.fields, map(similar, st.fields.B)
    empty = (nothing, nothing, nothing, nothing)
    p = H._open_hall_rate!(st, rate, f.B, f.n, f.ui, empty...)
    force = st.work.force
    H._copy_hybrid_fields!(force, f)
    H._open_hall_complete_fields!(st, force; ion_force = true)
    pushes = [H._open_hall_push_fields(st, s).E for s in eachindex(st.owners)]
    heat = lost = 0.0
    for I in CartesianIndices(f.n)
        y = 5 / 4 * (I[2] - 1)
        j = current(y)
        @test near(getindex.(f.J, I), (j, 0, 0))
        if I[1] in (1, 5)
            @test near(getindex.(f.E, I), (0, 0, 0))
            @test all(E -> near(getindex.(E, I), (0, 0, 0)), pushes)
            continue
        end
        # P = 3/2 for the pair. The two opposite drifts ±u give G = -u/3 and S = |u|².
        u = pair ? drift(y) : (0.0, 0.0, 0.0)
        J = (j, 0.0, 0.0)
        ideal = (0.0, -j * wave(y), 0.0)
        E = ideal .+ η .* (J .- u ./ 3)
        @test near(getindex.(f.E, I), E)
        for s in eachindex(pushes)
            slip = s == 1 ? J .+ u : J .- u
            recoil = (pair ? 2s / 3 : 1) * η .* slip
            @test near(getindex.(pushes[s], I), E .- recoil)
        end
        # Each interior node covers volume 5/8. The ideal field is orthogonal to J.
        heat += 5η / 8 * (j^2 - 2j * u[1] / 3 + sum(abs2, u))
        lost += 5η / 8 * j * (j - u[1] / 3)
        if !pair && I[1] == 3
            @test near(rate[3][I], -η * k^2 * wave(y))
        end
    end
    @test near((p.poynting, p.current, p.raw), (0, lost, -lost))
    @test near(p.inertia.joule, heat)
    @test near(get(p.inertia, :ion, 0), lost - heat)
end

@testset "A fresh harmonic evolves for one step, paired = $pair" for pair in (false, true)
    st, species = harmonic(pair)
    opening = copy(st.fields.B[3])
    step!(st, species, 1 / 128)
    @test st.step[] == 1 && opening != st.fields.B[3]
    d = open_hall_diagnostics(st)
    @test d.scope == :mixed_ohmic_reservoir
    @test d.ohmic.policy == :mixed_interior_ohmic_ideal_trace_external_sink_v1
    @test d.ohmic.last.joule_heat_outward > 0
    @test H._open_hall_checkpoint_schema(st) == 1 + 128 + 32768 + 131072 + 262144 + 65536 * pair
end

@testset "Oblique inflow carries the target flux, the specular wall only pressure" begin
    # A polytropic proton and He++ mixture with equal velocities and equal charge densities.
    # Thus G = 0. The pressure gradient and Hall field have independent x profiles.
    width, speed, target = 3 / 2, 1 / 2, 1 / 2
    op = MixedShockOperators((5, 1), (2.0, width))
    n, by = [1, 5 / 4, 1 / 2, 3 / 4, 1], [1 / 8, 1 / 2, 3 / 8, -1 / 4, 7 / 8]
    weights = width .* [1 / 4, 1 / 2, 1 / 2, 1 / 2, 1 / 4]
    species = map(1:2) do s
        ps = ParticleSet{2,Float64}(5; q = s, m = s^2)
        ps.x[1] .= 0:0.5:2
        ps.x[2] .= width / 2
        ps.v[1] .= -speed
        ps.weight .= weights .* n ./ (2s)
        assign_global_particle_ids!(ps; species = s - 1)
    end
    st = OpenHallHybrid(
        op,
        HybridModel(PolytropicElectrons(1 / 4, 1.0, 5 / 3); η),
        species,
        [(CLOSED, OpenHallReservoir(1 / (2s), speed, 0.0)) for s = 1:2];
        rng = Xoshiro(9),
        B = (fill(Bx, op.n), reshape(by, op.n), zeros(op.n)),
        targets = ((0.0, 0.0), (target, 0.0)),
        normal_field = Bx,
        ion_boundary = (:specular, :absorbing),
        max_levels = 4,
        max_births = 2,
        max_particles = 12,
        max_draws = 64,
    )
    init!(st, species)
    D, f = derivative(5, 1 / 2), st.fields
    j, pressure = D * by, D * (n .^ (5 / 3) ./ 4)
    j[end] -= 4 * (last(by) - target)
    # The inflow current contains its adjoint target correction. Only interior rows see η.
    ex, ey, ez = -(pressure .+ j .* by) ./ n, Bx .* j ./ n, speed .* by
    ex[1], ey[1], ez[1] = -pressure[1], 0, 0
    ez[2:4] .+= η .* j[2:4]
    @test near(f.J[3], j) && near(f.E, (ex, ey, ez))
    empty = (nothing, nothing, nothing, nothing)
    p = H._open_hall_rate!(st, map(similar, f.B), f.B, f.n, f.ui, empty...)
    @test near(p.poynting, -width * last(ez) * target)
    @test near(p.sat, -width * speed * last(by) * (last(by) - target))
    @test near(p.inertia.joule, η * width / 2 * sum(abs2, j[2:4]))
    @test near(p.current, sum(weights .* j .* ez))
    @test near(p.raw, sum(weights .* by .* (D * ez)))
    @test near(p.identity, 0)
end

@testset "The interior current changes induction but cancels from the single-ion kick" begin
    op = MixedShockOperators((3, 4, 5), (1.0f0, 3.0f0, 7.0f0))
    policy = H._open_hall_make_inertia(op, HybridModel(IsothermalElectrons(0.0f0); η))
    # Small integer multiples of 1/8 make every sum exactly representable.
    ideal = triple(c -> reshape(Float32.(1:60), op.n) .* c)
    J = triple(c -> reverse(ideal[c]; dims = c))
    E = map(copy, ideal)
    push = triple(_ -> zeros(Float32, op.n))
    H._open_hall_inertia_filter!(E, policy, op, J, nothing, (push,))
    @test push == ideal
    for d = 1:3
        @test E[d][[1, 3], :, :] == ideal[d][[1, 3], :, :]
        @test E[d][2, :, :] == ideal[d][2, :, :] .+ η .* J[d][2, :, :]
    end
end

@testset "Resistive limit and exact continuation on the projected grid" begin
    st, species = harmonic(false; max_levels = 0)
    # The Nyquist derivative vanishes, leaving mode three as the fastest on eight nodes.
    bound = 2η * (4 + (3k)^2)
    @test near(st.work.inertia.diffusion_bound, bound)
    check_rejected(() -> step!(st, species, 2.01 / bound), "ohmic_rate_bound", st, species)
    check_restart(
        () -> harmonic(true),
        (st, species) -> step!(st, species, 1 / 128);
        refused = [
            "must vanish at both faces" => damage(up, :inertia_witness, :opening_friction, 1, 10),
            "differs from accepted replay" =>
                damage(up, :inertia_witness, :work, :equation_residual),
            "checkpoint E differs from completed" => damage(up, :fields, :E, 1, 3),
        ],
    )
end

@testset "A v1 species-drag checkpoint must match its original endpoint exactly" begin
    op = MixedShockOperators((5, 1), (4.0, 1.0))
    ps = ParticleSet{2,Float64}(10)
    ps.x[1] .= repeat(0:4, 2)
    ps.weight .= repeat([0.5, 1, 1, 1, 0.5], 2) .* repeat([7, 18], inner = 5)
    ps.v[2] .= repeat([1, 0], inner = 5)
    tracer = ParticleSet{2,Float64}(0; q = 11, m = 11)
    ions = [assign_global_particle_ids!(ps), assign_global_particle_ids!(tracer; species = 1)]
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(1.0); η = 1 / 4),
        ions,
        [(CLOSED, CLOSED) for _ in ions];
        rng = Xoshiro(5),
        B = triple(_ -> zeros(op.n)),
        max_levels = 4,
        max_births = 0,
        max_particles = 16,
        max_draws = 0,
    )
    init!(st, ions)
    in_directory() do dir
        path = joinpath(dir, "legacy.chk")
        save_checkpoint(path, st, ions)
        current = deserialize(path)
        @test current.configuration.friction_policy === :charge_square_species_drag_v3
        @test all(iszero, current.fields.E[2])
        # In v1, η ((25 / (25r)) (7r) − 7) = −2^-52 for r = Float64(1/11).
        policy = merge(current.configuration, (friction_policy = :charge_square_species_drag_v1,))
        legacy = merge(deepcopy(current), (configuration = policy,))
        legacy.fields.E[2][2:4] .= -2.0^-52
        serialize(path, legacy)
        load_checkpoint!(st, ions, path)
        @test st.fields.E == current.fields.E
        save_checkpoint(path, st, ions)
        @test isempty(differences(contents(deserialize(path)), contents(current)))

        # Each policy rejects the other policy's field, even at a difference of 2^-52.
        for (config, state) in ((policy, current), (current.configuration, legacy))
            serialize(path, merge(state, (configuration = config,)))
            check_rejected(() -> load_checkpoint!(st, ions, path), "checkpoint E differs", st, ions)
        end
        unknown = merge(policy, (friction_policy = :unknown,))
        serialize(path, merge(current, (configuration = unknown,)))
        check_rejected(() -> load_checkpoint!(st, ions, path), "fixed configuration", st, ions)
    end
end

@testset "A v2 endpoint used the rounded total flux in the drift test" begin
    op = MixedShockOperators((5, 1), (4.0, 1.0))
    ions = [ParticleSet{2,Float64}(5; q, m = q^2) for q in (1, 2)]
    for (s, ps) in enumerate(ions)
        ps.x[1] .= 0:4
        ps.weight .= [0.5, 1, 1, 1, 0.5] .* (s == 1 ? 1.0 : 0.25 + eps())
        fill!(ps.v[2], 0.75)
        assign_global_particle_ids!(ps; species = s - 1)
    end
    st = OpenHallHybrid(
        op,
        HybridModel(IsothermalElectrons(1.0); η = 1 / 4),
        ions,
        [(CLOSED, CLOSED) for _ in ions];
        rng = Xoshiro(5),
        B = triple(_ -> zeros(op.n)),
        max_levels = 4,
        max_births = 0,
        max_particles = 16,
        max_draws = 0,
    )
    init!(st, ions)
    in_directory() do dir
        path = joinpath(dir, "rounded.chk")
        save_checkpoint(path, st, ions)
        current = deserialize(path)
        @test all(iszero, current.fields.E[2])
        policy = merge(current.configuration, (friction_policy = :charge_square_species_drag_v2,))
        old = merge(deepcopy(current), (configuration = policy,))
        old.fields.E[2][2:4] .= -2.0^-54
        serialize(path, old)
        load_checkpoint!(st, ions, path)
        @test st.fields.E == current.fields.E
        save_checkpoint(path, st, ions)
        @test isempty(differences(contents(deserialize(path)), contents(current)))
        for (config, state) in ((policy, current), (current.configuration, old))
            serialize(path, merge(state, (configuration = config,)))
            check_rejected(() -> load_checkpoint!(st, ions, path), "checkpoint E differs", st, ions)
        end
    end
end
