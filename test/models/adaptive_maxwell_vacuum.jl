# Fields without sources on a refined box. This file also covers
# `src/fields/adaptive_yee_hodge.jl` and `src/io/adaptive_maxwell_vacuum_checkpoint.jl`.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../support/adaptive_maxwell.jl")
include("support/saved_states.jl")

const DIAGONAL = (permittivity = (2, 3, 4), permeability = (1, 3 // 2, 2))
diagnose = adaptive_maxwell_diagnostics
largest(values) = Float64(maximum(abs, values))

@testset "A uniform cavity follows the discrete dispersion relation" begin
    # Light has the speed 3 / sqrt(2 * 9/8) = 2 in the medium. Each step rounds the fields once.
    e, mu, dt, steps = 2, 9 / 8, 1 / 8, 16
    media = (
        Float64 => (permittivity = e, permeability = mu),
        Float32 => (permittivity = (e, e, e), permeability = (mu, mu, mu)),
        Float64 => (permittivity = fill(e, 27), permeability = fill((mu, mu, mu), 27)),
    )
    theta = 2 * asin(2 * dt * sqrt(sinpi(1 / 6)^2 + (2 * sinpi(1 / 6))^2))
    for (T, medium) in media
        g = YeeGrid((3, 3, 3), T.(SIZE); boundaries = (:pec, :pec, :pec))
        fields = YeeFields(g)
        fields.E[3] .= [sinpi((i - 1) / 3) * sinpi((j - 1) / 3) for i = 1:4, j = 1:4, k = 1:3]
        topology = topology_of((); T)
        start = adaptive_yee_restrict(topology, g, fields)
        model = AdaptiveMaxwellVacuum(topology; c = 3, medium...)
        init!(model, start.electric, start.magnetic)
        opening = Float64.(model.electric)
        defect(k) = largest(step!(model, dt).electric - cos(k * theta) * opening)
        @test maximum(defect, 1:steps) <= 4 * steps * eps(T)
        result = diagnose(model)
        @test result.constitutive == (permittivity = fill(e, 27), permeability = fill(9 // 8, 27))
        @test result.step == steps && result.time == steps * dt && result.last_dt == dt
    end
end

@testset "A refined corner keeps the cavity frequency second order" begin
    # The energy ratio of the curl of a mode and the mode is its squared frequency. It must lie
    # between the values of the uniform coarse and fine grids.
    rates = (1 / SIZE[1]^2, 1 / SIZE[2]^2)
    uniform(n) = sum(rates) * (2n * sinpi(1 / 2n) / pi)^2
    defects = map((1, 2)) do k
        corner = Tuple(vec([(0, Tuple(I)) for I in CartesianIndices((k, k, k))]))
        mesh = CartesianAMRHierarchy((2k, 2k, 2k), SIZE, corner; periodic = PEC)
        topology = AdaptiveYeeTopology(mesh)
        wave(e) = prod(d -> sinpi(Float64(e.lower[d]) / SIZE[d]), 1:2)
        e = [e.axis == 3 ? wave(e) * Float64(e.upper[3] - e.lower[3]) : 0.0 for e in topology.edges]
        r = diagnose(init!(AdaptiveMaxwellVacuum(topology), e, adaptive_yee_curl(topology, e)))
        squared = Float64(r.magnetic_energy / r.electric_energy) / pi^2
        @test uniform(2k) < squared < uniform(4k)
        sum(rates) - squared
    end
    @test defects[1] / defects[2] > 3.5
end

@testset "Uniform fields stay as they are" begin
    # Only the third axis has walls, so the electric field may point along it.
    topology = topology_of(; periodic = (true, true, false))
    e, b = (0, 0, 3 // 4), (1 // 2, -5 // 4, 0)
    electric, magnetic = along(topology, e), flux(topology, x -> b)
    for (medium, permittivity, energy) in
        (((;), 1, b[1]^2 + b[2]^2), (DIAGONAL, 4, b[1]^2 + b[2]^2 // (3 // 2)))
        model = AdaptiveMaxwellVacuum(topology; c = 3 / 2, medium...)
        init!(model, electric, magnetic)
        step!(model, safe_step(model))
        @test model.electric == electric
        @test model.magnetic == magnetic
        result = diagnose(model)
        @test result.electric_energy == prod(Q.(SIZE)) * permittivity * e[3]^2 / 2
        @test result.magnetic_energy == prod(Q.(SIZE)) * Q(3 / 2)^2 * energy / 2
        @test result.modified_energy == result.electric_energy + result.magnetic_energy
        @test all(iszero, result.electric_gauss) && all(iszero, result.magnetic_gauss)
        # The walls carry opposite charges.
        @test iszero(sum(result.wall_charge))
        @test sum(abs, result.wall_charge) == 2 * permittivity * e[3] * SIZE[1] * SIZE[2]
        pairings = (nothing, nothing, prod(Q.(SIZE)) * permittivity * e[3])
        @test result.electric_closed_pairings == pairings
        seams = (b[1] * SIZE[2] * SIZE[3], b[2] * SIZE[1] * SIZE[3], nothing)
        @test result.magnetic_seam_fluxes == seams
    end
end

@testset "Each leaf stores the energy of its own medium" begin
    topology = topology_of(; periodic = PERIODIC)
    volumes = topology.cell_volumes
    e, b = (1 // 2, -3 // 4, 5 // 4), (2, 1, -1 // 2)
    rising = [1 + mod(i, 3) for i in eachindex(volumes)]
    axes3 = [(v, v + 1, v + 2) for v in rising]
    mixed = Any[isodd(i) ? v : (v, 2v, 3v) for (i, v) in enumerate(rising)]
    components(v) = v isa Tuple ? v : (v, v, v)
    for (epsilon, mu) in ((rising, reverse(rising)), (axes3, reverse(axes3)), (mixed, rising))
        model = AdaptiveMaxwellVacuum(topology; permittivity = epsilon, permeability = mu)
        init!(model, along(topology, e), flux(topology, x -> b))
        result = diagnose(model)
        stored = [sum(components(v) .* e .^ 2) for v in epsilon]
        @test result.electric_energy == sum(volumes .* stored) / 2
        stored = [sum(b .^ 2 .// components(v)) for v in mu]
        @test result.magnetic_energy == sum(volumes .* stored) / 2
    end
end

@testset "One step satisfies the weak wave equation" begin
    # Without a magnetic field, e0'M*e1 = e0'M*e0 - (c*dt)^2/2*(C*e0)'N*(C*e0). The energies of
    # e0, e1 and e0+e1 supply each product. Only e1 and e0+e1 are rounded.
    topology = topology_of()
    e0 = smooth_edges(topology)
    curl = adaptive_yee_curl(topology, e0)
    for medium in ((;), DIAGONAL)
        model = AdaptiveMaxwellVacuum(topology; c = 2, medium...)
        electric(e) = diagnose(init!(model, e, zero(curl))).electric_energy
        magnetic = diagnose(init!(model, zero(e0), curl)).magnetic_energy
        dt, before = safe_step(model), electric(e0)
        e1 = Q.(step_maxwell!(model, dt).electric)
        product = electric(e0 + e1) - electric(e1) - before
        @test product ≈ 2 * before - Q(dt)^2 * magnetic rtol = 32 * eps()

        # Rounding is the only source of energy, and it can hardly create charge.
        init!(model, e0, curl)
        first_step = diagnose(step_maxwell!(model, dt))
        second = diagnose(step_maxwell!(model, dt))
        change = second.modified_energy - first_step.modified_energy
        @test change == second.last_roundoff_work != 0
        charge = diagnose(init!(model, e0, curl)).electric_gauss
        @test largest(second.electric_gauss - charge) < 1e-13 < largest(charge)
        @test largest(second.magnetic_gauss) < 1e-13
    end
end

@testset "Restart in $name" for (name, T, medium) in (
    ("vacuum", Float32, (;)),
    ("an uneven medium", Float64, (permittivity = [1 + mod(i, 3) for i = 1:34],)),
    ("a diagonal medium", Float64, DIAGONAL),
)
    # The refined mesh would take ten times as long in the diagonal medium.
    topology = topology_of(medium == DIAGONAL ? () : INNER; T)
    e = smooth_edges(topology)
    build() = init!(AdaptiveMaxwellVacuum(topology; medium...), e, adaptive_yee_curl(topology, e))
    dt = safe_step(build())
    check_restart(build, model -> step!(model, dt))
    model = step!(build(), dt)
    profile = put(x -> x[1:end-1], :constitutive, :permittivity)
    check_damage(
        model,
        "keys differ" => saved -> merge(saved, (; extra = 1)),
        "policy, phase or precision differs" => put(:staggered, :phase),
        "checkpoint addresses differs" => put(reverse, :addresses),
        "checkpoint c differs" => put(raise, :c),
        "must retain its zero clock" => put(0, :step),
        "stored clock is inconsistent" => put(x -> x / 2, :time),
        "exceeds the strict stability bound" => put(x -> 4x, :last_dt) ∘ put(x -> 4x, :time),
        "differs from its fixed-step replay" => put(raise, :step),
        "need ordinary exact-type vectors" => put(x -> Float16.(x), :electric),
        "PEC requires zero tangential E" => put(x -> x .+ 1, :magnetic),
        (isempty(medium) ? () : ("coefficients differ" => profile,))...,
    )
end

@testset "A live standalone clock must also be restartable" for T in (Float32, Float64)
    topology = topology_of((); T)
    e = smooth_edges(topology)
    model = init!(AdaptiveMaxwellVacuum(topology), e, adaptive_yee_curl(topology, e))
    dt = T(0.025)
    t = zero(T)
    for _ = 1:10
        step!(model, dt)
        t += dt
    end
    @test t != 10dt
    @test diagnose(model).time == t
    before = H._checkpoint_state(model)
    for damaged in (nextfloat(t), prevfloat(t))
        model.time = damaged
        for operation in (
            () -> diagnose(model),
            () -> H._checkpoint_state(model),
            () -> step!(model, zero(T)),
            () -> step!(model, dt),
        )
            @test_throws "differs from its fixed-step replay" operation()
            @test isequal(model.time, damaged)
            @test !model._busy[]
        end
        model.time = t
        @test isequal(H._checkpoint_state(model), before)
    end
end

@testset "Invalid models, fields and steps" begin
    topology = topology_of()
    build(; options...) = () -> AdaptiveMaxwellVacuum(topology; options...)
    check_inputs(
        "c must be finite and positive" => build(c = 0),
        "requires a finite scalar or one value per leaf" => build(permittivity = Inf),
        "permeability must be strictly positive" => build(permeability = 0),
        "components must be finite and positive" => build(permittivity = (1, 0, 2)),
        "needs three Cartesian diagonal components" => build(permeability = (1, 2)),
        "needs one value per leaf" => build(permittivity = fill((1, 1, 1), 3)),
        "cochain length differs" => build(permeability = ones(3)),
        "requires nearest rounding and gradual underflow" => () -> without_subnormals(build()),
    )
    model, e = build()(), smooth_edges(topology)
    b = adaptive_yee_curl(topology, e)
    dt = safe_step(model)
    step!(init!(model, e, b), dt)
    before = contents(diagnose(model), model.electric, model.magnetic)
    @test step!(model, 0) === model
    @test isempty(differences(contents(diagnose(model), model.electric, model.magnetic), before))
    for (message, operation) in (
        "requires finite dt" => () -> step!(model, NaN),
        "requires nonnegative dt" => () -> step!(model, -dt),
        "duration rounds to zero" => () -> step!(model, 1 // big(2)^1200),
        "requires a fixed represented duration" => () -> step!(model, dt / 2),
        "PEC requires zero tangential E" => () -> init!(model, e .+ 1, b),
        "PEC requires zero tangential E" => () -> init!(model, e, b .+ 1),
        "endpoint fields exceed represented range" => () -> init!(model, e * big(2)^1030, b),
    )
        check_rejected(operation, message, model)
    end
    init!(model, e, b)
    limit = "exceeds the strict stability bound"
    check_rejected(() -> step!(model, maxwell_cfl(model)), limit, model)
    model._busy[] = true
    for operation in (
        () -> init!(model, e, b),
        () -> step!(model, dt),
        () -> diagnose(model),
        () -> H._checkpoint_state(model),
        () -> load_checkpoint!(model, "none"),
    )
        @test_throws "already has an active operation" operation()
    end
end

@testset "Slab moments give exact affine and quadratic transverse loads" begin
    # Bz = x and Bz = x²/2 give Ey' = −1 and −x. Centre x on the
    # transition, away from the jump in the periodic continuation.
    dims = (4, 2, 2)
    refs = Tuple((0, Tuple(i)) for i in CartesianIndices(dims) if i[1] > 2)
    t = AdaptiveYeeTopology(CartesianAMRHierarchy(dims, Float64.(dims), refs; periodic = true))
    model = AdaptiveMaxwellVacuum(t; metric = :slab_moments)
    x(a) = middle(a, 1) - 2
    area(f) = (f.upper[1] - f.lower[1]) * (f.upper[2] - f.lower[2])
    b1 = Q[f.axis == 3 ? area(f) * x(f) : 0 for f in t.faces]
    b2 = Q[
        f.axis == 3 ? area(f) * (x(f)^2 / 2 + (f.upper[1] - f.lower[1])^2 / 24) : 0 for f in t.faces
    ]
    e0 = along(t, (0, 1, 0))
    e1 = e0 .* x.(t.edges)
    edges = findall(a -> abs(x(a)) < 1, t.edges)
    nodes = findall(v -> abs(v[1] - 2) < 1, t.vertices)
    for (b, e) in ((b1, e0), (b2, e1))
        @test all(iszero, adaptive_yee_divergence(t, b))
        load = H._amv_adjoint_curl_load(model, b)
        dual = H._ayh_apply(model._hodge.electric, e)
        @test load[edges] == -dual[edges]
        @test all(iszero, H._amv_nodal_divergence(t, dual)[nodes])
    end
end

@testset "Slab metric adjoint, reversal and checkpoint policy" begin
    for T in (Float32, Float64)
        t = AdaptiveYeeTopology(yee_mesh(CORNER; T))
        # Use scalar coefficients that vary by leaf to exercise weighted
        # assembly as well as the unweighted policy.
        medium =
            T == Float32 ?
            (permittivity = [1 + mod(i, 3) for i in eachindex(t.addresses)], permeability = 2) : (;)
        e = Q[mod(i, 5) / 8 for i in eachindex(t.edges)]
        b = adaptive_yee_curl(t, e)
        fresh() = init!(AdaptiveMaxwellVacuum(t; metric = :slab_moments, medium...), e, b)
        m = fresh()
        dt = safe_step(m) / 2
        # Reassemble the CFL comparison weights for unit and varying
        # permittivity. A missing material profile represents vacuum.
        form = m._hodge.electric
        reference = zeros(Q, length(t.edges))
        for (i, block) in enumerate(form.blocks)
            coefficient = T == Float32 ? 1 + mod(i, 3) : 1
            for (edge, weight) in zip(block.entities, block.weights)
                reference[edge] += coefficient * weight / max(1, block.stabilization)
            end
        end
        @test H._ayh_cfl_electric(form) == (reference, 2)
        electric = H._ayh_apply(m._hodge.electric, e)
        magnetic = H._ayh_apply(m._hodge.magnetic, b)
        @test sum(e .* electric) > 0
        @test sum(b .* magnetic) > 0
        @test sum(electric .* H._amv_adjoint_curl(m, b)) == sum(b .* magnetic)
        step!(m, dt)
        reverse = init!(fresh(), m.electric, -m.magnetic)
        step!(reverse, dt)
        @test largest(reverse.electric - e) < 8eps(T)
        @test largest(reverse.magnetic + b) < 8eps(T)
        check_restart(fresh, model -> step!(model, dt))
        standard = AdaptiveMaxwellVacuum(t; medium...)
        for (target, source) in ((m, standard), (standard, m))
            state = H._checkpoint_state(source)
            check_rejected(
                () -> H._restore_checkpoint_state!(target, state),
                "policy, phase or precision differs",
                target,
            )
        end
    end
end

@testset "Uniform Yee limit and inadmissible metrics" begin
    t = AdaptiveYeeTopology(yee_mesh())
    standard = AdaptiveMaxwellVacuum(t)
    slab = AdaptiveMaxwellVacuum(t; metric = :slab_moments)
    @test maxwell_cfl(slab) == maxwell_cfl(standard)
    e = Q[mod(i, 5) / 8 for i in eachindex(t.edges)]
    b = adaptive_yee_curl(t, e)
    for model in (standard, slab)
        step!(init!(model, e, b), safe_step(standard))
    end
    @test slab.electric == standard.electric && slab.magnetic == standard.magnetic
    @test diagnose(slab) == diagnose(standard)
    @test_throws "metric must be" AdaptiveMaxwellVacuum(t; metric = :invalid)
    @test_throws "scalar media" AdaptiveMaxwellVacuum(t; metric = :slab_moments, DIAGONAL...)
    old = AdaptiveYeeTopology(yee_mesh(); legacy_numbering = true)
    @test_throws "local numbering" AdaptiveMaxwellVacuum(old; metric = :slab_moments)
end
