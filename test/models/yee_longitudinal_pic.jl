# Clouds that move along a closed line and the field between them. The models whose particles
# reach a wall share all that is tested here.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_longitudinal.jl")

const MODELS = (YeeLongitudinalPIC, YeeImpactLongitudinalPIC, YeeAbsorbingLongitudinalPIC)
# The width and the fixed charges keep their own precision.
other(T) = T === Float32 ? Float64 : Float32

function start(build, T, species; W = other(T), more...)
    options = (; shape = YeeTriangularCloud(W(0.21)), background_charge = W(0.37), more...)
    st = build(YeeGrid((5,), (T(1.3),)); left_plate_charge = W(-0.16), options...)
    return init!(st, species), species
end
# The last particle of the first kind has no weight.
two_kinds(T) = [
    population(T, [0.31, 0.77, 0.5], [0.5, -0.75, 0.1]; q = 0.3, weight = (0.2, 0.4, 0)),
    population(T, [0.43, 1.2], [0.25, 0.01]; q = -0.5, m = 2, weight = 0.1),
]

@testset "Steps of $build, $T" for build in MODELS, T in (Float32, Float64)
    for species in (two_kinds(T), ParticleSet{1,T}[], two_kinds(T)[1])
        st, _ = start(build, T, species)
        list = species isa ParticleSet ? [species] : species
        @test st.fields.E[1] == T.(initial_field(st, list))
        left = Q(st.left_plate_charge)
        right = -left - Q(st.background_charge) * Q(st.g.L[1])
        right -= sum(ps -> Q(ps.q) * sum(Q, ps.weight), list; init = Q(0))
        for k = 1:2
            before, old = deepcopy(list), copy(st.fields.E[1])
            after, new, impulse = interval(st, before, old, Q(1 // 64))
            @test step!(st, species, 1 / 64) === st
            @test same(list, after)
            @test st.fields.E[1] == new
            @test st.last_impulse[1] == impulse
            @test (st.time[], st.step[], st.last_dt[]) == (k / 64, k, 1 / 64)
            given = work(st, old, new, impulse)
            defect = kinetic(after) - kinetic(before) - given
            d = check_energies(st, species, before, old; work = given, defect)
            @test (d.left_plate_charge, d.right_plate_charge) == (left, right)
            @test d.gauss_residual == T.(gauss(st, list, new, left, right))
        end
        # A new start may change the step.
        init!(st, species)
        @test (st.time[], st.step[], st.last_dt[], st.last_work[]) == (0, 0, 0, 0)
        step!(st, species, 1 / 128)
    end
end

@testset "A cloud in a uniform background swings like a pendulum" begin
    # As long as the cloud stays in the left cell, its force is 1/4 - x and its mass is 1.
    function swing(steps)
        ps = population(Float64, [0.3], [0.03]; q = 1, m = 2)
        st = YeeLongitudinalPIC(
            YeeGrid((2,), (1.0,));
            shape = YeeTriangularCloud(0.1),
            background_charge = -2,
        )
        init!(st, ps)
        foreach(_ -> step!(st, ps, 0.4 / steps), 1:steps)
        s, c = sincos(0.4)
        return hypot(ps.x[1][1] - 0.25 - 0.05c - 0.03s, ps.v[1][1] + 0.05s - 0.03c)
    end
    errors = swing.((4, 8, 16))
    @test errors[1] / errors[2] ≈ 4 rtol = 0.1
    @test errors[2] / errors[3] ≈ 4 rtol = 0.1
end

@testset "Numbers near the limits of the range" begin
    # The charge of the middle node is too large, but not the field beside it.
    ps = population(Float64, [0.5]; q = floatmax(), weight = 2)
    g, shape = YeeGrid((2,), (1.0,)), YeeTriangularCloud(0.125)
    st = init!(YeeLongitudinalPIC(g; shape, left_plate_charge = -floatmax()), ps)
    @test st.fields.E[1] == Float64.(initial_field(st, [ps]))
    # Half of this step is not a number, and the ratio of charge and mass overflows.
    ps = population(Float64, [0.25]; q = 2.0^1022, m = floatmin(), weight = 0)
    st = init!(YeeLongitudinalPIC(g; shape, left_plate_charge = floatmin()), ps)
    after, new, _ = interval(st, [ps], st.fields.E[1], 3Q(SHORT))
    step!(st, ps, 3SHORT)
    @test ps.v[1][1] > 0 && same([ps], after)
    @test st.fields.E[1] == new
end

@testset "A run of $build continues from a file" for build in MODELS
    advance!(st, species) = step!(st, species, 1 / 64)
    check_restart(() -> start(build, Float32, two_kinds(Float32)), advance!)
    check_restart(() -> start(build, Float64, two_kinds(Float64)[1]), advance!)

    single = H._checkpoint_state(start(build, Float64, two_kinds(Float64)[1])...)
    none = H._checkpoint_state(start(build, Float64, ParticleSet{1,Float64}[])...)
    st, _ = run = start(build, Float64, two_kinds(Float64))
    advance!(run...)
    check_damage(
        run,
        "schema" => put(raise, :schema_version),
        "missing required fields" => record -> Base.structdiff(record, (; phase = 0)),
        "force policy" => put(:other, :force_policy),
        "policy" => put(:other, :gauss_policy),
        "dimension and precision" => put(Float32, :T),
        "grid L does not match" => put(raise, :L, 1),
        "cloud shape precision" => put(YeeTriangularCloud(0.21), :shape),
        "shape_width bits do not match" => put(YeeTriangularCloud(0.25f0), :shape),
        "background_charge bits" => put(raise, :background_charge),
        "exactly one population" => put(:scalar, :particle_layout),
        "must be scalar or collection" => put(:other, :particle_layout),
        "layouts cannot mix" => _ -> single,
        "population count does not match" => _ -> none,
        "completed boundary" => put(false, :initialized),
        "positive dt/time" => put(-, :time),
        "closed Yee PIC clock differs" => put(nextfloat, :time),
        "phase or diagnostics" => put(NaN, :last_work),
        "zero transverse E and all B" => put(a -> a .+ 1, :fields, :B, 2),
        "must not alias" => record -> put(record.fields.E[1], :last_impulse, 1)(record),
        "inconsistent" => put(raise, :right_plate_charge),
    )
    # Fields that nothing but the particles' history explains are kept.
    st.fields.E[1][2] = nextfloat(st.fields.E[1][2])
    changed = H._checkpoint_state(run...)
    fresh, targets = start(build, Float64, two_kinds(Float64))
    H._restore_checkpoint_state!(fresh, targets, deepcopy(changed))
    @test isempty(differences(contents(H._checkpoint_state(fresh, targets)), contents(changed)))
end

@testset "Particles in views can be reloaded, but not in another number" begin
    st, ps = start(YeeLongitudinalPIC, Float64, two_kinds(Float64)[1])
    step!(st, ps, 1 / 64)
    saved = deepcopy(H._checkpoint_state(st, ps))
    target, views = start(YeeLongitudinalPIC, Float64, viewed(two_kinds(Float64)[1]))
    H._restore_checkpoint_state!(target, views, saved)
    @test same(map(copy, (views.x..., views.v...)), map(copy, (ps.x..., ps.v...)))
    few, two = start(YeeLongitudinalPIC, Float64, viewed(two_kinds(Float64)[2]))
    @test_throws "resize" H._restore_checkpoint_state!(few, two, saved)
end

@testset "$build refuses invalid particles, fields and steps" for build in MODELS
    g, shape = YeeGrid((5,), (1.3,)), YeeTriangularCloud(0.21)
    ring = YeeGrid((5,), (1.3,); boundaries = (:periodic,))
    # Particles that change after the start need a new start.
    function late(change!)
        model, bound = start(build, Float64, two_kinds(Float64))
        next = change!(model, bound)
        return () -> step!(model, next isa Vector{<:ParticleSet} ? next : bound, 1 / 64)
    end
    function early(change!)
        invalid = two_kinds(Float64)
        change!(invalid)
        return () -> start(build, Float64, invalid)
    end
    # The absorbing model first compares its records of what it has taken.
    changed(message) = build === YeeAbsorbingLongitudinalPIC ? "absorbing" : message
    unused, species = build(g; shape), two_kinds(Float64)
    st, pair = start(build, Float64, two_kinds(Float64))
    # Two kinds at rest in the middle can only fail through their own oscillation.
    rest = [population(Float64, [0.5]; q, m = 16) for q in (1, -1)]
    still = init!(build(YeeGrid((8,), (1.0,)); shape = YeeTriangularCloud(1 / 32)), rest)
    check_inputs(
        "closed PEC" => () -> build(ring; shape),
        "one spatial dimension" => () -> build(YeeGrid((2, 2), (1.0, 1.0)); shape),
        "background_charge must be finite" => () -> build(g; shape, background_charge = NaN),
        "ParticleSet or ordered vector" => () -> init!(unused, (species[1],)),
        "call init! before" => () -> step!(unused, species, 1),
        "call init! before" => () -> diagnose(unused, species),
        "dt must be finite" => () -> step!(st, pair, -1),
        "rest-mode bound" => () -> step!(still, rest, 2),
        "nearest rounding" => () -> without_subnormals(() -> step!(st, pair, 1 / 64)),
        "nearest rounding" => () -> without_subnormals(() -> init!(st, pair)),
        "dt is fixed after" => late((st, species) -> (step!(st, species, 1 / 32); nothing)),
        changed("population count changed") => late((_, species) -> species[1:1]),
        changed("identity/order changed") => late((_, species) -> reverse(species)),
        "component identity changed" =>
            late((_, species) -> species[1].weight = copy(species[1].weight)),
        changed("source/provenance changed") => late((_, species) -> species[1].weight[1] *= 2),
        "source/provenance changed" => late((_, species) -> species[2].tag[1] += 1),
        "zero transverse E and all B" => late((st, _) -> st.fields.B[2][1] = SHORT),
        "weights must be finite" => early(species -> species[1].weight[2] = -1),
        "velocities must be finite" => early(species -> species[1].v[1][2] = NaN),
        "zero transverse components" => early(species -> species[2].v[3][1] = SHORT),
        "strictly inside (0,L)" => early(species -> species[2].x[1][1] = 0),
        "must be independent" => early(species -> species[2].weight = species[2].x[1]),
        "mass" => early(species -> species[2].m = -1),
        "does not round finite" =>
            early(species -> (species[2].q = -2; species[2].weight .= floatmax())),
    )
    # These steps fail late, after private fields and particles have changed.
    st, heavy = start(build, Float64, [population(Float64, [0.5], [1]; m = floatmax(), weight = 9)])
    check_rejected(() -> step!(st, heavy, 1 / 64), "diagnostic", st, heavy)
    light = (; q = 2 / floatmin(), m = floatmin(), weight = 0)
    fast = population(Float64, [0.5], [prevfloat(floatmax())]; light...)
    st = init!(build(g; shape, left_plate_charge = 16), fast)
    check_rejected(() -> step!(st, fast, SHORT), "does not produce finite", st, fast)
end

@testset "Without walls in the model no particle may come near one" begin
    st, ps = start(YeeLongitudinalPIC, Float64, population(Float64, [0.05], [-0.5]))
    check_rejected(() -> step!(st, ps, 0.1), "impact-exclusion tube", st, ps)
    step!(st, ps, 0.09)
    @test ps.x[1] ≈ [0.005]
    @test_throws "match grid precision" init!(st, population(Float32, [0.5]))
end
