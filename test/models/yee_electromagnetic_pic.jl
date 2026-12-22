# Clouds with three velocity components in the electromagnetic field of a closed line.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_electromagnetic.jl")

const LIGHT = ((1 / 2, (3 / 4, 1 / 2, -1 / 4)), (5 / 4, (-1 / 2, 1 / 4, 1 / 2)))
const HEAVY = ((3 / 4, (-1 / 4, 1 / 8, 1 / 2)), (3 / 2, (1 / 8, -1 / 4, 1 / 4)))
light(T = Float64) = particles(T, LIGHT...; q = -1 / 4)
pair(T = Float64) = [light(T), particles(T, HEAVY...; q = 1 / 2, m = 3)]
const PLATES = (background_charge = -1 / 16, left_plate_charge = 1 / 8)
const CUBIC = (cells = ((0, 3),), peak_rate = ((0, 6),), profile = :cubic)
const DT = 1 / 8

@testset "Two steps, $options, $T" for (T, options) in (
    (Float64, (;)),
    (Float32, (;)),
    (Float64, (; conductive_layer = LAYER)),
    (Float64, (; conductive_layer = CUBIC)),
    (Float64, (; relativistic = true)),
    (Float64, (; relativistic = true, conductive_layer = LAYER)),
)
    st, species = start(pair(T); T, PLATES..., options...)
    foreach(_ -> check_step(st, species, DT), 1:2)
    @test (st.time[], st.step[], st.last_dt[]) == (2DT, 2, DT)
    # A new start clears the history and may change the step.
    init!(st, species)
    @test (st.time[], st.step[], st.last_dt[], st.last_work[]) == (0, 0, 0, 0)
    check_step(st, species, DT / 2)
end

@testset "The error falls with the square of the step" begin
    function final(steps)
        st, species = start(pair(); PLATES...)
        foreach(_ -> step!(st, species, 1 / 4 / steps), 1:steps)
        values = [st.fields.E..., st.fields.B..., (species[1].x..., species[1].v...)...]
        return reduce(vcat, values)
    end
    runs = final.((4, 8, 16))
    ratio = maximum(abs, runs[1] - runs[2]) / maximum(abs, runs[2] - runs[3])
    @test ratio ≈ 4 rtol = 0.1
end

const TINY, HUGE = nextfloat(0.0f0), floatmax(Float32)
# A particle without weight in a constant field.
@testset "A force outside the range of numbers, $(case.name)" for case in (
    # The force is less than half of the smallest number, but the charge is large.
    (name = :tiny, n = 2, width = 2.0^100, x = 0.25, q = 126, m = -126, dt = -56, E = TINY),
    (name = :large, n = 7, width = 2.0^-10, x = 0.5, q = -126, m = 126, dt = -20, E = HUGE),
    (name = :turning, n = 7, width = 2.0^-10, x = 0.5, q = -100, m = 0, dt = -40, E = 0),
)
    ps = particles(Float32, (case.x, (0, 0, 1)); q = 2.0^case.q, m = 2.0^case.m, weight = 0)
    st = YeeElectromagneticPIC(
        YeeGrid((case.n,), (1.0f0,));
        shape = YeeTriangularCloud(case.width),
        left_plate_charge = case.E,
    )
    case.name === :turning && fill!(st.fields.B[2], HUGE)
    init!(st, ps)
    r = replay(st, [ps], Q(2)^case.dt)
    step!(st, ps, 2.0f0^case.dt)
    @test ps.v[1][1] != 0
    @test [v[1] for v in ps.v] == Float32.(only(r.live).v)
    @test ps.x[1][1] == Float32(only(r.live).x)
end

@testset "A run continues from a file, $options" for options in (
    (;),
    (; conductive_layer = LAYER),
    (; relativistic = true),
    (; relativistic = true, conductive_layer = LAYER),
)
    layered, free = haskey(options, :conductive_layer), length(options) == 2
    refused = Pair[
        "schema"=>put(raise, :schema_version),
        "c bits do not match"=>put(raise, :c),
        "stepping policy"=>put(:other, :event_policy),
        "policy version"=>put(raise, :gather_policy_version),
        "completed boundary"=>put(false, :initialized),
        "destination precision"=>put(Float32, :last_work),
        "energy-change history"=>put(NaN, :last_physical_energy_change),
        "zero tangential electric data"=>put(raise, :last_impulse, 2, 1),
        "zero tangential E"=>put(raise, :fields, :E, 3, 9),
        "zero Bx"=>put(raise, :fields, :B, 1, 1),
        "plate charge"=>put(raise, :right_plate_charge),
    ]
    layered && append!(
        refused,
        [
            "profile or policy" => put(:cubic, :layer, :profile),
            "ledger" => put(raise, :layer_history, :last_defect),
        ],
    )
    free && append!(
        refused,
        [
            "requires its opening state" => put(nothing, :free_drift_opening),
            "clock differs" => put(raise, :free_drift_opening, :time),
            "current differs" => put(-, :free_drift_opening, :velocities, 1, 1, 1),
            "particles differ" => put(-, :species, 1, :v, 3, 1),
            "energy histories differ" => put(raise, :last_modified_energy_defect),
        ],
    )
    fresh() = start(pair(); PLATES..., options...)
    check_restart(fresh, (st, species) -> step!(st, species, DT); refused)
end

@testset "A model of one kind of particles continues from a file" begin
    function fresh()
        st, species = start([light()])
        return init!(st, only(species)), only(species)
    end
    check_restart(fresh, (st, ps) -> step!(st, ps, DT))
end

@testset "Invalid models" begin
    line = YeeGrid((8,), (2.0,))
    build(g = line; options...) =
        () -> YeeElectromagneticPIC(g; shape = YeeTriangularCloud(3 / 8), options...)
    layer(options) = build(; conductive_layer = options)
    check_inputs(
        "requires closed PEC" => build(YeeGrid((8,), (2.0,); boundaries = (:periodic,))),
        "one spatial dimension" => build(YeeGrid((2, 2), (1.0, 1.0))),
        "particle boundary policy" => build(particle_boundary = :other),
        "source-free" => build(relativistic = true, particle_boundary = :open),
        "c must be finite and positive" => build(c = 0),
        "background_charge must be finite" => build(background_charge = Inf),
        "left_plate_charge must be finite" => build(left_plate_charge = NaN),
        "requires cells and peak_rate" => layer((; cells = ((2, 2),))),
        "layer profile" => layer((; LAYER..., profile = :linear)),
        "at least one interior cell" => layer((; LAYER..., cells = ((4, 4),))),
    )
    # A layer without cells is no layer.
    @test build(conductive_layer = (cells = ((0, 0),), peak_rate = ((0, 0),)))()._layer === nothing
end

@testset "Invalid particles, fields and steps" begin
    st, species = start(pair())
    fast, others = start(pair(); relativistic = true)
    # Two kinds at rest in the middle can only fail through their own oscillation.
    function resting(charge)
        kinds = [particles(Float64, (1 / 2, (0, 0, 0)); q) for q in (charge, -charge)]
        still = YeeElectromagneticPIC(YeeGrid((4,), (1.0,)); shape = YeeTriangularCloud(1 / 16))
        init!(still, kinds)
        return () -> step!(still, kinds, 1 / 8)
    end
    unused = YeeElectromagneticPIC(st.g; shape = st.shape)
    function late(change!)
        model, bound = start(pair())
        change!(model, bound)
        return () -> step!(model, bound, DT)
    end
    as_fast_as_light = [particles(Float64, (1, (3 / 2, 0, 0)); q = 1)]
    check_inputs(
        "call init! before" => () -> step!(unused, species, DT),
        "call init! before" => () -> diagnose(unused, species),
        "dt must be finite and positive" => () -> step!(st, species, 0),
        "below Maxwell CFL" => () -> step!(st, species, 1 / 6),
        "below Maxwell CFL" => () -> yee_modified_energy(st, 1 / 6),
        "longitudinal rest-mode bound" => resting(9),
        "transverse Maxwell/plasma rest-mode bound" => resting(7.5),
        "exit tube" => late((_, species) -> species[1].v[1][1] = 4),
        "inflow requires" => () -> step!(st, species, DT; inflow = ()),
        "inflow requires" => () -> step!(fast, others, DT; inflow = ()),
        "zero tangential E" => late((st, _) -> st.fields.E[2][1] = 1),
        "zero Bx" => late((st, _) -> st.fields.B[1][2] = 1),
        "must have |v| < c" => () -> start(as_fast_as_light; relativistic = true),
        "identity/order changed" => () -> step!(st, reverse(species), DT),
        "nearest rounding" => () -> without_subnormals(() -> step!(st, species, DT)),
    )
    step!(st, species, DT)
    @test_throws "dt is fixed after" step!(st, species, DT / 2)
    @test_throws "requires fixed dt" yee_modified_energy(st, DT / 2)
end

@testset "A step that fails late changes nothing" begin
    # The second half of the kick overflows.
    fastest = (1 / 2, (prevfloat(floatmax()), 0, 0))
    ps = particles(Float64, fastest; q = 2.0^1022, m = floatmin(), weight = 0)
    g, shape = YeeGrid((2,), (1.0,)), YeeTriangularCloud(1 / 8)
    st = init!(YeeElectromagneticPIC(g; shape, left_plate_charge = 4), ps)
    check_rejected(() -> step!(st, ps, nextfloat(0.0)), "finite", st, ps)
    # A relativistic particle arrives at a wall that the model does not have.
    st, ps = start([particles(Float64, (1 / 8, (-5 / 4, 0, 0)); q = 1 / 4)]; relativistic = true)
    check_rejected(() -> step!(st, ps, DT), "reaches a plate", st, ps)
    # The layer would damp the field to less than nothing.
    st, ps = start(pair(); conductive_layer = (; LAYER..., peak_rate = ((8, 32),)))
    check_rejected(() -> step!(st, ps, DT), "strictly below one", st, ps)
end
