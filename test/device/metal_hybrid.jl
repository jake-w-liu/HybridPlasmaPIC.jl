# The hybrid model on an Apple GPU, against the serial model in double precision, which has its
# own tests in test/integrators and test/models.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
include("support/clouds.jl")
include("support/hybrid_migrations.jl")

const N, L, DT = 8, 4, 1 / 32
const DX = L / N
isothermal(T) = IsothermalElectrons(T(1 / 4))
quadratic(T) = PolytropicElectrons(T(3 / 8), T(2), T(2))
const RESISTIVE = (η = 1 / 16, ηH = 1 / 1024)
# The highest wave of the grid has a part in each component.
field(T) = (fill(T(3 / 4), N), T[(-1)^i / 8 + i / 32 for i = 1:N], T[cospi(i / 2) / 4 for i = 1:N])
double(ps) = ParticleSet{1,Float64}(
    map(a -> Float64.(a), ps.x),
    map(a -> Float64.(a), ps.v),
    Float64.(ps.weight),
    copy(ps.id),
    copy(ps.tag),
    Float64(ps.q),
    Float64(ps.m),
)
function model_of(closure, species; B = field(Float32), coefficients = (;), rest...)
    model = HybridModel(closure(Float32); coefficients...)
    ions = map(resident, species)
    return metal_hybrid_stepper((N,), (Float32(L),), model, ions; dt = DT, B, rest...)
end
"Ions at equal distances with different velocities."
row(count; options...) =
    ions([(L * (i - 0.7) / count, (cospi(i / 3), 1 / i, -i / 8)) for i = 1:count]; options...)

# Closure, shape, coefficients, parts of a magnetic step and the lengths of the steps.
const CASES = (
    (isothermal, CIC(), RESISTIVE, 2, (DT, DT, DT)),
    (isothermal, TSC(), (; η = 1 / 16), 1, (DT, DT, DT)),
    (quadratic, CIC(), (; ηH = 1 / 1024), 1, (DT, DT / 2, 3DT / 2)),
    (quadratic, TSC(), (;), 3, (DT / 2, DT, DT / 4)),
)
@testset "Steps of the serial model, $(case[1:2])" for case in CASES
    closure, shape, coefficients, NB, steps = case
    species = [row(16; weight = 1 / 4), row(9; q = 2, m = 5, weight = 1 / 8, first_id = 17), ions()]
    variable_dt = !allequal(steps)
    st = model_of(closure, species; shape, NB, variable_dt, coefficients)
    hosts = map(double, species)
    g = FourierGrid((N,), (Float64(L),))
    model = HybridModel(closure(Float64); coefficients...)
    serial = HybridStepper(g, model, shape, 25)
    foreach(copyto!, serial.fields.B, field(Float64))
    init!(serial, hosts)
    function compare()
        found, expected = st.fields, serial.fields
        check_markers(st.species, markers(hosts), L)
        for name in (:B, :E)
            @testset "$name" begin
                arrays = map(Array, getproperty(found, name))
                @test error_of(arrays, getproperty(expected, name)) <= 2e-5
            end
        end
        @test error_of((Array(found.n), Array(found.pe)), (expected.n, expected.pe)) <= 2e-5
    end
    compare()
    for h in steps
        @test (variable_dt ? step!(st; dt = h) : step!(st)) === st
        step!(serial, hosts, h; NB)
        compare()
    end
    r = metal_hybrid_host_diagnostics(st)
    @test (r.step, r.time) == (3, sum(steps))
    @test r.velocity_offset == -last(steps) / 2
    @test r.minimum_density ≈ minimum(serial.fields.n) rtol = 2e-5
    @test r.divergence_max <= 1e-6
    budget = energy_budget(hosts, serial.fields.B, serial.fields.n, model.closure, g)
    @test collect(values(r.energy)) ≈ collect(values(budget)) rtol = 2e-5
    if closure === quadratic
        @test r.represented_electron_internal ≈ DX * sum(serial.fields.pe) rtol = 2e-5
    end
    variable_dt && @test (r.last_dt, r.time_before) == (last(steps), sum(steps[1:2]))
end

function erase_inventory(saved)
    for p in saved.species
        fill!(p.weight, 0.0f0)
    end
    return saved
end

const DAMAGES = [
    "record inventory differs" => saved -> Base.structdiff(saved, (; fields = 0)),
    "checkpoint family differs" => saved -> (; saved..., integrator = :other),
    "schema differs" => saved -> (; saved..., schema = 4),
    "configuration differs" => saved -> (; saved..., configuration = (; n = (N,))),
    "clock differs from its fixed step history" => saved -> (; saved..., time = 2saved.time),
    "velocity phase differs" => saved -> (; saved..., velocity_offset = 0.0f0),
    "population inventory differs" => saved -> (; saved..., species = []),
    "positive ion inventory" => erase_inventory,
    "restored hybrid field" =>
        saved -> (; saved..., fields = (; saved.fields..., E = map(-, saved.fields.E))),
    "restored hybrid field" =>
        saved -> (;
            saved...,
            friction = (; saved.friction..., field = map(-, saved.friction.field)),
        ),
    "friction inventory differs" =>
        saved ->
            (; saved..., friction = (; saved.friction..., parts = saved.friction.parts[1:1])),
]
const DAMAGED_INTERVALS = [
    "interval policy differs" => saved -> (; saved..., interval_policy = :other),
    "does not replay its last interval" => saved -> (; saved..., last_dt = 2saved.last_dt),
    "does not replay its last interval" =>
        saved -> (; saved..., step = 2, time_before = floatmin(Float32)),
    "RK4 coefficient" => saved -> (; saved..., step = 2, time_before = 2floatmin(Float32)),
]
# At most two ions of a species reach each node, so the sums do not depend on their order.
sparse(shape) =
    [row(shape == CIC() ? N : N ÷ 2), row(3; q = 2, m = 5, weight = 1 / 8, first_id = N + 1)]
const KINDS = Iterators.product((isothermal, quadratic), (CIC(), TSC()), (false, true))
@testset "Restart, $kind" for kind in KINDS
    closure, shape, variable_dt = kind
    fresh() = model_of(closure, sparse(shape); shape, variable_dt, coefficients = RESISTIVE)
    refused = if closure === isothermal && shape == CIC()
        variable_dt ? DAMAGED_INTERVALS : DAMAGES
    else
        []
    end
    check_restart(fresh, step!; refused)
end

@testset "Older and simpler files, $shape" for (schema, shape) in ((1, CIC()), (2, TSC()))
    fresh(; options...) = model_of(isothermal, sparse(shape)[1:1]; shape, options...)
    st = step!(fresh())
    saved = metal_hybrid_host_snapshot(st)
    # The first files had no resistivity.
    configuration = Base.structdiff(saved.configuration, (; eta = 0, etaH = 0))
    in_directory() do directory
        old, fixed = joinpath(directory, "old"), joinpath(directory, "fixed")
        serialize(old, (; saved..., schema, configuration))
        save_checkpoint(fixed, st)
        archive = joinpath(directory, "archive")
        archive_run(archive, st; rng_seed = 0)
        @test load_archive(archive).meta.backend == "Metal"
        step!(st)
        for (path, options) in ((old, (;)), (fixed, (; variable_dt = true)))
            other = load_checkpoint!(fresh(; options...), path)
            step!(other)
            found, expected = map(metal_hybrid_host_snapshot, (other, st))
            @test isempty(differences(contents(found.fields), contents(expected.fields)))
            @test isempty(differences(contents(found.species), contents(expected.species)))
        end
        resistive = fresh(coefficients = RESISTIVE)
        check_rejected(() -> load_checkpoint!(resistive, old), "schema differs", resistive)
        varying = step!(fresh(variable_dt = true))
        save_checkpoint(fixed, varying)
        other = fresh()
        check_rejected(() -> load_checkpoint!(other, fixed), "interval policy differs", other)
    end
    # Reconstruct the two-step record of the pre-resistivity writer at 9ecbe91f.
    legacy = (; metal_hybrid_host_snapshot(st)..., schema, configuration)
    check_legacy_hybrid(
        () -> fresh(variable_dt = true),
        metal_hybrid_host_snapshot,
        legacy,
        schema + 4,
        DT,
    )
end

@testset "Refused input" begin
    all_ions = [row(N)]
    build(closure = isothermal; options...) = () -> model_of(closure, all_ions; options...)
    simple = HybridModel(isothermal(Float32))
    on_grid(n, length; model = simple) =
        () -> metal_hybrid_stepper((n,), (length,), model, map(resident, all_ions); dt = DT)
    wide = HybridModel(isothermal(Float32); RESISTIVE...)
    # Both q/m are one, but the small charge divided by the large one
    # rounds to zero. Even an empty species has a share in the saved force.
    tiny = floatmin(Float32)
    disparate = [row(N; q = 2^25, m = 2^25, weight = 2.0^-25), ions(; q = tiny, m = tiny)]
    check_inputs(
        "requires a Float32 D1 grid" => on_grid(N, 4.0),
        "requires a power-of-two grid" => on_grid(6, 4.0f0),
        "domain length must be positive" => on_grid(N, 0.0f0),
        "squared wavenumber is not a normal" => on_grid(2, 1.0f-19; model = wide),
        "squared wavenumber is not a normal" => on_grid(4, 1.0f30; model = wide),
        "ordinary private D1 populations" =>
            () -> metal_hybrid_stepper((N,), (4.0f0,), simple, all_ions; dt = DT),
        "requires CIC or TSC" => build(shape = NGP()),
        "NB must be a positive Int" => build(NB = 0),
        "requires de2=0" => build(coefficients = (; de2 = 1e-3)),
        "η must be zero or a nonnegative normal" => build(coefficients = (; η = 1e-50)),
        "ηH must be zero or a nonnegative normal" => build(coefficients = (; ηH = 1e39)),
        "require represented gamma = 2" => build(T -> PolytropicElectrons(T(1), T(1), T(5 / 3))),
        "pe0 must be zero or positive normal" =>
            build(T -> PolytropicElectrons(T(1e-40), T(1), T(2))),
        "ratio of ion charges is not a normal" =>
            () -> model_of(
                isothermal,
                [row(N), row(N; q = 1e-37, m = 1e-37), row(N; q = 1e3)];
                coefficients = RESISTIVE,
            ),
        "ratio of ion charges is not a normal" =>
            () -> model_of(isothermal, disparate; coefficients = RESISTIVE),
        "requires positive ion charges" => () -> model_of(isothermal, [row(N; q = -1)]),
        "B requires three ordinary" => build(B = field(Float32)[1:2]),
        "initial phase exceeds" => build(B = field(Float32)[[2, 1, 3]]),
        "initial phase exceeds" => build(coefficients = (; nfloor = 10)),
    )
end

@testset "A live clock must agree with the carried interval" begin
    fixed = step!(model_of(isothermal, [row(N)]))
    before = saved_state(fixed)
    for key in (:time, :time_before, :last_dt)
        old = getproperty(fixed, key)
        setproperty!(fixed, key, 2.0f0 * Float32(DT))
        @test_throws "fixed step history" step!(fixed)
        @test_throws "fixed step history" metal_hybrid_host_snapshot(fixed)
        setproperty!(fixed, key, old)
        @test isempty(differences(before, saved_state(fixed)))
    end

    varying = model_of(isothermal, [row(N)]; variable_dt = true)
    # The first interval is small enough to disappear into the second sum.
    step!(varying; dt = DT / 2^26)
    step!(varying)
    @test varying.time == varying.last_dt == DT
    before = saved_state(varying)
    old = varying.time_before
    varying.time_before = floatmin(Float32)
    @test_throws "does not replay its last interval" step!(varying; dt = 0)
    varying.time_before = old
    @test isempty(differences(before, saved_state(varying)))
end

@testset "A refused step changes nothing" begin
    fixed = model_of(isothermal, [row(N)])
    check_rejected(() -> step!(fixed; dt = DT / 2), "requires its fixed timestep", fixed)
    varying = model_of(isothermal, [row(N)]; variable_dt = true)
    check_rejected(() -> step!(varying; dt = 2.0f-38), "half interval must be positive", varying)
    fast = model_of(isothermal, [ions([(i * DX - 0.1, (L / DT, 0, 0)) for i = 1:N])])
    check_rejected(() -> step!(fast), "complete hybrid candidate exceeds", fast)
    # A step of the length zero checks the state and keeps it.
    before = saved_state(fixed)
    step!(fixed; dt = 0)
    @test isempty(differences(before, saved_state(fixed)))
    step!(fixed)
    init!(fixed)
    s = metal_hybrid_host_snapshot(fixed)
    @test (s.time, s.step, s.velocity_offset) == (0, 0, 0)
end

@testset "The opening clock must allow every prior RK4 stage and kick" begin
    for (NB, mass, factor) in ((1, 1, 6), (4, 1, 24), (1, 10, 20))
        ps = ions([(i * DX, (0, 0, 0)) for i = 0:(N-1)]; m = mass)
        st = model_of(
            T -> IsothermalElectrons(zero(T)),
            [ps];
            variable_dt = true,
            NB,
            B = ntuple(_ -> zeros(Float32, N), 3),
        )
        h = factor * floatmin(Float32)
        step!(st; dt = h)
        step!(st; dt = h)
        step!(st)
        s = metal_hybrid_host_snapshot(st)
        @test (s.step, s.time_before, s.time) == (3, 2h, DT)
        st.time_before = prevfloat(2h)
        @test_throws "does not replay its last interval" step!(st; dt = 0)
        @test_throws "does not replay its last interval" metal_hybrid_host_snapshot(st)
        st.time_before = s.time_before
        @test isequal(metal_hybrid_host_snapshot(st), s)
        in_directory() do directory
            path = joinpath(directory, "opening")
            serialize(path, (; s..., time_before = prevfloat(2h)))
            check_rejected(
                () -> load_checkpoint!(st, path),
                "does not replay its last interval",
                st,
            )
            serialize(path, s)
            @test isequal(metal_hybrid_host_snapshot(load_checkpoint!(st, path)), s)
        end
    end
end

function beam(q, density, speed)
    positions = [(i * DX, (0, 0, speed)) for i = 0:(N-1)]
    return ions(positions; q, m = q, weight = density * DX / q, first_id = 1 + N * (q - 1))
end

mixture(species, shape = CIC()) = model_of(
    T -> IsothermalElectrons(zero(T)),
    species;
    shape,
    coefficients = (; η = 1 / 16),
    B = ntuple(_ -> zeros(Float32, N), 3),
)

@testset "Common motion gives no resistive force, $shape" for shape in (CIC(), TSC())
    # With exact unit velocities the total flux equals the density,
    # but multiplying 41 by its rounded reciprocal does not give one.
    @test 41.0f0 * inv(41.0f0) != 1
    for streams in ([beam(1, 1, 1), beam(2, 40, 1)], [beam(1, 41, -1), ions(; q = 2)])
        st = mixture(streams, shape)
        for step = 0:2
            step > 0 && step!(st)
            s = metal_hybrid_host_snapshot(st)
            @test all(==(41), s.fields.n)
            @test all(a -> all(iszero, a), s.friction.field)
            @test all(a -> all(iszero, a), Iterators.flatten(s.friction.slips))
            @test all(a -> all(iszero, a), s.fields.E)
            @test all(i -> s.species[i].v == streams[i].v, eachindex(streams))
        end
    end
end

@testset "Resolve the signed velocity difference before combining species" begin
    e = eps(Float32)
    # Equal charge densities give a bulk velocity exactly halfway
    # between the streams. G = e/3 and the two slips are -2e/3 and 4e/3.
    for sign in (-1, 1), reverse_order in (false, true)
        streams = [beam(1, 1, sign), beam(2, 1, sign * nextfloat(1.0f0))]
        reverse_order && reverse!(streams)
        st = mixture(streams)
        s = metal_hybrid_host_snapshot(st)
        for (ps, slip) in zip(streams, s.friction.slips)
            expected = (ps.q == 1 ? -2 : 4) * sign * e / 3
            @test all(v -> isapprox(v, expected; rtol = 4e), slip[3])
        end
        @test all(v -> isapprox(v, sign * e / 3; rtol = 4e), s.friction.field[3])
        @test all(v -> isapprox(v, sign * e / 48; rtol = 4e), s.fields.E[3])
    end
    # Each flux/density equals 3/4, although the totals round separately.
    rounded = mixture([beam(1, 1, 0.75), beam(2, 0.5f0 + 2e, 0.75)])
    s = metal_hybrid_host_snapshot(rounded)
    @test all(a -> all(iszero, a), Iterators.flatten(s.friction.slips))
    @test all(a -> all(iszero, a), s.friction.field)
end

@testset "The saved species forces account for the same field" begin
    fresh() = mixture([beam(1, 1, 1), beam(2, 40, 1), ions()])
    st = fresh()
    in_directory() do directory
        path = joinpath(directory, "mixture")
        for advance in (false, true)
            advance && step!(st)
            saved = metal_hybrid_host_snapshot(st)
            for damage! in (
                s -> fill!(s.friction.parts[1], 2),
                s -> fill!(s.friction.slips[1][3], 1),
                s -> fill!(s.friction.slips[3][1], 1),
                s -> fill!(s.species[2].weight, 1),
            )
                bad = deepcopy(saved)
                damage!(bad)
                serialize(path, bad)
                check_rejected(() -> load_checkpoint!(st, path), "species friction", st)
            end
            save_checkpoint(path, st)
            fill!(st.fields.friction.slips[1][3], 1.0f0)
            @test_throws "species friction" save_checkpoint(path, st)
            load_checkpoint!(st, path)
            @test isequal(metal_hybrid_host_snapshot(st), saved)
        end

        # Recreate the old writer's direct quotients on this exact
        # scatter. One complete old grid remains readable. A mixture
        # of the old and new policies has no corresponding initial state.
        legacy = metal_hybrid_host_snapshot(fresh())
        d = 1.0f0 - 41.0f0 * inv(41.0f0)
        for (j, charge) in enumerate((1, 40))
            speed = first(legacy.friction.parts[j]) * d
            fill!(legacy.friction.slips[j][3], 41speed)
            legacy.friction.field[3] .+= charge * speed
        end
        legacy.fields.E[3] .= legacy.friction.field[3] ./ 16
        serialize(path, legacy)
        load_checkpoint!(st, path)
        @test isequal(metal_hybrid_host_snapshot(st), legacy)
        legacy.fields.E[3][1] = legacy.friction.field[3][1] = 0
        for slip in legacy.friction.slips
            slip[3][1] = 0
        end
        serialize(path, legacy)
        check_rejected(() -> load_checkpoint!(st, path), "species friction", st)
    end
end
