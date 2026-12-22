# Maxwell's equations in vacuum on the Yee grid, also with a given current.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../fields/support/yee.jl")
include("support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

both(f) = (f(Float32), f(Float64))
ordinary(T) =
    map(GRIDS) do (n, dx, boundaries)
        fields = (electric = 1, magnetic = 1)
        (; name = "$T, $n cells", T, n, dx, boundaries, c = 1.25, part = 0.5, fields...)
    end
line(name, T, c, part, electric, magnetic) =
    (; name, T, n = (4,), dx = (1,), boundaries = (:pec,), c, part, electric, magnetic)

# `part` is the step in units of the largest one. In the rows with extreme speeds and spacings the
# factor of one stage leaves the range of ordinary numbers. Two powers of two then replace it, or
# exact arithmetic if this is not enough.
const CASES = (
    ordinary(Float32)...,
    ordinary(Float64)...,
    line("Float32, slow light", Float32, 2.0^-70, 2.0^-80, 2.0^-60, 2.0^100),
    line("Float64, slow light", Float64, 2.0^-600, 2.0^-500, 2.0^-200, 2.0^900),
    (;
        name = "Float64, fast light in wide cells",
        T = Float64,
        n = (4,),
        dx = (2.0^600,),
        boundaries = (:pec,),
        c = 2.0^500,
        part = 2.0^-600,
        electric = 2.0^900,
        magnetic = 2.0^-200,
    ),
    line("Float64, slowest light", Float64, 2.0^-1000, 2.0^-1000, 2.0^-1000, 2.0^1000),
    (;
        name = "Float64, thin and wide cells",
        T = Float64,
        n = (3, 4),
        dx = (2.0^-600, 2.0^600),
        boundaries = (:pec, :periodic),
        c = 1,
        part = 0.5,
        electric = 1,
        magnetic = 1,
    ),
    both(T -> line("$T, largest fields", T, 1, 1 / 8, 0.65floatmax(T), 0.65floatmax(T)))...,
)

function vacuum(case)
    g = grid(case.T, case.n, case.dx, case.boundaries)
    model = MaxwellVacuum(g; c = case.c)
    fill_fields!(model.fields, case.electric, case.magnetic, g)
    return model, case.T(case.part) * maxwell_cfl(model)
end

@testset "A step equals the rational one: $(case.name)" for case in CASES
    model, dt = vacuum(case)
    g, (; E, B) = model.g, deepcopy(model.fields)
    largest(limit) = Q(limit)^2 * sum(dx -> (Q(model.c) / Q(dx))^2, g.dx)
    @test largest(maxwell_cfl(model)) <= 1 < largest(nextfloat(maxwell_cfl(model)))

    nothing_added = map(zero, E)
    # A given current is supported in one dimension.
    impulses = length(g.n) == 1 ? (nothing_added, map(a -> reverse(a) ./ 8, E)) : (nothing_added,)
    for (k, impulse) in enumerate(impulses)
        model, dt = vacuum(case)
        arrays = (model.fields.E..., model.fields.B...)
        result = k == 1 ? step_maxwell!(model, dt) : step_maxwell!(model, dt, impulse)
        @test result === model && (model.time[], model.step[]) == (dt, 1)
        @test all(map(===, arrays, (model.fields.E..., model.fields.B...)))
        exact = leapfrog(g, E, B, model.c, dt, impulse)
        bounds = leapfrog(g, sizes(E), sizes(B), model.c, dt, sizes(impulse), +)
        @test agree(model.fields.E, exact[1], bounds[1])
        @test agree(model.fields.B, exact[2], bounds[2])
    end
    length(g.n) == 1 || continue
    # A current of zeros changes no bit.
    free, driven = first(vacuum(case)), first(vacuum(case))
    step_maxwell!(free, dt)
    step_maxwell!(driven, dt, nothing_added)
    @test isempty(differences(contents(free.fields), contents(driven.fields)))
end

@testset "A standing wave has the frequency of the grid" begin
    g = grid(Float64, (6, 5), (0.75, 1.5), (:pec, :periodic))
    model = MaxwellVacuum(g; c = 1.25)
    x, y = yee_coordinates(g, :electric, 3)
    k = (2pi, 2pi) ./ g.L
    wave = sin.(k[1] .* x) .* cos.(k[2] .* y')
    model.fields.E[3] .= wave
    apply_yee_pec!(model.fields, g)
    dt = 0.8 * maxwell_cfl(model)
    phase = 2asin(model.c * dt * hypot((2 .* sin.(k .* g.dx ./ 2) ./ g.dx)...) / 2)
    foreach(_ -> step_maxwell!(model, dt), 1:9)
    @test model.fields.E[3] ≈ cos(9phase) .* wave atol = 1e-14
end

@testset "A step allocates nothing" begin
    for T in (Float32, Float64)
        g = grid(T, (4, 3, 5), (1, 2, 3), (:pec, :periodic, :pec))
        model = MaxwellVacuum(g)
        @test allocations(step_maxwell!, model, maxwell_cfl(model) / 4) == 0
    end
end

const PLANE = CASES[length(GRIDS)+3]

@testset "A run continues from a file" begin
    check_restart(() -> first(vacuum(PLANE)), model -> step_maxwell!(model, 0.125))
    model = first(vacuum(PLANE))
    step_maxwell!(model, 0.125)
    check_damage(
        model,
        "unsupported fields" => record -> merge(record, (; more = 1)),
        "unsupported Maxwell vacuum checkpoint schema" => put(raise, :schema_version),
        "dimension and precision must match" => put(1, :D),
        "checkpoint c does not match" => put(raise, :c),
        "unsupported field components" => put(F -> merge(F, (; J = F.E)), :fields),
        "must use ordinary CPU arrays" => put(E -> (E[1], E[2]), :fields, :E),
        "wrong shape" => put(a -> a[:, 1:3], :fields, :E, 1),
        "Yee fields must be finite" => put(a -> a .* NaN, :fields, :B, 1),
        "arrays must not alias" => put(F -> (E = F.E, B = (F.B[1], F.B[2], F.B[2])), :fields),
        "zero tangential E and normal B" => put(a -> a .+ 1, :fields, :E, 2),
    )
end

@testset "Invalid steps are refused" begin
    function refused(message, change!, dt = 0.125, impulse...)
        model = first(vacuum(CASES[length(GRIDS)+1]))
        impulse = map(p -> p === :zero ? map(zero, model.fields.E) : p, impulse)
        change!(model, impulse...)
        state() = contents(model.fields, model.time[], model.step[])
        before = state()
        @test_throws message step_maxwell!(model, dt, impulse...)
        @test isempty(differences(state(), before))
    end
    same(model, impulse...) = nothing
    limit = maxwell_cfl(first(vacuum(CASES[length(GRIDS)+1])))
    refused("dt must be finite", same, 0)
    refused("strictly below the Maxwell CFL limit", same, limit)
    refused("does not advance the clock", (m, _...) -> m.time[] = 1e30)
    refused("zero tangential E and normal B", (m, _...) -> m.fields.B[1][1] = 1)
    refused("Yee fields must be finite", (m, _...) -> m.fields.E[1][2] = NaN)
    refused("wrong shape", (m, _...) -> resize!(m.fields.E[1], 2))
    # The magnetic field passes the largest number in the last stage.
    function grow!(model)
        fill!(model.fields.B[3], 0.95floatmax())
        model.fields.E[2][2:3] .= (0.25, -0.25) .* floatmax()
    end
    refused("nonfinite field", grow!)
    refused("three current arrays", same, 0.125, nothing)
    refused("ordinary CPU vectors", same, 0.125, (zeros(3), zeros(4), zeros(Float32, 4)))
    refused("wrong shape", same, 0.125, (zeros(3), zeros(3), zeros(4)))
    refused("electric data must be finite", (_, p) -> p[1][2] = Inf, 0.125, :zero)
    refused("zero tangential electric data", (_, p) -> p[3][4] = 1, 0.125, :zero)
    refused("must not alias", same, 0.125, (zeros(3), fill(zeros(4), 2)...))
    lower!(model, p) = (model.fields.E[1][2] = -(p[1][2] = floatmax()))
    refused("nonfinite field", lower!, 0.125, :zero)
    plane, dt = vacuum(PLANE)
    check_inputs(
        "support one spatial dimension" => () -> step_maxwell!(plane, dt, plane.fields.E),
        "c must be finite and positive" => () -> MaxwellVacuum(plane.g; c = 0),
    )
end
