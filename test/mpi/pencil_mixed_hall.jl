# The field operators of the open Hall model on 4 ranks: derivatives, the Hall rate, the penalty
# at the walls and the projection. The serial operators have tests of their own.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/pencil_fields.jl")
include("../support/pencil_particles.jl")
include("../support/pencil_mixed_hall.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const Q = Rational{BigInt}

"Return arrays of random numbers between -1/2 and 1/2, which are the same on every rank."
waves(T, n, count, seed = 0) = ntuple(c -> rand(Xoshiro(seed + c), T, n...) .- T(1 / 2), count)
operators((n, lengths), T; options...) = (
    MixedShockOperators(n, T.(lengths)),
    distributed_mixed_shock_operators(n, T.(lengths); options...),
)

@testset "Derivatives in $T on $(length(grid[1])) axes" for T in (Float32, Float64),
    grid in (PLANE, BOX)

    serial, op = operators(grid, T)
    n, D = serial.n, length(serial.n)
    scalar, vector = waves(T, n, 1), waves(T, n, 3)
    transpose(axis) = (out, f, op) -> mixed_derivative_transpose!(only(out), only(f), op, axis)
    cases = [
        ((out, f, op) -> mixed_gradient!(out, only(f), op), D, scalar),
        (mixed_curl!, 3, vector),
        ((out, v, op) -> mixed_divergence!(only(out), v, op), 1, vector),
        [(transpose(axis), 1, scalar) for axis = 1:D]...,
    ]
    # Numbers near the end of the range are scaled for their transform.
    high = exponent(floatmax(T)) - 3
    for (derivative!, count, input) in cases
        expected = waves(T, n, count)
        fields, large = owned(expected, op), owned(expected, op)
        derivative!(expected, input, serial)
        derivative!(fields, owned(input, op), op)
        @test field_error(expected, fields) <= 64eps(T)
        derivative!(large, owned(map(a -> ldexp.(a, high), input), op), op)
        @test field_error(map(a -> ldexp.(a, high), expected), large) <= 64eps(T)
    end
end

# The penalty acts at one wall in each case.
@testset "The Hall rate and the penalty for $(nameof(typeof(case[3])))" for case in (
    (Float32, PLANE, IsothermalElectrons(0.3f0), (0.5f0, 0.0f0)),
    (Float64, BOX, EvolvingElectrons(5 / 3), (0.0, 0.25)),
)
    T, grid, closure, sat_speeds = case
    (serial, op), physics = operators(grid, T), HybridModel(closure)
    n, evolving = serial.n, closure isa EvolvingElectrons
    B, flow, (density, pe) = waves(T, n, 3), waves(T, n, 3, 3), waves(T, n, 2, 6)
    foreach(a -> a .+= 1, (density, pe))
    single(a) = only(owned((a,), op))
    stage = (owned(B, op), single(density), owned(flow, op), physics, op)
    pressure = evolving ? single(pe) : nothing
    rate, out = waves(T, n, 3), owned(B, op)
    scratch, options = MixedHallWorkspace(serial), evolving ? (; pressure = pe) : (;)
    given = mixed_hall_rhs!(rate, B, density, flow, physics, serial, scratch; options...)
    hall = mixed_hall_rhs!(out, stage..., distributed_mixed_hall_workspace(op); pressure)
    @test all(name -> field_error(given[name], hall[name]) <= 64eps(T), (:E, :J, :gradp, :rate))
    @test all(name -> field_error((given[name],), (hall[name],)) <= 8eps(T), (:pe, :ninv))
    @test map(parent, out) == map(parent, hall.rate)
    # The field carries the energy E x B out through both walls.
    flux = given.E[2] .* B[3] .- given.E[3] .* B[2]
    low, high = map(x -> prod(serial.dx[2:end]) * sum(selectdim(flux, 1, x)), (1, n[1]))
    names = (:magnetic_power, :current_work, :outward_poynting, :identity_residual)
    walls = (hall.budget.outward_poynting_low, hall.budget.outward_poynting_high)
    @test gap((given.budget[names], -low, high) => (hall.budget[names], walls...)) <= 256eps(T)

    # A wall node with the half width dx/2 changes at the rate -speed*(b - target)/(dx/2).
    targets = ((T(1 / 4), T(1 / 8)), (T(-1 / 4), T(1 / 16)))
    side = findfirst(>(0), sat_speeds)
    works, half = [Q(0), Q(0)], prod(Q, serial.dx) / 2
    for c = 2:3, I in CartesianIndices(Base.tail(n))
        x = CartesianIndex(side == 1 ? 1 : n[1], I)
        b, target = Q(B[c][x]), Q(targets[side][c-1])
        exact = -Q(sat_speeds[side]) * (b - target) / (Q(serial.dx[1]) / 2)
        stored = H._from_exact(T, exact)
        rate[c][x] += stored
        works .+= half .* b .* (exact, Q(stored))
    end
    work = distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)
    result = mixed_hall_rhs!(out, stage..., work; pressure)
    @test field_error(rate, out) <= 64eps(T)
    budget = result.budget
    @test [budget.ideal_sat_work[side], budget.sat_work[side]] == works
    @test budget.sat_rounding_work[side] == works[2] - works[1]
    parts = (:ideal_sat_work, :sat_work, :sat_rounding_work, :assembly_work)
    @test all(name -> iszero(budget[name][3-side]), parts)
    # The rest of the power comes from the rounding of the sum of both rates.
    total = mixed_magnetic_rate_budget(first(stage), result.hall.E, result.hall.J, out, op)
    @test total.magnetic_power == budget.magnetic_power
    added = total.magnetic_power - result.hall.budget.magnetic_power
    @test added == works[2] + budget.assembly_work[side]
end

@testset "Products below the smallest number" begin
    (serial, op), physics = operators(PLANE, Float64), HybridModel(IsothermalElectrons(0.0))
    n, tiny = serial.n, sqrt(floatmin()) / 1024
    density, flow = ones(n), (fill(tiny, n), zeros(n), zeros(n))
    out = owned(waves(Float64, n, 3), op)
    rate!(B) = mixed_hall_rhs!(
        out,
        owned(B, op),
        only(owned((density,), op)),
        owned(flow, op),
        physics,
        op,
        distributed_mixed_hall_workspace(op),
    )
    before = map(copy ∘ parent, out)
    @test_throws "underflows as a whole" rate!((zeros(n), zeros(n), fill(tiny, n)))
    @test map(parent, out) == before
    # They do not matter if any rank holds a larger field.
    B, rate = (ones(n), zeros(n), fill(tiny, n)), waves(Float64, n, 3)
    flow[3][2:3, 1] .= 1 / 8
    given = mixed_hall_rhs!(rate, B, density, flow, physics, serial, MixedHallWorkspace(serial))
    @test field_error(given.E, rate!(B).E) <= 8eps()
    @test field_error(rate, out) <= 64eps()
end

"Return the numbers of a report without the fields that it borrows."
numbers(report) = Base.structdiff(report, (; correction = 0))

function check_projection(T, grid; options...)
    serial, op = operators(grid, T; options...)
    plain = MixedHallProjectionWorkspace(serial)
    work = distributed_mixed_hall_projection_workspace(op)
    raw, change = waves(T, serial.n, 3), waves(T, serial.n, 3, 3)
    B, rate = map(similar, raw), map(similar, change)
    fields, rates = owned(raw, op), owned(change, op)
    function check(expected, report, out, mine)
        @test field_error(out, mine) <= 256eps(T)
        @test field_error(expected.correction, report.correction) <= 256eps(T)
        @test gap((numbers(expected),) => (numbers(report),)) <= 1024eps(T)
    end
    expected = project_mixed_field!(B, raw, serial, plain)
    check(expected, project_mixed_field!(fields, owned(raw, op), op, work), B, fields)
    expected = project_mixed_rate!(rate, change, B, serial, plain)
    report = project_mixed_rate!(rates, owned(change, op), owned(B, op), op, work)
    check(expected, report, rate, rates)
    project_mixed_field!(fields, owned(map(zero, raw), op), op, work)
    @test all(a -> all(iszero, parent(a)), fields)
end

@testset "Projection" begin
    check_projection(Float32, PLANE)
    check_projection(Float64, BOX)
    # With fewer layers than ranks, the modes take another way between the ranks.
    on_two_ranks(comm -> check_projection(Float64, ((9, 4, 1), (4.0, 2.2, 1.0)); comm))
end

@testset "Grids that are refused" begin
    n, lengths = (5, 4), (1.0, 1.0)
    grid(n, lengths) = () -> distributed_mixed_shock_operators(n, lengths)
    check_inputs(
        on_rank(1, "two or three integer sizes") => grid(faulty((5,), n), lengths),
        on_rank(1, "two or three integer sizes") => grid(faulty((5, 4.0), n), lengths),
        on_rank(1, "at least three nodes") => grid(faulty((2, 4), n), lengths),
        on_rank(1, "share grid precision") => grid(n, faulty((1.0, 1.0f0), lengths)),
        on_rank(1, "lengths must be positive") => grid(n, faulty((1.0, Inf), lengths)),
        on_rank(1, "configuration differs") => grid(n, faulty((1.0, 2.0), lengths)),
        "an empty mixed pencil" => grid((3, 4), lengths),
        "spacings must be positive" => grid(n, (1.0, nextfloat(0.0))),
        "invalid distributed mixed SBP" => grid(n, (1.2e-307, 1.0)),
        "coefficients must be finite" => grid(n, (1.0, 1e-308)),
    )
end

# In the rest of this file only rank 1 holds a bad value, and no rank may store a result. The nodes
# have the distance one along x. The waves along y and z are so long that a large value on rank 1
# gives no large derivative on another rank.
const LONG = ((5, 5, 4), (4.0, 350.0, 200.0))
constant(value, op) = fill_cells!(cell -> value, distributed_field(op))
bad(value, op; usual = 1.0) = constant(faulty(value, usual), op)

@testset "Derivatives that are refused" begin
    (_, op), (_, other), (_, single) = operators.((LONG,), (Float64, Float64, Float32))
    f, blank, wide = constant(1.0, op), constant(0.0, op), bad(nextfloat(0.0), op; usual = 1e308)
    v, out = ntuple(_ -> constant(1.0, op), 3), ntuple(_ -> distributed_field(op), 3)
    steep(top) = fill_cells!(cell -> faulty(cospi(cell[1]) * top, 0.0), distributed_field(op))
    gradient(f; out = out) = () -> mixed_gradient!(out, f, op)
    curl(v; out = out) = () -> mixed_curl!(out, v, op)
    divergence(v) = () -> mixed_divergence!(out[1], v, op)
    transposed(f, axis = 1) = () -> mixed_derivative_transpose!(out[1], f, op, axis)
    mark!(out)
    # A rank that fails must not send the old contents of its buffer to the others.
    fill!(parent(op.physical), NaN)
    check_inputs(
        at_fault("CPU PencilArray{Float64}", gradient(faulty(parent(f), f))),
        at_fault("CPU PencilArray{Float64}", gradient(faulty(distributed_field(single), f))),
        at_fault("this operator's physical pencil", gradient(faulty(distributed_field(other), f))),
        at_fault("gradient output must be a tuple", gradient(f; out = faulty(out[1:2], out))),
        at_fault("curl output must be a tuple", curl(v; out = faulty(out[1:2], out))),
        at_fault("curl input must be a tuple", curl(faulty(v[1:2], v))),
        at_fault("divergence input must be a tuple", divergence(faulty(v[1:2], v))),
        at_fault("roles must be independent", curl(v; out = faulty(v, out))),
        at_fault("transpose axis must be between 1 and 3", transposed(f, faulty(4, 1))),
        at_fault("transpose configuration differs", transposed(f, faulty(2, 1))),
        at_fault("nearest rounding", () -> without_subnormals(gradient(f))),
        at_fault("mixed input crosses", gradient(bad(Inf, op))),
        at_fault("dynamic range is too wide", gradient(wide)),
        at_fault("dynamic range is too wide", curl((f, wide, blank))),
        at_fault("mixed gradient crosses", gradient(steep(1e308))),
        at_fault("mixed curl crosses", curl((f, steep(1e308), blank))),
        at_fault("mixed divergence crosses", divergence((steep(1e308), f, blank))),
        at_fault("transpose inverse norm crosses", transposed(steep(1e308))),
        at_fault("mixed transpose crosses", transposed(steep(0.8e308))),
    )
    @test is_marked(out)
end

@testset "Rates that are refused" begin
    (_, op), (_, other) = operators.((LONG,), (Float64, Float64))
    vector(value) = ntuple(_ -> constant(value, op), 3)
    f, blank, v, u, rest, out = constant(1.0, op), constant(0.0, op), map(vector, (1, 1, 0, 0))...
    electrons, evolving = IsothermalElectrons(0.3), HybridModel(EvolvingElectrons(5 / 3))
    model, hot = HybridModel(electrons), HybridModel(IsothermalElectrons(1e308))
    thin = HybridModel(electrons; nfloor = 1e-310)
    work, foreign = map(distributed_mixed_hall_workspace, (op, other))
    rate(; B = v, density = f, flow = u, physics = model, work = work, out = out, options...) =
        () -> mixed_hall_rhs!(out, B, density, flow, physics, op, work; options...)
    mine(electrons; options...) = faulty(HybridModel(electrons; options...), model)
    mark!(out)
    check_inputs(
        at_fault("needs a HybridModel", rate(physics = faulty(electrons, model))),
        at_fault("workspace must belong to this operator", rate(work = faulty(foreign, work))),
        at_fault("mixed vector must be a tuple", rate(flow = faulty(u[1:2], u))),
        at_fault("rate output must be a tuple", rate(out = faulty(out[1:2], out))),
        at_fault("rate output must be a tuple", rate(out = faulty(nothing, out))),
        # The fields of an earlier report belong to the workspace.
        at_fault("roles must be independent", rate(out = faulty(work.rate, out))),
        at_fault("requires original η=ηH=de2=0", rate(physics = mine(electrons; η = 0.1))),
        at_fault("grid-precision isothermal", rate(physics = mine(IsothermalElectrons(0.3f0)))),
        at_fault("grid-precision isothermal", rate(physics = faulty(evolving, model))),
        at_fault("grid-precision EvolvingElectrons", rate(pressure = faulty(blank, nothing))),
        at_fault("stage configuration differs", rate(physics = mine(IsothermalElectrons(0.4)))),
        at_fault("density must be at least nfloor", rate(density = bad(0.0, op))),
        at_fault("strictly positive", rate(physics = evolving, pressure = bad(0.0, op))),
        at_fault("Hall pressure crosses", rate(physics = hot, density = bad(2.0, op))),
        at_fault("density crosses", rate(physics = thin, density = bad(1e-310, op))),
        at_fault(
            "electric field crosses",
            rate(B = (v[1], bad(1e200, op), v[3]), flow = (bad(1e200, op), u[2:3]...)),
        ),
        at_fault(
            "budget input must be a tuple",
            () -> mixed_magnetic_rate_budget(v, u, rest, faulty(out[1:2], out), op),
        ),
    )

    targets, B = ((0.0, 0.0), (0.0, 0.0)), (blank, constant(1e100, op), rest[1])
    penalty(sat_speeds) = distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)
    left, right = penalty((1.0, 0.0)), penalty((0.0, 1.0))
    # The field and the penalty change the field at the first wall by -1e308 each.
    jet = fill_cells!(cell -> faulty(cell[1] == 1 ? 1e208 : 0.0, 0.0), distributed_field(op))
    check_inputs(
        at_fault("finite at grid precision", () -> penalty(faulty((1, 1), (1.0, 1.0)))),
        at_fault("rate output must be a tuple", rate(work = left, out = faulty(nothing, out))),
        at_fault("stage configuration differs", rate(work = faulty(left, right))),
        at_fault(
            "SAT rate exceeds grid range",
            rate(B = (blank, bad(1e100, op), rest[1]), work = penalty((1e250, 0.0))),
        ),
        at_fault(
            "combined SAT rate exceeds grid range",
            rate(; B, flow = (jet, rest[2:3]...), work = penalty((5e207, 0.0))),
        ),
    )
    @test is_marked(out)
end

@testset "Projections that are refused" begin
    # The constraints are multiplied by the spacing along x, which is 10 on the last grid.
    far = (first(BOX), (40.0, 3.5, 2.0))
    op, other, long = map(grid -> last(operators(grid, Float64)), (BOX, BOX, far))
    plan, foreign, far_plan = map(distributed_mixed_hall_projection_workspace, (op, other, long))
    still(op) = ntuple(_ -> distributed_field(op), 3)
    noise = waves(Float64, op.n, 3)
    B, rest, out, large = owned(noise, op), still(op), still(op), owned(3e307 .* noise, long)
    project(; B = B, work = plan, out = out, options...) =
        () -> project_mixed_field!(out, B, op, work; options...)
    rate(change, B; options...) = () -> project_mixed_rate!(out, change, B, op, plan; options...)
    mark!(out)
    check_inputs(
        at_fault("workspace must belong", project(work = faulty(foreign, plan))),
        at_fault("projection output must be a tuple", project(out = faulty(out[1:2], out))),
        at_fault("projection input must be a tuple", project(B = faulty(B[1:2], B))),
        at_fault("relative tolerance must be below one", project(rtol = faulty(1.0, 0.1))),
        at_fault("projection configuration differs", project(rtol = faulty(0.2, 0.1))),
        "constraint rows crosses its finite range" =>
            () -> project_mixed_field!(still(long), large, long, far_plan),
        "distributed field equation" => project(rtol = 1e-30),
        "input B state constraint" => rate(rest, B),
        "distributed rate equation" => rate(B, rest; rtol = 1e-30),
    )
    @test is_marked(out)
end
