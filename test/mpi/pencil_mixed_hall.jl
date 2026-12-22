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
owned(arrays, op) = map(a -> fill_cells!(a, distributed_field(op)), arrays)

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
    # Numbers near the end of the range are scaled for their transform. This changes no digit.
    high = exponent(floatmax(T)) - 3
    for (derivative!, count, input) in cases
        expected = waves(T, n, count)
        fields, large = owned(expected, op), owned(expected, op)
        derivative!(expected, input, serial)
        derivative!(fields, owned(input, op), op)
        @test field_error(expected, fields) <= 64eps(T)
        derivative!(large, owned(map(a -> ldexp.(a, high), input), op), op)
        @test map(parent, large) == map(a -> ldexp.(parent(a), high), fields)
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
    none, one = zeros(n), ones(n)
    flow, out = (fill(tiny, n), none, zeros(n)), owned(waves(Float64, n, 3), op)
    rate!(B) = mixed_hall_rhs!(
        out,
        owned(B, op),
        only(owned((one,), op)),
        owned(flow, op),
        physics,
        op,
        distributed_mixed_hall_workspace(op),
    )
    before = map(copy ∘ parent, out)
    @test_throws "underflows as a whole" rate!((none, none, fill(tiny, n)))
    @test map(parent, out) == before
    # They do not matter if any rank holds a larger field.
    B, rate = (one, none, fill(tiny, n)), waves(Float64, n, 3)
    flow[3][:, 1] .= 1 / 8
    given = mixed_hall_rhs!(rate, B, one, flow, physics, serial, MixedHallWorkspace(serial))
    @test field_error(given.E, rate!(B).E) <= 8eps() && field_error(rate, out) <= 64eps()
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
