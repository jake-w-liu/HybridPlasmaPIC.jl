# Ohm's law with a Hall term on an adaptive Yee mesh, and its midpoint step.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("../support/adaptive_yee.jl")

const V = (1 // 4, 1 // 8, -1 // 3)
induction = adaptive_yee_hall_induction

# Edge values without any symmetry. They vanish on the edges of conducting walls.
function rough(operator, stride = 5)
    free = operator._hodge.free_edges
    return [free[i] ? Q(mod(stride * i, 7) - 3, 16) : zero(Q) for i in eachindex(free)]
end
uneven(topology) = [Q(2 + mod(3i, 5), 3) for i in eachindex(topology.addresses)]
midpoint(operator, b, dt; density = 1, atol = 1e-12, rtol = 0, max_iterations = 60, sources...) =
    adaptive_yee_hall_midpoint(operator, b, density, dt; atol, rtol, max_iterations, sources...)
energy(operator, b) = midpoint(operator, b, 0).receipt.magnetic_energy_before

@testset "The Hall field on a refined mesh, periodic = $periodic" for periodic in (true, false)
    operator = AdaptiveYeeHallInduction(yee_mesh(CORNER; periodic))
    (; topology) = operator
    b, density = adaptive_yee_curl(topology, rough(operator)), uneven(topology)
    # All three mass solves see zero loads. Each result owns its edge vector,
    # and a subsequent nonzero load on the same operator still needs a solve.
    hodge = operator._hodge
    load = zeros(Q, length(topology.edges))
    quiet = induction(operator, zero(b), density; weak_ion_current = load)
    @test quiet.current == quiet.ion_current == quiet.electric == load
    @test quiet.current !== quiet.current_load && quiet.electric !== quiet.hall_load
    @test quiet.ion_current !== quiet.weak_ion_current
    @test (@atomic hodge.electric_blocks.value) === nothing
    hall = induction(operator, b, density)
    @test (@atomic hodge.electric_blocks.value) !== nothing
    @test induction(operator, b, 2density).electric == hall.electric / 2
    @test hall.magnetic_rate == -adaptive_yee_curl(topology, hall.electric)

    # A small loop of electric field changes the magnetic energy by its work on the current.
    other = rough(operator, 3)
    change = adaptive_yee_curl(topology, other)
    work = energy(operator, b + change) - energy(operator, b) - energy(operator, change)
    @test dot(other, hall.current_load) == work != 0

    # If the ions carry the whole current, the electrons rest and need no field.
    still = induction(operator, b, density; weak_ion_current = hall.current_load)
    @test still.ion_current == hall.current && any(!iszero, hall.electric)
    @test all(iszero, still.electric)
end

@testset "Moving ions in a uniform field" begin
    operator = AdaptiveYeeHallInduction(yee_mesh(CORNER))
    (; topology) = operator
    B = (1 // 2, 1 // 4, 1)
    b = flux(topology, _ -> B)
    @test energy(operator, b) == sum(abs2, B) * 6 // 2
    moving(ion_velocity) = induction(operator, b, 2; ion_velocity)
    @test moving(V).electric == along(topology, cross(collect(B), collect(V)))
    @test all(iszero, moving(V).current) && all(iszero, moving((0, 0, 0)).electric)
    # The parts of the field from two groups of leaves add up.
    group = [isodd(i) ? V : (0, 0, 0) for i in eachindex(topology.addresses)]
    rest = [v == V ? (0, 0, 0) : V for v in group]
    @test moving(group).electric + moving(rest).electric == moving(V).electric
    @test moving(group).electric != moving(rest).electric
end

@testset "Resistivity" begin
    mesh = yee_mesh()
    profile = [Q(mod(i, 3)) for i in eachindex(mesh.addresses)]
    fields = map((profile, 3 .- profile, 3)) do resistivity
        operator = AdaptiveYeeHallInduction(mesh; resistivity)
        b = adaptive_yee_curl(operator.topology, rough(operator))
        induction(operator, b, uneven(operator.topology))
    end
    first_part, second_part, whole = fields
    @test whole.resistive_electric == 3whole.current
    @test whole.joule_power == 3dot(whole.current, whole.current_load) > 0
    @test first_part.resistive_electric + second_part.resistive_electric == 3whole.current
    @test first_part.joule_power + second_part.joule_power == whole.joule_power
    @test first_part.electric == first_part.ideal_electric + first_part.resistive_electric
    @test AdaptiveYeeHallInduction(mesh; resistivity = 0)._resistivity === nothing
end

@testset "Midpoint steps in $T" for (T, atol) in ((Float32, 1e-7), (Float64, 1e-12))
    operator, h = AdaptiveYeeHallInduction(yee_mesh(; T); resistivity = 1 // 8), 1 // 256
    (; topology) = operator
    b = adaptive_yee_curl(topology, rough(operator))
    load = adaptive_yee_curl(topology, rough(operator, 3))
    load = induction(operator, load, 1).current_load
    for sources in ((;), (; ion_velocity = V), (; weak_ion_current = load))
        step = midpoint(operator, b, h; atol, sources...)
        @test step.electric isa Vector{T}
        @test step.magnetic == b - h * adaptive_yee_curl(topology, step.electric)
        rate = induction(operator, (b + step.magnetic) / 2, 1; sources...).magnetic_rate
        @test maximum(abs, step.magnetic - b - h * rate) <= atol
        (; joule_work, energy_change, midpoint_ion_mechanical_work) = step.receipt
        @test energy_change == energy(operator, step.magnetic) - energy(operator, b)
        # The residual acts on 24 faces with a field below ten.
        @test joule_work > 1e4atol
        @test abs(energy_change + joule_work + midpoint_ion_mechanical_work) <= 240atol
    end
    relative = midpoint(operator, b, h; atol = 0, rtol = 1e-3).receipt
    @test relative.tolerance == Q(1e-3) * maximum(abs, b)
    @test relative.iterations < midpoint(operator, b, h; atol).receipt.iterations
    @test midpoint(operator, b, 0).magnetic == b
end

@testset "Refused input" begin
    operator = AdaptiveYeeHallInduction(yee_mesh(; T = Float32))
    walls = AdaptiveYeeHallInduction(yee_mesh(; periodic = false))
    b, load = adaptive_yee_curl(operator.topology, rough(operator)), rough(operator)
    zeros_b, ones_e = zeros(length(walls.topology.faces)), ones(length(walls.topology.edges))
    zero_load(n) = () -> H._ayh_inverse(operator._hodge, zeros(Q, n))
    hall(n = 1; options...) = induction(operator, b, n; options...)
    step(dt = 1 / 256; options...) = midpoint(operator, b, dt; options...)
    vast = big(10)^50
    check_inputs(
        "resistivity must be nonnegative" =>
            () -> AdaptiveYeeHallInduction(yee_mesh(); resistivity = -1),
        "strictly positive ion charge density" => () -> hall(0),
        "either ion_velocity or weak_ion_current" =>
            () -> hall(; ion_velocity = V, weak_ion_current = load),
        "must be an edge vector" => () -> hall(; weak_ion_current = V),
        "one value per edge" => zero_load(length(load) - 1),
        "one value per edge" => zero_load(length(load) + 1),
        "three finite Cartesian components" => () -> hall(; ion_velocity = (1, 2)),
        "three finite Cartesian components" => () -> hall(; ion_velocity = (1.0, 2.0, NaN)),
        "one ion velocity triple per leaf" => () -> hall(; ion_velocity = [V]),
        "zero on constrained PEC edges" =>
            () -> induction(walls, zeros_b, 1; weak_ion_current = ones_e),
        "zero normal magnetic flux" => () -> induction(walls, zeros_b .+ 1, 1),
        "finite nonnegative dt" => () -> step(-1),
        "finite nonnegative dt" => () -> step(Inf),
        "must survive conversion" => () -> step(1e-60),
        "finite atol >= 0 and 0 <= rtol < 1" => () -> step(; atol = -1),
        "finite atol >= 0 and 0 <= rtol < 1" => () -> step(; rtol = 1),
        "limit must be in" => () -> step(; max_iterations = 0),
        "limit must be in" => () -> step(; max_iterations = typemax(Int)),
        "overflows Float32" => () -> step(; density = 1 // vast),
        "stagnated above tolerance" => () -> step(; atol = 0),
        "did not converge" => () -> step(; atol = 0, max_iterations = 1),
    )
end
