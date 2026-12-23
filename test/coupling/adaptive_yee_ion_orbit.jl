# The midpoint orbit of one ion in fixed fields on a refined adaptive Yee mesh.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
include("../support/adaptive_yee.jl")

orbit(coupling, e, b, ion, dt; position_atol, velocity_atol = position_atol, max_iterations = 10) =
    adaptive_yee_ion_orbit(coupling, e, b, ion..., dt; position_atol, velocity_atol, max_iterations)

@testset "Uniform fields in $T" for (T, atol) in ((Float32, 2.0^-20), (Float64, 2.0^-46))
    coupling = AdaptiveYeeCoupling(yee_mesh(CORNER; T))
    (; topology) = coupling
    e, b = along(topology, (0, 0, 1 // 4)), flux(topology, _ -> (0, 0, 1))
    # The midpoint rule turns the velocity with q*B*dt/2m = 1/4. Its midpoint is (18, 4)/17
    # in the plane, and the electric field adds 1/8 along z.
    ion = (T.((1.5, 1.25, 0.25)), T.((1, 0.5, 0.25)), T(1), T(2))
    moved = orbit(coupling, e, b, ion, 1; position_atol = atol)
    @test moved.velocity isa NTuple{3,T}
    @test maximum(abs, moved.velocity .- (19 / 17, -1 / 34, 3 / 8)) <= 4eps(T)
    @test maximum(abs, moved.position .- (18 / 17 - 1 / 2, 5 / 4 + 4 / 17, 9 / 16)) <= 4eps(T)
    @test moved.winding == (1, 0, 0)
    @test moved.electric_average == (0, 0, 1 // 4)
    @test moved.magnetic_average == (0, 0, 1)
    (; kinetic_change, electric_work) = moved.receipt
    @test kinetic_change == sum(abs2, Q.(moved.velocity)) - sum(abs2, Q.(ion[2]))
    @test isapprox(electric_work, 5 / 64; rtol = 8eps(T))
    rest = orbit(coupling, e, b, ion, 0; position_atol = 0)
    @test (rest.position, rest.velocity) == ion[1:2] && rest.electric_average === nothing
end

@testset "Fields that vary along a path through the refined cell" begin
    coupling = AdaptiveYeeCoupling(yee_mesh(CORNER))
    (; topology) = coupling
    # A field that is the gradient of a potential does work equal to the change of that
    # potential, which the charge samples at both ends.
    potential = [Q(mod(7i, 11), 64) for i in eachindex(topology.vertices)]
    e, still = adaptive_yee_gradient(topology, potential), zeros(Q, length(topology.faces))
    ion = ((0.75, 1.0, 0.375), (1.0, 1.5, -0.25), 3.0, 4.0)
    moved = orbit(coupling, e, still, ion, 1 / 2; position_atol = 1e-12, max_iterations = 40)
    current = adaptive_yee_deposit_current(coupling, [moved.trajectory])
    gain = dot(potential, current.charge_after - current.charge_before)
    @test moved.receipt.electric_work == gain == dot(e, current.impulse)
    @test abs(moved.receipt.kinetic_change - gain) <= 1e-10 && gain != 0

    # The mean field along a straight line is the mean of the fields at many of its points.
    neutral = ((0.25, 0.5, 0.125), (0.5, 0.5, 0.25), 0.0, 1.0)
    radial = flux(topology, identity)
    straight = orbit(coupling, e, radial, neutral, 1; position_atol = 0)
    @test straight.velocity == neutral[2] && straight.position == (0.75, 1.0, 0.375)
    points = [neutral[1] .+ neutral[2] .* ((i - 0.5) / 512) for i = 1:512]
    sampled = [Float64.(adaptive_yee_gather_magnetic(coupling, radial, x)) for x in points]
    @test maximum(abs, straight.magnetic_average .- reduce(.+, sampled) ./ 512) <= 0.01
    @test !allequal(sampled)
end

@testset "An ion that turns back at a jump of the field" begin
    coupling = AdaptiveYeeCoupling(yee_mesh(CORNER))
    (; topology) = coupling
    # The field along x is 16 below x = 1 and -16 above. The ion starts 1/64 below the jump and
    # moves by d = 1/16, a quarter of it below. Its mean field is 16*(1/4 - 3/4) = -8, so its
    # velocity falls from 5/4 to -3/4 in the time 1/4, and the mean of the two is d/(1/4).
    # Repeated kicks alone multiply an error of the velocity by -4.
    potential = [16 * min(x[1], 2 - x[1]) for x in topology.vertices]
    e, still = adaptive_yee_gradient(topology, potential), zeros(Q, length(topology.faces))
    ion = ((63 / 64, 0.7, 0.3), (1.25, 0.0, 0.0), 1.0, 1.0)
    turned = orbit(coupling, e, still, ion, 1 / 4; position_atol = 2.0^-40, max_iterations = 20)
    @test maximum(abs, turned.velocity .- (-3 / 4, 0, 0)) <= 2.0^-39
    @test maximum(abs, turned.position .- (67 / 64, 0.7, 0.3)) <= 2.0^-39
end

@testset "Refused input" begin
    coupling = AdaptiveYeeCoupling(yee_mesh(; T = Float32))
    walls = AdaptiveYeeCoupling(yee_mesh(; T = Float32, periodic = false))
    (; topology) = coupling
    e, b = along(topology, (0, 0, 1 // 4)), flux(topology, _ -> (0, 0, 1))
    x, v = (1.5f0, 1.25f0, 0.25f0), (1.0f0, 0.25f0, 0.25f0)
    move(dt = 1; x = x, v = v, m = 1.0f0, e = e, on = coupling, position_atol = 1e-6, limits...) =
        orbit(on, e, b, (x, v, 1.0f0, m), dt; position_atol, limits...)
    check_inputs(
        "all axes to be periodic" => () -> move(; on = walls),
        "finite state and positive mass" => () -> move(; x = (NaN32, 1.0f0, 0.0f0)),
        "finite state and positive mass" => () -> move(; v = (Inf32, 1.0f0, 0.0f0)),
        "finite state and positive mass" => () -> move(; m = 0.0f0),
        "finite nonnegative dt" => () -> move(-1),
        "outside represented range" => () -> move(1e-60),
        "finite nonnegative tolerances" => () -> move(; position_atol = -1),
        "finite nonnegative tolerances" => () -> move(; velocity_atol = NaN),
        "limit must be in" => () -> move(; max_iterations = 0),
        "exceeds represented range" => () -> move(; e = e * big(10)^50),
        "stagnated above tolerance" => () -> move(; velocity_atol = 0),
        "did not converge" => () -> move(; velocity_atol = 0, max_iterations = 1),
    )
end
