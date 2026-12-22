# The velocity of the electrons and the rate of the magnetic field on a periodic grid.
using HybridPlasmaPIC, Test, Main.TestSupport

@testset "Electrons carry the current that the ions leave in $T" for T in (Float32, Float64)
    # The box has the lengths 2pi and pi, so sin(x + 2y) has the derivatives (1, 2) cos(x + 2y).
    g = FourierGrid((8, 6), T.((2pi, pi)))
    wave(f) = [f(2pi * i / 8 + 2 * (pi * j / 6)) for i = 0:7, j = 0:5]
    f = HybridFields{2,T}(g.n)
    foreach((B, size) -> B .= size .* wave(sin), f.B, (2, -1, 3)) # The field has no divergence.
    foreach(fill!, f.ui, (1, -2, 3))
    f.n .= 2
    f.n[1] = 1 / 8
    electrons = ntuple(_ -> similar(f.n), 3)
    @test electron_velocity!(electrons, f, g; nfloor = 1 / 2) === electrons
    # The curl of (2, -1, 3) sin(x + 2y) is (6, -3, -5) cos(x + 2y).
    J, n = [size .* wave(cos) for size in (6, -3, -5)], max.(f.n, 1 / 2)
    miss(a, b) = maximum(abs, a .- b) / eps(T)
    @test all(<=(256), map(miss, f.J, J))
    @test all(<=(256), map((u, ion, J) -> miss(u, ion .- J ./ n), electrons, (1, -2, 3), J))
    # The result can replace the velocity of the ions.
    @test electron_velocity!(f.ui, f.ui, f.J, f.n; nfloor = 1 / 2) == electrons

    rate = ntuple(_ -> similar(f.n), 3)
    @test faraday_rhs!(rate, f.B, g) === rate
    @test all(<=(256), map((a, b) -> miss(a, -b), rate, J))
end

@testset "Refused arrays" begin
    a, b = ntuple(_ -> ones(4), 3), (ones(4), ones(4), ones(5))
    check_inputs(
        "ue[3] size (5,) does not match" => () -> electron_velocity!(b, a, a, ones(4)),
        "ui[3] size (5,) does not match" => () -> electron_velocity!(a, b, a, ones(4)),
        "J[3] size (5,) does not match" => () -> electron_velocity!(a, a, b, ones(4)),
        "nfloor must be finite and positive" =>
            () -> electron_velocity!(a, a, a, ones(4); nfloor = 0),
    )
    @test a == ntuple(_ -> ones(4), 3)
end
