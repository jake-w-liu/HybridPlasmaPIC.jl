using HybridPlasmaPIC, Test, Main.TestSupport

# Manufactured h is linear in x and a single wave on each transverse axis,
# so the SBP faces and every interior derivative are exact before rounding.
@testset "Density pressure is a pure electric gradient on $n in $T" for (n, T) in (
    ((5, 6), Float32),
    ((5, 7, 4), Float64),
)

    D = length(n)
    op = MixedShockOperators(n, ntuple(d -> T(d + 1), D))
    h = zeros(T, n)
    vector() = ntuple(_ -> zeros(T, n), 3)
    B, ui, out, expected = vector(), vector(), vector(), vector()
    for I in CartesianIndices(n)
        x = op.coordinates[1][I[1]]
        h[I] = x / 4
        expected[1][I] = -1 / 4
        for d = 2:D
            k = 2π / op.L[d]
            a = k * op.coordinates[d][I[d]]
            h[I] += (1 + x) * sin(a) / 8
            expected[1][I] -= sin(a) / 8
            expected[d][I] = -k * (1 + x) * cos(a) / 8
        end
    end
    ordinary = MixedHallWorkspace(op)
    specific = MixedHallWorkspace(op; pressure_force = :enthalpy_gradient)
    p0, n0 = T(2), T(1.25)
    for gamma in (T(5 / 3), T(3 / 4), nextfloat(one(T)), one(T), nothing)
        # Invert the pressure primitive, including the finite limit at γ = 1.
        if gamma === nothing || isone(gamma)
            density = n0 .* exp.(h .* (n0 / p0))
        else
            a = gamma - 1
            density = n0 .* exp.(log1p.(h .* (a * n0 / (gamma * p0))) ./ a)
        end
        closure =
            gamma === nothing ? IsothermalElectrons(p0 / n0) : PolytropicElectrons(p0, n0, gamma)
        args = (out, B, density, ui, HybridModel(closure), op)
        direct = mixed_hall_rhs!(args..., ordinary)
        @test maximum(v -> maximum(abs, v), out) > 1e-3
        result = mixed_hall_rhs!(args..., specific)
        @test (result.pe, result.gradp, result.ninv) == (direct.pe, direct.gradp, direct.ninv)
        # Two derivatives of this unit-scale field use at most four cells per
        # unit length and two short FFTs. The resulting curl is roundoff.
        @test all(c -> maximum(abs, result.E[c] - expected[c]) < 100eps(T), 1:3)
        @test maximum(v -> maximum(abs, v), out) < 200eps(T)
    end
end

@testset "Enthalpy uses the density law and a single scale, even on a range event" begin
    op = MixedShockOperators((3, 1), (2.0, 3.0))
    field(x) = fill(x, op.n)
    B, ui, out = ntuple(_ -> ntuple(_ -> field(0.0), 3), 3)
    work = MixedHallWorkspace(op; pressure_force = :enthalpy_gradient)
    density = reshape([2.0, 3.0, 4.0], op.n)
    evaluate(model; n = density, options...) =
        mixed_hall_rhs!(out, B, n, ui, model, op, work; options...)
    # The vy*Bz product underflows, triggering exact completion. For p = n²/2
    # the longitudinal field is -Dn, with no extra factor of 1/n.
    B[3] .= ui[2] .= sqrt(floatmin()) / 1024
    result = evaluate(HybridModel(PolytropicElectrons(0.5, 1.0, 2.0)))
    @test result.E[1] ≈ field(-1.0) atol = 8eps()
    @test all(v -> all(iszero, v), out)
    B[3] .= ui[2] .= 0
    @test all(v -> all(iszero, v), evaluate(HybridModel(PolytropicElectrons(0.0, 1.0, 2.0))).E)
    # A normal pressure gradient in electric units can survive when p rounds to zero.
    tiny = 2.0^-600
    model = HybridModel(PolytropicElectrons(0.5, 1.0, 2.0); nfloor = tiny)
    result = evaluate(model; n = density .* tiny)
    @test all(iszero, result.pe)
    @test result.E[1] ./ tiny ≈ field(-1.0) atol = 8eps()
    # The ratio of the endpoint densities exceeds the Float64 range.
    extreme = reshape([2.0^-800, 1.0, 2.0^800], op.n)
    result = evaluate(HybridModel(IsothermalElectrons(0.5); nfloor = first(extreme)); n = extreme)
    @test result.E[1] ≈ field(-400log(2)) rtol = 8eps()
    foreach(a -> fill!(a, 1), out)
    check_inputs(
        "pressure_force must be" => () -> MixedHallWorkspace(op; pressure_force = :unknown),
        "requires density-only" =>
            () -> evaluate(HybridModel(EvolvingElectrons()); pressure = field(1.0)),
        "enthalpy underflows" => () -> evaluate(HybridModel(IsothermalElectrons(nextfloat(0.0)))),
        "mixed Hall enthalpy" =>
            () -> evaluate(
                HybridModel(IsothermalElectrons(floatmax() / 2); nfloor = 1e-5);
                n = reshape([1e-4, 0.5, 1.0], op.n),
            ),
    )
    @test all(a -> all(isone, a), out)
end

@testset "A resolved enthalpy can lose its entire gradient in $T" for T in (Float32, Float64)
    dx = ldexp(one(T), precision(T) + 6)
    op = MixedShockOperators((3, 4, 3), (2dx, 4dx, 3dx))
    B, ui, out = ntuple(_ -> ntuple(_ -> zeros(T, op.n), 3), 3)
    work = MixedHallWorkspace(op; pressure_force = :enthalpy_gradient)
    model = HybridModel(IsothermalElectrons(4floatmin(T)))
    n = fill(dx, op.n)
    evaluate() = mixed_hall_rhs!(out, B, n, ui, model, op, work)
    # A single doubled row gives a potential jump of 4floatmin(T) log(2).
    # Its slope is log(2)/32 of the subnormal spacing before the stencil
    # factor, which is less than two for all three of these grids.
    for d = 1:3
        fill!(n, dx)
        selectdim(n, d, 2) .*= 2
        foreach(a -> fill!(a, 1), out)
        @test_throws "Ohm field underflows as a whole" evaluate()
        @test all(a -> all(isone, a), out)
    end
    # A constant plus the even-axis Nyquist mode has exactly zero gradient.
    fill!(n, dx)
    selectdim(n, 2, 2:2:4) .*= 2
    @test all(a -> all(iszero, a), evaluate().E)
    # A normal motional field still resolves the whole field.
    selectdim(n, 2, 4) .= dx
    B[1] .= ui[3] .= one(T)
    @test all(==(-one(T)), evaluate().E[2])
end
