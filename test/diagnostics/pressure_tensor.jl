# Temperatures along and across the field, and the work of a pressure tensor.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const PAIRS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)) # The order of the components.

@testset "Temperatures along and across the field, $T" for T in (Float32, Float64)
    general = [3.0 0.5 -0.25; 0.5 2 1; -0.25 1 5]
    tensors = [general, [2.0 0 1; 0 4 0; 1 0 3], [1.0 2 3; 2 6 4; 3 4 9]]
    fields, n = [[1.0, 2, -2], [0.0, 0, 0], [0.0, 0, 0.3]], [2.0, 4, 1 / 4]
    P = map(((i, j),) -> [T(A[i, j]) for A in tensors], PAIRS)
    B = ntuple(c -> [T(b[c]) for b in fields], 3)
    along, across = temperatures_par_perp(P, T.(n), B; nfloor = 1 / 2)
    # Without a field both temperatures are the mean. The last density is below its floor.
    b = [1, 2, -2] / 3
    pressures = [b' * general * b, tr(tensors[2]) / 3, 9]
    traces = tr.(tensors)
    @test along ≈ pressures ./ [2, 4, 1 / 2] rtol = 8eps(T)
    @test across ≈ (traces - pressures) ./ 2 ./ [2, 4, 1 / 2] rtol = 8eps(T)
    short = (B[1], B[2], B[3][1:2])
    check_inputs(
        "nfloor must be finite and positive" =>
            () -> temperatures_par_perp(P, T.(n), B; nfloor = 0),
        "temperature_input[10] axes" => () -> temperatures_par_perp(P, T.(n), short),
    )
end

@testset "The strain of each velocity component works against its pressures" begin
    g = FourierGrid((5, 3), (2.0, 3.0))
    k, x, y = (pi, 2pi / 3), 2 / 5 .* (0:4), (0:2)'
    P = ntuple(c -> [c + sin(c * i + 2j) for i = 1:5, j = 1:3], 6)
    a, b = (1.0, -2.0, 0.5), (3.0, 0.7, -1.5)
    u = ntuple(c -> a[c] .* sin.(k[1] .* x) .+ b[c] .* cos.(k[2] .* y), 3)
    pressure(i, j) = P[findfirst(==(minmax(i, j)), PAIRS)]
    work = sum(1:3) do i
        -a[i] * k[1] .* cos.(k[1] .* x) .* pressure(i, 1) .+
        b[i] * k[2] .* sin.(k[2] .* y) .* pressure(i, 2)
    end
    @test pressure_strain(P, u, g) ≈ work rtol = 64eps()
    check_inputs(
        "P[6] size (5, 2)" => () -> pressure_strain((P[1:5]..., ones(5, 2)), u, g),
        "u[3] size (5, 2)" => () -> pressure_strain(P, (u[1], u[2], ones(5, 2)), g),
    )
end
