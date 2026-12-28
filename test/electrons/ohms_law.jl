# The electric field, the velocity of the electrons and the rate of the magnetic field on a
# periodic grid.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
include("../models/support/electron_equations.jl")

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

# Any numbers on the nodes. The matrices need no smooth fields.
profile(a, b) = [sin(a * i + b * j) for i = 1:5, j = 1:3]
const DENSITY = [i == j == 1 ? 1 / 8 : 1 + 0.3 * sin(i + 2j) for i = 1:5, j = 1:3]
const LINE = FourierGrid((4,), (2pi,))
const FLOW = stack(c -> vec(profile(c, 1)), 1:3)
const FIELD = [0.5 0.8 1.0] .+ 0.2 .* stack(c -> vec(profile(1, c)), 1:3)

# The divergence of p1*I + (p2 - p1)*b*b' for the unit vector b of the field.
function stress(closure, B, floor)
    n, size = vec(DENSITY), max.(sqrt.(dots(B, B)), floor)
    b, p1, p2 = B ./ size, closure.Cperp * n .* size, closure.Cpar * n .^ 3 ./ size .^ 2
    row(c) = divergence((c .== [1 2]) .* p1 + (p2 - p1) .* b[:, c] .* b[:, 1:2])
    return stack(row, 1:3)
end
miss(found, expected, T) =
    maximum(abs, stack(vec, found) - expected) / maximum(abs, expected) / eps(T)

@testset "The electric field follows Ohm's law, $T and $name" for T in (Float32, Float64),
    (name, closure) in (
        "isothermal electrons" => IsothermalElectrons(0.3),
        "gyrotropic electrons" => CGLElectrons(0.3, 0.9, 1, 1),
    )

    gyrotropic = closure isa CGLElectrons
    g, f = FourierGrid(CELLS, T.(LENGTHS)), HybridFields{2,T}(CELLS; anisotropic = gyrotropic)
    f.n .= DENSITY
    foreach((a, b) -> vec(a) .= b, (f.ui..., f.B...), (eachcol(FLOW)..., eachcol(FIELD)...))
    η, ηH, de2 = 1 / 16, 1 / 1024, 1 / 128
    @test ohms_law!(f, HybridModel(closure; η, ηH, de2, nfloor = 1 / 2), g) === f.E
    @test f.floor_count[] == 1
    B = Float64.(stack(vec, f.B))
    J, n = curl(B), max.(vec(DENSITY), 1 / 2)
    force = gyrotropic ? stress(closure, B, 0) : closure.Te * gradient(vec(DENSITY))
    expected = crossed(B, FLOW) + (crossed(J, B) - force) ./ n
    expected += η * J - ηH * (DX^2 + DY^2) * J
    # The inertia of the electrons adds de2*curl(curl(E)), but no longitudinal field.
    E = Float64.(stack(vec, f.E))
    @test miss(eachcol(E + de2 * curl(curl(E))), expected, T) <= 1024
    @test miss(f.J, J, T) <= 256
end

@testset "The stress of gyrotropic electrons, $T" for (T, s) in
                                                      ((Float32, 2.0f0^120), (Float64, 2.0^1016))
    # A transform of the large pressures would leave the range of the numbers.
    g, B = FourierGrid(CELLS, T.(LENGTHS)), ntuple(c -> T.(reshape(FIELD[:, c], CELLS)), 3)
    for scale in (1, s), floor in (1e-12, 1.4)
        closure = CGLElectrons{Float64}(0.3 * scale, 0.9 * scale)
        force, n = ntuple(_ -> zeros(T, CELLS), 3), T.(DENSITY)
        @test anisotropic_pressure_force!(force, n, B, closure, g; bfloor = floor) === force
        expected = stress(CGLElectrons(0.3, 0.9, 1, 1), Float64.(stack(vec, B)), floor)
        @test miss(map(F -> F ./ scale, force), expected, T) <= 256
    end
end

# On four nodes the odd Fourier derivative at the origin is π/4 times
# the difference between nodes two and four. Evaluate the diagonal as
# a sum of principal projections independently of the force routine.
@testset "CGL principal pressure $T D$D axis $axis" for T in (Float32, Float64), D = 1:3, axis = 1:D

    cells = ntuple(d -> d == axis ? 4 : 2, D)
    g = FourierGrid(cells, T.(cells))
    f = HybridFields{D,T}(cells; anisotropic = true)
    for I in CartesianIndices(cells)
        f.n[I] = I[axis] == 2 ? 2 : 1
    end
    law = CGLElectrons{T}(ldexp(one(T), 60), one(T))
    out = ntuple(_ -> similar(f.n), 3)
    for tilt in T.((0, 2.0^-30, 2.0^-24))
        for d = 1:3
            fill!(f.B[d], d == axis ? -one(T) : tilt)
        end
        r = 2 * BigFloat(tilt)^2
        diagonal(n) = n^3 / (1 + r)^2 + BigFloat(law.Cperp) * n * r / sqrt(1 + r)
        expected = T(big(π) / 4 * (diagonal(2) - diagonal(1)))
        anisotropic_pressure_force!(out, f.n, f.B, law, g)
        @test out[axis][1] ≈ expected rtol = 16eps(T) atol = 0
        ohms_law!(f, HybridModel(law), g)
        @test f.E[axis][1] ≈ -expected rtol = 16eps(T) atol = 0
    end
    # Below the magnetic floor b is not a unit vector.
    foreach(a -> fill!(a, zero(T)), f.B)
    fill!(f.B[axis], T(0.5))
    anisotropic_pressure_force!(out, f.n, f.B, law, g; bfloor = one(T))
    @test out[axis][1] ≈ T(π / 4 * (0.75 * law.Cperp + 7 / 4)) rtol = 16eps(T)
end

@testset "The inertia of the electrons stops transverse waves of any length" begin
    wave = Float32[0, 1, 0, -1]
    for (L, de2, transverse) in ((1.0f-37, 1.0f0, 0), (1.0f38, floatmax(Float32), 1))
        E = ntuple(_ -> copy(wave), 3)
        H._apply_electron_inertia!(E, de2, FourierGrid((4,), (L,)))
        for (field, part) in zip(E, (1, transverse, transverse))
            @test maximum(abs, field - part * wave) <= 8eps(Float32)
        end
    end
    shared, g = (wave, wave, copy(wave)), FourierGrid((4,), (1.0f0,))
    @test_throws "must not alias" H._apply_electron_inertia!(shared, 1.0f0, g)
end

@testset "Products outside the range of the numbers still give the field" begin
    # The two products of the flow and the field cancel, or there is only one of them.
    large = 2.0^600
    for (u, B, expected) in
        (((0, large, large), (0, large, large), 0), ((0, large, 0), (0, 0, large), -Inf))
        f = HybridFields{1,Float64}((4,))
        f.n .= 1
        foreach(fill!, (f.ui..., f.B...), (u..., B...))
        ohms_law!(f, HybridModel(IsothermalElectrons(0)), LINE)
        @test all(==(expected), f.E[1]) && iszero(f.E[2]) && iszero(f.E[3])
    end
    # The resistive fields of a wave with the wave number one are eta*J and etaH*J.
    for (b, n, η) in ((2.0^-1000, 1, 2.0^-60), (2.0^1000, 2.0^1000, 2.0^-30))
        f = HybridFields{1,Float64}((4,))
        f.n .= n
        f.B[2] .= b .* [1, 0, -1, 0]
        ohms_law!(f, HybridModel(TransportElectrons(); η, ηH = η / 4), LINE)
        expected = big(1.25η) .* f.J[3]
        allowed = nextfloat(0.0) + 64eps() * maximum(abs, expected)
        @test maximum(abs, f.J[3]) ≈ b rtol = 8eps()
        @test maximum(abs, f.E[3] - expected) / allowed <= 1
    end
end

@testset "The projection removes the divergence of the magnetic field" begin
    f, out = HybridFields{2,Float64}(CELLS), zeros(CELLS)
    g = FourierGrid(CELLS, LENGTHS)
    foreach((a, b) -> vec(a) .= b, f.B, eachcol(FIELD))
    size = magnetic_divergence!(out, f, g)
    @test miss((out,), hcat(divergence(FIELD)), Float64) <= 64
    @test size ≈ sqrt(sum(abs2, divergence(FIELD))) rtol = 64eps()
    project_b!(f, g)
    @test magnetic_divergence!(out, f, g) <= 256eps() * size
    # The current and the mean field stay.
    B = stack(vec, f.B)
    @test miss(eachcol(curl(B)), curl(FIELD), Float64) <= 256
    @test sum(B; dims = 1) ≈ sum(FIELD; dims = 1) rtol = 64eps()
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
    function force(; F = zeros(4), n = ones(4), y = zeros(4), z = ones(4), options...)
        out, B, closure = (zeros(4), zeros(4), F), (zeros(4), y, z), CGLElectrons(1, 0, 1, 1)
        return () -> anisotropic_pressure_force!(out, n, B, closure, LINE; options...)
    end
    small(closure) = () -> ohms_law!(HybridFields{1,Float64}((3,)), HybridModel(closure), LINE)
    check_inputs(
        "bfloor must be finite and positive" => force(; bfloor = 0),
        "n size (3,)" => force(; n = ones(3)),
        "B[3] size (3,)" => force(; z = ones(3)),
        "Fp[3] size (3,)" => force(; F = ones(3)),
        "magnitude must be finite" => force(; y = fill(1.7e308, 4), z = fill(1.7e308, 4)),
        "pressure exceeds numeric range" => force(; n = fill(1e200, 4), z = fill(1e200, 4)),
        "range is too wide for lossless" => force(; n = [1e308, 5e-324, 1, 1]),
        "n size (3,)" => small(IsothermalElectrons(1)),
        "size (3,) does not match" => small(CGLElectrons(1, 1, 1, 1)),
    )
end
