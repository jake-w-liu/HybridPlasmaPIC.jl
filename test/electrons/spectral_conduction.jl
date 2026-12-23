# The heat that Fourier derivatives of the electron temperature carry, compared with matrices.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
const CELLS = (6, 5)

# Derivative of the trigonometric interpolant through n nodes of a period L. The mode that
# alternates between the nodes has no odd derivative. Its size |k| times its amplitude is
# separate, and only an even number of nodes has it.
function matrices(n, L)
    slope(m) =
        m == 0 ? 0.0 :
        iseven(n) ? pi / L * cospi(m) / tanpi(m / n) : pi / L * cospi(m) / sinpi(m / n)
    D = [slope(i - j) for i = 1:n, j = 1:n]
    N = [iseven(n) ? pi * cospi(i - j) / L : 0.0 for i = 1:n, j = 1:n]
    return D, N
end

# The derivatives of a field along one axis.
along_axis(A, f, d) = d == 1 ? A * f : f * A'

const LIMIT = (; electron_mass = 1 / 4, alpha = 0.3)
const ALONG = (; κ_parallel = 3 / 4, κ_perpendicular = 1 / 8)
const CLOSURES = (
    isotropic = ConductingElectrons(5 / 3; κ = 3 / 4),
    equal = FieldAlignedConductingElectrons(5 / 3; κ_parallel = 3 / 4, κ_perpendicular = 3 / 4),
    aligned = FieldAlignedConductingElectrons(5 / 3; ALONG...),
    limited = FluxLimitedConductingElectrons(5 / 3; kappa = 3 / 4, LIMIT...),
    Spitzer = FluxLimitedConductingElectrons(
        5 / 3;
        kappa = 3 / 4,
        conductivity = :spitzer,
        reference_temperature = 2,
        LIMIT...,
    ),
    aligned_limited = FieldAlignedFluxLimitedConductingElectrons(5 / 3; ALONG..., LIMIT...),
    aligned_Spitzer = FieldAlignedSpitzerConductingElectrons(
        5 / 3;
        ALONG...,
        reference_temperature = 2,
        LIMIT...,
    ),
)
along(c::ConductingElectrons) = c.κ
along(c::FluxLimitedConductingElectrons) = c.κ
along(c) = c.κ_parallel
across(c::Union{ConductingElectrons,FluxLimitedConductingElectrons}) = c.κ
across(c) = c.κ_perpendicular
reference(c) = 0
reference(c::FluxLimitedConductingElectrons) = c.conductivity === :spitzer ? 2 : 0
reference(::FieldAlignedSpitzerConductingElectrons) = 2
unlimited(c) = c isa Union{ConductingElectrons,FieldAlignedConductingElectrons}

# The heat Σ D q - Σ N r of the flux q = A D T, which has all three components, and of
# r = diag(A) N T. A limit divides all of them by the same number.
function expected_heat(c, p, n, B, lengths)
    T, operators = p ./ n, map(matrices, CELLS, lengths)
    gradient = [along_axis(operators[d][1], T, d) for d = 1:2]
    nyquist = [along_axis(operators[d][2], T, d) for d = 1:2]
    q, r = [zero(p) for _ = 1:3], [zero(p) for _ = 1:2]
    for I in eachindex(p)
        b = [Float64(B[d][I]) for d = 1:3]
        b ./= sqrt(sum(abs2, b))
        A = [across(c) * (i == j) + (along(c) - across(c)) * b[i] * b[j] for i = 1:3, j = 1:3]
        reference(c) == 0 || (A .*= (T[I] / reference(c))^(5 / 2))
        flux = A * [gradient[1][I], gradient[2][I], 0]
        other = [A[d, d] * nyquist[d][I] for d = 1:2]
        total = sqrt(sum(abs2, flux) + sum(abs2, other))
        share = unlimited(c) ? 1 : 1 / (1 + total / (0.3 * p[I] * sqrt(4T[I])))
        foreach(d -> q[d][I] = share * flux[d], 1:3)
        foreach(d -> r[d][I] = share * other[d], 1:2)
    end
    return sum(1:2) do d
        along_axis(operators[d][1], q[d], d) - along_axis(operators[d][2], r[d], d)
    end
end

# The exact heat that the package describes by its sources.
function found_heat(c, p, n, B, g)
    work = H._conduction_storage(g, c)
    heat = H._conduction_heat!(work, c, p, n, B, g)
    heat === nothing && return zeros(Q, size(p))
    return sum(map((factor, row) -> factor .* Q.(row), heat.factors, heat.sources)) .- heat.mean
end

function plasma(T)
    rng = Xoshiro(7)
    draw() = T.(1 .+ rand(rng, CELLS...))
    p, n, B = draw(), draw(), (draw(), -draw(), draw())
    # In three cells the field is parallel to an axis.
    foreach(d -> foreach(c -> c == d || (B[c][d] = 0), 1:3), 1:3)
    return p, n, B
end

@testset "The heat agrees with matrices, $name" for name in keys(CLOSURES)
    lengths, closure = (2.0, 3.0), CLOSURES[name]
    for T in (Float32, Float64)
        g = FourierGrid(CELLS, T.(lengths))
        p, n, B = plasma(T)
        heat = found_heat(closure, p, n, B, g)
        expected = expected_heat(closure, map(x -> Float64.(x), (p, n))..., B, lengths)
        @test all(<=(256eps(T) * maximum(abs, expected)), abs.(heat - expected))
        @test iszero(sum(heat))
    end
end

@testset "A small contrast of the temperature keeps its digits" begin
    g = FourierGrid(CELLS, (2.0, 3.0))
    pattern = Float64.(rand(Xoshiro(5), -9:9, CELLS...))
    n, B = fill(3.0, CELLS), ntuple(_ -> ones(CELLS), 3)
    for name in (:isotropic, :aligned), contrast in (1.0, 2.0^-40)
        # The mean temperature takes no part in the heat of an unlimited flux.
        heat = found_heat(CLOSURES[name], 1024 .+ contrast .* pattern, n, B, g)
        expected = expected_heat(CLOSURES[name], pattern, n, B, (2.0, 3.0))
        @test maximum(abs, heat / contrast - expected) <= 256eps() * maximum(abs, expected)
    end
    # A temperature that varies along one axis carries no heat along the other.
    p = [2.0 + i for i = 1:6, j = 1:5]
    heat = H._conduction_heat!(
        H._conduction_storage(g, CLOSURES.isotropic),
        CLOSURES.isotropic,
        p,
        n,
        B,
        g,
    )
    @test all(iszero, heat.sources[2]) && iszero(heat.factors[2])
    # Quotients with other divisors can be equal, and equal temperatures exchange nothing.
    density = 2.0 .^ rand(Xoshiro(3), -3:3, CELLS...)
    for closure in CLOSURES
        work = H._conduction_storage(g, closure)
        @test H._conduction_heat!(work, closure, 3 .* density, density, B, g) === nothing
    end
end

@testset "The heat keeps its digits far below the reference temperature" begin
    for T in (Float32, Float64)
        g, (p, n, B) = FourierGrid(CELLS, T.((2.0, 3.0))), plasma(T)
        # A factor of 2^80 in the reference temperature divides the heat by 2^200. The limit of
        # the flux is too high to matter.
        near, far = map((0, 80)) do power
            options = (; reference_temperature = 2.0^power, electron_mass = 1, alpha = 2.0^60)
            c = FieldAlignedSpitzerConductingElectrons{T}(5 / 3; ALONG..., options...)
            return found_heat(c, p, n, B, g) * Q(2)^(5power ÷ 2)
        end
        @test maximum(abs, far - near) <= 256eps(T) * maximum(abs, near)
    end
end

@testset "The rounded flux never exceeds its limit" begin
    square(values) = sum(x -> Q(x)^2, values)
    for T in (Float32, Float64), κ in (T(1), 2 / eps(T), sqrt(floatmax(T)))
        rng = Xoshiro(11)
        c = FieldAlignedSpitzerConductingElectrons{T}(5 / 3; κ_parallel = κ, LIMIT...)
        for _ = 1:40
            gradient = ntuple(_ -> T(2rand(rng) - 1), 6)
            direction, p, n = ntuple(_ -> T(randn(rng)), 3), T(1 + rand(rng)), T(1 + rand(rng))
            row = map(x -> [x], gradient)
            size = H._limited_flux_logarithm(c, row, [p], [n], Q(κ))
            unit = H._binary_unit(ceil(Int, size))
            law = H._heat_flux_law(c, H._split_conductivity(c, T), one(Q), unit)
            flux, other = map((true, false)) do nearest
                H._heat_flux(T, gradient, direction, p, n, law, nearest)
            end
            # Certified numbers and fractions give the same bits.
            @test flux === other
            limit = Q(c.α)^2 / Q(c.electron_mass) * Q(p)^3 / Q(n) / unit^2
            @test square(flux) <= limit
            κ > 2 / eps(T) && @test square(flux) >= (1 - 64eps(T)) * limit
        end
    end
end
