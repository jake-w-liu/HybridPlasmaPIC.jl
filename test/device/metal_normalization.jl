# Conversion of units for arrays on an Apple GPU. The conversion on the host has its own test.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/metal.jl")

# The pressure has the scale B0^2.
units(T, B) = PlasmaUnits{T}(1, B, 1, 1, 1, 1)
convert_units(back) = back ? to_normalized : to_SI

# Metal replaces subnormal numbers by zero, so that the host must take over some of the work.
@testset "Results at the ends of the range, $T" for T in (Float16, Float32)
    k = T == Float16 ? 5 : 50
    small, tiny = floatmin(T), nextfloat(zero(T))
    values = T[0, -0.0, tiny, -3tiny, prevfloat(small), small, 1, -1, floatmax(T), Inf, -Inf, NaN]
    for exponent in (k, -k), back in (false, true)
        shift = back ? -2exponent : 2exponent
        # Each value alone, because one critical value sends the whole array to the host.
        for value in values
            source = private(T[value])
            result = convert_units(back)(source, :pressure, units(T, T(2)^exponent))
            @test result isa typeof(source)
            @test isequal(Array(result), [ldexp(value, shift)])
        end
        pairs = complex.(values, reverse(values))
        result = convert_units(back)(private(pairs), :pressure, units(T, T(2)^exponent))
        parts = map(f -> ldexp.(f.(pairs), shift), (real, imag))
        @test isequal(Array(result), complex.(parts...))
    end
end

# The search for a critical value divides the array among many threads.
@testset "One critical value among $count" for count in (1, 33, 1025, 65537)
    for index in unique((1, cld(count, 2), count))
        values = ones(Float32, count)
        values[index] = nextfloat(0.0f0)
        result = to_SI(private(values), :pressure, units(Float32, 2.0f0^50))
        @test Array(result) == ldexp.(values, 100)
    end
end

@testset "The result has the shape of the array, B0 = $B" for B in (2.0f0, 2.0f0^80)
    base = private(Float32[1, -2, 0, 4])
    matrix = reshape(base, 2, 2)
    sources = (
        base,
        matrix,
        view(base, 1:2:4),
        transpose(matrix),
        private(Float32[]),
        private(zeros(Float32, 0, 3)),
    )
    for source in sources, back in (false, true)
        f = convert_units(back)
        result = f(source, :pressure, units(Float32, B))
        @test result isa Metal.MtlArray{Float32,ndims(source)}
        @test Array(result) == f(Array(source), :pressure, units(Float32, B))
    end
    # Julia gives a number for an array without dimensions.
    @test to_SI(private(fill(3.0f0)), :pressure, units(Float32, 2.0f0)) === 12.0f0
end
