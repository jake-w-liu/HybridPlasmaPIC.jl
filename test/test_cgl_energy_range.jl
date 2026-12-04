using HybridPlasmaPIC, Test, Random

isdefined(@__MODULE__, :CGLEnergyRangeOracle) || include("cgl_energy_range_oracle.jl")

# Range tests use Float64 fields. The ordinary-output and certificate sweeps run
# (T, C) = (Float64, Float32), (Float64, Float64) and (Float32, Float64): the last
# makes the field precision the smaller one in the certificate's
# min(precision(T), precision(C)) and narrows the closure-to-field conversion.
@testset "CGL complete norm, pressure and volume ranges" begin
    O = CGLEnergyRangeOracle
    large, small = ldexp(1.0, 600), ldexp(1.0, -600)
    g = FourierGrid((2, 2, 2), (1.0, 1.0, 1.0))
    for amplitude in (large, small)
        B = (fill(amplitude, g.n), zeros(g.n), zeros(g.n))
        for (n, c) in (
            (ones(g.n), CGLElectrons(inv(amplitude), 0.0, 1.0, 1.0)),
            (fill(amplitude, g.n), CGLElectrons(0.0, 1.0, 1.0, 1.0)),
        )
            before = map(copy, (n, B...))
            @test !isfinite(O.ordinary(n, B, c, g.dx)) || iszero(O.ordinary(n, B, c, g.dx))
            value = electron_internal_energy(n, B, c, g)
            @test isfinite(value) && value > 0
            @test O.rounded(value, O.interval(n, B, c, g.dx)...)
            @test all(isequal.(before, (n, B...)))
        end
    end
    # Two nonzero components require an irrational norm; volume and invariant
    # coefficients compensate their square-range excursion.
    for sign in (-1.0, 1.0), amplitude in (large, small)
        n = fill(sign, g.n)
        B = (fill(amplitude, g.n), fill(amplitude, g.n), zeros(g.n))
        c = CGLElectrons(inv(amplitude), 0.0, 1.0, 1.0)
        @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    end
    # Overflowing, underflowing and compensating partial volume products.
    for lengths in ((large, large, small), (small, small, large), (small, large, small))
        h = FourierGrid((2, 2, 2), lengths)
        n, B = ones(h.n), (ones(h.n), zeros(h.n), zeros(h.n))
        c = CGLElectrons(1.0, 1.0, 1.0, 1.0)
        @test O.rounded(electron_internal_energy(n, B, c, h), O.interval(n, B, c, h.dx)...)
    end
end

@testset "CGL equivalent radicals, midpoint tails and output overflow" begin
    O = CGLEnergyRangeOracle
    g = FourierGrid((4,), (4.0,))
    n = [2.0, -1.0, 0.0, 0.0]
    a = ldexp(1.0, 550)
    B = ([a, 2a, 0, 0], [a, 2a, 0, 0], zeros(4))
    @test electron_internal_energy(n, B, CGLElectrons(inv(a), 0.0, 1.0, 1.0), g) === 0.0
    c = CGLElectrons(inv(a), 1.0, 1.0, 1.0)
    @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    # A rational norm makes exact rounding-cell boundaries independent of the
    # square-root interval. A subnormal field exercises norm underflow.
    B = (fill(nextfloat(0.0), 4), zeros(4), zeros(4))
    c = CGLElectrons(1.0, 0.0, 1.0, 1.0)
    for density in (0.5, 1.5, 2.5)
        n .= (density, 0, 0, 0)
        @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    end
    fill!(n, 1.0)
    B = (fill(floatmax(Float64), 4), zeros(4), zeros(4))
    @test electron_internal_energy(n, B, c, g) === Inf
    fill!(n, -1.0)
    @test electron_internal_energy(n, B, c, g) === -Inf
end

@testset "CGL ordinary output, allocation, singularity and nonfinite behavior" begin
    O = CGLEnergyRangeOracle
    rng = MersenneTwister(192841)
    for (T, C) in ((Float64, Float32), (Float64, Float64), (Float32, Float64)),
        D in (1, 3),
        mixed in (false, true)

        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> one(T), D))
        n = T(0.5) .+ rand(rng, T, g.n)
        mixed && (n[1:2:end] .*= -one(T))
        B = ntuple(_ -> T(0.5) .+ rand(rng, T, g.n), 3)
        c = CGLElectrons(C(0.7), C(1.1), one(C), one(C))
        expected = O.ordinary(n, B, c, g.dx)
        before = map(copy, (n, B...))
        @test isequal(electron_internal_energy(n, B, c, g), expected)
        @test O.allocated(n, B, c, g) == 0
        @test all(isequal.(before, (n, B...)))
    end
    g = FourierGrid((2,), (1.0,))
    n = ones(2)
    B = ntuple(_ -> zeros(2), 3)
    for ppar in (0.0, 1.0), density in (0.0, 1.0, -1.0)
        c = CGLElectrons(1.0, ppar, 1.0, 1.0)
        fill!(n, density)
        @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
    end
    c = CGLElectrons(1.0, 1.0, 1.0, 1.0)
    n .= (1.0, -1.0)
    @test isnan(electron_internal_energy(n, B, c, g))
    for value in (Inf, -Inf, NaN)
        fill!(n, 1.0)
        fill!(B[1], 1.0)
        n[1] = value
        @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
        fill!(n, 1.0)
        B[1][1] = value
        @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
    end
    @test_throws ArgumentError electron_internal_energy(n, B, c, g; pe = ones(2))
    @test isnan(electron_internal_energy(n, c, g))
end

@testset "CGL mixed-precision complete factors and independent error enclosures" begin
    O = CGLEnergyRangeOracle
    Q = O.Q
    rng = MersenneTwister(391887)
    checked = accepted = 0
    g = FourierGrid((2,), (1.0,))
    n = fill(ldexp(1.0, 200), 2)
    B = (ones(2), zeros(2), zeros(2))
    c = CGLElectrons(ldexp(1.0f0, -100), 0.0f0, 1.0f0, 1.0f0)
    @test O.rounded(electron_internal_energy(n, B, c, g), O.interval(n, B, c, g.dx)...)
    for (T, C) in ((Float64, Float32), (Float64, Float64), (Float32, Float64)),
        count in (2, 16),
        trial = 1:16

        g = FourierGrid((count,), (one(T),))
        n = zeros(T, count)
        B = ntuple(_ -> zeros(T, count), 3)
        for i = 1:count
            n[i] = ldexp(T(0.75) + rand(rng, T) / T(2), rand(rng, (-20, -5, 0, 5, 20)))
            isodd(trial) && rand(rng, Bool) && (n[i] = -n[i])
            for a in B
                a[i] = ldexp(T(0.75) + rand(rng, T) / T(2), rand(rng, (-30, -5, 0, 5, 30)))
            end
        end
        c = CGLElectrons{C}(
            ldexp(one(C), rand(rng, (-30, 0, 30))),
            ldexp(one(C), rand(rng, (-30, 0, 30))),
        )
        value, absolute, normal, active, largest, nonnegative =
            HybridPlasmaPIC._cgl_energy_probe(n, B, c, g.dx, Val(true))
        lo, hi = O.interval(n, B, c, g.dx; bits = 512)
        certified =
            normal && HybridPlasmaPIC._cgl_energy_normal_certified(value, absolute, count, C)
        if normal && nonnegative && !iszero(value)
            volume = prod(Q, g.dx)
            @test Q(largest) * volume / (BigInt(1) << 19) <= lo
            @test hi <= Q(largest) * volume * (2count) * (BigInt(1) << 19)
            if HybridPlasmaPIC._cgl_energy_positive_certified(largest, g.dx, count)
                @test Q(floatmin(T)) <= lo <= hi < Q(floatmax(T))
                @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
            end
        end
        if normal
            checked += 1
            p = min(precision(T), precision(C))
            delta = Q(count + 22) / (BigInt(1) << p)
            error = delta / (1 - 2delta) * Q(absolute)
            @test Q(value) - error <= lo <= hi <= Q(value) + error
        end
        if certified
            accepted += 1
            @test isequal(electron_internal_energy(n, B, c, g), O.ordinary(n, B, c, g.dx))
            @test Q(floatmin(T)) <= min(abs(lo), abs(hi))
            @test max(abs(lo), abs(hi)) < Q(floatmax(T))
        else
            @test O.rounded(electron_internal_energy(n, B, c, g), lo, hi)
        end
    end
    @test checked > 0
    @test accepted > 0
end
