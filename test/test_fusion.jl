using HybridPlasmaPIC, Test

_tuple_maxabs(a, b) = maximum(abs.(a .- b))

struct ZeroBasedCube{T} <: AbstractArray{T,3}
    parent::Array{T,3}
end
Base.size(a::ZeroBasedCube) = size(a.parent)
Base.axes(a::ZeroBasedCube) = ntuple(d -> 0:(size(a, d)-1), 3)
Base.getindex(a::ZeroBasedCube, i::Int, j::Int, k::Int) = a.parent[i+1, j+1, k+1]

@testset "fusion: toroidal curvilinear mesh" begin
    # One representative per constructor validation family.
    @test_throws ArgumentError ToroidalGrid(3.0, 1.0, 2, 8, 8)
    @test_throws ArgumentError ToroidalGrid(3.0, 1.0, big(typemax(Int)) + 1, 8, 8)
    @test_throws ArgumentError ToroidalGrid(Inf, 1.0, 8, 8, 8)
    @test_throws ArgumentError ToroidalGrid(3.0, 0.0, 8, 8, 8)
    @test_throws ArgumentError ToroidalGrid(1.0, 1.0, 8, 8, 8)
    @test_throws ArgumentError ToroidalGrid(3.0, 1.0, 8, 8, 8; T = AbstractFloat)

    g = ToroidalGrid(3.0, 1.0, 8, 10, 12)
    @test gridsize(g) == (8, 10, 12)
    @test scale_factors(g, 2, 3) == (1.0, g.r[2], 3.0 + g.r[2] * cos(g.θ[3]))
    @test jacobian(g, 2, 3) ≈ g.r[2] * (3.0 + g.r[2] * cos(g.θ[3]))
    @test _tuple_maxabs(to_cartesian(g, 0.5, π / 2, 0.0), (3.0, 0.0, 0.5)) < 1e-14
    @test_throws ArgumentError to_cartesian(g, 0.5, NaN, 0.0)
    @test ToroidalGrid(3.0, 1.0, 8, 8, 8; T = Float32) isa ToroidalGrid{Float32}

    offset = ZeroBasedCube(ones(gridsize(g)))
    @test_throws ArgumentError metric_gradient(g, offset)
    @test_throws ArgumentError metric_divergence(g, offset, offset, offset)

    # Divergence of unit radial/poloidal fields and a sin(φ) toroidal field
    # stays accurate at extreme torus scales.
    large = ToroidalGrid(2.0e200, 1.0e200, 8, 8, 8)
    large_ones = ones(gridsize(large))
    large_zero = zeros(gridsize(large))
    large_divergence = metric_divergence(large, large_ones, large_zero, large_zero)
    large_exact = [
        inv(large.r[i]) + cos(large.θ[j]) / (large.R0 + large.r[i] * cos(large.θ[j])) for
        i = 1:8, j = 1:8, k = 1:8
    ]
    @test all(isfinite, large_divergence)
    @test maximum(abs.((large_divergence .- large_exact) ./ large_exact)) < 1.0e-12

    large_Aφ = [sin(large.φ[k]) for i = 1:8, j = 1:8, k = 1:8]
    large_poloidal = metric_divergence(large, large_zero, large_ones, large_zero)
    large_toroidal = metric_divergence(large, large_zero, large_zero, large_Aφ)
    poloidal_exact = [
        -sin(large.θ[j]) * (sin(large.dθ) / large.dθ) / (large.R0 + large.r[i] * cos(large.θ[j])) for i = 1:8, j = 1:8, k = 1:8
    ]
    toroidal_exact = [
        cos(large.φ[k]) * (sin(large.dφ) / large.dφ) / (large.R0 + large.r[i] * cos(large.θ[j])) for i = 1:8, j = 1:8, k = 1:8
    ]
    @test large_poloidal ≈ poloidal_exact rtol = 5.0e-14 atol = 1.0e-215
    @test large_toroidal ≈ toroidal_exact rtol = 5.0e-14 atol = 1.0e-215

    alloc_grid = ToroidalGrid(3.0, 1.0, 20, 24, 16)
    alloc_Ar = rand(gridsize(alloc_grid)...)
    alloc_zero = zeros(gridsize(alloc_grid))
    metric_divergence(alloc_grid, alloc_Ar, alloc_zero, alloc_zero)
    divergence_bytes = @allocated metric_divergence(alloc_grid, alloc_Ar, alloc_zero, alloc_zero)
    @test divergence_bytes < 2sizeof(alloc_Ar)

    ffun(r, θ, φ) = r^2 * cos(θ) * sin(φ)
    grad_an(r, θ, φ, R) = (2r * cos(θ) * sin(φ), -r * sin(θ) * sin(φ), (r^2 * cos(θ) * cos(φ)) / R)
    function max_gradient_error(N)
        gg = ToroidalGrid(3.0, 1.0, N, N, N)
        Nr, Nθ, Nφ = gridsize(gg)
        ff = [ffun(gg.r[i], gg.θ[j], gg.φ[k]) for i = 1:Nr, j = 1:Nθ, k = 1:Nφ]
        fr, fθ, fφ = metric_gradient(gg, ff)
        e = 0.0
        for k = 1:Nφ, j = 1:Nθ, i = 2:Nr-1
            R = gg.R0 + gg.r[i] * cos(gg.θ[j])
            ga = grad_an(gg.r[i], gg.θ[j], gg.φ[k], R)
            e = max(e, abs(fr[i, j, k] - ga[1]), abs(fθ[i, j, k] - ga[2]), abs(fφ[i, j, k] - ga[3]))
        end
        return e
    end
    e1 = max_gradient_error(24)
    e2 = max_gradient_error(48)
    @test e1 < 0.05
    @test e2 < e1 / 3

    # The metric flux Fr=r*R*Ar vanishes at the coordinate axis.  For
    # Ar=r^2/R it is exactly r^3, so the axis-aware inner stencil must recover
    # dFr/dr=3r^2 without the sign reversal of a regular one-sided stencil.
    for Naxis in (3, 4, 5, 16)
        axis = ToroidalGrid(3.0, 1.0, Naxis, Naxis, Naxis)
        Nr, Nθ, Nφ = gridsize(axis)
        axis_Ar =
            [axis.r[i]^2 / (axis.R0 + axis.r[i] * cos(axis.θ[j])) for i = 1:Nr, j = 1:Nθ, k = 1:Nφ]
        axis_zero = zeros(Nr, Nθ, Nφ)
        axis_div = metric_divergence(axis, axis_Ar, axis_zero, axis_zero)
        for i = 1:Nr-1
            R = axis.R0 + axis.r[i] * cos(axis.θ[2])
            @test axis_div[i, 2, 1] ≈ 3axis.r[i] / R rtol = 1e-13 atol = 1e-14
        end
    end

    function max_divergence_error(N)
        gg = ToroidalGrid(3.0, 1.0, N, N, N)
        Nr, Nθ, Nφ = gridsize(gg)
        Ar = Array{Float64}(undef, Nr, Nθ, Nφ)
        Aθ = similar(Ar)
        Aφ = similar(Ar)
        exact = similar(Ar)
        for k = 1:Nφ, j = 1:Nθ, i = 1:Nr
            r = gg.r[i]
            θ = gg.θ[j]
            φ = gg.φ[k]
            R = gg.R0 + r * cos(θ)
            Ar[i, j, k] = r^2 * sin(θ) * cos(φ)
            Aθ[i, j, k] = r * cos(θ) * sin(φ)
            Aφ[i, j, k] = r * sin(θ) * sin(φ)
            dFr = (3r^2 * R + r^3 * cos(θ)) * sin(θ) * cos(φ)
            dFθ = (-r^2 * sin(θ) * cos(θ) - R * r * sin(θ)) * sin(φ)
            dFφ = r^2 * sin(θ) * cos(φ)
            exact[i, j, k] = (dFr + dFθ + dFφ) / (r * R)
        end
        computed = metric_divergence(gg, Ar, Aθ, Aφ)
        return maximum(abs.(computed .- exact))
    end
    div_e16 = max_divergence_error(16)
    div_e32 = max_divergence_error(32)
    @test div_e32 < div_e16 / 3
end

# Exact-rounding checks keep Float16 (its FMA double-rounds through Float32)
# and Float64; Float32 shares the Float64 code paths. Helpers below only read
# the singly assigned bindings of their enclosing scope, so closures measured
# by @allocated never capture a boxed variable.
@testset "fusion: guiding-centre gyrokinetics" begin
    # True iff `candidate` is the round-to-nearest-even value of `value`, judged
    # from its representable neighbours, independently of both the production
    # converter and Julia's ambient BigFloat conversion.
    function nearest_hardware_result(candidate::T, value::Rational{BigInt}) where {T}
        isnan(candidate) && return false
        iszero(value) && return iszero(candidate) && !signbit(candidate)
        signbit(candidate) == (value < 0) || return false
        exact(x) = Rational{BigInt}(x)
        x, magnitude = abs(candidate), abs(value)
        maximum = floatmax(T)
        overflow = exact(maximum) + (exact(maximum) - exact(prevfloat(maximum))) / 2
        isinf(x) && return magnitude >= overflow
        lower = iszero(x) ? zero(value) : (exact(prevfloat(x)) + exact(x)) / 2
        upper = x == maximum ? overflow : (exact(x) + exact(nextfloat(x))) / 2
        U = T === Float16 ? UInt16 : T === Float32 ? UInt32 : UInt64
        even = iseven(reinterpret(U, x))
        return (magnitude > lower || (magnitude == lower && even)) &&
               (magnitude < upper || (magnitude == upper && even))
    end
    gcstate(gc) = (gc.X, gc.vpar, gc.μ, gc.q, gc.m)
    function pushgc!(gc, dt, E, B, gradB, κ, gradpar_B)
        return push_guiding_centre!(gc; dt, E, B, gradB, κ, gradpar_B)
    end
    # A rejected push throws ArgumentError and leaves the state untouched.
    function rejects_push(gc; args...)
        before = gcstate(gc)
        @test_throws ArgumentError push_guiding_centre!(gc; args...)
        @test gcstate(gc) == before
    end
    Z3, ez = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)

    @test _tuple_maxabs(exb_drift((0.0, 1.0, 0.0), (0.0, 0.0, 2.0)), (0.5, 0.0, 0.0)) < 1e-14
    @test_throws ArgumentError exb_drift((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    @test_throws ArgumentError exb_drift((1.0, 0.0, 0.0), (0.0, 0.0, Inf))
    @test_throws DimensionMismatch exb_drift((1.0, 0.0), (0.0, 0.0, 1.0))

    vg = gradb_drift(1.0, 1.0, 1.0, (0.0, 0.0, 2.0), (3.0, 0.0, 0.0))
    @test _tuple_maxabs(vg, (0.0, 6 / 16, 0.0)) < 1e-14
    @test_throws ArgumentError gradb_drift(-1.0, 1.0, 1.0, (0.0, 0.0, 2.0), (3.0, 0.0, 0.0))
    @test_throws ArgumentError gradb_drift(1.0, 0.0, 1.0, (0.0, 0.0, 2.0), (3.0, 0.0, 0.0))
    @test_throws ArgumentError gradb_drift(1.0, 1.0, -1.0, (0.0, 0.0, 2.0), (3.0, 0.0, 0.0))

    vc = curvature_drift(1.0, 1.0, 1.0, (0.0, 0.0, 2.0), (0.5, 0.0, 0.0))
    @test _tuple_maxabs(vc, (0.0, 0.25, 0.0)) < 1e-14
    @test_throws ArgumentError curvature_drift(Inf, 1.0, 1.0, (0.0, 0.0, 2.0), (0.5, 0.0, 0.0))

    @testset "scale-safe drift arithmetic" begin
        for scale in (1e-200, 1e200)
            E, B, G = (0.0, scale, 0.0), (0.0, 0.0, scale), (scale, 0.0, 0.0)
            @test collect(exb_drift(E, B)) ≈ [1.0, 0.0, 0.0] rtol = 8eps()
            @test collect(gradb_drift(1.0, 1.0, 1.0, B, G)) ≈ [0.0, inv(2scale), 0.0] rtol = 16eps()
            @test collect(curvature_drift(1.0, 1.0, 1.0, B, G)) ≈ [0.0, 1.0, 0.0] rtol = 16eps()
        end

        let M = floatmax(Float64), E = (0.0, 0.75M, 0.0), G = (0.0, -0.75M, 0.0), κ = (0.0, M, 0.0)
            args = (; vpar = 0.5, vperp = 1.0, q = 1.0, m = 2.0, E, B = (0.0, 0.0, 1.0))
            total = drift_velocity(; args..., gradB = G, κ)
            oracle = setprecision(2048) do
                BigFloat(E[2]) - BigFloat(G[2]) - BigFloat(κ[2]) / 2
            end
            @test all(isfinite, total)
            @test total == (Float64(oracle), 0.0, 0.0)
        end

        ratio_numerators = (-7.392147589140323e-207, -5.024715391148077e126)
        ratio_denominators = (5.97155727804291e-38, -1.4093084331804231e281)
        ratio_exact =
            (Rational{BigInt}(ratio_numerators[1]) * Rational{BigInt}(ratio_numerators[2])) /
            (Rational{BigInt}(ratio_denominators[1]) * Rational{BigInt}(ratio_denominators[2]))
        ratio = HybridPlasmaPIC._gyro_scaled_ratio(ratio_numerators, ratio_denominators)
        @test ratio == -nextfloat(0.0)
        @test nearest_hardware_result(ratio, ratio_exact)

        let E = (0.5, 0.2, -0.1), B = (0.3, -1.2, 2.0), G = (0.4, 0.0, 0.3), κ = (0.1, -0.2, 0.05)
            args = (; vpar = 0.7, vperp = 1.1, q = 1.0, m = 1.0, E, B, gradB = G, κ)
            # Every drift is a cross product with B, so the total is perpendicular to B.
            total = drift_velocity(; args...)
            @test abs(total[1] * B[1] + total[2] * B[2] + total[3] * B[3]) < 1e-12
            exb_drift(E, B)
            gradb_drift(1.1, 1.0, 1.0, B, G)
            curvature_drift(0.7, 1.0, 1.0, B, κ)
            @test (@allocated exb_drift(E, B)) == 0
            @test (@allocated gradb_drift(1.1, 1.0, 1.0, B, G)) == 0
            @test (@allocated curvature_drift(0.7, 1.0, 1.0, B, κ)) == 0
            @test (@allocated drift_velocity(; args...)) == 0
        end
    end

    @testset "public drifts retain raw cross components" begin
        function exact_cross_drift(a, b, numerators, denominators)
            exact(x) = Rational{BigInt}(x)
            coefficient =
                prod(exact, numerators; init = big(1) // big(1)) /
                prod(exact, denominators; init = big(1) // big(1))
            return ntuple(3) do i
                j, k = mod1(i + 1, 3), mod1(i + 2, 3)
                coefficient * (exact(a[j]) * exact(b[k]) - exact(a[k]) * exact(b[j]))
            end
        end
        rotate(a, shift) = ntuple(i -> a[mod1(i + shift, 3)], 3)
        for T in (Float16, Float64)
            z, o, M, tiny = zero(T), one(T), floatmax(T), nextfloat(zero(T))
            for sign in (-o, o), shift = 0:2
                field = rotate((M, sign * tiny, z), shift)
                axis = rotate((z, z, o), shift)
                for (actual, expected) in (
                    (exb_drift(field, axis), exact_cross_drift(field, axis, (), ())),
                    (
                        gradb_drift(o, sign, T(2), axis, field),
                        exact_cross_drift(axis, field, (T(2),), (T(2), sign)),
                    ),
                    (
                        curvature_drift(-o, sign, o, axis, field),
                        exact_cross_drift(axis, field, (o,), (sign,)),
                    ),
                    (
                        gradb_drift(M, sign * T(0.5), M, field, axis),
                        exact_cross_drift(field, axis, (M, M, M), (T(2), sign * T(0.5), M, M, M)),
                    ),
                    (
                        curvature_drift(-M, sign, o, field, axis),
                        exact_cross_drift(field, axis, (M, M), (sign, M, M)),
                    ),
                )
                    @test actual isa NTuple{3,T}
                    @test all(nearest_hardware_result(actual[i], expected[i]) for i = 1:3)
                end
                # The public composition must retain each repaired component.
                total = drift_velocity(;
                    vpar = z,
                    vperp = z,
                    q = sign,
                    m = o,
                    E = field,
                    B = axis,
                    gradB = field,
                    κ = field,
                )
                @test total == exb_drift(field, axis)
            end

            # Cross cancellation occurs before division by the magnetic norm.
            # Include raw products that individually overflow, with finite drifts.
            for (B, field) in
                (((o, T(2), z), (nextfloat(o), T(2), z)), ((M, prevfloat(M), z), (M, M, z)))
                Bs = maximum(abs, B)
                Bn = hypot((B ./ Bs)...)
                cases = (
                    (exb_drift(field, B), exact_cross_drift(field, B, (), (Bs, Bs, Bn, Bn))),
                    (
                        gradb_drift(o, -o, T(2), B, field),
                        exact_cross_drift(B, field, (T(2),), (T(2), -o, Bs, Bs, Bs, Bn, Bn, Bn)),
                    ),
                    (
                        curvature_drift(-o, -o, o, B, field),
                        exact_cross_drift(B, field, (o,), (-o, Bs, Bs, Bn, Bn)),
                    ),
                )
                for (actual, expected) in cases
                    @test all(nearest_hardware_result(actual[i], expected[i]) for i = 1:3)
                end
            end
            axis = (z, z, o)
            huge = (M, M, M)
            @test exb_drift(huge, huge) == (z, z, z)
            @test gradb_drift(z, o, M, (z, z, tiny), huge) == (z, z, z)
            @test curvature_drift(z, -o, M, (z, z, tiny), huge) == (z, z, z)
            @test_throws ArgumentError exb_drift((M, z, z), (z, z, T(0.5)))
            @test_throws ArgumentError gradb_drift(M, o, o, axis, (o, z, z))
            @test_throws ArgumentError curvature_drift(M, o, o, axis, (o, z, z))
            @test gradb_drift(o, 1, 1, axis, (o, z, z)) isa NTuple{3,T}
            @test curvature_drift(o, 1, 1, axis, (o, z, z)) isa NTuple{3,T}
        end
        @test exb_drift((1, 2, 0), (0, 0, 1)) isa NTuple{3,Float64}
        @test exb_drift(Float32.((1, 2, 0)), (0.0, 0.0, 1.0)) isa NTuple{3,Float64}

        # Retained BigFloat inputs can carry more bits than the working precision.
        # Cancellation must use those stored bits and preserve caller rounding.
        retained = setprecision(BigFloat, 256) do
            z, o = zero(BigFloat), one(BigFloat)
            ((o + ldexp(o, -200), o, z), (o, o, z))
        end
        for mode in (RoundNearest, RoundDown, RoundUp)
            setprecision(BigFloat, 64) do
                setrounding(BigFloat, mode) do
                    field, B = retained
                    Bs = maximum(abs, B)
                    Bn = hypot((B ./ Bs)...)
                    reference = setprecision(BigFloat, 2048) do
                        ldexp(one(BigFloat), -200) / (BigFloat(Bs) * BigFloat(Bn))^2
                    end
                    expected = BigFloat(reference)
                    o = one(BigFloat)
                    @test exb_drift(field, B)[3] == expected
                    @test curvature_drift(o, -o, o, B, field)[3] == expected
                    @test precision(BigFloat) == 64
                    @test rounding(BigFloat) == mode
                end
            end
        end
    end

    @testset "guiding-centre construction and push" begin
        @test_throws ArgumentError GuidingCentre((0.0, 0.0, 0.0), Inf, 0.0, 1.0, 1.0)
        @test_throws ArgumentError GuidingCentre((0.0, 0.0, 0.0), 0.0, -1.0, 1.0, 1.0)
        @test_throws ArgumentError GuidingCentre((0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 1.0)
        @test_throws ArgumentError GuidingCentre((0.0, 0.0, 0.0), 0.0, 0.0, 1.0, -1.0)
        @test GuidingCentre((0, 0, 0), 0, 0, 1, 1) isa GuidingCentre{Float64}

        gc = GuidingCentre(Z3, 0.5, 0.0, 1.0, 1.0)
        pushgc!(gc, 0.2, ez, ez, Z3, Z3, 0.0)
        @test _tuple_maxabs(gc.X, (0.0, 0.0, 0.1)) < 1e-14
        @test gc.vpar ≈ 0.7
        rejects_push(gc; dt = Inf, E = Z3, B = ez, gradB = Z3, κ = Z3, gradpar_B = 0.0)
        rejects_push(gc; dt = 0.1, E = (Inf, 0.0, 0.0), B = ez, gradB = Z3, κ = Z3, gradpar_B = 0.0)

        # E×B drift (1,0,0) plus parallel streaming over a few steps.
        gc = GuidingCentre(Z3, 0.5, 0.5, 1.0, 1.0)
        for _ = 1:10
            pushgc!(gc, 0.01, (0.0, 1.0, 0.0), ez, Z3, Z3, 0.0)
        end
        @test gc.X[1] ≈ 0.1 rtol = 1e-12
        @test abs(gc.X[2]) < 1e-12
        @test gc.X[3] ≈ 0.05 rtol = 1e-12
        @test gc.vpar ≈ 0.5

        gc = GuidingCentre(Z3, 0.0, 0.0, 1.0, 1.0)
        pushgc!(gc, 0.1, (1e-200, 0.0, 0.0), (0.0, 0.0, 1e-200), Z3, Z3, 0.0)
        @test collect(gc.X) ≈ [0.0, -0.1, 0.0] rtol = 8eps()
        @test gc.vpar == 0.0

        gc = GuidingCentre(Z3, 0.0, 1e200, 1e200, 1e200)
        pushgc!(gc, 1.0, (0.0, 0.0, 1e200), ez, Z3, Z3, 1e200)
        @test gc.vpar == 0.0
        @test all(isfinite, gc.X)

        # q*E∥ - μ*∂∥B with an underflowing charge and gradient, at unit and maximal dt/m.
        t, M = nextfloat(0.0), floatmax(Float64)
        force = Float64(setprecision(4096) do
            BigFloat(2t) * BigFloat(M) - BigFloat(M) * BigFloat(t)
        end)
        for dt_m in (1.0, M)
            gc = GuidingCentre(Z3, 0.0, M, 2t, dt_m)
            pushgc!(gc, dt_m, (0.0, 0.0, M), ez, Z3, Z3, t)
            @test gc.vpar == force
            @test all(isfinite, gc.X)
        end
    end

    @testset "gyroaverage ring geometry and streaming sample mean" begin
        @test gyroaverage(x -> x[1]^2 + x[2]^2 + x[3]^2, (1.0, 2.0, 3.0), 0.5, ez; n = 32) ≈ 14.25
        @test_throws ArgumentError gyroaverage(x -> x[1], Z3, 1.0, ez; n = 2)
        @test_throws ArgumentError gyroaverage(x -> x[1], Z3, -1.0, ez)
        @test_throws ArgumentError gyroaverage(x -> x[1], Z3, 1.0, (0.0, 0.0, Inf))
        ring_square = x -> x[1]^2 + x[2]^2
        for Bz in (1e-200, 1e200)
            @test gyroaverage(ring_square, Z3, 1.0, (0.0, 0.0, Bz); n = 16) ≈ 1.0 rtol = 8eps()
        end
        let f = _ -> 1.0
            gyroaverage(f, Z3, 1.0, ez; n = 16)
            @test (@allocated gyroaverage(f, Z3, 1.0, ez; n = 16)) == 0
        end

        for n in (8192, 12000, 70000)
            calls, finite_points = Ref(0), Ref(true)
            callback = pt -> begin
                calls[] += 1
                finite_points[] &= all(isfinite, pt)
                one(Float16)
            end
            @test gyroaverage(callback, Float16.((0, 0, 0)), Float16(0), Float16.((0, 0, 1)); n) ===
                  Float16(1)
            @test calls[] == n
            @test finite_points[]
        end

        permutations = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
        for T in (Float16, Float64)
            z, o, M, tiny = zero(T), one(T), floatmax(T), nextfloat(zero(T))
            center, axis = (z, z, z), (z, z, o)
            for constant in (M, tiny, -M, -tiny), n in (3, 16, 8192)
                @test gyroaverage(_ -> constant, center, z, axis; n) === constant
            end
            for sign in (-o, o)
                points = NTuple{3,T}[]
                @test gyroaverage(p -> (push!(points, p); o), center, T(2), (z, z, sign); n = 4) ===
                      o
                @test points ==
                      [(T(2), z, z), (z, sign * T(2), z), (-T(2), z, z), (z, -sign * T(2), z)]
            end
            # A tiny direction component remains representable after multiplying
            # by the radius. The first point is independently known in this plane.
            points = NTuple{3,T}[]
            gyroaverage(p -> (push!(points, p); z), center, M, (M, tiny, z); n = 4)
            @test first(points) == (-tiny, M, z)
            @test all(p -> all(isfinite, p), points)

            for values in (
                    (M, 3tiny, -M),
                    (T(3), T(3) * eps(T) / T(2), 3tiny),
                    (-T(3), -T(3) * eps(T) / T(2), -3tiny),
                ),
                order in permutations

                index = Ref(0)
                expected = sum(Rational{BigInt}, values) / 3
                actual = gyroaverage(_ -> values[order[(index[]+=1)]], center, z, axis; n = 3)
                @test nearest_hardware_result(actual, expected)
                @test index[] == 3
                @test actual isa T
            end

            # A nonrepresentable point is rejected before its callback; inputs
            # remain intact, and callback errors retain their original identity.
            calls = Ref(0)
            X = (M, z, z)
            @test_throws ArgumentError gyroaverage(_ -> (calls[] += 1; o), X, M, axis; n = 4)
            @test calls[] == 0
            @test X == (M, z, z)
            sentinel = ErrorException("ring callback failed")
            failure = try
                gyroaverage(_ -> begin
                    calls[] += 1
                    calls[] == 2 && throw(sentinel)
                    o
                end, center, z, axis; n = 4)
                nothing
            catch error
                error
            end
            @test failure === sentinel
            @test calls[] == 2
        end

        # A nonfinite or nonreal sample is rejected as soon as it is returned.
        for bad in (Inf, NaN, 1 + im)
            calls = Ref(0)
            @test_throws ArgumentError gyroaverage(
                _ -> (calls[] += 1; calls[] == 2 ? bad : 1.0),
                (0.0, 0.0, 0.0),
                0.0,
                (0.0, 0.0, 1.0);
                n = 4,
            )
            @test calls[] == 2
        end
        @test_throws ArgumentError gyroaverage(_ -> 1.0, Z3, 0.0, ez; n = big(typemax(Int)) + 1)
        values = (Float16(1), Float32(2), 3.0)
        index = Ref(0)
        mixed = gyroaverage(_ -> values[(index[]+=1)], Float16.((0, 0, 0)), 0, (0, 0, 1); n = 3)
        @test mixed === 2.0

        function stored_rational(x::BigFloat)
            setprecision(BigFloat, precision(x)) do
                Rational{BigInt}(x)
            end
        end
        function bigfloat_rounding_cell(value, exact, mode)
            iszero(exact) && return iszero(value)
            (isfinite(value) && !iszero(value)) || return false
            lower, current, upper = stored_rational.((prevfloat(value), value, nextfloat(value)))
            mode === RoundDown && return current <= exact < upper
            mode === RoundUp && return lower < exact <= current
            even = iseven(
                numerator(stored_rational(significand(abs(value))) * big(2)^(precision(value) - 1)),
            )
            left, right = (lower + current) / 2, (current + upper) / 2
            return (left < exact || (left == exact && even)) &&
                   (exact < right || (exact == right && even))
        end
        retained = setprecision(BigFloat, 256) do
            z, o = zero(BigFloat), one(BigFloat)
            δ = ldexp(o, -200)
            (; values = (o + δ, -o, z), X = (-o + δ, z, z), ρ = o + δ, δ)
        end
        for mode in (RoundNearest, RoundDown, RoundUp)
            setprecision(BigFloat, 64) do
                setrounding(BigFloat, mode) do
                    z, o = zero(BigFloat), one(BigFloat)
                    index = Ref(0)
                    average = gyroaverage(
                        _ -> retained.values[(index[]+=1)],
                        (z, z, z),
                        z,
                        (z, z, o);
                        n = 3,
                    )
                    @test bigfloat_rounding_cell(average, stored_rational(retained.δ) / 3, mode)
                    for (X, radius) in ((retained.X, o), ((-o, z, z), retained.ρ))
                        points = NTuple{3,BigFloat}[]
                        gyroaverage(p -> (push!(points, p); z), X, radius, (z, z, o); n = 4)
                        @test first(points)[1] == retained.δ
                    end
                    @test precision(BigFloat) == 64
                    @test rounding(BigFloat) == mode
                end
            end
        end
    end

    @testset "ordinary ring arithmetic retains complete coordinates" begin
        part_value(p) = (Rational{BigInt}(p[1]) + Rational{BigInt}(p[2])) * (big(2) // big(1))^p[3]
        function ordinary_ring_resources(::Type{T}) where {T}
            # Do not capture the enclosing testset's mutable field bindings.
            local callback, X, radius, B
            callback(p) = p[1]^2 + p[2]^2 + p[3]^2 + one(T)
            X, radius, B = T.((0.1, 0.2, 0.3)), T(0.7), T.((0.3, -1.2, 2))
            gyroaverage(callback, X, radius, B; n = 16)
            return @allocated gyroaverage(callback, X, radius, B; n = 16)
        end
        # The aligned cache serves Float32 and Float64 through the same generic code.
        let T = Float64
            z, o = zero(T), one(T)
            @test ordinary_ring_resources(T) == 0
            for scale in (ldexp(o, -10), o, ldexp(o, 10)),
                B in (T.((0.3, -1.2, 2)), T.((2, 0.2, -0.1)))

                X, radius = scale .* T.((0.1, 0.2, 0.3)), scale * T(0.7)
                geometry = HybridPlasmaPIC._gyro_ring_geometry(X, radius, B)
                @test geometry.aligned.usable
                for i = 1:3, j = 1:3
                    original = (geometry.center[i], geometry.cosine[i], geometry.sine[i])[j]
                    cache = geometry.aligned.coordinates[i]
                    @test part_value(cache.terms[j]) * (big(2) // big(1))^cache.power ==
                          part_value(original)
                end
                points = NTuple{3,T}[]
                average = gyroaverage(X, radius, B; n = 16) do point
                    push!(points, point)
                    point[1]^2 + point[2]^2 + point[3]^2 + o
                end
                @test length(points) == 16
                samples = map(p -> p[1]^2 + p[2]^2 + p[3]^2 + o, points)
                @test nearest_hardware_result(average, sum(Rational{BigInt}, samples) / 16)
                reference = geometry.reference
                j, k = mod1(reference + 1, 3), mod1(reference + 2, 3)
                H = Rational{BigInt}(geometry.Bscale) * Rational{BigInt}(geometry.Bnorm)
                P = Rational{BigInt}(geometry.Pscale) * Rational{BigInt}(geometry.Pnorm)
                for phase = 0:15
                    s, c = T.(sincospi(2 * (phase / 16)))
                    for i = 1:3
                        u =
                            i == reference ? P / H :
                            -Rational{BigInt}(B[reference]) * Rational{BigInt}(B[i]) / (H * P)
                        v =
                            i == reference ? big(0) // big(1) :
                            i == j ? Rational{BigInt}(B[k]) / P : -Rational{BigInt}(B[j]) / P
                        exact =
                            Rational{BigInt}(X[i]) +
                            Rational{BigInt}(radius) *
                            (Rational{BigInt}(c) * u + Rational{BigInt}(s) * v)
                        @test abs(Rational{BigInt}(points[phase+1][i]) - exact) <=
                              Rational{BigInt}(eps(T)) * abs(exact)
                    end
                end
            end
            # Binary alignment must retain every low bit. A crossed-scale basis
            # cannot use the cached arithmetic even if its head would round away.
            radius = nextfloat(z)
            geometry = HybridPlasmaPIC._gyro_ring_geometry((o, z, z), radius, (z, z, o))
            @test !geometry.aligned.usable
            @test HybridPlasmaPIC._gyro_ring_point((o, z, z), radius, (z, z, o), geometry, z, o) ==
                  (o, radius, z)
            geometry = HybridPlasmaPIC._gyro_ring_geometry((z, z, z), T(0.5), (z, z, o))
            floor = geometry.aligned.floor
            for phase in (prevfloat(floor), floor, nextfloat(floor)), sign in (-o, o)
                c = sign * phase
                radius = T(0.5)
                for center in (-radius * c, prevfloat(-radius * c), nextfloat(-radius * c))
                    X, B = (center, z, z), (z, z, o)
                    geometry = HybridPlasmaPIC._gyro_ring_geometry(X, radius, B)
                    point = HybridPlasmaPIC._gyro_ring_point(X, radius, B, geometry, c, o)
                    exact =
                        Rational{BigInt}(center) + Rational{BigInt}(radius) * Rational{BigInt}(c)
                    @test nearest_hardware_result(point[1], exact)
                    @test point[2:3] == (radius, z)
                end
            end
            # Straddle the cancellation guard and final-output range boundaries.
            for radius in (floatmin(T), T(2) * floatmin(T), o, floatmax(T) / T(2)),
                center in (-radius, prevfloat(-radius), nextfloat(-radius))

                X, B = (center, z, z), (z, z, o)
                geometry = HybridPlasmaPIC._gyro_ring_geometry(X, radius, B)
                point = HybridPlasmaPIC._gyro_ring_point(X, radius, B, geometry, o, z)
                @test nearest_hardware_result(
                    point[1],
                    Rational{BigInt}(center) + Rational{BigInt}(radius),
                )
            end
            for multiplier in (T(118), T(120), T(122))
                X, B = (-o + multiplier * eps(T), z, z), (z, z, o)
                geometry = HybridPlasmaPIC._gyro_ring_geometry(X, o, B)
                point = HybridPlasmaPIC._gyro_ring_point(X, o, B, geometry, o, z)
                @test nearest_hardware_result(point[1], Rational{BigInt}(X[1]) + 1)
            end
        end
    end

    @testset "magnetic-moment drift avoids perpendicular-speed squaring" begin
        # The stored moment gives v_gradB = μ (b × ∇B)/(q |B|) directly. The
        # oracle evaluates the local-field equations at high precision, including
        # cases where v_perp^2 is outside the Float64 range.
        function moment_push_oracle(gc; dt, E, B, gradB, κ, gradpar_B)
            return setprecision(2048) do
                eb, bb, gb, kb = map(x -> BigFloat.(x), (E, B, gradB, κ))
                Bmag = sqrt(sum(abs2, bb))
                b = bb ./ Bmag
                cross(a, c) = (
                    a[2] * c[3] - a[3] * c[2],
                    a[3] * c[1] - a[1] * c[3],
                    a[1] * c[2] - a[2] * c[1],
                )
                μ, q, m, vpar = BigFloat.((gc.μ, gc.q, gc.m, gc.vpar))
                velocity =
                    vpar .* b .+ cross(eb, bb) ./ Bmag^2 .+ (μ / q / Bmag) .* cross(b, gb) .+
                    (m * vpar^2 / q / Bmag) .* cross(b, kb)
                X = BigFloat.(gc.X) .+ BigFloat(dt) .* velocity
                v = vpar + BigFloat(dt) * (q * sum(eb .* b) - μ * BigFloat(gradpar_B)) / m
                return X, v
            end
        end

        gradB, Bdir = (0.3, -0.4, 0.5), (0.2, -0.6, 0.7)
        for scale in (1e-200, 1e200), charge in (-2.0, 2.0)
            gc_moment = GuidingCentre((0.2, -0.1, 0.3), -0.35, scale, charge, 4.25)
            args = (; dt = 0.125, E = Z3, B = scale .* Bdir, gradB, κ = Z3, gradpar_B = 0.0)
            expected_X, expected_v = moment_push_oracle(gc_moment; args...)
            push_guiding_centre!(gc_moment; args...)
            @test maximum(abs.(BigFloat.(gc_moment.X) .- expected_X)) < 16eps()
            @test gc_moment.vpar == Float64(expected_v)
            @test gc_moment.μ == scale
        end

        Enormal, κnormal = (0.4, -0.2, 0.3), (0.1, 0.2, -0.3)
        normal_args = (; dt = 0.125, E = Enormal, B = Bdir, gradB, κ = κnormal, gradpar_B = 0.2)
        gc_normal = GuidingCentre((0.2, -0.1, 0.3), -0.35, 0.8, -2.0, 4.25)
        normal_X, normal_v = moment_push_oracle(gc_normal; normal_args...)
        push_guiding_centre!(gc_normal; normal_args...)
        @test maximum(abs.(BigFloat.(gc_normal.X) .- normal_X)) < 16eps()
        @test abs(BigFloat(gc_normal.vpar) - normal_v) < 16eps()

        gc_zero = GuidingCentre(Z3, 0.0, 0.0, 1.0, 1.0)
        push_guiding_centre!(gc_zero; normal_args..., E = Z3, κ = Z3)
        @test gc_zero.X == Z3
        @test gc_zero.vpar == 0.0

        M, xhat = floatmax(Float64), (1.0, 0.0, 0.0)
        gc_overflow = GuidingCentre((0.0, M, 0.0), 0.0, 1.0, 1.0, 1.0)
        rejects_push(gc_overflow; dt = M, E = Z3, B = ez, gradB = xhat, κ = Z3, gradpar_B = 0.0)
    end

    @testset "parallel acceleration retains the scaled force difference" begin
        # Exact rational arithmetic supplies the local constant-field Euler
        # oracle without rounding q*E, μ*gradpar_B, or dt/m independently.
        R = Rational{BigInt}
        function check_parallel_case(q, Epar, μ, gradpar_B, m, dt, vpar = 0.125)
            gc_parallel = GuidingCentre(Z3, vpar, μ, q, m)
            expected_v = R(vpar) + R(dt) * (R(q) * R(Epar) - R(μ) * R(gradpar_B)) / R(m)
            pushgc!(gc_parallel, dt, (0.0, 0.0, Epar), ez, Z3, Z3, gradpar_B)
            @test nearest_hardware_result(gc_parallel.vpar, expected_v)
            @test gc_parallel.X[1:2] == (0.0, 0.0)
            @test nearest_hardware_result(gc_parallel.X[3], R(dt) * R(vpar))
            @test gc_parallel.μ == μ
        end

        # Squaring these binary scales exceeds the Float64 range; the combined
        # scaled acceleration is exactly representable.
        for s in (ldexp(1.0, -600), ldexp(1.0, 600))
            for sign in (-1.0, 1.0)
                check_parallel_case(sign * s, s, 0.0, 0.0, s, inv(s))
                check_parallel_case(1.0, 0.0, s, sign * s, s, inv(s))
            end
            check_parallel_case(s, s, s, -s, s, inv(s))
            check_parallel_case(s, s, s, s, s, inv(s))
            check_parallel_case(s, nextfloat(s), s, s, s, inv(s), eps() / 2)
            check_parallel_case(s, s, 0.0, 0.0, s, -inv(s))
            check_parallel_case(s, s, 0.0, 0.0, s, 0.0)
        end
        large = ldexp(1.0, 600)
        small = inv(large)
        tiny, M = nextfloat(0.0), floatmax(Float64)
        check_parallel_case(small, 1.0, 0.0, 0.0, small, large)
        check_parallel_case(large, 1.0, 0.0, 0.0, large, small, small)
        check_parallel_case(2tiny, M, M, tiny, M, M, 0.0)
        # Subnormal charge with dt straddling the half-tiny rounding tie.
        for dt in (0.5, 1.0, 1.5), sign in (-1.0, 1.0)
            check_parallel_case(sign * tiny, 1.0, 0.0, 0.0, 1.0, dt, 0.0)
        end
        check_parallel_case(M, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0)
        for dt in (3.0, -3.0)
            check_parallel_case(tiny, 1.5, tiny, 1.0, 1.0, dt, 0.0)
        end
        check_parallel_case(M, 1.0, M / 2, 1.0, 1.0, 2.0, 0.0)

        let gc_alloc = GuidingCentre(Z3, 0.125, 1.0, 1.0, 1.0)
            for gradpar_B in (0.0, 0.2, 0.5)
                args = (; dt = 0.125, E = (0.0, 0.0, 0.5), B = ez, gradB = Z3, κ = Z3, gradpar_B)
                push_guiding_centre!(gc_alloc; args...)
                @test (@allocated push_guiding_centre!(gc_alloc; args...)) == 0
            end
        end

        for (vpar, Epar, m, dt) in ((0.0, 1.0, small, M), (M / 2, M, 1.0, 1.0))
            gc_overflow = GuidingCentre(Z3, vpar, 0.0, 1.0, m)
            E = (0.0, 0.0, Epar)
            rejects_push(gc_overflow; dt, E, B = ez, gradB = Z3, κ = Z3, gradpar_B = 0.0)
        end
    end

    @testset "parallel velocity evaluates the full field expression" begin
        function check_full_parallel_case(E, B, q, m, dt, vpar = 0.0, μ = 0.0, gradpar_B = 0.0)
            gc_full = GuidingCentre(Z3, vpar, μ, q, m)
            expected = setprecision(4096) do
                eb, bb = BigFloat.(E), BigFloat.(B)
                Epar = sum(eb .* bb) / sqrt(sum(abs2, bb))
                BigFloat(vpar) +
                BigFloat(dt) / BigFloat(m) *
                (BigFloat(q) * Epar - BigFloat(μ) * BigFloat(gradpar_B))
            end
            pushgc!(gc_full, dt, E, B, Z3, Z3, gradpar_B)
            @test abs(BigFloat(gc_full.vpar) - expected) <= 16eps() * abs(expected)
            @test all(isfinite, gc_full.X)
            @test gc_full.μ == μ
        end

        M, tiny, small, ones3 = floatmax(Float64), nextfloat(0.0), ldexp(1.0, -600), (1.0, 1.0, 1.0)
        check_full_parallel_case((M, M, M), ones3, small, 1.0, 1.0)
        check_full_parallel_case((M, tiny, 0.0), (0.0, 1.0, 0.0), M, tiny, 1.0)
        check_full_parallel_case((0.0, M, 0.0), (M, tiny, 0.0), M, tiny, 1.0)
        check_full_parallel_case((M, -M, tiny), ones3, M, tiny, 1.0)
        check_full_parallel_case((0.0, 0.0, 4.0), ez, M, 1.0, 0.5, -M)
        check_full_parallel_case((0.0, 0.0, 4.0), ez, M, 1.0, 0.5, -M, M, 1.0)
        check_full_parallel_case((0.0, 0.0, nextfloat(1.0)), ez, 1.0, 1.0, 0.5, -1.0, 1.0, -1.0)
        check_full_parallel_case((M, M, M), ones3, M, tiny, 0.0, 0.125)

        gc_overflow = GuidingCentre(Z3, 0.0, 0.0, M, 1.0)
        E4 = (0.0, 0.0, 4.0)
        rejects_push(gc_overflow; dt = 1.0, E = E4, B = ez, gradB = Z3, κ = Z3, gradpar_B = 0.0)
    end

    @testset "certified stationary force balance stays allocation-free" begin
        function check_stationary_balance(T, q, μ, Epar, gradpar_B, mass, dt, Bz)
            q, μ, Epar, gradpar_B, mass, dt, Bz = T.((q, μ, Epar, gradpar_B, mass, dt, Bz))
            exact(x) = Rational{BigInt}(x)
            @test exact(q) * exact(Epar) * sign(Bz) == exact(μ) * exact(gradpar_B)
            z = (zero(T), zero(T), zero(T))
            gc_balance = GuidingCentre(z, zero(T), μ, q, mass)
            args = (;
                dt,
                E = (zero(T), zero(T), Epar),
                B = (zero(T), zero(T), Bz),
                gradB = z,
                κ = z,
                gradpar_B,
            )
            push_guiding_centre!(gc_balance; args...)
            @test gc_balance.vpar == zero(T)
            @test gc_balance.X == z
            @test (@allocated push_guiding_centre!(gc_balance; args...)) == 0
        end
        for T in (Float16, Float64)
            check_stationary_balance(T, 1, 1, 1, 1, 1, 0.1, 1)
            check_stationary_balance(T, -2, 4, -0.5, 0.25, 0.5, -0.1, 2)
            check_stationary_balance(T, 0.5, 0.25, -0.5, 1, 2, 0.2, -0.5)

            # A tiny aligned term must not disappear behind an exact large pair.
            tiny = nextfloat(zero(T))
            terms = (
                (T(0.5), zero(T), 1, true),
                (T(0.5), zero(T), exponent(tiny), true),
                (-T(0.5), zero(T), 1, true),
            )
            _, needs_exact = HybridPlasmaPIC._gyro_sum_scaled_parts(terms)
            @test needs_exact

            # A retained low product can prove cancellation; an underflowed
            # low*low contribution cannot be silently declared exact.
            parts = HybridPlasmaPIC._gyro_ratio_parts((T(0.7), T(0.2)), ())
            represented =
                (Rational{BigInt}(parts[1]) + Rational{BigInt}(parts[2])) *
                (BigInt(2) // BigInt(1))^parts[3]
            @test parts[4]
            @test represented == Rational{BigInt}(T(0.7)) * Rational{BigInt}(T(0.2))
            opposite = (-parts[1], -parts[2], parts[3], parts[4])
            cancelled, uncertain = HybridPlasmaPIC._gyro_sum_parts((parts, opposite))
            @test cancelled[4] && iszero(cancelled[1]) && iszero(cancelled[2])
            @test !uncertain
            low_product = HybridPlasmaPIC._gyro_multiply_parts(
                (T(0.5), tiny, 0, true),
                (T(0.5), tiny, 0, true),
            )
            @test !low_product[4]
            _, uncertain = HybridPlasmaPIC._gyro_sum_parts((
                (T(0.5), tiny, -1, true),
                (-T(0.5), zero(T), -1, true),
                (T(0.5), zero(T), 1, true),
                (-T(0.5), zero(T), 1, true),
            ))
            @test uncertain
        end

        # Float16 can round a nonzero FMA residual to zero. Such a residual
        # cannot certify a product even when the rounded product is nonzero.
        a, b = Float16(0.006355), Float16(0.006924)
        residual = fma(a, b, -(a * b))
        @test iszero(residual)
        @test Rational{BigInt}(a) * Rational{BigInt}(b) != Rational{BigInt}(a * b)
        @test !HybridPlasmaPIC._gyro_product_is_exact(a, b, residual)
    end

    @testset "position retains the complete displacement expression" begin
        function position_oracle(gc; dt, E, B, gradB, κ, gradpar_B)
            return setprecision(8192) do
                eb, bb, gb, kb = map(x -> BigFloat.(x), (E, B, gradB, κ))
                magnitude = sqrt(sum(abs2, bb))
                cross(a, b) = (
                    a[2] * b[3] - a[3] * b[2],
                    a[3] * b[1] - a[1] * b[3],
                    a[1] * b[2] - a[2] * b[1],
                )
                v, μ, q, m = BigFloat.((gc.vpar, gc.μ, gc.q, gc.m))
                velocity =
                    v .* bb ./ magnitude .+
                    (cross(eb, bb) .+ μ / q .* cross(bb, gb) .+ m * v^2 / q .* cross(bb, kb)) ./
                    magnitude^2
                BigFloat.(gc.X) .+ BigFloat(dt) .* velocity
            end
        end

        function check_position_case(
            T;
            X = (zero(T), zero(T), zero(T)),
            vpar = zero(T),
            μ = zero(T),
            q = one(T),
            m = one(T),
            dt = one(T),
            E = (zero(T), zero(T), zero(T)),
            B = (zero(T), zero(T), one(T)),
            gradB = (zero(T), zero(T), zero(T)),
            κ = (zero(T), zero(T), zero(T)),
        )
            gc_position = GuidingCentre(X, vpar, μ, q, m)
            args = (; dt, E, B, gradB, κ, gradpar_B = zero(T))
            expected = map(x -> T(x, RoundNearest), position_oracle(gc_position; args...))
            @test all(isfinite, expected)
            push_guiding_centre!(gc_position; args...)
            @test gc_position.X == expected
            @test gc_position.vpar == vpar
            @test gc_position.μ == μ
        end

        function check_parallel_field_allocations(T)
            z = (zero(T), zero(T), zero(T))
            field = T.((0.3, -1.2, 2))
            for vpar in (zero(T), T(0.25))
                gc_position = GuidingCentre(z, vpar, one(T), one(T), one(T))
                args = (;
                    dt = T(0.01),
                    E = field,
                    B = field,
                    gradB = field,
                    κ = field,
                    gradpar_B = zero(T),
                )
                expected = position_oracle(gc_position; args...)
                push_guiding_centre!(gc_position; args...)
                @test maximum(abs.(BigFloat.(gc_position.X) .- expected)) <= 8eps(T)
                gc_position.X, gc_position.vpar = z, vpar
                @test (@allocated push_guiding_centre!(gc_position; args...)) == 0
            end
            # Electric and μ-gradient drifts balance before multiplication by
            # a generally inexact timestep, for either charge sign.
            balanced = (
                (T(0.7), T(0.7), T.((0, 0, 2)), T.((0.5, 0.2, 0)), T.((0.5, 0.2, 0))),
                (T(2), T(3), T.((0, 0, 1)), T.((0.5, 2, 0)), T.((0.75, 3, 0))),
            )
            for (μ, charge, B, E, G) in balanced, s in (one(T), -one(T))
                gc_position = GuidingCentre(z, zero(T), μ, s * charge, T(3))
                args = (; dt = T(0.1), E, B, gradB = s .* G, κ = z, gradpar_B = zero(T))
                @test all(iszero, position_oracle(gc_position; args...))
                push_guiding_centre!(gc_position; args...)
                @test gc_position.X == z
                @test (@allocated push_guiding_centre!(gc_position; args...)) == 0
            end
        end

        for T in (Float16, Float64)
            M, tiny, z, o = floatmax(T), nextfloat(zero(T)), zero(T), one(T)
            check_position_case(T; vpar = M, B = (M, tiny, z))
            check_position_case(T; X = (z, z, -M), vpar = M, dt = T(2))
            check_position_case(T; E = (M, tiny, z), X = (z, M, z))
            check_position_case(T; E = (M, z, z), B = (z, z, tiny), dt = tiny)
            check_position_case(T; E = (z, M, z), μ = M, q = T(0.5), gradB = (z, o, z))
            check_position_case(T; E = (z, tiny, z), B = (z, z, T(2)), dt = T(2))
            check_position_case(T; E = (z, M, z), μ = M, gradB = (z, -o, z), dt = T(0.5))
            check_position_case(T; μ = o, q = M, gradB = (M, tiny, z), dt = M)
            check_position_case(T; X = (z, z, -M), vpar = o, q = M, κ = (M, tiny, z), dt = M)

            # Zero time does not require the unadvanced drift to fit in T.
            check_position_case(
                T;
                X = (o, -o, z),
                vpar = M,
                μ = M,
                E = (M, z, z),
                B = (z, z, tiny),
                gradB = (M, z, z),
                κ = (M, z, z),
                dt = z,
            )

            zero3, axis = (z, z, z), (z, z, o)
            gc_overflow = GuidingCentre(zero3, M, z, o, o)
            args = (; dt = T(2), E = zero3, B = axis, gradB = zero3, κ = zero3, gradpar_B = z)
            rejects_push(gc_overflow; args...)
            check_parallel_field_allocations(T)
        end

        @testset "exact fallbacks preserve retained BigFloat state" begin
            # Inputs stored at 256 bits, pushed at a lower working precision.
            working_precision = 64
            δ_exact = big(1) // big(2)^200
            for mode in (RoundNearest, RoundDown, RoundUp, RoundToZero)
                retained = setprecision(256) do
                    z, o = BigFloat(0), BigFloat(1)
                    δ = BigFloat(δ_exact)
                    high = o + δ
                    Z, axis = (z, z, z), (z, z, o)
                    position_cases = (
                        (GuidingCentre((z, z, -o), high, z, o, o), Z, Z, Z),
                        (GuidingCentre((z, z, -o + δ), o, z, o, o), Z, Z, Z),
                        (GuidingCentre(Z, z, high, o, o), (z, o, z), (z, o, z), Z),
                        (GuidingCentre(Z, z, o, high, o), (z, o, z), (z, o, z), Z),
                        (GuidingCentre(Z, o, z, o, high), (z, o, z), Z, (z, o, z)),
                    )
                    force_cases = (
                        (GuidingCentre(Z, z, o, high, o), o, δ_exact),
                        (GuidingCentre(Z, z, high, o, o), o, -δ_exact),
                        (GuidingCentre(Z, -o + δ, z, o, o), z, δ_exact),
                        (GuidingCentre(Z, -o, z, o, high), z, -δ_exact / (1 + δ_exact)),
                    )
                    (; z, o, Z, axis, high, position_cases, force_cases)
                end
                setprecision(working_precision) do
                    setrounding(BigFloat, mode) do
                        @test HybridPlasmaPIC._exact_rational(retained.high) == 1 + δ_exact
                        for (gc_retained, E, gradB, κ) in retained.position_cases
                            args = (;
                                dt = retained.o,
                                E,
                                B = retained.axis,
                                gradB,
                                κ,
                                gradpar_B = retained.z,
                            )
                            expected = BigFloat.(position_oracle(gc_retained; args...))
                            μ_before = gc_retained.μ
                            push_guiding_centre!(gc_retained; args...)
                            @test gc_retained.X == expected
                            @test all(x -> precision(x) == working_precision, gc_retained.X)
                            @test gc_retained.μ == μ_before
                            @test precision(BigFloat) == working_precision
                            @test rounding(BigFloat) == mode
                        end
                        for (gc_retained, gradpar_B, exact_velocity) in retained.force_cases
                            expected = BigFloat(setprecision(8192) do
                                BigFloat(exact_velocity)
                            end)
                            push_guiding_centre!(
                                gc_retained;
                                dt = retained.o,
                                E = retained.axis,
                                B = retained.axis,
                                gradB = retained.Z,
                                κ = retained.Z,
                                gradpar_B,
                            )
                            @test gc_retained.vpar == expected
                            @test precision(gc_retained.vpar) == working_precision
                            @test precision(BigFloat) == working_precision
                            @test rounding(BigFloat) == mode
                        end
                    end
                end
            end
        end
    end

    @testset "hardware fallback rounding ignores BigFloat settings" begin
        for T in (Float16, Float64),
            working_precision in (2, precision(T), 256),
            mode in (RoundNearest, RoundDown, RoundUp, RoundToZero)

            z, o = zero(T), one(T)
            tiny, half_ulp = nextfloat(z), eps(o) / 2
            axis, zeros3 = (z, z, o), (z, z, z)
            setprecision(BigFloat, working_precision) do
                setrounding(BigFloat, mode) do
                    for sign in (-1, 1), side in (-1, 0, 1)
                        exact_result =
                            sign * (
                                Rational{BigInt}(o) +
                                Rational{BigInt}(half_ulp) +
                                side * Rational{BigInt}(tiny)
                            )
                        expected = sign * (side > 0 ? nextfloat(o) : o)
                        @test nearest_hardware_result(expected, exact_result)
                        gc_position = GuidingCentre((sign * o, z, z), z, o, o, o)
                        push_guiding_centre!(
                            gc_position;
                            dt = o,
                            E = (z, sign * half_ulp, z),
                            B = axis,
                            gradB = (z, -sign * side * tiny, z),
                            κ = zeros3,
                            gradpar_B = z,
                        )
                        @test gc_position.X == (expected, z, z)
                        @test gc_position.vpar == z
                        gc_force = GuidingCentre(zeros3, sign * o, o, o, o)
                        push_guiding_centre!(
                            gc_force;
                            dt = o,
                            E = (z, z, sign * half_ulp),
                            B = axis,
                            gradB = zeros3,
                            κ = zeros3,
                            gradpar_B = -sign * side * tiny,
                        )
                        @test gc_force.X == (z, z, sign * o)
                        @test gc_force.vpar == expected
                    end
                    # Exercise the older exact product-ratio fallback through
                    # its public drift caller as well as the complete push.
                    drift = exb_drift((z, T(5) * tiny, z), (z, z, T(9)))
                    @test drift == (tiny, z, z)
                    @test nearest_hardware_result(drift[1], 5Rational{BigInt}(tiny) / 9)
                    @test precision(BigFloat) == working_precision
                    @test rounding(BigFloat) == mode
                end
            end
        end
    end
end

# Exact transfer arithmetic, extreme values and allocations live in test_amr.jl;
# this covers the public level API and its validation.
@testset "fusion: adaptive mesh refinement" begin
    coarse = AMRGrid([1.0, 2.0, 3.0], 0.25; x0 = -0.5)
    fine = refine(coarse)
    @test ncells(fine) == 2ncells(coarse)
    @test effective_resolution(fine) ≈ 0.125
    @test cell_center(coarse, 1) ≈ -0.375
    @test !any(refine_flags(coarse.u, 1e-12))
    back = AMRGrid(similar(coarse.u), coarse.dx; x0 = coarse.x0)
    restrict!(back, fine)
    @test back.u ≈ coarse.u

    @test_throws ArgumentError AMRGrid(Float64[], 1.0)
    @test_throws ArgumentError AMRGrid([1.0], 0.0)
    @test_throws ArgumentError AMRGrid([1.0], Inf)
    @test_throws ArgumentError AMRGrid([1.0], 1.0; x0 = NaN)

    integer_grid = AMRGrid([1, 2, 3], 0.5)
    @test eltype(integer_grid.u) === Float64
    @test integer_grid.dx == 0.5

    # Mismatched levels are rejected before any output is written.
    bad_dx = AMRGrid(fill(-7.0, 6), 0.2; x0 = coarse.x0)
    bad_dx_before = copy(bad_dx.u)
    @test_throws ArgumentError prolong!(bad_dx, coarse)
    @test bad_dx.u == bad_dx_before

    bad_origin = AMRGrid(fill(-9.0, 6), coarse.dx / 2; x0 = coarse.x0 + 1)
    bad_origin_before = copy(bad_origin.u)
    @test_throws ArgumentError prolong!(bad_origin, coarse)
    @test bad_origin.u == bad_origin_before

    coarse_out = AMRGrid(fill(-11.0, 3), coarse.dx; x0 = coarse.x0)
    coarse_out_before = copy(coarse_out.u)
    @test_throws ArgumentError restrict!(coarse_out, bad_origin)
    @test coarse_out.u == coarse_out_before
end
