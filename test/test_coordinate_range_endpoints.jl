module CoordinateRangeEndpointTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# The coordinate guard is generic over the range-guarded formats; Float64
# witnesses cover it (Float16 keeps its own shifted-view regression below).
# 3 divides 2^53+1 and 2^54-1, so both velocities below are exact.
function endpoint_inputs(::Type{T}, kind) where {T}
    ulp = Q(2)^(exponent(floatmax(T)) - precision(T) + 1)
    threshold = Q(floatmax(T)) + ulp / 2
    if kind === :finite_native
        power = Q(2)^exponent(floatmax(T))
        dt = T(3) / T(2)
        x, exact_v = T(power - ulp), (power + ulp / 2) / Q(dt)
    else
        dt = T(3)
        x, exact_v = zero(T), threshold / Q(dt)
    end
    v = T(exact_v)
    @test Q(v) == exact_v
    return x, v, dt, threshold
end

# Independent endpoint oracle: exact overflow threshold, native bits for a
# valid finite native result, and the known floatmax cell for rescued rows.
function endpoint_expected(::Type{T}, x, v, dt, threshold) where {T}
    exact = Q(x) + Q(dt) * Q(v)
    abs(exact) >= threshold && return exact < 0 ? -T(Inf) : T(Inf)
    native = H._particle_coordinate_native(x, v, dt)
    isfinite(native) && return native
    ulp = Q(2)^(exponent(floatmax(T)) - precision(T) + 1)
    @test Q(floatmax(T)) - ulp / 2 < abs(exact) < threshold
    return exact < 0 ? -floatmax(T) : floatmax(T)
end

check_range(actual::T, x, v, dt, threshold) where {T} =
    @test isequal(actual, endpoint_expected(T, x, v, dt, threshold))

# Every (kind, direction, x offset) boundary row around the overflow endpoint.
function endpoint_rows(::Type{T}) where {T}
    rows = []
    for kind in (:finite_native, :overflowing_product)
        x, v, dt, threshold = endpoint_inputs(T, kind)
        for direction in (-1, 1), x0 in (prevfloat(x), x, nextfloat(x))
            push!(rows, (T(direction) * x0, T(direction) * v, dt, threshold))
        end
    end
    return rows
end

function population(::Type{T}, n, strided, x, v; D = 1) where {T}
    vector(a) = strided ? view(fill(a, 2n), 1:2:2n) : fill(a, n)
    return ParticleSet{D,T}(
        ntuple(_ -> vector(x), D),
        (vector(v), vector(zero(T)), vector(zero(T))),
        ones(T, n),
        UInt64.(1:n),
        zeros(UInt32, n),
        zero(T),
        one(T),
    )
end

@testset "Coordinate nearest-overflow classification and finite native bits" begin
    T, n = Float64, 17
    fields = ntuple(_ -> zero(T), 3)
    for (xx, vv, dt, threshold) in endpoint_rows(T)
        check_range(H._particle_coordinate(xx, vv, dt), xx, vv, dt, threshold)
        # First and last index keep the guarded path when one boundary row is
        # mixed with ordinary particles, for contiguous and strided storage.
        for strided in (false, true), index in (1, n)
            ps = population(T, n, strided, one(T), one(T))
            ps.x[1][index], ps.v[1][index] = xx, vv
            push_uniform!(ps, fields, fields, dt)
            check_range(ps.x[1][index], xx, vv, dt, threshold)
            @test ps.v[1][index] == vv

            ps = population(T, n, strided, one(T), one(T))
            ps.x[1][index], ps.v[1][index] = xx, vv
            midpoint = (zeros(T, n),)
            zeros3 = ntuple(_ -> zeros(T, n), 3)
            push_gathered!(ps, zeros3, zeros3, 2dt; xmid = midpoint)
            check_range(midpoint[1][index], xx, vv, dt, threshold)
            @test ps.v[1][index] == vv
        end
    end
end

@testset "Coordinate signed zero and nonfinite input propagation" begin
    T = Float64
    for x in (zero(T), -zero(T)), v in (zero(T), -zero(T)), dt in (one(T), -one(T))
        @test isequal(H._particle_coordinate(x, v, dt), x + dt * v)
    end
    for operands in (
        (T(Inf), one(T), one(T)),
        (T(Inf), -T(Inf), one(T)),
        (one(T), T(Inf), zero(T)),
        (T(NaN), one(T), one(T)),
    )
        @test isequal(
            H._particle_coordinate(operands...),
            H._particle_coordinate_native(operands...),
        )
    end
end

@testset "Shifted particle views cannot retain a stale coordinate bound" begin
    T = Float16
    for gathered in (false, true)
        # Earlier position writes become later velocity reads: 600 -> 2400 ->
        # 7280 -> 21840, exceeding the initial bound 9600. The last exact drift
        # is the overflow tie minus one minsubnormal and rounds to floatmax.
        backing = T[600, 600, 80, 0, -nextfloat(zero(T))]
        ps = ParticleSet{1,T}(
            (view(backing, 2:5),),
            (view(backing, 1:4), view(zeros(T, 4), 1:4), view(zeros(T, 4), 1:4)),
            ones(T, 4),
            UInt64.(1:4),
            zeros(UInt32, 4),
            zero(T),
            one(T),
        )
        fields = ntuple(_ -> zeros(T, 4), 3)
        if gathered
            push_gathered!(ps, fields, fields, T(3); xmid = (zeros(T, 4),))
        else
            push_uniform!(ps, map(first, fields), map(first, fields), T(3))
        end
        @test backing[2:4] == T[2400, 7280, 21840]
        @test backing[5] == floatmax(T)
    end
end

@testset "Coordinate endpoint classification reaches model drift owners" begin
    T, n = Float64, 17
    for (xx, vv, dt, threshold) in endpoint_rows(T), D = 1:3, strided in (false, true)
        function make_population()
            ps = population(T, n, strided, one(T), zero(T); D)
            ps.x[D][n], ps.v[D][n] = xx, vv
            return ps
        end
        half = endpoint_expected(T, xx, vv, dt / 2, threshold)
        @test isfinite(half)
        # The periodic midpoint owner records a native finite half-step;
        # the unwrapped full position retains the exact overflow decision.
        ps = make_population()
        midpoint = ntuple(_ -> zeros(T, n), D)
        L = ntuple(_ -> T(8), D)
        D == 1 ? H._drift_record_mid!(ps, midpoint[1], dt, L[1]) :
        H._drift_record_mid!(ps, midpoint, dt, L)
        check_range(ps.x[D][n], xx, vv, dt, threshold)
        @test isequal(midpoint[D][n], mod(half, L[D]))
        @test all(==(one(T)), ps.x[D][1:(n-1)])

        # The hybrid kernel publishes an unwrapped midpoint before its
        # boundary owner runs.
        ps = make_population()
        work = (
            Ep = ntuple(_ -> zeros(T, n), 3),
            Bp = ntuple(_ -> zeros(T, n), 3),
            xmid = ntuple(_ -> zeros(T, n), D),
        )
        @test !H._coordinate_batch_certified(ps, H._coordinate_batch_max(ps.x, T), dt, abs(vv))
        H._hybrid_kick_drift!(ps, work, zero(T), dt, dt, Val(true))
        check_range(ps.x[D][n], xx, vv, dt, threshold)
        @test isequal(work.xmid[D][n], half)
        @test ps.v[D][n] == vv

        # Electrostatics rejects true overflow and wraps a finite rescue.
        ps = make_population()
        grid = FourierGrid(ntuple(_ -> 4, D), L)
        electric = ntuple(_ -> zeros(T, n), 3)
        expected = endpoint_expected(T, xx, vv, dt, threshold)
        if isfinite(expected)
            H._espic_push!(ps, electric, grid, dt, true, dt)
            @test isequal(ps.x[D][n], mod(expected, L[D]))
            @test ps.v[D][n] == vv
        else
            @test_throws ArgumentError H._espic_push!(ps, electric, grid, dt, true, dt)
        end
    end
end

@testset "Zero-factor drift keeps exact range and native IEEE bits" begin
    T = Float64
    M = floatmax(T)
    coordinates = (zero(T), -zero(T), one(T), -T(0.75) * M, prevfloat(M), M, -M)
    factors = (-M, -nextfloat(zero(T)), one(T), M)
    for x in coordinates,
        z in (zero(T), -zero(T)),
        factor in factors,
        (v, dt) in ((z, factor), (factor, z))

        actual = H._particle_coordinate(x, v, dt)
        @test isfinite(actual)
        @test Q(actual) == Q(x)
        @test bitstring(actual) == bitstring(H._particle_coordinate_native(x, v, dt))
    end
    n = 17
    zeros3 = ntuple(_ -> zeros(T, n), 3)
    same_bits(a, y) = all(b -> bitstring(b) == bitstring(y), a)
    for x in (M, -T(0.75) * M), (v, dt) in ((zero(T), M), (M, zero(T)))
        fields = ntuple(_ -> zero(T), 3)
        ps = population(T, n, false, x, v)
        push_uniform!(ps, fields, fields, dt)
        @test same_bits(ps.x[1], x) && same_bits(ps.v[1], v)
        ps = population(T, n, false, x, v)
        midpoint = (zeros(T, n),)
        push_gathered!(ps, zeros3, zeros3, dt; xmid = midpoint)
        @test same_bits(ps.x[1], x) && same_bits(midpoint[1], x) && same_bits(ps.v[1], v)
    end
    for x in (zero(T), M, T(Inf), -T(Inf), T(NaN)),
        z in (zero(T), -zero(T)),
        factor in (T(Inf), -T(Inf), T(NaN)),
        (v, dt) in ((z, factor), (factor, z))

        @test bitstring(H._particle_coordinate(x, v, dt)) ==
              bitstring(H._particle_coordinate_native(x, v, dt))
    end
end
end
