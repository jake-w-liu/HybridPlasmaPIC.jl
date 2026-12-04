using HybridPlasmaPIC, Test

# Input validation is precision-specific (range and sign checks before narrowing to T) but
# independent of the spatial dimension, so D = 1 is used.
@testset "Radiation input conversion validates before mutation" begin
    for T in (Float16, Float32, Float64)
        ps = ParticleSet{1,T}(2)
        fill!(ps.x[1], T(0.25))
        ps.v[1] .= T(0.5)
        before = deepcopy(ps)
        Z = (zero(T), zero(T), zero(T))
        wide = BigFloat(floatmax(T)) * 2
        # Fields are validated before the K = 0 or dt = 0 no-op.
        for bad in (NaN, Inf, -Inf, wide), component = 1:3, field in (:E, :B)
            values = ntuple(i -> i == component ? bad : zero(bad), 3)
            E, B = field === :E ? (values, Z) : (Z, values)
            for (K, dt) in ((one(T), one(T)), (zero(T), one(T)), (one(T), zero(T)))
                @test_throws ArgumentError apply_radiation_reaction!(ps, E, B, dt; K)
                @test ps.v == before.v
            end
        end
        # Check source signs before narrowing: a negative subnormal source may
        # otherwise become signed zero in the destination precision.
        negative_tiny = -BigFloat(nextfloat(zero(T))) / 2
        for bad in (NaN, Inf, -Inf, wide, -one(T), negative_tiny)
            @test_throws ArgumentError apply_radiation_reaction!(ps, Z, Z, one(T); K = bad)
            @test ps.v == before.v
            @test_throws ArgumentError apply_radiation_reaction!(ps, Z, Z, bad; K = one(T))
            @test ps.v == before.v
        end
        for (K, dt) in ((zero(T), one(T)), (one(T), zero(T)))
            @test apply_radiation_reaction!(ps, Z, Z, dt; K) === ps
            @test ps.v == before.v
            # The established no-op contract does not inspect particle velocities.
            ps.v[1][end] = T(NaN)
            @test apply_radiation_reaction!(ps, Z, Z, dt; K) === ps
            @test isnan(ps.v[1][end])
            ps.v[1][end] = before.v[1][end]
        end
        # Wider finite inputs use the same validated conversion as the pusher.
        ordinary, wide_inputs = deepcopy(ps), deepcopy(ps)
        E, B, dt, K = (T(0.3), T(0.2), T(-0.1)), (T(0.1), T(-0.2), T(0.4)), T(0.125), T(0.25)
        apply_radiation_reaction!(ordinary, E, B, dt; K)
        Ew, Bw = BigFloat.(E), BigFloat.(B)
        apply_radiation_reaction!(wide_inputs, Ew, Bw, BigFloat(dt); K = BigFloat(K))
        @test wide_inputs.v == ordinary.v
        @test all(isfinite, Iterators.flatten(wide_inputs.v))
        @test (ps.x, ps.weight, ps.id, ps.tag) == (before.x, before.weight, before.id, before.tag)
    end
end
