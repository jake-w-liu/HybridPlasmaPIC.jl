using HybridPlasmaPIC, Test, Random, Serialization

# The validation is generic in the float type. This Float64 tuple is strictly
# superluminal by an exact rational comparison, although the original
# divided/squared/summed Float calculation is below one.
const _RELATIVISTIC_BOUNDARY_WITNESS = (-0.474852586251129, 0.8763033506698198, -0.0812862776577999)

_relativistic_exact_norm(v) = sum(abs2, Rational{BigInt}.(v))
function _relativistic_test_bytes(value)
    io = IOBuffer()
    serialize(io, value)
    return take!(io)
end
_relativistic_check(ps, c) = HybridPlasmaPIC._require_subluminal_velocities(ps, c, "test")

@testset "Relativistic validation resolves the stored light-speed boundary" begin
    v = _RELATIVISTIC_BOUNDARY_WITNESS
    @test _relativistic_exact_norm(v) > 1
    @test sum(abs2, v) < 1
    half_range = exponent(floatmax(Float64)) ÷ 2
    for e in (-half_range, 0, half_range), order in ((1, 2, 3), (3, 1, 2)), mask in (0, 5)
        c = ldexp(1.0, e)
        u = ntuple(d -> ldexp(v[order[d]], e) * (iszero(mask & (1 << (d - 1))) ? 1 : -1), 3)
        ps = ParticleSet{1,Float64}(2)
        fill!(ps.x[1], 0.2)
        for d = 1:3
            ps.v[d][2] = u[d]
        end
        @test _relativistic_exact_norm(u) > Rational{BigInt}(c)^2
        before = _relativistic_test_bytes(ps)
        @test_throws ArgumentError _relativistic_check(ps, c)
        @test _relativistic_test_bytes(ps) == before

        # Moving the largest component one stored ULP toward zero yields a
        # neighboring physical state. Preserve every one the old guard accepts.
        largest = argmax(abs.(u))
        uvalid = Base.setindex(u, copysign(prevfloat(abs(u[largest])), u[largest]), largest)
        @test _relativistic_exact_norm(uvalid) < Rational{BigInt}(c)^2
        for d = 1:3
            ps.v[d][2] = uvalid[d]
        end
        ratios = uvalid ./ c
        if ratios[1]^2 + ratios[2]^2 + ratios[3]^2 < 1
            @test isnothing(_relativistic_check(ps, c))
        else
            @test_throws ArgumentError _relativistic_check(ps, c)
        end
    end

    rng = Xoshiro(927)
    ps = ParticleSet{1,Float64}(1)
    for _ = 1:200
        direction = randn(rng, 3)
        direction ./= sqrt(sum(abs2, direction))
        u = direction .* (1 + rand(rng, -10:10) * eps())
        for d = 1:3
            ps.v[d][1] = u[d]
        end
        if u[1]^2 + u[2]^2 + u[3]^2 < 1 && _relativistic_exact_norm(u) < 1
            @test isnothing(_relativistic_check(ps, 1.0))
        else
            @test_throws ArgumentError _relativistic_check(ps, 1.0)
        end
    end
end

@testset "Relativistic validation retains bits lost by division" begin
    c = 0.7619480428727838
    u = _RELATIVISTIC_BOUNDARY_WITNESS .* c
    @test _relativistic_exact_norm(u) > Rational{BigInt}(c)^2
    @test _relativistic_exact_norm(u ./ c) < 1
    ps = ParticleSet{1,Float64}(1)
    for d = 1:3
        ps.v[d][1] = u[d]
    end
    @test_throws ArgumentError _relativistic_check(ps, c)
end

@testset "Relativistic validation preserves BigFloat settings and stored bits" begin
    stored = setprecision(BigFloat, 256) do
        BigFloat.(_RELATIVISTIC_BOUNDARY_WITNESS)
    end
    for bits in (11, 53, 128), mode in (RoundNearest, RoundDown, RoundUp, RoundToZero)
        setprecision(BigFloat, bits) do
            setrounding(BigFloat, mode) do
                ps = ParticleSet{1,BigFloat}(1)
                for d = 1:3
                    ps.v[d][1] = stored[d]
                end
                @test_throws ArgumentError _relativistic_check(ps, one(BigFloat))
                @test precision(BigFloat) == bits
                @test rounding(BigFloat) == mode
                @test all(precision(ps.v[d][1]) == 256 for d = 1:3)
                ps.v[1][1] = BigFloat(0.5)
                ps.v[2][1] = ps.v[3][1] = zero(BigFloat)
                @test isnothing(_relativistic_check(ps, one(BigFloat)))
            end
        end
    end
end

@testset "Radiation rejects superluminal stored velocities before cooling" begin
    ps = ParticleSet{1,Float64}(2)
    fill!(ps.x[1], 0.2)
    ps.v[1][1] = 0.25
    for d = 1:3
        ps.v[d][2] = _RELATIVISTIC_BOUNDARY_WITNESS[d]
    end
    before = _relativistic_test_bytes(ps)
    z = (0.0, 0.0, 0.0)
    for E in ((0.0, 1.0, 0.0), z)
        @test_throws ArgumentError apply_radiation_reaction!(ps, E, z, 0.1; K = 1.0)
        @test _relativistic_test_bytes(ps) == before
    end
end

@testset "Relativistic PIC and checkpoint boundary rejection is transactional" begin
    T, raw = Float64, _RELATIVISTIC_BOUNDARY_WITNESS
    g = FourierGrid((4,), (T(2pi),))
    for State in (EMPIC1D, EMPIC), mobile in (false, true)
        s = State(g, 2; relativistic = true, c = one(T), mobile, mi = T(16))
        electrons = ParticleSet{1,T}(2; q = -one(T))
        ions = mobile ? ParticleSet{1,T}(2; m = T(16)) : nothing
        fill!(electrons.x[1], T(0.2))
        mobile && fill!(ions.x[1], T(0.2))
        init_empic!(s, electrons, ions)
        mktempdir() do dir
            path = joinpath(dir, "valid.bin")
            save_checkpoint(path, s, electrons, ions)
            saved = read(path)
            for species in (mobile ? (:electrons, :ions) : (:electrons,))
                ps = species === :electrons ? electrons : ions
                for d = 1:3
                    ps.v[d][2] = T(raw[d])
                end
                before = _relativistic_test_bytes((s, electrons, ions))
                @test_throws ArgumentError step_empic!(s, electrons, ions, T(0.001))
                @test _relativistic_test_bytes((s, electrons, ions)) == before
                @test_throws ArgumentError save_checkpoint(path, s, electrons, ions)
                @test read(path) == saved
                @test _relativistic_test_bytes((s, electrons, ions)) == before
                foreach(v -> fill!(v, zero(T)), ps.v)

                payload = deserialize(IOBuffer(saved))
                for d = 1:3
                    getproperty(payload, species).v[d][2] = T(raw[d])
                end
                bad_path = joinpath(dir, "superluminal.bin")
                serialize(bad_path, payload)
                before = _relativistic_test_bytes((s, electrons, ions))
                @test_throws ArgumentError load_checkpoint!(s, electrons, ions, bad_path)
                @test _relativistic_test_bytes((s, electrons, ions)) == before
            end
            @test load_checkpoint!(s, electrons, ions, path) === s
        end
    end
end
