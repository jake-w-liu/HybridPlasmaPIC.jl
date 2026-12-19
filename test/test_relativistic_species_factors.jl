module RelativisticSpeciesFactorTests
using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
using Random: Xoshiro
const H = HybridPlasmaPIC

# Independent axial E-only solution: momentum translates by q*duration*E/m.
# This does not invoke the package's Boris, priming or conversion owners.
function axial_reference(v::T, q, m, duration, electric, c) where {T}
    Q = Rational{BigInt}
    return setprecision(BigFloat, 512) do
        setrounding(BigFloat, RoundNearest) do
            V, C = BigFloat(v), BigFloat(c)
            impulse = BigFloat(Q(q) * Q(duration) * Q(electric) / Q(m))
            momentum = V / sqrt(1 - (V / C)^2) + impulse
            T(momentum / sqrt(1 + (momentum / C)^2))
        end
    end
end

function physical_bytes(es, species...)
    names = filter(!=(:transaction), fieldnames(typeof(es)))
    state = NamedTuple{names}(map(name -> getfield(es, name), names))
    io = IOBuffer()
    serialize(io, (state, species))
    return take!(io)
end

function transverse!(es, value)
    fill!(es isa EMPIC1D ? es.Ey : es.E[2], value)
    return nothing
end

field_values(es) = es isa EMPIC1D ? (es.Ex, es.Ey, es.Bz) : (es.E..., es.B...)

# Independent Cayley rotation, from the original Lorentz gap and coefficient.
# Agreement at two widths is a regression check, not a production certificate.
function normal_kick_reference(bits, ::Type{T}, v, E, B, ratio, dt, c) where {T}
    Q = Rational{BigInt}
    return setprecision(BigFloat, bits) do
        setrounding(BigFloat, RoundNearest) do
            gap = 1 - sum(x -> Q(x)^2, v) / Q(c)^2
            initial = BigFloat.(collect(v)) / sqrt(BigFloat(gap))
            h = BigFloat(Q(dt) * ratio / 2)
            electric = h * BigFloat.(collect(E))
            minus = initial + electric
            C2 = BigFloat(c)^2
            t = h * BigFloat.(collect(B)) / sqrt(1 + dot(minus, minus) / C2)
            t2 = dot(t, t)
            momentum =
                ((1 - t2) * minus + 2dot(t, minus) * t + 2cross(minus, t)) / (1 + t2) + electric
            gamma = sqrt(1 + dot(momentum, momentum) / C2)
            values = Tuple(momentum / gamma)
            scale = max(norm(collect(values)), max(norm(initial), norm(electric)) / gamma)
            binade = max(exponent(scale), exponent(floatmin(T)))
            budget = BigFloat(2)^(binade - precision(T) + 3)
            return (; values, budget)
        end
    end
end

normal_kick_ok(actual, reference) =
    all(1:3) do i
        isfinite(actual[i]) && abs(BigFloat(actual[i]) - reference.values[i]) <= reference.budget
    end

# The first-order certificate must admit only kicks inside the contract, and nearly
# all of them unless the kick almost stops a fast particle.
@testset "First-order relativistic certificate in $T" for T in (Float32, Float64)
    rng = Xoshiro(20261221)
    Q = Rational{BigInt}
    c = T(3)
    admitted = accurate = 0
    for speed in (0.05, 0.5, 0.99, 0.9999), angle in (1e-2, 0.5), stop in (false, true), _ = 1:15
        q, m, dt = T(0.1 + 9rand(rng)), T(0.1 + 9rand(rng)), T(0.01 + rand(rng))
        factor = H._BorisSpeciesFactors(q, m, q / m)
        half = Float64(factor.qm) * Float64(dt) / 2
        direction = normalize(randn(rng, 3))
        v = Tuple(T.(Float64(c) * speed .* direction))
        momentum = Float64(c) * speed / sqrt(1 - speed^2) .* direction
        kick = stop ? -momentum .+ 0.1 .* randn(rng, 3) : 0.1speed .* randn(rng, 3)
        E = Tuple(T.(kick ./ half))
        B = ntuple(_ -> T(angle * (2rand(rng) - 1) / half), 3)
        raw, _, _, _, _, ginit =
            H._boris_rel_parts(v..., E..., B..., factor.qm, dt, c, Val(true), Val(true))
        reference = normal_kick_reference(512, T, v, E, B, Q(q) / Q(m), dt, c)
        within = normal_kick_ok(raw, reference)
        admits = H._boris_rel_first_order_accurate(ginit, v, E, B, factor, dt, c)
        @test within || !admits
        within && @test isequal(H._boris_rel(v..., E..., B..., factor, dt, c), raw)
        admitted += admits & !stop
        accurate += within & !stop
    end
    @test admitted >= 0.95accurate
    @test accurate >= 110
end

@testset "Relativistic normal accuracy retains native bits or repairs the full kick" begin
    # Corrected GitHub observation: Float16 rows 3/4 and Float32 row 3 violate
    # four ulps for both coefficient meanings; the Float32 batch also admitted.
    rows = (
        (
            0x3af5,
            0x38c1,
            (0xbefd, 0x3fa6, 0x3ab6),
            (0xb8e1, 0x3e23, 0x3ebb),
            (0xbaf9, 0x3ec5, 0xbff8),
        ),
        (
            0x3f8f,
            0x3ddb,
            (0xbd53, 0x3c71, 0xbeea),
            (0xbcad, 0x3f01, 0xbc14),
            (0x3e7c, 0x3d3e, 0x3fcf),
        ),
    )
    Q = Rational{BigInt}
    for T in (Float16, Float32, Float64), (index, row) in enumerate(rows)
        cv(x) = T(reinterpret(Float16, x))
        q, m = cv(row[1]), cv(row[2])
        v, E, B = cv.(row[3]) ./ T(4), cv.(row[4]) ./ T(4), cv.(row[5])
        dt, c = T(2), T(128)
        for factor in (H._BorisSpeciesFactors(q, m, q / m), q / m)
            ratio = factor isa Number ? Q(factor) : Q(q) / Q(m)
            low = normal_kick_reference(512, T, v, E, B, ratio, dt, c)
            high = normal_kick_reference(1024, T, v, E, B, ratio, dt, c)
            @test T.(low.values) == T.(high.values) && low.budget == high.budget
            raw, parts, u, c2, gap, ginit =
                H._boris_rel_parts(v..., E..., B..., q / m, dt, c, Val(true), Val(true))
            @test H._boris_rel_in_range(raw, parts, u, q / m, dt, c2, gap)
            if T === Float16 || (T === Float32 && index == 1)
                @test !normal_kick_ok(raw, high)
                @test !H._boris_rel_accuracy_native(raw, ginit, v, E, B, factor, dt, c)
            end
            actual = H._boris_rel(v..., E..., B..., factor, dt, c)
            @test normal_kick_ok(actual, low) && normal_kick_ok(actual, high)
            normal_kick_ok(raw, high) && @test isequal(actual, raw)
            repaired, accepted = H._boris_rel_dd_attempt(raw, v, E, B, factor, dt, c)
            @test accepted && normal_kick_ok(repaired, high)
            scales = H._boris_batch_scales(map(x -> T[x], v), E, B, (q / m) * dt / 2, 1:1)
            admitted = H._boris_rel_batch_admission((q / m) * dt / 2, factor, dt, c, scales...)
            admitted &&
                @test normal_kick_ok(H._boris_rel_native(v..., E..., B..., factor, dt, c), high)
            !normal_kick_ok(raw, high) && @test !admitted
        end
        # Exercise both actual model callers; EMPIC1D consumes its planar
        # polarization, whereas general EMPIC consumes all original fields.
        if T !== Float16
            for State in (EMPIC1D, EMPIC)
                fields_E = State === EMPIC1D ? (E[1], E[2], zero(T)) : E
                fields_B = State === EMPIC1D ? (zero(T), zero(T), B[3]) : B
                reference =
                    normal_kick_reference(1024, T, v, fields_E, fields_B, Q(q) / Q(m), dt, c)
                ps = ParticleSet{1,T}(2; q, m)
                ps.x[1] .= zero(T)
                for i = 1:3
                    ps.v[i] .= v[i]
                end
                ep, bp = map(x -> fill(x, 2), fields_E), map(x -> fill(x, 2), fields_B)
                es = State(FourierGrid((4,), (T(4),)), 2; relativistic = true, c)
                if State === EMPIC1D
                    H._push_velocities!(es, ps, ep[1], ep[2], bp[3], dt)
                else
                    H._push_velocities!(es, ps, ep, bp, dt)
                end
                @test all(p -> normal_kick_ok(ntuple(i -> ps.v[i][p], 3), reference), 1:2)
                @test all(i -> all(==(fields_E[i]), ep[i]) && all(==(fields_B[i]), bp[i]), 1:3)
            end
        end
    end
end

# From here on, Float32 is kept where its extreme quotients/scales take a
# different range-repair route from Float64; other tests use Float64 alone.
@testset "Relativistic ordinary nonzero batches retain certified native results" begin
    T = Float64
    z, dt, c = zero(T), T(0.125), T(8)
    v, fields = (T(0.3), z, z), (z, z, z)
    h = dt / 2
    scales = H._boris_batch_scales(map(x -> T[x], v), fields, fields, h, 1:1)
    @test H._boris_rel_batch_admission(h, one(T), dt, c, scales...)
    native = H._boris_rel_native(v..., fields..., fields..., one(T), dt, c)
    reference = normal_kick_reference(1024, T, v, fields, fields, Rational{BigInt}(1), dt, c)
    @test normal_kick_ok(native, reference)
    @test isequal(H._boris_rel(v..., fields..., fields..., one(T), dt, c), native)
end

@testset "Relativistic zero native scale has its own quantum budget" begin
    for T in (Float32, Float64)
        z, c = zero(T), one(T)
        dt, electric = 2floatmin(T), ldexp(one(T), -precision(T))
        h = dt / 2
        v, E, B = (z, z, z), (electric, z, z), (z, z, z)
        scales = H._boris_batch_scales(map(x -> T[x], v), E, B, h, 1:1)
        @test isinf(scales[4]) && iszero(h * electric)
        @test H._boris_rel_batch_admission(h, one(T), dt, c, scales...)
        reference = normal_kick_reference(1024, T, v, E, B, Rational{BigInt}(1), dt, c)
        @test normal_kick_ok(H._boris_rel_native(v..., E..., B..., one(T), dt, c), reference)
        # Add a nonzero-scale row: it cannot donate its larger budget to row 1.
        velocities = (T[0, 0.25], T[0, 0], T[0, 0])
        ep = (T[electric, 0], T[0, 0], T[0, 0])
        bp = ntuple(_ -> zeros(T, 2), 3)
        scales = H._boris_batch_scales(velocities, ep, bp, h, 1:2)
        admitted = H._boris_rel_batch_admission(h, one(T), dt, c, scales...)
        for p = 1:2
            vp, ee = ntuple(i -> velocities[i][p], 3), ntuple(i -> ep[i][p], 3)
            actual =
                admitted ? H._boris_rel_native(vp..., ee..., B..., one(T), dt, c) :
                H._boris_rel(vp..., ee..., B..., one(T), dt, c)
            exact = normal_kick_reference(1024, T, vp, ee, B, Rational{BigInt}(1), dt, c)
            @test normal_kick_ok(actual, exact)
        end
    end
end

@testset "Relativistic stages retain original species factors" begin
    for (T, mass_power, field_power) in ((Float32, 80, 60), (Float64, 600, 400))
        z, c = zero(T), one(T)
        zero3 = (z, z, z)
        # Overflowed quotient, underflowed quotient and a subnormal quotient.
        cases = (
            (one(T), nextfloat(z), 2floatmin(T), ldexp(one(T), -precision(T) - 8)),
            (
                nextfloat(z),
                ldexp(one(T), mass_power),
                ldexp(one(T), field_power),
                ldexp(one(T), field_power),
            ),
            (one(T), floatmax(T), one(T), T(0.125)),
        )
        for (q, m, dt, electric) in cases
            factor = H._validated_boris_factor(ParticleSet{1,T}(1; q, m))
            E = (z, electric, z)
            expected = axial_reference(z, q, m, dt, electric, c)
            @test expected != z
            @test H._boris_rel(zero3..., E..., zero3..., factor, dt, c) == (z, expected, z)
            ep, bp = map(x -> T[x], E), map(x -> T[x], zero3)
            primed = (z, axial_reference(z, q, m, -dt / 2, electric, c), z)
            v = ntuple(_ -> T[0], 3)
            H._prime_empic1d!(v, ep[1], ep[2], bp[3], factor, dt / 2, 1, true, c)
            @test map(only, v) == primed
            v = ntuple(_ -> T[0], 3)
            H._prime_leapfrog!(v, ep, bp, factor, dt / 2, 1, true, c)
            @test map(only, v) == primed
        end
        # A non-exact normal ratio cannot be a DD scalar-coefficient proof.
        ps = ParticleSet{1,T}(1; q = one(T), m = T(3))
        factor = H._validated_boris_factor(ps)
        E = (z, T(0.125), z)
        @test !H._rel_prime_exact_coefficient(factor)
        expected = axial_reference(z, ps.q, ps.m, -T(0.5), E[2], c)
        @test H._rel_prime_repair(zero3, zero3, E, zero3, factor, T(0.5), c) == (z, expected, z)
        ordinary = H._BorisSpeciesFactors(one(T), one(T), one(T))
        @test H._boris_rel(zero3..., E..., zero3..., ordinary, T(0.125), c) ==
              H._boris_rel(zero3..., E..., zero3..., one(T), T(0.125), c)
        neutral = H._BorisSpeciesFactors(z, nextfloat(z), z)
        @test H._boris_rel(zero3..., E..., zero3..., neutral, one(T), c) == zero3
        # Explicit qm is still the supplied scalar, including IEEE propagation.
        @test all(isnan, H._boris_rel(zero3..., E..., zero3..., T(Inf), one(T), c))
    end
end

@testset "Relativistic EMPIC light-ion phase, restart and rollback" begin
    for T in (Float32, Float64), State in (EMPIC1D, EMPIC)
        mass, dt, c = nextfloat(zero(T)), 2floatmin(T), one(T)
        electric = ldexp(one(T), -precision(T) - 8)
        options = (; mobile = true, mi = mass, relativistic = true, c)
        model(n) = State(FourierGrid((4,), (T(4),)), n; options...)
        es = model(4)
        electrons = ParticleSet{1,T}(4; q = -one(T))
        ions = ParticleSet{1,T}(4; m = mass)
        electrons.x[1] .= T.(0:3)
        ions.x[1] .= electrons.x[1]
        init_empic!(es, electrons, ions)
        primed = axial_reference(zero(T), one(T), mass, -dt / 2, electric, c)
        expected = axial_reference(primed, one(T), mass, dt, electric, c)
        transverse!(es, one(T))
        before = physical_bytes(es, electrons, ions)
        @test_throws ArgumentError step_empic!(es, electrons, ions, dt)
        @test physical_bytes(es, electrons, ions) == before
        transverse!(es, electric)
        @test step_empic!(es, electrons, ions, dt) === es
        @test all(==(expected), ions.v[2])
        @test es.step[] == 1 && es.time[] == dt

        mktempdir() do directory
            path = joinpath(directory, "light-ion.bin")
            save_checkpoint(path, es, electrons, ions)
            fresh = model(0)
            fresh_e = ParticleSet{1,T}(0; q = -one(T))
            fresh_i = ParticleSet{1,T}(0; m = mass)
            load_checkpoint!(fresh, fresh_e, fresh_i, path)
            @test fresh.transaction === nothing
            @test fresh_i.q == one(T) && fresh_i.m == mass
            es.n_sub = fresh.n_sub = 2
            kick_dt = dt / 2 + (2dt) / 2
            @test all(==(electric), field_values(es)[2])
            next_velocity = axial_reference(expected, one(T), mass, kick_dt, electric, c)
            step_empic!(es, electrons, ions, 2dt)
            step_empic!(fresh, fresh_e, fresh_i, 2dt)
            @test all(==(next_velocity), ions.v[2])
            for (loaded, original) in ((fresh_e, electrons), (fresh_i, ions))
                @test all(
                    name -> getfield(loaded, name) == getfield(original, name),
                    fieldnames(typeof(original)),
                )
            end
            @test field_values(fresh) == field_values(es)
            @test (fresh.time[], fresh.step[], fresh.last_dt[], fresh.last_sub_dt[]) ==
                  (es.time[], es.step[], es.last_dt[], es.last_sub_dt[])
        end
        # The original-factor result may round to c; retain C1 rejection/undo.
        transverse!(es, one(T))
        before = physical_bytes(es, electrons, ions)
        @test_throws ArgumentError step_empic!(es, electrons, ions, 2dt)
        @test physical_bytes(es, electrons, ions) == before
    end
end

@testset "Relativistic kicks preserve repeated-storage sequential reads" begin
    T = Float64
    for State in (EMPIC1D, EMPIC)
        count, dt, c = 3, T(0.125), one(T)
        electric = ldexp(one(T), cld(precision(T), 2) - 3)
        v = ntuple(_ -> view(T[0], ones(Int, count)), 3)
        ps = ParticleSet{1,T}(
            (zeros(T, count),),
            v,
            ones(T, count),
            UInt64.(1:count),
            zeros(UInt32, count),
            one(T),
            one(T),
        )
        E, B = (zero(T), electric, zero(T)), ntuple(_ -> zero(T), 3)
        Ep, Bp = map(x -> fill(x, count), E), map(x -> fill(x, count), B)
        h = dt / 2
        scales = H._boris_batch_scales(v, Ep, Bp, h, 1:count)
        @test H._boris_rel_batch_certificate(h, one(T), dt, c, scales...)
        @test !H._euler_batch_storage_safe(v, v, Ep, Bp)
        expected = ntuple(_ -> zero(T), 3)
        for _ = 1:count
            expected = H._boris_rel(expected..., E..., B..., one(T), dt, c)
        end
        es = State(FourierGrid((4,), (T(4),)), count; relativistic = true, c)
        if State === EMPIC1D
            H._push_velocities!(es, ps, Ep[1], Ep[2], Bp[3], dt)
        else
            H._push_velocities!(es, ps, Ep, Bp, dt)
        end
        @test map(first, v) == expected
    end
end
end
