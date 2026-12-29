using Random, Test, Serialization
let defs = first(split(read(joinpath(@__DIR__, "paired.jl"), String), "@testset"))
    include_string(Main, defs)
end
Q = Rational{BigInt}

# Compare distances using exact integers and powers of two. Include a
# width spanning most of the exponent range, a midpoint and its neighbours,
# and both ordinary and wrapped axis intervals.
function oracle(T, U)
    rng = Xoshiro(0x195)
    samples = 0
    wrong_floor = wrong_rounded = wrong_wrap = 0
    function one_interval(a, x, b)
        expected = 2Q(x) <= Q(a) + Q(b)
        got = H._tah_material_cic_axis(T[a, b], x, b, false, Val(:nearest))
        wrap = H._tah_material_cic_axis(T[zero(T), a], x, b, true, Val(:nearest))
        @test got == (expected ? 1 : 2)
        @test wrap == (expected ? 2 : 1)
        samples += 1
        wrong_floor += got != 1
        wrong_rounded += (x - a <= b - x) != expected
        wrong_wrap += wrap == 1
    end
    for i = 1:6000
        a, x, b =
            sort(T[reinterpret(T, rand(rng, zero(U):reinterpret(U, floatmax(T)))) for _ = 1:3])
        a < x < b || continue
        one_interval(a, x, b)
        mid = T((Q(a) + Q(b)) / 2)
        for p in (prevfloat(mid), mid, nextfloat(mid))
            a <= p < b && one_interval(a, p, b)
        end
    end
    span = ldexp(one(T), T == Float32 ? 100 : 1000)
    for scale in (one(T), span, inv(span))
        x, hi = scale / 2, prevfloat(scale)
        gap = scale - hi
        for lo in (prevfloat(gap), gap, nextfloat(gap))
            lo > 0 && one_interval(lo, x, hi)
        end
    end
    step = nextfloat(zero(T))
    for x in (step, 2step, 3step)
        one_interval(zero(T), x, 4step)
    end
    @test wrong_floor > 0 && wrong_rounded > 0 && wrong_wrap > 0
    @show T samples wrong_floor wrong_rounded wrong_wrap
    flush(stdout)
end

function both_damage(st)
    expected = H._checkpoint_state(st)
    for (writer, reader) in ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
        path = joinpath(@__DIR__, "checks.$(writer)")
        writer(path, st)
        intact = read(path)
        one, two = st.ion_rf_phase, st._committed_ion_rf_phase
        n, ti, te = only(one.moments)
        one.moments[1] = (n, 2ti, te)
        @test_throws "differs from the accepted receipt" writer(path, st)
        @test read(path) == intact
        two.moments[1] = (n, 2ti, te)
        @test_throws "mapped power differs from trace replay" writer(path, st)
        @test read(path) == intact
        one.moments[1] = two.moments[1] = (n, ti, 2te)
        @test_throws "disagree on opening electron pressure" writer(path, st)
        @test read(path) == intact
        one.moments[1] = two.moments[1] = (n, ti, te)
        before1, before2 = one.receiver.before[1], two.receiver.before[1]
        v = before1[1]
        before1[1] = before2[1] = v + 1
        @test_throws "endpoint velocities or work differ from replay" writer(path, st)
        @test read(path) == intact
        before1[1] = before2[1] = v
        @test agrees(H._checkpoint_state(st), expected)
        @test reader(st, path) === st
        @test agrees(H._checkpoint_state(st), expected)
    end
    corrupt = deepcopy(expected)
    n, ti, te = only(corrupt.ion_rf_phase.moments)
    corrupt.ion_rf_phase.moments[1] = (n, 2ti, te)
    path = joinpath(@__DIR__, "corrupt.raw")
    serialize(path, corrupt)
    @test_throws "mapped power differs from trace replay" load_checkpoint!(st, path)
    @test agrees(H._checkpoint_state(st), expected)
    flush(stdout)
end

function fresh(profile, cells)
    expected = deserialize(joinpath(@__DIR__, "A1-$profile.raw"))
    after = deserialize(joinpath(@__DIR__, "A1-$profile.end"))
    for name in ("A1", "B2"), (ext, reader) in (("raw", load_checkpoint!), ("arc", load_archive!))
        st = receiver(profile, cells)
        @test reader(st, joinpath(@__DIR__, "$name-$profile.$ext")) === st
        @test agrees(H._checkpoint_state(st), expected)
        power(st)
        if profile == "both" && name == "A1" && ext == "raw"
            both_damage(st)
        end
        advance!(st, 2)
        power(st)
        @test agrees(H._checkpoint_state(st), after)
        println("ok ", profile, " ", name, " ", ext)
        flush(stdout)
    end
end
@testset "A195 exact node choices" begin
    oracle(Float32, UInt32)
    oracle(Float64, UInt64)
end
@testset "A195 fresh records and refusal" begin
    fresh("both", 8)
    fresh("ion8", 8)
    fresh("small", 2)
    fresh("ion16", 16)
end
