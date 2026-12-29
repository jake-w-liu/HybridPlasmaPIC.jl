@assert VERSION >= v"1.13" && Threads.nthreads() == 1
using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd())
function guard(T, n, level, direction)
    ps = ParticleSet{1,T}[]
    g = FourierGrid((n,), (T(n),))
    build() = ImplicitEMPICStepper(g, CIC(), ps)
    s = build()
    init!(s, ps)
    fill!(s.fields.E[1], level)
    s.fields.E[1][1] = nextfloat(level, 3direction)
    goal = copy(s.fields.E[1])
    mktempdir() do dir
        path = joinpath(dir, "st.chk")
        save_checkpoint(path, s, ps)
        previous = read(path)
        data = deserialize(path)
        data.fields.E[1][1] = nextfloat(level, 5direction)
        bad = joinpath(dir, "bad.chk")
        serialize(bad, data)
        @test_throws H._ImplicitEMTrialError load_checkpoint!(s, ps, bad)
        @test s.fields.E[1] == goal && s.time[] == 0 && s.step[] == 0 && !s.busy
        s.fields.E[1][1] = data.fields.E[1][1]
        @test_throws H._ImplicitEMTrialError save_checkpoint(path, s, ps)
        @test read(path) == previous
        load_checkpoint!(s, ps, path)
        @test s.fields.E[1] == goal
        run = joinpath(dir, "series.run")
        archive_run(run, s, ps; rng_seed = 42)
        other = build()
        load_archive!(other, ps, run)
        @test other.fields.E[1] == goal && !other.busy && other.initialized[]
    end
end
@testset "Restart admission and rollback" begin
    for (T, n, level, sh) in
        ((Float32, 7, 111, -1), (Float64, 7, 96, 1), (Float32, 17, 66, -1), (Float64, 17, 69, 1))
        guard(T, n, T(level), sh)
    end
end
@testset "Exact and untouched offset branches" begin
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        for x in T[
                0,
                tiny,
                17tiny,
                floatmin(T),
                eps(T),
                one(T),
                2,
                floatmax(T)/2,
                prevfloat(floatmax(T)),
            ],
            sign in (-1, 1),
            count in (1, 2, 8)

            y = copysign(x, sign)
            a = T[y, prevfloat(y), nextfloat(y)]
            if !all(isfinite, a)
                continue
            end
            count == 2 && fill!(a, y)
            count == 8 && (a[1] = -y)
            old = copy(a)
            b = zero(a)
            p = H._implicit_em_divergence_input!(b, a, extrema(a)...)
            @test isequal(a, old)
            if p === b
                @test Rational{BigInt}.(a) .- Rational{BigInt}(maximum(a)) == Rational{BigInt}.(p)
            else
                @test p === a && all(iszero, b)
            end
        end
    end
end
function checkall(T, n, axis, level)
    ps = ParticleSet{length(n),T}[]
    model = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ps)
    f = model.work.endpoint
    for (arr, count) in ((f.E, 3), (f.B, -5), (f.J, 7))
        for I in CartesianIndices(n)
            arr[axis][I] = I[axis] == 1 ? nextfloat(level, count) : level
        end
    end
    h = T(1 / 8)
    c, g, m = H._implicit_em_field_defects!(model, f, h)
    n0 = n[axis]
    unit = eps(abs(level)) * pi / (n0 * sinpi(1 / n0))
    for (expected, value) in ((unit * 7 * h, c), (unit * 5, m), (unit * 3, g))
        @test Float64(value) ≈ expected rtol = 32eps(T)
    end
end
@testset "E, B, J independently shifted on all axes" begin
    for T in (Float32, Float64),
        n in ((7,), (7, 11), (7, 11, 13)),
        axis = 1:length(n),
        level in (-111, 95)

        checkall(T, n, axis, T(level))
    end
end
