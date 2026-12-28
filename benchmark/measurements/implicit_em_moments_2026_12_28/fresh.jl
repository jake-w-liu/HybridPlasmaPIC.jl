using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
println("Threads ", Threads.nthreads(), " BLAS ", BLAS.get_num_threads(), " Julia ", VERSION)
function cold(copies)
    s = [ParticleSet{1,Float64}(5copies; q, m = 1) for q in (-1, 1)]
    for p in s
        p.weight .= 1 / copies
        p.x[1] .= mod.(0:5copies-1, 5) .+ 0.25
    end
    st = ImplicitEMPICStepper(
        FourierGrid((5,), (5.0,)),
        CIC(),
        s;
        component_forcing = true,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = 1e-11,
    )
    fill!(st.fields.E[2], 1 / 8)
    init!(st, s)
    return st, s
end
function plasma(copies, N)
    w = sqrt(2)
    amp = 1 / 8
    st, s = cold(copies)
    d0 = implicit_em_diagnostics(st)
    for j = 1:N
        step!(st, s, 1 / N)
        d = implicit_em_diagnostics(st)
        r = d.last_report
        angle = j * 2atan(w / (2N))
        @test maximum(abs.(st.fields.E[2] .- amp * cos(angle))) <= 1e-9
        @test maximum(maximum(abs.(p.v[2] .- p.q * amp * sin(angle) / w)) for p in s) <= 1e-9
        @test abs(d.total - d0.total) <= 1e-9 && d.gauss <= 256eps()
        @test r.energy_change == r.delta_kinetic + r.delta_field == sum(r.defects)
        @test maximum(abs, d.momentum) <= 1e-9
        @test r.continuity == r.magnetic_divergence == 0
    end
    maximum(abs.(st.fields.E[2] .- amp * cos(w)))
end
function check(st, s)
    H._implicit_em_check_opening_moments(
        st.last_report,
        H._implicit_em_particle_moments(s, st.work.mobile),
    )
end
function cost(copies)
    st, s = cold(copies)
    step!(st, s, 0.125)
    check(st, s)
    trials = [@timed check(st, s) for _ = 1:11]
    steps = [@timed step!(st, s, 0.125) for _ = 1:5]
    println(
        "markers ",
        10copies,
        " median exact check us / bytes ",
        sort([t.time for t in trials])[6] * 1e6,
        " / ",
        sort([t.bytes for t in trials])[6],
        " median step us / bytes ",
        sort([t.time for t in steps])[3] * 1e6,
        " / ",
        sort([t.bytes for t in steps])[3],
    )
    flush(stdout)
end
function exact_image(x, v, h, L)
    Q = Rational{BigInt}
    map((2, 1)) do j
        q = mod(Q(x) + Q(v) * Q(h) / j, Q(L))
        y = typeof(x)(BigFloat(q; precision = 4608))
        y == L ? zero(x) : y
    end
end
function phase(T)
    rng = Xoshiro(701)
    minexp, maxexp = exponent(floatmin(T)), exponent(floatmax(T))
    rnd() = ldexp(1 + rand(rng, T), rand(rng, minexp+1:maxexp-1))
    for _ = 1:2000
        L = rnd()
        x = min(rand(rng, T) * L, prevfloat(L))
        v = rand(rng, Bool) ? rnd() : -rnd()
        h = rnd()
        @test H._implicit_em_reduced_orbit(x, v, h, L) == exact_image(x, v, h, L)
    end
end
@testset "Independent P18" begin
    for copies in (1, 16)
        err = [plasma(copies, N) for N in (4, 8, 16)]
        orders = log2.(err[1:2] ./ err[2:3])
        println("copies ", copies, " errors ", err, " order ", orders)
        @test all(q -> 1.9 < q < 2.1, orders)
    end
    for copies in (1, 16, 256)
        cost(copies)
    end
    foreach(phase, (Float32, Float64))
end
println("Peak bytes ", Sys.maxrss())
