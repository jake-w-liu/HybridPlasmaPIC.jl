# Scalar-electron electrostatic PIC: exact spectral projection rounding, Poisson
# oracles, validation before mutation, leapfrog staggering, and closed-form
# physics (Langmuir ω = ω_pe, two-stream γ = ω_pe/(2√2), stable kv0 > ω_pe null).

using HybridPlasmaPIC, FFTW, Test, Random

# Expands real and imaginary components independently of the production complex
# projection and checks exact rounding cells with no Rational-to-float conversion.
module SpectralProjectionOracle
using Test
exact(x::AbstractFloat) = Rational{BigInt}(x)
exact(z::Complex) = complex(exact(real(z)), exact(imag(z)))
function projection(a, k, source, divisor)
    kr, ar = map(exact, k), map(exact, a)
    norm = sum(x * x for x in kr)
    iszero(norm) && return ar
    return ntuple(length(k)) do d
        x =
            real(ar[d]) +
            kr[d] * (
                imag(exact(source)) / exact(divisor) -
                sum(kr[j] * real(ar[j]) for j in eachindex(kr))
            ) / norm
        y =
            imag(ar[d]) -
            kr[d] * (
                real(exact(source)) / exact(divisor) +
                sum(kr[j] * imag(ar[j]) for j in eachindex(kr))
            ) / norm
        complex(x, y)
    end
end
function in_rounding_cell(actual::T, expected) where {T}
    if isinf(actual)
        largest = exact(floatmax(T))
        threshold = largest + (largest - exact(prevfloat(floatmax(T)))) / 2
        return actual > 0 ? expected >= threshold : expected <= -threshold
    end
    isfinite(actual) || return false
    here = exact(actual)
    previous, following = prevfloat(actual), nextfloat(actual)
    low = isfinite(previous) ? (exact(previous) + here) / 2 : here - (exact(following) - here) / 2
    high = isfinite(following) ? (exact(following) + here) / 2 : here + (here - exact(previous)) / 2
    even = T === Float32 ? iseven(reinterpret(UInt32, actual)) : iseven(reinterpret(UInt64, actual))
    return low < expected < high || even && (expected == low || expected == high)
end
function check(actual, expected)
    for (value, reference) in zip(actual, expected)
        for (v, r) in ((real(value), real(reference)), (imag(value), imag(reference)))
            @test in_rounding_cell(v, r)
            if iszero(v) && !iszero(r)
                @test signbit(v) == (r < 0)
            end
        end
    end
end
end

function _spectral_projection_test_allocations(a, k, source, divisor)
    HybridPlasmaPIC._spectral_project_mode(a, k, source, divisor)
    HybridPlasmaPIC._spectral_poisson_mode(k, source)
    return (
        @allocated(HybridPlasmaPIC._spectral_project_mode(a, k, source, divisor)),
        @allocated(HybridPlasmaPIC._spectral_poisson_mode(k, source))
    )
end

# Lattice-loaded unit-density particle set (default: electrons) on grid g.
function _espic_test_electrons(g::FourierGrid{D}, counts; q = -1.0, m = 1.0) where {D}
    e = ParticleSet{D,Float64}(prod(counts); q, m)
    D == 1 ? load_lattice_1d!(e, 0.0, g.L[1]) : load_lattice!(e, ntuple(_ -> 0.0, D), g.L, counts)
    set_density_weight!(e, 1.0, g)
    return e
end

@testset "Longitudinal projection complete-expression rounding" begin
    H = HybridPlasmaPIC
    oracle = SpectralProjectionOracle
    rng = MersenneTwister(531789)
    # Float32 is kept: the exact path rounds through precision-specific IEEE packing.
    for T in (Float32, Float64), D = 1:3
        emin, emax = T === Float32 ? (-149, 125) : (-1074, 1021)
        for iteration = 1:60
            sample() = ldexp(
                T(rand(rng, (-1.25, -1.0, -0.75, 0.0, 0.75, 1.0, 1.25))),
                rand(rng, emin:emax),
            )
            # One square must lose range independently of the production selector.
            extreme_exponent =
                T === Float32 ? (isodd(iteration) ? -120 : 100) : (isodd(iteration) ? -1000 : 800)
            k = ntuple(
                d ->
                    d == 1 ? ldexp(T(isodd(iteration) ? -1.25 : 1.25), extreme_exponent) : sample(),
                D,
            )
            source = complex(sample(), sample())
            a = ntuple(_ -> complex(sample(), sample()), D)
            divisor = sample()
            iszero(divisor) && (divisor = one(T))
            actual = H._spectral_project_mode(a, k, source, divisor)
            oracle.check(actual, oracle.projection(a, k, source, divisor))
            zeros_mode = ntuple(_ -> zero(Complex{T}), D)
            oracle.check(
                H._spectral_poisson_mode(k, source),
                oracle.projection(zeros_mode, k, source, one(T)),
            )
        end
        # Ordinary helpers stay allocation-free; null modes pass through.
        k = ntuple(d -> T(d), D)
        a = ntuple(d -> complex(T(d) / 3, T(d) / 7), D)
        @test _spectral_projection_test_allocations(a, k, complex(T(0.1), T(0.2)), T(0.3)) == (0, 0)
        null = ntuple(_ -> zero(T), D)
        @test H._spectral_project_mode(a, null, complex(T(3)), one(T)) === a
        @test H._spectral_poisson_mode(null, complex(T(3))) == ntuple(_ -> zero(Complex{T}), D)
    end
    for T in (Float32, Float64)
        tiny = nextfloat(zero(T))
        for sign in (-one(T), one(T)),
            source in (complex(sign * tiny, zero(T)), complex(zero(T), sign * tiny))

            k = (T(2),)
            oracle.check(
                H._spectral_poisson_mode(k, source),
                oracle.projection((zero(Complex{T}),), k, source, one(T)),
            )
        end
        # Binade midpoint ties arise after cancellation of representable components.
        for a in ((complex(T(2)), complex(-eps(T))), (complex(prevfloat(T(4))), complex(eps(T))))
            k = (tiny, tiny)
            oracle.check(
                H._spectral_project_mode(a, k, zero(Complex{T}), one(T)),
                oracle.projection(a, k, zero(Complex{T}), one(T)),
            )
        end
    end
end

@testset "A uniform Poisson background cannot erase the fundamental" begin
    for T in (Float32, Float64), Model in (Electrostatic1D, ElectrostaticPIC)
        g = FourierGrid((4,), (T(2π),))
        state = Model(g, 0; n0 = ldexp(one(T), 80))
        state.ne .= T[1, 2, 1, 0]
        poisson_E!(state)
        field = Model === Electrostatic1D ? state.E : state.E[1]
        @test field ≈ T[1, 0, -1, 0] ./ g.kvec[1][2] rtol = 8eps(T)
        @test state.ne == T[1, 2, 1, 0]
    end
end

@testset "Electrostatic Poisson preserves nonzero extreme wave numbers" begin
    for T in (Float32, Float64), D = 1:3, axis = 1:D, large_domain in (false, true)
        scale =
            T === Float32 ? (large_domain ? T(1e25) : T(1e-25)) :
            (large_domain ? T(1e200) : T(1e-200))
        g = FourierGrid(ntuple(_ -> 4, D), ntuple(d -> d == axis ? T(2pi) * scale : T(4), D))
        electrons = ParticleSet{D,T}(4^(D - 1); q = -one(T), m = one(T))
        for (p, I) in enumerate(CartesianIndices(ntuple(d -> d == axis ? 1 : 4, D)))
            for d = 1:D
                electrons.x[d][p] = T(I[d] - 1) * g.dx[d]
            end
            electrons.weight[p] = prod(g.dx)
        end
        es = ElectrostaticPIC(g, length(electrons.weight); n0 = T(0.25))
        init_espic!(es, electrons)
        # Plane rho=(-3/4,1/4,1/4,1/4) has only the represented +/-1
        # coefficients -1 and the discarded Nyquist coefficient -1.
        amplitude = setprecision(BigFloat, 256) do
            T(-inv(2BigFloat(g.kvec[axis][2])))
        end
        for I in CartesianIndices(es.E[axis])
            @test es.E[axis][I] ≈ amplitude * (zero(T), one(T), zero(T), -one(T))[I[axis]] rtol =
                16eps(T) atol = zero(T)
        end
        @test all(d -> d == axis || all(iszero, es.E[d]), 1:3)
    end
    for T in (Float32, Float64), overflow in (false, true)
        kscale = T === Float32 ? (overflow ? T(1e15) : T(1e-15)) : (overflow ? T(1e150) : T(1e-150))
        amplitude =
            T === Float32 ? (overflow ? T(1e30) : T(1e-35)) : (overflow ? T(1e200) : T(1e-200))
        g = FourierGrid((4,), (T(2pi) / kscale,))
        es = ElectrostaticPIC(g, 0; n0 = zero(T))
        es.ne .= amplitude .* T[1, 0, 0, 0]
        poisson_E!(es)
        expected = setprecision(BigFloat, 256) do
            T(-BigFloat(amplitude) / (2BigFloat(g.kvec[1][2])))
        end
        @test es.E[1][2] ≈ expected rtol = 16eps(T)
    end
end

@testset "Electrostatic constructor validation" begin
    for (n, L, N) in (((8, 6), (2π, 3π), 5), ((6, 5, 4), (2π, 3π, 4π), 7))
        es = ElectrostaticPIC(FourierGrid(n, L), N; n0 = 0.75)
        @test es.n0 == 0.75 && size(es.ne) == n
        @test all(size(Ec) == n for Ec in es.E) && all(length(Ep) == N for Ep in es.Ep)
    end
    g1, g2 = FourierGrid((8,), (2π,)), FourierGrid((8, 6), (2π, 3π))
    @test Electrostatic1D(g1, 4; n0 = 1.0).n0 == 1.0
    for (C, g) in ((Electrostatic1D, g1), (ElectrostaticPIC, g2))
        @test_throws ArgumentError C(g, 4; n0 = NaN)
        @test_throws ArgumentError C(g, 4; n0 = -1.0)
        @test_throws ArgumentError C(g, -1; n0 = 1.0)
    end
    g4 = FourierGrid((2, 2, 2, 2), (1.0, 1.0, 1.0, 1.0))
    @test_throws ArgumentError ElectrostaticPIC(g4, 1; n0 = 1.0)
end

@testset "Electrostatic species validation before mutation and buffer resizing" begin
    fields(es) = es isa Electrostatic1D ? (es.E,) : es.E
    state(es, e) = deepcopy((e.x, e.v, fields(es), es.ne))
    buffers(es) = es isa Electrostatic1D ? (es.Ep,) : es.Ep
    for (C, n, counts) in ((Electrostatic1D, (8,), (8,)), (ElectrostaticPIC, (8, 8), (2, 2)))
        g = FourierGrid(n, ntuple(_ -> 2π, length(n)))
        badq = _espic_test_electrons(g, counts; q = 0.0)
        es = C(g, prod(counts); n0 = 1.0)
        @test_throws ArgumentError init_espic!(es, badq)
        for (c, E) in enumerate(fields(es))
            fill!(E, c)
        end
        fill!(es.ne, 0.25)
        before = state(es, badq)
        @test_throws ArgumentError step_espic!(es, badq, 0.1)
        @test state(es, badq) == before
        badm = _espic_test_electrons(g, counts; m = 2.0)
        @test_throws ArgumentError init_espic!(C(g, prod(counts); n0 = 1.0), badm)
        e = _espic_test_electrons(g, counts)
        es = C(g, 1; n0 = 1.0) # init_espic! resizes undersized particle buffers
        init_espic!(es, e)
        @test all(length(Ep) == nparticles(e) for Ep in buffers(es))
        @test step_espic!(es, e, 0.01) === es
    end
end

@testset "ElectrostaticPIC 2D uniform equilibrium is force-free" begin
    g = FourierGrid((8, 6), (2π, 3π))
    e = _espic_test_electrons(g, (8, 6))
    es = ElectrostaticPIC(g, nparticles(e); n0 = 1.0)
    init_espic!(es, e)
    @test maximum(abs, es.ne .- 1.0) < 1e-12
    @test all(maximum(abs, es.E[c]) < 1e-12 for c = 1:3)
    x0 = deepcopy(e.x)
    for _ = 1:5
        step_espic!(es, e, 0.1)
    end
    @test maximum(abs, es.ne .- 1.0) < 1e-12
    @test all(maximum(abs, es.E[c]) < 1e-12 for c = 1:3)
    @test e.x == x0
    @test field_energy(es) < 1e-24
end

@testset "ElectrostaticPIC 3D spectral Poisson oracle" begin
    n = (16, 12, 10)
    g = FourierGrid(n, (2π, 2π, 2π))
    es = ElectrostaticPIC(g, 0; n0 = 0.5)
    A, k = 0.15, (1.0, 2.0, 3.0) # modes (1, 2, 3) on 2π boxes
    k2 = sum(abs2, k)
    expected = ntuple(_ -> zeros(n), 3)
    for I in CartesianIndices(n)
        x = ntuple(d -> (I[d] - 1) * g.dx[d], 3)
        c, s = cos.(k .* x), sin.(k .* x)
        es.ne[I] = es.n0 - A * prod(c)
        for d = 1:3
            expected[d][I] = A * k[d] / k2 * s[d] * prod(c[j] for j = 1:3 if j != d)
        end
    end
    poisson_E!(es)
    for d = 1:3
        @test maximum(abs, es.E[d] .- expected[d]) < 1e-12
    end
    @test field_energy(es) ≈ 0.5 * sum(sum(abs2, E) for E in es.E) * prod(g.dx)
end

# Dominant positive-frequency peak (parabolic interpolation); bin j sits at mag[j+1].
function _peakfreq(series, dt)
    Nt = length(series)
    mag = abs.(fft(series))
    j = argmax(view(mag, 3:(Nt÷2+1))) + 1
    a, b, c = mag[j], mag[j+1], mag[j+2]
    d = a - 2b + c
    δ = d != 0 ? 0.5 * (a - c) / d : 0.0
    return 2π * (j + δ) / (Nt * dt)
end

# Exponential growth rate of |E1| over its clean log-linear window.
function _growth(amp, tt)
    amax = maximum(amp)
    lo = findfirst(a -> a > 20 * amp[1], amp)
    hi = findfirst(a -> a > 0.3 * amax, amp)
    lo = lo === nothing ? 1 : lo
    hi = hi === nothing ? length(amp) : hi
    hi <= lo && return 0.0
    return (log(amp[hi]) - log(amp[lo])) / (tt[hi] - tt[lo])
end

@testset "Phase-12 electrostatic PIC: Langmuir ω = ω_pe" begin
    L, k = 2π, 1.0
    g = FourierGrid((64,), (L,))
    e = _espic_test_electrons(g, (400 * 64,))
    rng = MersenneTwister(1)
    A = 0.05
    for p in eachindex(e.weight)
        e.v[1][p] = 0.03 * randn(rng)
        e.x[1][p] = mod(e.x[1][p] - (A / k) * sin(k * e.x[1][p]), L) # δn = A cos(kx)
    end
    es = Electrostatic1D(g, nparticles(e); n0 = 1.0)
    init_espic!(es, e)
    dt = 0.05
    series = ComplexF64[]
    W = Float64[]
    for _ = 1:1200
        step_espic!(es, e, dt)
        push!(series, mode_amplitude(es.E, g, (1,)))
        push!(W, field_energy(es) + kinetic_energy(e))
    end
    @test abs(_peakfreq(series, dt) - 1.0) < 0.04 # ω_pe = 1
    @test (maximum(W) - minimum(W)) / W[1] < 0.05 # total energy bounded
end

@testset "Phase-12 electrostatic PIC: two-stream growth and stable null" begin
    # Cold ±v0 beams (v0 = 1) seeded by a 0.1% ripple; returns |E1| before and after each step.
    function two_stream(k; dt = 0.05, nsteps = 800)
        local a0, amp
        L = 2π / k
        g = FourierGrid((64,), (L,))
        e = _espic_test_electrons(g, (800 * 64,))
        for p in eachindex(e.weight)
            e.v[1][p] = isodd(p) ? 1.0 : -1.0
            e.x[1][p] = mod(e.x[1][p] - (0.001 / k) * sin(k * e.x[1][p]), L)
        end
        es = Electrostatic1D(g, nparticles(e); n0 = 1.0)
        init_espic!(es, e)
        a0 = abs(mode_amplitude(es.E, g, (1,)))
        amp = [abs(mode_amplitude(step_espic!(es, e, dt).E, g, (1,))) for _ = 1:nsteps]
        return a0, amp, [step * dt for step = 1:nsteps]
    end
    # Fastest-growing mode: γ = ω_pe/(2√2) ≈ 0.3536.
    _, amp, tt = two_stream(0.6124)
    @test abs(_growth(amp, tt) - 0.35355) / 0.35355 < 0.08
    # kv0 = 1.2 > ω_pe: bounded, no exponential growth.
    a0, amp, _ = two_stream(1.2)
    @test max(a0, maximum(amp)) < 50 * (a0 + 1e-6)
end

@testset "Electrostatic PIC preserves velocity staggering across timestep changes" begin
    # A zero-weight tracer in a prescribed constant field gives an exact
    # acceleration oracle independent of deposition and the Poisson solver. The
    # loaded v^0 is primed once to v^{-1/2} (2nd-order leapfrog); dt = 0 must not
    # consume that priming.
    acceleration = (0.7, -0.3, 0.2)
    for (constructor, D) in
        ((Electrostatic1D, 1), (ElectrostaticPIC, 1), (ElectrostaticPIC, 2), (ElectrostaticPIC, 3))
        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> 10.0, D))
        e = ParticleSet{D,Float64}(1; q = -1.0, m = 1.0)
        e.weight .= 0.0
        foreach(x -> x .= 1.0, e.x)
        es = constructor(g, 1; n0 = 0.0)
        init_espic!(es, e)
        function set_field!()
            if es isa Electrostatic1D
                es.E .= -acceleration[1]
            else
                for d = 1:D
                    es.E[d] .= -acceleration[d]
                end
            end
        end
        elapsed = 0.0
        for dt in (0.1, 0.2, 0.05)
            previous_dt = es.last_dt[]
            step_espic!(es, e, 0.0)
            @test es.last_dt[] == previous_dt
            set_field!()
            step_espic!(es, e, dt)
            elapsed += dt
            for d = 1:D
                @test e.x[d][1] ≈ 1 + acceleration[d] * elapsed^2 / 2 atol = 2e-15
                @test e.v[d][1] ≈ acceleration[d] * (elapsed - dt / 2) atol = 2e-15
            end
        end
        fields = es isa Electrostatic1D ? (es.E,) : es.E
        before = deepcopy((e.x, e.v, es.last_dt[], fields, es.ne))
        for dt in (NaN, Inf, -0.1)
            @test_throws ArgumentError step_espic!(es, e, dt)
            @test (e.x, e.v, es.last_dt[], fields, es.ne) == before
        end
        # Reinitializing after reloading physical velocities discards old timestep history.
        foreach(v -> v .= 0.0, e.v)
        init_espic!(es, e)
        @test es.last_dt[] == 0.0
        set_field!()
        step_espic!(es, e, 0.08)
        for d = 1:D
            @test e.x[d][1] ≈ before[1][d][1] + acceleration[d] * 0.08^2 / 2 atol = 2e-15
        end
    end
end

@testset "Electrostatic PIC changing-timestep Langmuir convergence is 2nd order" begin
    function variable_dt_amplitude(constructor, refinement)
        g = FourierGrid((32,), (2π,))
        e = _espic_test_electrons(g, (2048,))
        @. e.x[1] -= 0.02 * sin(e.x[1])
        es = constructor(g, nparticles(e))
        init_espic!(es, e)
        # Change step at the same physical time under each refinement.
        for (count, dt) in ((10refinement, 0.04 / refinement), (20refinement, 0.02 / refinement))
            for _ = 1:count
                step_espic!(es, e, dt)
            end
        end
        return abs(mode_amplitude(es isa Electrostatic1D ? es.E : es.E[1], g, (1,)))
    end
    for constructor in (Electrostatic1D, ElectrostaticPIC)
        values = [variable_dt_amplitude(constructor, r) for r in (1, 2, 4)]
        @test log2(abs(values[1] - values[2]) / abs(values[2] - values[3])) > 1.7 # ≈1 if unprimed
    end
end
