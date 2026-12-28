using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function hom(
    T,
    n,
    exponent;
    forcing = false,
    limit = 200,
    case = :oblique,
    shrink = 0,
    tol = 128,
    dt = 2,
)
    m = inv(eps(T)) * T(2)^exponent
    if case == :oblique
        species = [(1, m, 1, (1, -0.5, 0.25))]
    elseif case == :axial
        species = [(1, m, 1, (1, 0, 0))]
    elseif case == :pair
        species = [(1, m, 1, (1, -0.5, 0.25)), (-1, 8m, 0.5, (0.125, -0.25, 1))]
    elseif case == :separated
        species = [
            (1, m, 1, (1, -0.5, 0.25)),
            (1, 512m, 1024, (1, -0.25, 1)),
            (-1, 32m, 1024, (1, -0.25, 1)),
        ]
    elseif case == :gyro
        species = [(1, m, 1, (1, -0.5, 0.25))]
    end
    mobile = fill(true, length(species))
    charge = sum(t -> t[1] * t[3], species)
    if !iszero(charge)
        push!(species, (-1, m, charge, (0, 0, 0)))
        push!(mobile, false)
    end
    cs = CartesianIndices(n)
    ps = [ParticleSet{length(n),T}(length(cs); q = t[1], m = t[2]) for t in species]
    for (s, p) in enumerate(ps), (j, c) in enumerate(cs)
        p.id[j] = j
        p.weight[j] = species[s][3]
        for d = 1:3
            d <= length(n) && (p.x[d][j] = c[d] - 1)
            p.v[d][j] = species[s][4][d]
        end
    end
    g = FourierGrid(n, T.(n))
    opts = (;
        mobile,
        c = 2,
        nonlinear_atol = tol * eps(T),
        nonlinear_rtol = 0,
        reduce_turns = true,
        max_jv_shrink = shrink,
        component_forcing = forcing,
        max_linear = limit,
    )
    st = ImplicitEMPICStepper(g, CIC(), ps; opts...)
    if case == :gyro
        for d = 1:3
            fill!(st.fields.B[d], T((0.5, 0.125, -0.25)[d]))
        end
    end
    init!(st, ps)
    return st, ps, T(dt)
end
function reference(st, ps, h)
    # Simultaneous midpoint equations, represented inputs as exact fractions.
    Q = Rational{BigInt}
    active = ps[st.work.mobile]
    n = length(active)
    z = zeros(Q, 3n + 3)
    L = zeros(Q, 3n + 3, 3n + 3)
    b = map(a -> Q(first(a)), st.fields.B)
    rot = Q[0 b[3] -b[2]; -b[3] 0 b[1]; b[2] -b[1] 0]
    e = 3n+1:3n+3
    z[e] .= map(a -> Q(first(a)), st.fields.E)
    for (s, p) in enumerate(active)
        ix = 3s-2:3s
        z[ix] .= map(a -> Q(first(a)), p.v)
        force = Q(p.q) / Q(p.m)
        L[ix, ix] .= force * rot
        for j = 1:3
            L[ix[j], e[j]] = force
            L[e[j], ix[j]] = -Q(p.q) * Q(first(p.weight))
        end
    end
    y = (I - Q(h) / 2 * L) \ ((I + Q(h) / 2 * L) * z)
    U(a) = sum(abs2, a[e]) / 2
    K(a) =
        sum(Q(p.m) * Q(first(p.weight)) * sum(abs2, a[3s-2:3s]) / 2 for (s, p) in enumerate(active))
    @test U(y) + K(y) == U(z) + K(z)
    return z, y, K(y) - K(z)
end
function homogeneous(kind, m, ex, dt)
    st, ps, h = hom(Float32, (m,), ex; case = kind, dt)
    x, y, K = reference(st, ps, h)
    step!(st, ps, h)
    r = st.last_report
    unit = eps(Float32)
    maxdv = maximum(abs, y[1:end-3] - x[1:end-3])
    observed = reduce(vcat, [collect(map(first, p.v)) for p in ps[st.work.mobile]])
    err = maximum(abs, observed .- y[1:end-3])
    peak = maximum(eachindex(observed)) do j
        p = ps[(j-1)÷3+1]
        maximum(v -> abs(Rational{BigInt}(v) - y[j]), p.v[mod1(j, 3)])
    end
    actual = Float64(r.delta_kinetic) / m
    work = Float64(r.particle_work) / m
    println(
        "oracle ",
        (;
            kind,
            m,
            ex,
            h,
            vel_eps = Float64(maxdv / unit),
            error_eps = Float64(peak / unit),
            energy = Float64(K),
            actual,
            work,
        ),
    )
    @test r.energy_change == sum(r.defects)
    if kind == :pair || kind == :oblique || kind == :gyro
        @test peak <= Rational{BigInt}(unit)
        @test sign(actual) == sign(K) == sign(work)
    end
end
@testset "Homogeneous exact rational midpoint" begin
    for (kind, m, ex, h) in (
        (:pair, 3, -6, 1.5),
        (:oblique, 5, -6, 0.25),
        (:gyro, 3, -6, 0.25),
        (:separated, 5, -6, 2),
        (:separated, 9, -6, 2),
    )
        homogeneous(kind, m, ex, h)
    end
end
