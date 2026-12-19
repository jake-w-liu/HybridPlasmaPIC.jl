module ImplicitHybridAcceptanceTests
using HybridPlasmaPIC, Test, Serialization, Random, LinearAlgebra
const H = HybridPlasmaPIC
Q(x) = Rational{BigInt}(x)

# Uniform lattice on the grid nodes: CIC deposits a constant density from any
# translated copy, so n, ui, pe and E stay uniform, grad(pe) = 0 and J = 0 for
# a uniform B. The endpoint is then the fixed point v1 = Boris_h(v0; Emid, B0),
# Emid = -ubar x B0, checked against exact rational Picard iteration that
# shares no code with the production Newton/GMRES solver.
function fixture(::Type{T}; Te = T(1 / 64), masses = (2, 5), N = 8) where {T}
    g = FourierGrid((N,), (one(T),))
    species = [ParticleSet{1,T}(N; q = one(T), m = T(m)) for m in masses]
    dx = g.L[1] / g.n[1]
    for (k, ps) in enumerate(species)
        ps.x[1] .= [T((p - 1) * dx) for p = 1:N]
        fill!(ps.weight, one(T))
        for c = 1:3
            fill!(ps.v[c], T(0.03 * c * k + 0.01 * (c == 3 ? -1 : 1)))
        end
    end
    model = HybridModel(IsothermalElectrons(Te); nfloor = T(1e-6))
    st = ImplicitHybridStepper(g, model, CIC(), species)
    fill!(st.fields.B[3], T(1 / 2))
    return st, species
end

# A random 32-cell state with a sinusoidal B needs more than one GMRES
# iteration and one rejected trial at h = 1/2, exercising the solver caps.
function nonlinear_budget_fixture(::Type{T}; kwargs...) where {T}
    N = 32
    g = FourierGrid((N,), (one(T),))
    species = [ParticleSet{1,T}(N; q = one(T), m = T(m)) for m in (2, 5)]
    rng = MersenneTwister(7)
    for (k, ps) in enumerate(species)
        for p = 1:N
            ps.x[1][p] = T(rand(rng))
            for c = 1:3
                ps.v[c][p] = T(0.1 * (rand(rng) - 0.5) + 0.05 * c * k)
            end
            ps.weight[p] = T(1 + 0.1 * (rand(rng) - 0.5))
        end
    end
    model = HybridModel(IsothermalElectrons(T(1 / 64)); nfloor = T(1e-6))
    st = ImplicitHybridStepper(g, model, CIC(), species; kwargs...)
    for I in eachindex(st.fields.B[3])
        st.fields.B[3][I] = T(0.5 + 0.1 * sin(2π * ((I - 1) / N)))
    end
    return st, species
end

function snapshot(st, species)
    io = IOBuffer()
    markers = [deepcopy((ps.x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)) for ps in species]
    fields = deepcopy((st.fields.B, st.fields.E, st.fields.n))
    phase = (st.time[], st.step[], st.last_dt[], st.initialized[])
    serialize(io, (fields, phase, markers, st.last_report))
    return take!(io)
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

function boris_reference(v, alpha, duration, E, B)
    h = alpha * duration / 2
    u = v .+ h .* E
    t = h .* B
    s = (2 / (1 + sum(abs2, t))) .* t
    vp = u .+ cross3(u, t)
    return u .+ cross3(vp, s) .+ h .* E
end

# Exact fixed point on the uniform lattice: n_s = w*N_s/L, ubar is the
# charge-weighted mean of vbar = (v0+v1)/2 and B1 = B0. Picard iteration
# contracts for these small gyro angles; 200 iterations leave a defect far
# below the solver tolerance.
function coupled_oracle(v0, charge_mass, ns, B0, h)
    alpha = [Q(q) / Q(m) for (q, m) in charge_mass]
    weights = [Q(q) * Q(n) for ((q, m), n) in zip(charge_mass, ns)]
    nbar = sum(weights)
    mean(v) = ntuple(c -> sum(weights[s] * v[s][c] for s in eachindex(v)) / nbar, 3)
    vbar = copy(v0)
    B = Q.(B0)
    for _ = 1:200
        Emid = .-cross3(mean(vbar), B)
        for s in eachindex(vbar)
            vbar[s] = (v0[s] .+ boris_reference(v0[s], alpha[s], h, Emid, B)) ./ 2
        end
    end
    Emid = .-cross3(mean(vbar), B)
    v1 = [boris_reference(v0[s], alpha[s], h, Emid, B) for s in eachindex(vbar)]
    return v1, .-cross3(mean(v1), B)
end

# The stepper is generic over its admitted Float32/Float64; Float64 is exercised.
const T = Float64

@testset "Direct construction, coupled solve and rational oracle" begin
    st, species = fixture(T)
    @test_throws ArgumentError step!(st, species, T(1 / 64))
    init!(st, species)
    @test st.initialized[] && iszero(st.time[]) && st.last_report === nothing
    B0 = deepcopy.(st.fields.B)
    v0 = [Tuple(Q(ps.v[c][1]) for c = 1:3) for ps in species]
    x0 = [Q(ps.x[1][1]) for ps in species]
    h = T(1 / 64)
    step!(st, species, h)
    r = st.last_report
    @test r !== nothing
    @test r.velocity_residual <= r.tolerance && r.magnetic_residual <= r.tolerance
    @test r.newton_iterations >= 0 && r.linear_iterations >= 0 && r.backtracks >= 0
    @test isfinite(r.initial_residual) && r.initial_residual >= 0
    qm = [(ps.q, ps.m) for ps in species]
    ns = [nparticles(ps) for ps in species]
    v1, E1 = coupled_oracle(v0, qm, ns, (B0[1][1], B0[2][1], B0[3][1]), Q(h))
    # Bound: the accepted normalized residual is at most `tolerance`; the
    # Picard oracle converges far below it. 16x covers the residual-to-unknown
    # conditioning of these small systems plus Float rounding.
    tol = 16 * Float64(r.tolerance) + 256eps(Float64)
    for (i, ps) in enumerate(species)
        @test all(c -> abs(ps.v[c][1] - Float64(v1[i][c])) <= tol, 1:3)
        midpoint = mod(x0[i] + Q(h) * (v0[i][1] + v1[i][1]) / 2, Q(1))
        @test abs(mod(ps.x[1][1], one(T)) - Float64(midpoint)) <= tol
    end
    # Uniform Emid => curl = 0 => B unchanged to field rounding.
    @test all(c -> all(isapprox(st.fields.B[c], B0[c]; rtol = 512eps(T), atol = 512eps(T))), 1:3)
    # Endpoint Ohm field at a node matches the independent -u1 x B1.
    @test all(c -> abs(st.fields.E[c][1] - Float64(E1[c])) <= tol, 1:3)
    d = implicit_hybrid_diagnostics(st, species)
    @test d.phase === :synchronous_integer && d.last_solve === st.last_report
    @test d.step == st.step[] == 1 && d.time == st.time[] == h
    before = snapshot(st, species)
    step!(st, species, zero(T))
    @test zero(T) < recommended_dt(st) < T(1)
    @test snapshot(st, species) == before
end

@testset "Implicit timestep resolves the active odd-symbol Hall and gyro scales" begin
    for N in (2, 8)
        st, species = fixture(T; Te = zero(T), masses = (2,), N)
        @test_throws ArgumentError recommended_dt(st)
        for ps in species, v in ps.v
            fill!(v, zero(T))
        end
        fill!(st.fields.B[3], zero(T))
        fill!(st.fields.B[1], T(4))
        init!(st, species)
        # One ion per node and the guide field parallel to the wavevector.
        # The two-cell odd derivative vanishes. At eight cells, |m|max = 3.
        k = N == 2 ? 0.0 : 6π
        n, alpha, B = N, 0.5, 4.0
        half_hall = k^2 * B / (2n)
        wave = half_hall + hypot(half_hall, k * B * sqrt(alpha / n))
        expected = T(0.25 / max(alpha * B, wave))
        h = recommended_dt(st)
        @test h isa T
        @test isapprox(h, expected; rtol = 32eps(T))
        @test isapprox(recommended_dt(st; safety = 0.125), h / 2; rtol = 32eps(T))
        @test recommended_dt(st; max_dt = h / 4) == h / 4
        @test iszero(recommended_dt(st; max_dt = floatmin(T)))
        @test_throws ArgumentError recommended_dt(st; safety = 1.01)
        fill!(st.fields.B[1], T(8))
        init!(st, species)
        @test isapprox(recommended_dt(st), h / 2; rtol = 32eps(T))

        if N == 2
            fill!(st.fields.B[1], zero(T))
            species[1].v[1][1] = T(4)
            init!(st, species)
            @test isapprox(recommended_dt(st), T(1 / 32); rtol = 32eps(T))
        end
    end
end

@testset "Spatial helical mode follows the coupled midpoint amplification" begin
    # On a four-node lattice the two fundamental helicities have exact real
    # and imaginary samples. For U = vy + i*vz and W = By + i*Bz, curl(B)
    # has transverse amplitude -k*W. Thus J×B has no longitudinal part.
    # One stationary marker per node makes CIC gather/deposit the identity,
    # and -ui×B cancels the magnetic part of the centered ion force. With
    # constant density and Bx, the remaining equations on the mode are
    #   U' = i*Bx*(q/m)*k*W/n,  W' = i*Bx*(k*U + k^2*W/n).
    # Boris with fixed midpoint fields solves the centered Lorentz equation,
    # so the coupled step is the Cayley map of this independent operator.
    n0, Bx, mass, dt = 1.0, 1 / 2, 2.0, 1 / 16
    initial = [1 / 32, 1 / 16]
    for sign in (-1, 1)
        g = FourierGrid((4,), (one(T),))
        ps = ParticleSet{1,T}(4; q = one(T), m = T(mass))
        x0 = T[0, 1/4, 1/2, 3/4]
        copyto!(ps.x[1], x0)
        set_density_weight!(ps, T(n0), g)
        fill!(ps.v[1], zero(T))
        mode = ComplexF64[1, sign*im, -1, -sign*im]
        ps.v[2] .= real.(initial[1] .* mode)
        ps.v[3] .= imag.(initial[1] .* mode)
        model = HybridModel(IsothermalElectrons(zero(T)); nfloor = T(1 / 4))
        species = [ps]
        st = ImplicitHybridStepper(g, model, CIC(), species)
        fill!(st.fields.B[1], T(Bx))
        st.fields.B[2] .= real.(initial[2] .* mode)
        st.fields.B[3] .= imag.(initial[2] .* mode)
        init!(st, species)
        step!(st, species, T(dt))

        k = sign * 2π
        A = im * Bx * [0.0 k/(mass*n0); k k^2/n0]
        half = dt / 2
        expected = (I - half * A) \ ((I + half * A) * initial)
        # Check all nodes, so contamination by other modes also fails. Eight
        # times the absolute block residual budget covers combining real and
        # imaginary parts and the residual-to-state conditioning of this
        # two-mode control. All initial block scales equal one.
        tol = 8 * Float64(st.last_report.tolerance) + 256eps(T)
        @test norm(complex.(ps.v[2], ps.v[3]) .- expected[1] .* mode, Inf) <= tol
        @test norm(complex.(st.fields.B[2], st.fields.B[3]) .- expected[2] .* mode, Inf) <= tol
        @test maximum(abs, ps.v[1]) <= tol
        @test maximum(abs, st.fields.B[1] .- Bx) <= tol
        @test maximum(abs, st.fields.n .- n0) <= tol
        # A tiny numerical displacement at x=0 may wrap back across the seam.
        @test all(δ -> min(abs(δ), 1 - abs(δ)) <= tol, ps.x[1] .- x0)
    end
end

# Linear rates of one Fourier mode on unit cells, with unit density, charge and mass, two
# cold CIC markers per cell and an oblique field. The amplitudes are the displacement and
# velocity of the markers at each offset, then By and Bz. The cloud sums are exact.
const OFFSETS = (1 / 4, 3 / 4)
const OBLIQUE = (0.6, 0.0, 0.8)
cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
function oblique_rates(z, k, Te)
    xi, v, By, Bz = z[1:2], reshape(z[3:8], 2, 3), z[9], z[10]
    cloud = [((1 - o) * cis(k * o) + o * cis(-k * (1 - o))) / 2 for o in OFFSETS]
    density = sum(xi[j] * (cis(-k * (1 - o)) - cis(k * o)) / 2 for (j, o) in enumerate(OFFSETS))
    current = (0, -im * k * Bz, im * k * By)
    electron = ntuple(c -> sum(cloud .* v[:, c]) - current[c], 3)
    E = .-cross3(electron, OBLIQUE) .- (im * k * Te * density, 0, 0)
    kicks = [2 * conj(cloud[j]) .* E .+ cross3(v[j, :], OBLIQUE) for j = 1:2]
    return [v[:, 1]; [kicks[j][c] for c = 1:3 for j = 1:2]; im * k * E[3]; -im * k * E[2]]
end

@testset "Oblique waves of every branch follow the linear midpoint map" begin
    k, Te, dt, amplitude = 2 * pi / 5, 1 / 4, 1 / 2, 2.0^-17
    # An arbitrary combination excites all ten eigenmodes.
    z = [complex(cos(i^2 + 0.5), sin(i^3 + 0.25)) for i = 1:10]
    unit(i) = [ComplexF64(i == j) for j = 1:10]
    A = reduce(hcat, [oblique_rates(unit(i), k, Te) for i = 1:10])
    turned = (I - dt / 2 * A) \ ((I + dt / 2 * A) * z)

    ps = ParticleSet{1,Float64}(10; q = 1.0, m = 1.0)
    rest = [cell + offset for cell = 0:4 for offset in OFFSETS]
    markers(a) = amplitude .* real.(repeat(a, 5) .* cis.(k .* rest))
    nodes(a) = amplitude .* real.(a .* cis.(k .* (0:4)))
    ps.x[1] .= rest .+ markers(z[1:2])
    foreach(c -> ps.v[c] .= markers(z[(2c+1):(2c+2)]), 1:3)
    fill!(ps.weight, 1 / 2)
    species = [ps]
    model = HybridModel(IsothermalElectrons(Te); nfloor = 1 / 4)
    st = ImplicitHybridStepper(
        FourierGrid((5,), (5.0,)),
        model,
        CIC(),
        species;
        nonlinear_atol = 1e-13,
        nonlinear_rtol = 0.0,
    )
    for c = 1:3
        st.fields.B[c] .= OBLIQUE[c] .+ (c == 1 ? 0.0 : nodes(z[7+c]))
    end
    init!(st, species)
    step!(st, species, dt)

    # A nonlinear port differs from the linear map by 1.1 * amplitude^2.
    tolerance = 4 * amplitude^2
    shift = rem.(ps.x[1] .- rest, 5, RoundNearest)
    @test maximum(abs, shift .- markers(turned[1:2])) <= tolerance
    for c = 1:3
        @test maximum(abs, ps.v[c] .- markers(turned[(2c+1):(2c+2)])) <= tolerance
        field = OBLIQUE[c] .+ (c == 1 ? 0.0 : nodes(turned[7+c]))
        @test maximum(abs, st.fields.B[c] .- field) <= tolerance
    end
end

@testset "Failure leaves public state and prior report intact" begin
    st, species = fixture(T)
    fill!(st.fields.B[3], T(NaN))
    @test_throws ArgumentError init!(st, species)
    fill!(st.fields.B[3], T(1 / 2))
    init!(st, species)
    step!(st, species, T(1 / 64))
    for bad_dt in (T(-1), T(NaN), T(Inf))
        before = snapshot(st, species)
        @test_throws ArgumentError step!(st, species, bad_dt)
        @test snapshot(st, species) == before
    end
    # Public-field corruption is rejected at the step boundary without
    # touching any state, including the corrupted field itself.
    fill!(st.fields.B[1], T(Inf))
    corrupted = snapshot(st, species)
    @test_throws ArgumentError step!(st, species, T(1 / 64))
    @test snapshot(st, species) == corrupted
    fill!(st.fields.B[1], zero(T))
    step!(st, species, T(1 / 64))
    @test st.step[] == 2
    # A nonzero residual with max_newton = 0 exhausts the bounded solver: the
    # attempt fails as ConvergenceError with state and (empty) report intact.
    st0, species0 = fixture(T)
    st0 = ImplicitHybridStepper(st0.g, st0.model, CIC(), species0; max_newton = 0)
    fill!(st0.fields.B[3], T(1 / 2))
    init!(st0, species0)
    before0 = snapshot(st0, species0)
    @test_throws ImplicitHybridConvergenceError step!(st0, species0, T(1 / 64))
    @test snapshot(st0, species0) == before0
    @test st0.last_report === nothing && iszero(st0.step[])
end

@testset "Linear and backtracking caps fail safely and reuse state" begin
    for (reason, kwargs) in
        ((:linear_residual, (; max_linear = 1)), (:backtrack_limit, (; max_backtrack = 0)))
        st, species = nonlinear_budget_fixture(T; kwargs...)
        init!(st, species)
        before = snapshot(st, species)
        err = try
            step!(st, species, T(1 / 2))
            nothing
        catch caught
            caught
        end
        @test err isa ImplicitHybridConvergenceError
        @test err.reason == reason
        @test snapshot(st, species) == before
        @test st.last_report === nothing
        @test iszero(st.step[])
        # The bounded failure leaves a reusable state: the same stepper accepts
        # a smaller step under the same caps and publishes only then.
        step!(st, species, T(1 / 64))
        @test st.step[] == 1
        @test st.last_report !== nothing
    end
end

@testset "Final residuals are fresh and reproducible" begin
    st, species = nonlinear_budget_fixture(T)
    init!(st, species)
    step!(st, species, T(1 / 64))
    w = st.work
    stored = copy(w.residual)
    fresh = similar(w.residual)
    metrics = H._implicit_hybrid_residual!(fresh, st, w.z)
    # The reported endpoint residual must be reproducible from the accepted
    # unknown, not a stale Newton or line-search value.
    @test fresh == stored
    @test metrics[1] == st.last_report.velocity_residual
    @test metrics[2] == st.last_report.magnetic_residual
    @test maximum(metrics) <= st.last_report.tolerance
end

# The solver's Jacobian at the opening state of a step, with the number of velocity rows.
function opening_jacobian(st, species, h)
    H._implicit_hybrid_stage!(st, species, h)
    w = st.work
    H._implicit_hybrid_residual!(w.residual, st, w.z)
    A = H._ImplicitHybridJacobian(st)
    rows = 3length(w.Ep[1])
    for i in eachindex(w.z)
        A.z_exact[i] = H._exact_rational(w.z[i])
        A.qscale[i] = H._exact_rational(H._implicit_pic_scale(st, i, rows))
    end
    return A, rows
end

# Uniform plasma with ions too heavy to respond. The field rows of its Jacobian are the
# homogeneous operator that the Fourier preconditioners claim to invert.
function uniform_plasma(cells::NTuple{D,Int}, preconditioner, flow, conducting) where {D}
    g = FourierGrid(cells, cells ./ 2)
    ions = ParticleSet{D,T}(prod(cells); q = 1, m = 2.0^60)
    for (p, I) in enumerate(CartesianIndices(cells)), d = 1:D
        ions.x[d][p] = (I[d] - 1) / 2
    end
    fill!(ions.weight, 3 / 2 / 2^D)
    foreach(fill!, ions.v, flow)
    closure = conducting ? ConductingElectrons(2.0; κ = 1 / 2) : IsothermalElectrons(0.0)
    model = HybridModel(closure; η = conducting ? 1 / 4 : 0.0, nfloor = 1 / 4)
    st = ImplicitHybridStepper(g, model, CIC(), [ions]; preconditioner)
    foreach(fill!, st.fields.B, (1.0, 1 / 2, -1 / 4))
    conducting && fill!(st.fields.pe, 1.0)
    return st, st.owners
end

const STILL = (0.0, 0.0, 0.0)
const FLOWING = (1 / 4, -1 / 2, 1 / 8)

@testset "Fourier preconditioners invert a uniform Jacobian, $cells $preconditioner" for (
    cells,
    preconditioner,
    flow,
    conducting,
) in (
    ((8,), :hall, STILL, false),
    ((4, 6), :hall, STILL, false),
    ((4, 6), :hall_advection, FLOWING, false),
    ((4, 6), :hall_advection, FLOWING, true),
    ((4, 5, 6), :hall_advection, FLOWING, true),
)
    st, species = uniform_plasma(cells, preconditioner, flow, conducting)
    init!(st, species)
    A, rows = opening_jacobian(st, species, 1 / 2)
    inverse = H._implicit_pic_right_preconditioner(st)
    # Every grid mode takes part, with the mean, Nyquist and longitudinal parts.
    source = zeros(length(st.work.z))
    fields = (rows+1):length(source)
    rand!(Xoshiro(3), view(source, fields))
    source[fields] .= 2 .* source[fields] .- 1
    solution, image = similar(source), similar(source)
    mul!(solution, inverse, source)
    @test all(iszero, solution[1:rows])
    # An independent port leaves 2e-6 from the forward difference, and more than 2
    # without the inverse.
    mul!(image, A, solution)
    @test maximum(abs, image[fields] .- source[fields]) <= 1e-5
    mul!(image, A, source)
    @test maximum(abs, image[fields] .- source[fields]) > 1
end

@testset "Fourier preconditioners shorten a stiff solve, $preconditioner" for (
    preconditioner,
    flow,
    conducting,
) in (
    (:hall, STILL, false),
    (:hall_advection, FLOWING, true),
)
    # A small random divergence-free field excites every mode. The largest Hall
    # rotation of the step is 22.
    function solve(choice)
        st, species = uniform_plasma((8, 8), choice, flow, conducting)
        rng = Xoshiro(5)
        ripple = ntuple(_ -> zeros(8, 8), 3)
        curl!(ripple, ntuple(_ -> rand(rng, 8, 8) ./ 2^12, 3), st.g)
        foreach((b, r) -> b .+= r, st.fields.B, ripple)
        init!(st, species)
        step!(st, species, 2.0)
        report = st.last_report
        # An evolving pressure nests the solver counts beside its own receipt.
        return conducting ? report.solver : report, st.fields.B
    end
    plain, reference = solve(:identity)
    fast, field = solve(preconditioner)
    @test fast.linear_iterations <= 2 * fast.newton_iterations
    @test plain.linear_iterations >= 20 * fast.linear_iterations
    @test all(map((a, b) -> maximum(abs, a .- b) <= 1e-6, field, reference))
end

@testset "Jacobian action matches a central residual difference" begin
    st, species = fixture(T)
    init!(st, species)
    A, nv = opening_jacobian(st, species, T(1) / 64)
    w = st.work
    rng = Xoshiro(17)
    p = randn(rng, T, length(w.z))
    p ./= norm(p)
    jv = similar(w.z)
    mul!(jv, A, p)
    zscale = one(T)
    for i in eachindex(w.z)
        zscale = max(zscale, abs(w.z[i] / H._implicit_pic_scale(st, i, nv)))
    end
    delta = sqrt(eps(T)) * zscale
    rplus = similar(w.residual)
    rminus = similar(w.residual)
    H._implicit_hybrid_residual!(rplus, st, w.z .+ delta .* p)
    H._implicit_hybrid_residual!(rminus, st, w.z .- delta .* p)
    central = (rplus .- rminus) ./ (2delta)
    tol = T(1e-7)
    @test norm(jv - central) <= tol * max(norm(jv), norm(central), one(T))
end

@testset "Checkpoint/archive round-trip continues bitwise" begin
    st, species = fixture(T)
    fill!(st.fields.B[3], T(1 / 4))
    init!(st, species)
    step!(st, species, T(1 / 64))
    mktempdir() do dir
        path = joinpath(dir, "ih.chk")
        save_checkpoint(path, st, species)
        dest_species = [ParticleSet{1,T}(nparticles(ps); q = ps.q, m = ps.m) for ps in species]
        for (dst, src) in zip(dest_species, species)
            dst.x[1] .= src.x[1]
            fill!(dst.weight, one(T))
        end
        restored = ImplicitHybridStepper(
            FourierGrid(st.g.n, st.g.L),
            HybridModel(IsothermalElectrons(st.model.closure.Te); nfloor = st.model.nfloor),
            CIC(),
            dest_species,
        )
        load_checkpoint!(restored, dest_species, path)
        @test snapshot(restored, dest_species) == snapshot(st, species)
        for h in (T(1 / 128), zero(T))
            step!(st, species, h)
            step!(restored, dest_species, h)
            @test snapshot(restored, dest_species) == snapshot(st, species)
        end
    end
end

# `copies` identical boxes side by side along y, each with `short` nodes on that axis.
function replicated_fixture(shape, short, copies)
    cells, per_cell = (6, short * copies), 4
    g = FourierGrid(cells, Float64.(cells))
    rng = Xoshiro(29)
    count = per_cell * 6 * short
    x, y = 6 .* rand(rng, 0:1023, count) ./ 1024, short .* rand(rng, 0:1023, count) ./ 1024
    v = ntuple(_ -> 0.02 .* randn(rng, count), 3)
    v[1] .+= 0.1 .* sinpi.(x ./ 3) # along the pressure force, so the work is never small
    ions = ParticleSet{2,Float64}(copies * count)
    ions.x[1] .= repeat(x, copies)
    ions.x[2] .= vec(y .+ short .* (0:copies-1)')
    foreach((to, from) -> to .= repeat(from, copies), ions.v, v)
    fill!(ions.weight, 1 / per_cell)
    model = HybridModel(EvolvingElectrons(5 / 3))
    species = [ions]
    limits = (nonlinear_atol = 1e-12, nonlinear_rtol = 0.0)
    st = ImplicitHybridStepper(g, model, shape, species; limits...)
    fill!(st.fields.B[1], 1 / 4)
    for I in CartesianIndices(cells)
        along, across = sinpi((I[1] - 1) / 3), mod1(I[2], short) / short
        st.fields.B[2][I] = along / 16
        st.fields.B[3][I] = 1 / 2 + along * across / 16
        st.fields.pe[I] = 1 + cospi((I[1] - 1) / 3) * across / 16
    end
    return st, species, count
end

@testset "Repeated $shape nodes on an axis of $short equal a longer box" for shape in
                                                                             (CIC(), TSC(), PCS()),
    (short, copies) in ((1, 4), (2, 2), (3, 2))

    # The longer box has at least four nodes on the axis, so no stencil repeats a node there.
    st, species, count = replicated_fixture(shape, short, 1)
    long, long_species, _ = replicated_fixture(shape, short, copies)
    init!(st, species)
    init!(long, long_species)
    for _ = 1:2
        step!(st, species, 1 / 16)
        step!(long, long_species, 1 / 16)
        report, long_report = st.last_report.pressure, long.last_report.pressure
        work = Float64(report.particle_work)
        @test abs(work) > 1e-4 && abs(copies * work - long_report.particle_work) <= 1e-10
        # Deposition and gathering use the same weights, so their work agrees to rounding.
        @test abs(report.particle_work - report.ion_current_work) <= 1e-13
    end
    ions, long_ions = species[1], long_species[1]
    for (a, b) in zip((ions.x[1], ions.v...), (long_ions.x[1], long_ions.v...))
        @test maximum(abs, a .- b[1:count]) <= 1e-10
    end
    # A marker that leaves through y = 0 returns at the far side of its own box.
    shift = rem.(ions.x[2] .- long_ions.x[2][1:count], short, RoundNearest)
    @test maximum(abs, shift) <= 1e-10
    fields(s) = (s.fields.B..., s.fields.E..., s.fields.n, s.fields.pe)
    for (a, b) in zip(fields(st), fields(long))
        @test maximum(abs, repeat(a, 1, copies) .- b) <= 1e-10
    end
    restored, restored_species, _ = replicated_fixture(shape, short, 1)
    mktempdir() do dir
        path = joinpath(dir, "short.chk")
        save_checkpoint(path, st, species)
        load_checkpoint!(restored, restored_species, path)
    end
    step!(st, species, 1 / 16)
    step!(restored, restored_species, 1 / 16)
    @test snapshot(restored, restored_species) == snapshot(st, species)
end
end # module
