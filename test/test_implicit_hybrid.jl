module ImplicitHybridAcceptanceTests
using HybridPlasmaPIC, Test, Serialization, Random, LinearAlgebra
const H = HybridPlasmaPIC
Q(x) = Rational{BigInt}(x)

# Uniform lattice on the grid nodes: CIC deposits a constant density from any
# translated copy of it, so n, ui, pe, J=curl(B) and E stay spatially uniform
# and every particle of a species sees the same fields. Zero net transverse ui
# is not required; pe = Te*n is uniform so grad(pe) = 0 and J = 0 for a uniform
# seeded B. The represented endpoint is then the fixed point
#   v1 = Boris_h(v0; Emid, B0),  Emid = -ubar x B0,
#   ubar = sum_s q_s n_s (v0+v1)/2 / sum_s q_s n_s,
# solved here by exact rational Picard iteration, which shares no code with the
# production Newton/GMRES solver.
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

# A random 32-cell state with a seeded sinusoidal B is nonlinear enough to need
# more than one GMRES iteration and one rejected trial at h = 1/2, so the
# bounded solver's linear and backtracking caps can be exercised for real.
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
        x = (I - 1) / N
        st.fields.B[3][I] = T(0.5 + 0.1 * sin(2π * x))
    end
    return st, species
end

function snapshot(st, species)
    io = IOBuffer()
    serialize(
        io,
        (
            fields = deepcopy((B = st.fields.B, E = st.fields.E, n = st.fields.n)),
            phase = (st.time[], st.step[], st.last_dt[]),
            species = [
                deepcopy((
                    x = ps.x,
                    v = ps.v,
                    weight = ps.weight,
                    id = ps.id,
                    tag = ps.tag,
                    q = ps.q,
                    m = ps.m,
                )) for ps in species
            ],
            initialized = st.initialized[],
            report = st.last_report,
        ),
    )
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

# Exact fixed point of the represented coupled equations on a uniform lattice:
# densities n_s = w*N_s/L are constant, so nbar = sum(q_s n_s), ubar is the
# charge-weighted mean of vbar = (v0+v1)/2, J and grad(pe) vanish, and
# B1 = B0 - h*curl(Emid) = B0. Picard iteration contracts for the small
# gyro-angle steps used here; 200 iterations drive its defect far below the
# solver tolerance, so the remaining difference is the stepper's own residual.
function coupled_oracle(v0, charge_mass, ns, B0, h)
    alpha = [Q(q) / Q(m) for (q, m) in charge_mass]
    weights = [Q(q) * Q(n) for ((q, m), n) in zip(charge_mass, ns)]
    nbar = sum(weights)
    vbar = copy(v0)
    B = Q.(B0)
    for _ = 1:200
        ubar = ntuple(c -> sum(weights[s] * vbar[s][c] for s in eachindex(vbar)) / nbar, 3)
        Emid = .-cross3(ubar, B)
        for s in eachindex(vbar)
            v1 = boris_reference(v0[s], alpha[s], h, Emid, B)
            vbar[s] = (v0[s] .+ v1) ./ 2
        end
    end
    ubar = ntuple(c -> sum(weights[s] * vbar[s][c] for s in eachindex(vbar)) / nbar, 3)
    v1 = [boris_reference(v0[s], alpha[s], h, .-cross3(ubar, B), B) for s in eachindex(vbar)]
    u1 = ntuple(c -> sum(weights[s] * v1[s][c] for s in eachindex(vbar)) / nbar, 3)
    return v1, .-cross3(u1, B)
end

@testset "Direct construction, coupled solve and rational oracle" begin
    for T in (Float32, Float64)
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
        # Picard oracle converges far below it. 16x covers the residual-to-
        # unknown conditioning of these small systems plus Float rounding.
        tol = 16 * Float64(r.tolerance) + 256eps(Float64)
        for (i, ps) in enumerate(species), c = 1:3
            @test abs(ps.v[c][1] - Float64(v1[i][c])) <= tol
        end
        for (i, ps) in enumerate(species)
            @test abs(
                mod(ps.x[1][1], one(T)) -
                Float64(mod(x0[i] + Q(h) * (v0[i][1] + v1[i][1]) / 2, Q(1))),
            ) <= tol
        end
        # Uniform Emid => curl = 0 => B unchanged to field rounding.
        for c = 1:3
            @test all(isapprox(st.fields.B[c], B0[c]; rtol = 512eps(T), atol = 512eps(T)))
        end
        # Endpoint Ohm field at a node matches the independent -u1 x B1.
        for c = 1:3
            @test abs(st.fields.E[c][1] - Float64(E1[c])) <= tol
        end
        d = implicit_hybrid_diagnostics(st, species)
        @test d.phase === :synchronous_integer && d.last_solve === st.last_report
        @test d.step == st.step[] == 1 && d.time == st.time[] == h
        before = snapshot(st, species)
        step!(st, species, zero(T))
        @test zero(T) < recommended_dt(st) < T(1)
        @test snapshot(st, species) == before
    end
end

@testset "Implicit timestep resolves the active odd-symbol Hall and gyro scales" begin
    for T in (Float32, Float64), N in (2, 8)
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
    n0, Bx, mass = 1.0, 1 / 2, 2.0
    initial = [1 / 32, 1 / 16]
    for T in (Float32, Float64), sign in (-1, 1), dt in (1 / 128, 1 / 16)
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
        velocity_error = norm(complex.(ps.v[2], ps.v[3]) .- expected[1] .* mode, Inf)
        magnetic_error = norm(complex.(st.fields.B[2], st.fields.B[3]) .- expected[2] .* mode, Inf)
        @info "Implicit hybrid spatial amplification" T sign dt velocity_error magnetic_error tol
        @test velocity_error <= tol
        @test magnetic_error <= tol
        @test maximum(abs, ps.v[1]) <= tol
        @test maximum(abs, st.fields.B[1] .- Bx) <= tol
        @test maximum(abs, st.fields.n .- n0) <= tol
        # A tiny numerical displacement at x=0 may wrap back across the seam.
        @test all(δ -> min(abs(δ), 1 - abs(δ)) <= tol, ps.x[1] .- x0)
    end
end

@testset "Failure leaves public state and prior report intact" begin
    for T in (Float32, Float64)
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
        # A nonzero residual with max_newton = 0 exhausts the bounded solver:
        # the attempt fails as ConvergenceError with state and (empty) report
        # intact.
        st0, species0 = fixture(T)
        st0 = ImplicitHybridStepper(st0.g, st0.model, CIC(), species0; max_newton = 0)
        fill!(st0.fields.B[3], T(1 / 2))
        init!(st0, species0)
        before0 = snapshot(st0, species0)
        @test_throws ImplicitHybridConvergenceError step!(st0, species0, T(1 / 64))
        @test snapshot(st0, species0) == before0
        @test st0.last_report === nothing && iszero(st0.step[])
    end
end

@testset "Linear and backtracking caps fail safely and reuse state" begin
    for T in (Float32, Float64)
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
            # The bounded failure leaves a reusable state: the same stepper
            # accepts a smaller step under the same caps and publishes only then.
            step!(st, species, T(1 / 64))
            @test st.step[] == 1
            @test st.last_report !== nothing
        end
    end
end

@testset "Final residuals are fresh and reproducible" begin
    for T in (Float32, Float64)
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
end

@testset "Jacobian action matches a central residual difference" begin
    for T in (Float32, Float64)
        st, species = fixture(T)
        init!(st, species)
        h = T(1) / 64
        H._implicit_hybrid_stage!(st, species, h)
        w = st.work
        H._implicit_hybrid_residual!(w.residual, st, w.z)
        A = H._ImplicitHybridJacobian(st)
        nv = 3length(w.Ep[1])
        for i in eachindex(w.z)
            A.z_exact[i] = H._exact_rational(w.z[i])
            A.qscale[i] = H._exact_rational(H._implicit_pic_scale(st, i, nv))
        end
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
        plus = w.z .+ delta .* p
        minus = w.z .- delta .* p
        rplus = similar(w.residual)
        rminus = similar(w.residual)
        H._implicit_hybrid_residual!(rplus, st, plus)
        H._implicit_hybrid_residual!(rminus, st, minus)
        central = (rplus .- rminus) ./ (2delta)
        tol = T === Float32 ? T(1e-3) : T(1e-7)
        @test norm(jv - central) <= tol * max(norm(jv), norm(central), one(T))
    end
end

@testset "Checkpoint/archive round-trip continues bitwise" begin
    for T in (Float32, Float64)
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
end
end # module
