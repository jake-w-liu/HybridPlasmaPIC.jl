module ImplicitHybridSubcycleTests
using HybridPlasmaPIC, Test, Serialization, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

record_values(r) =
    NamedTuple{fieldnames(typeof(r))}(ntuple(i -> getfield(r, i), fieldcount(typeof(r))))
report_values(::Nothing) = nothing
report_values(r::ImplicitHybridSolveReport) = record_values(r)
report_values(r::NamedTuple) =
    (solver = record_values(r.solver), pressure = record_values(r.pressure))

function snapshot(st, species)
    return deepcopy((
        fields = H._hybrid_field_state(st.fields),
        floor = st.fields.floor_count[],
        populations = [
            (x = ps.x, v = ps.v, weight = ps.weight, id = ps.id, tag = ps.tag, q = ps.q, m = ps.m)
            for ps in species
        ],
        counts = st._population_counts,
        phase = (st.initialized[], st.time[], st.step[], st.last_dt[]),
        report = report_values(st.last_report),
    ))
end

# Uniform node lattice, as in test_implicit_hybrid.jl: CIC deposits a uniform
# density from any common translation of it, so n, ui, E = -ui×B, J = 0 and
# grad(pe) = 0 stay uniform and every particle of a species sees the same fields.
function lattice(::Type{T}; Te = T(1 / 64), masses = (2, 5), cells = 8, kwargs...) where {T}
    g = FourierGrid((cells,), (one(T),))
    species = [ParticleSet{1,T}(cells; q = one(T), m = T(m)) for m in masses]
    dx = g.L[1] / g.n[1]
    for (k, ps) in enumerate(species)
        ps.x[1] .= [T((p - 1) * dx) for p = 1:cells]
        fill!(ps.weight, one(T))
        for c = 1:3
            fill!(ps.v[c], T(0.03 * c * k + 0.01 * (c == 3 ? -1 : 1)))
        end
    end
    model = HybridModel(IsothermalElectrons(Te); nfloor = T(1e-6))
    st = ImplicitHybridStepper(g, model, CIC(), species; kwargs...)
    fill!(st.fields.B[3], T(1 / 2))
    return st, species
end

# The four-node evolving-pressure fixture of test_implicit_hybrid_pressure.jl (1D).
function pressure_lattice(::Type{T}; kwargs...) where {T}
    g = FourierGrid((4,), (T(4),))
    species = [ParticleSet{1,T}(4; q = one(T), m = T(2)), ParticleSet{1,T}(4; q = T(2), m = T(5))]
    sine, cosine = T[0, 1, 0, -1], T[1, 0, -1, 0]
    for (s, ps) in enumerate(species), p = 1:4
        ps.x[1][p] = T(p - 1)
        ps.weight[p] = s == 1 ? T(1 / 2) : T(1 / 4)
        for c = 1:3
            ps.v[c][p] = (s == 1 ? T(1 / 16) : -T(1 / 32)) * sine[p]
        end
    end
    st = ImplicitHybridStepper(g, HybridModel(EvolvingElectrons(T(2))), CIC(), species; kwargs...)
    for I = 1:4
        st.fields.pe[I] = one(T) + (cosine[I] + sine[I] / 2) / T(32)
        st.fields.B[1][I] = T(1 / 4)
        st.fields.B[2][I] = cosine[I] / 16
        st.fields.B[3][I] = T(1 / 2) + sine[I] / 16
    end
    return st, species
end

# A random 32-cell two-species state with a sinusoidal guide field (the
# nonlinear fixture of test_implicit_hybrid.jl), optionally with pressure.
function random_state(::Type{T}, closure; kwargs...) where {T}
    cells = 32
    g = FourierGrid((cells,), (one(T),))
    species = [ParticleSet{1,T}(cells; q = one(T), m = T(m)) for m in (2, 5)]
    rng = MersenneTwister(7)
    for (k, ps) in enumerate(species)
        for p = 1:cells
            ps.x[1][p] = T(rand(rng))
            for c = 1:3
                ps.v[c][p] = T(0.1 * (rand(rng) - 0.5) + 0.05 * c * k)
            end
            ps.weight[p] = T(1 + 0.1 * (rand(rng) - 0.5))
        end
    end
    model = HybridModel(closure; nfloor = T(1e-6))
    st = ImplicitHybridStepper(g, model, CIC(), species; kwargs...)
    for I in eachindex(st.fields.B[3])
        x = (I - 1) / cells
        st.fields.B[3][I] = T(0.5 + 0.1 * sin(2π * x))
        closure isa EvolvingElectrons && (st.fields.pe[I] = T(1 + 0.1 * cos(2π * x)))
    end
    return st, species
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

# Independent fixed point of the subcycled equations on the uniform lattice:
#   v^k_s = Boris_tau(v^(k-1)_s; Emid, B0),  tau = h/N,  Emid = -ubar×B0,
#   ubar = sum_s q_s n_s (1/N) sum_k (v^(k-1)_s + v^k_s)/2 / sum_s q_s n_s.
# B1 = B0 because Emid is uniform. Picard iteration in 256-bit BigFloat shares
# no code with the Newton/GMRES owner and contracts for these small gyro
# angles; 200 sweeps leave a defect far below any Float64 solve tolerance.
function substep_oracle(v0, charge_mass, ns, B0, h, N)
    return setprecision(BigFloat, 256) do
        F(x) = BigFloat(Q(x))
        alpha = [F(q) / F(m) for (q, m) in charge_mass]
        weights = [F(q) * F(n) for ((q, m), n) in zip(charge_mass, ns)]
        nbar = sum(weights)
        B = map(F, B0)
        tau = F(h) / N
        chains = [[map(F, v0[s]) for _ = 0:N] for s in eachindex(v0)]
        mean_velocity(s) =
            ntuple(c -> sum((chains[s][k][c] + chains[s][k+1][c]) / 2 for k = 1:N) / N, 3)
        flow() =
            ntuple(c -> sum(weights[s] * mean_velocity(s)[c] for s in eachindex(chains)) / nbar, 3)
        for _ = 1:200
            E = .-cross3(flow(), B)
            for s in eachindex(chains), k = 1:N
                chains[s][k+1] = boris_reference(chains[s][k], alpha[s], tau, E, B)
            end
        end
        v1 = [chains[s][N+1] for s in eachindex(chains)]
        shift = [tau * N * mean_velocity(s)[1] for s in eachindex(chains)]
        u1 = ntuple(c -> sum(weights[s] * v1[s][c] for s in eachindex(chains)) / nbar, 3)
        E1 = .-cross3(u1, B)
        return ([Float64.(v) for v in v1], Float64.(mod.(shift, 1)), Float64.(E1))
    end
end

@testset "Explicit subcycles=1 equals the default stepper bitwise" begin
    for T in (Float32, Float64)
        cases = (
            (; kwargs...) -> random_state(T, IsothermalElectrons(T(1 / 64)); kwargs...),
            (; kwargs...) -> pressure_lattice(T; kwargs...),
        )
        for make in cases
            reference, reference_species = make()
            explicit, explicit_species = make(; subcycles = 1)
            @test reference.subcycles === explicit.subcycles === 1
            for (st, species) in ((reference, reference_species), (explicit, explicit_species))
                init!(st, species)
                step!(st, species, T(1 / 64))
                step!(st, species, T(1 / 128))
            end
            @test explicit.step[] == 2
            @test isequal(
                snapshot(explicit, explicit_species),
                snapshot(reference, reference_species),
            )
            a = H._implicit_hybrid_configuration(explicit)
            b = H._implicit_hybrid_configuration(reference)
            @test typeof(a) === typeof(b) && isequal(a, b)
            @test !haskey(a, :subcycles) && a.quadrature_policy === :lifted_single_midpoint_v1
            @test H._implicit_hybrid_checkpoint_schema(explicit) ===
                  H._implicit_hybrid_checkpoint_schema(reference)
        end
    end
end

@testset "Substep oracle and momentum invariant on the uniform lattice" begin
    for T in (Float32, Float64), N in (2, 4)
        st, species = lattice(T; subcycles = N)
        init!(st, species)
        B0 = (st.fields.B[1][1], st.fields.B[2][1], st.fields.B[3][1])
        B0_grid = map(copy, st.fields.B)
        v0 = [Tuple(ps.v[c][1] for c = 1:3) for ps in species]
        x0 = [copy(ps.x[1]) for ps in species]
        momentum(populations) = ntuple(
            c -> sum(
                Q(ps.m) * sum(Q(ps.weight[p]) * Q(ps.v[c][p]) for p in eachindex(ps.weight)) for
                ps in populations
            ),
            3,
        )
        P0 = momentum(species)
        h = T(1 / 8)
        step!(st, species, h)
        r = st.last_report
        @test length(st.work.Ep[1]) == N * sum(nparticles, species)
        @test r.velocity_residual <= r.tolerance && r.magnetic_residual <= r.tolerance
        qm = [(ps.q, ps.m) for ps in species]
        ns = [nparticles(ps) for ps in species]
        v1, shift, E1 = substep_oracle(v0, qm, ns, B0, h, N)
        # Each accepted substep row is within `tolerance` of the represented
        # Boris map; the rotations do not amplify, so N rows add at most N
        # residual budgets. 16x covers residual-to-unknown conditioning.
        tol = 16 * N * Float64(r.tolerance) + 256eps(Float64)
        for (s, ps) in enumerate(species), c = 1:3
            @test all(v -> abs(v - v1[s][c]) <= tol, ps.v[c])
        end
        for (s, ps) in enumerate(species), p in eachindex(ps.weight)
            expected = mod(Float64(x0[s][p]) + shift[s], 1.0)
            delta = abs(Float64(ps.x[1][p]) - expected)
            @test min(delta, 1 - delta) <= tol
        end
        for c = 1:3
            @test all(isapprox(st.fields.B[c], B0_grid[c]; rtol = 512eps(T), atol = 512eps(T)))
            @test abs(st.fields.E[c][1] - E1[c]) <= tol
        end
        # Summing the substep equations over k and species with weights m_s*W_s,
        # sum_s q_s W_s (N*Emid + sum_k vbar_k×B) = N*nbar*(Emid + ubar×B) = 0:
        # the total ion momentum is invariant while each species rotates.
        P1 = momentum(species)
        Sv = Float64(r.velocity_scale)
        mass = sum(ps -> Float64(ps.m) * sum(Float64, ps.weight), species)
        bound = 4 * N * (Float64(r.tolerance) + 64eps(T)) * Sv * mass
        @test all(c -> abs(Float64(P1[c] - P0[c])) <= bound, 1:3)
        if T === Float64
            change = maximum(s -> maximum(c -> abs(species[s].v[c][1] - v0[s][c]), 1:3), 1:2)
            @test change > 1000 * bound / mass
        end
    end
end

@testset "Subcycled work receipt: Boris energy and deposit/gather duality" begin
    T, N = Float64, 4
    st, species = random_state(T, EvolvingElectrons(T(5 / 3)); subcycles = N)
    init!(st, species)
    h = T(1 / 64)
    step!(st, species, h)
    r, w = st.last_report, st.work
    p = r.pressure
    @test p.energy_change == p.delta_kinetic + p.delta_magnetic + p.delta_electron == sum(p.defects)
    nv = 3length(w.Ep[1])
    @test nv == 3N * sum(ps -> length(ps.weight), w.old_species)
    # The accepted residual is a pure function of the old state and unknown.
    stored, fresh = copy(w.residual), similar(w.residual)
    metrics = H._implicit_hybrid_residual!(fresh, st, w.z)
    @test fresh == stored
    @test metrics[1] == r.solver.velocity_residual && maximum(metrics) <= r.solver.tolerance

    tol, Sv = Float64(r.solver.tolerance), Float64(r.solver.velocity_scale)
    vmax = max(
        maximum(abs, view(w.z, 1:nv)),
        maximum(ps -> maximum(c -> maximum(abs, ps.v[c]), 1:3), w.old_species),
    )
    Emax = maximum(c -> maximum(abs, w.Ep[c]), 1:3)
    Bmax = maximum(c -> maximum(abs, w.Bp[c]), 1:3)
    alpha = maximum(ps -> Float64(ps.q) / Float64(ps.m), w.old_species)
    mass = sum(ps -> Float64(ps.m) * sum(Float64, ps.weight), w.old_species)
    tau = Float64(h) / N
    # Per substep, with b the exact Boris image and r = v^k - b, the identity
    # |b|^2-|v^(k-1)|^2 = 2*alpha*tau*((v^(k-1)+b)/2)⋅E leaves
    # m*w*(vbar⋅r + alpha*tau*(r/2)⋅(((v^(k-1)+b)/2)×B)) in deltaK - Wp.
    # |r| is at most the row tolerance plus Boris rounding.
    reach = vmax + tol * Sv + tau * alpha * (Emax + 2vmax * Bmax)
    bound1 = 4 * 3N * mass * reach * (tol * Sv + 8eps(T) * max(vmax, 1.0))
    @test abs(Float64(p.defects[1])) <= bound1
    # Wp - Wi differs only by deposit, gather and mean rounding: CIC gather is
    # the transpose of deposition and sum_k tau*q*w*vbar_k*S = h*V*Mbar. The
    # absolute scale bounds every gathered |sum_nodes S*E| by the grid maximum.
    @test st.work.ion_electric === nothing
    Egrid = ntuple(c -> maximum(abs, w.midpoint.E[c]), 3)
    work_scale = 0.0
    base = 0
    for ps in w.old_species
        n = length(ps.weight)
        for k = 1:N
            block = base + (k - 1) * 3n
            for j = 1:n, c = 1:3
                previous = k == 1 ? Float64(ps.v[c][j]) : Float64(w.z[block-3n+(c-1)*n+j])
                vbar = (previous + Float64(w.z[block+(c-1)*n+j])) / 2
                work_scale +=
                    tau * Float64(ps.q) * Float64(ps.weight[j]) * abs(vbar) * Float64(Egrid[c])
            end
        end
        base += 3N * n
    end
    # Generous count of rounded summands and products per represented cell sum.
    terms = 2 * 3N * sum(ps -> length(ps.weight), w.old_species) + 16
    bound2 = 2 * terms * eps(T) * work_scale
    @test abs(Float64(p.defects[2])) <= bound2
    # Both gates stay well below the absolute work scale, so neither is vacuous.
    @test bound1 + bound2 < work_scale / 16
end

@testset "Schemas 10 and 11 raw/archive continuation and cross-N rejection" begin
    for T in (Float32, Float64)
        cases = (
            (10, (; kwargs...) -> lattice(T; kwargs...)),
            (11, (; kwargs...) -> pressure_lattice(T; kwargs...)),
        )
        for (schema, make) in cases
            st, species = make(; subcycles = 2)
            init!(st, species)
            step!(st, species, T(1 / 64))
            step!(st, species, T(1 / 128))
            mktempdir() do directory
                raw, archive = joinpath(directory, "sub.chk"), joinpath(directory, "sub.run")
                save_checkpoint(raw, st, species)
                archive_run(archive, st, species; rng_seed = 0x5ab)
                saved = deserialize(raw)
                @test saved.schema === schema && saved.integrator === :implicit_hybrid_midpoint
                @test saved.configuration.subcycles === 2
                @test saved.configuration.quadrature_policy ===
                      :orbit_averaged_power_two_substep_midpoint_v1
                expected = snapshot(st, species)
                restored = Any[]
                for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                    destination, destination_species = make(; subcycles = 2)
                    load!(destination, destination_species, path)
                    @test isequal(snapshot(destination, destination_species), expected)
                    push!(restored, (destination, destination_species))
                    for other in (1, 4)
                        mismatch, mismatch_species = make(; subcycles = other)
                        before = snapshot(mismatch, mismatch_species)
                        @test_throws ArgumentError load!(mismatch, mismatch_species, path)
                        @test isequal(snapshot(mismatch, mismatch_species), before)
                    end
                end
                for h in (T(3 / 256), zero(T), T(1 / 256))
                    step!(st, species, h)
                    for (destination, destination_species) in restored
                        step!(destination, destination_species, h)
                        @test isequal(
                            snapshot(destination, destination_species),
                            snapshot(st, species),
                        )
                    end
                end
                single, single_species = make()
                init!(single, single_species)
                step!(single, single_species, T(1 / 64))
                single_path = joinpath(directory, "single.chk")
                save_checkpoint(single_path, single, single_species)
                @test deserialize(single_path).schema === schema - 9
                subcycled, subcycled_species = make(; subcycles = 2)
                before = snapshot(subcycled, subcycled_species)
                @test_throws ArgumentError load_checkpoint!(
                    subcycled,
                    subcycled_species,
                    single_path,
                )
                @test isequal(snapshot(subcycled, subcycled_species), before)
            end
        end
    end
    T = Float64
    for (closure, bases) in (
            (IsothermalElectrons(T(1 / 64)), (1, 3, 5)),
            (EvolvingElectrons(T(2)), (2, 4, 6)),
            (TransportElectrons(T(2)), (7, 8, 9)),
        ),
        (preconditioner, base) in zip((:identity, :hall, :hall_advection), bases),
        N in (1, 2, 8)

        g = FourierGrid((4,), (T(4),))
        species = [ParticleSet{1,T}(4; q = one(T), m = T(2))]
        # The keyword constructor leaves positions uninitialized; the stepper
        # constructor rejects non-finite positions.
        copyto!(species[1].x[1], T[0, 1, 2, 3])
        model =
            closure isa TransportElectrons ? HybridModel(closure; η = 1e-3) : HybridModel(closure)
        st = ImplicitHybridStepper(g, model, CIC(), species; preconditioner, subcycles = N)
        @test H._implicit_hybrid_checkpoint_schema(st) == (N == 1 ? base : base + 9)
        @test length(st.work.Ep[1]) == 4N
        @test length(st.work.z) == 3N * 4 + (closure isa IsothermalElectrons ? 12 : 16)
    end
end

@testset "Subcycle admission and timestep advice" begin
    for T in (Float32, Float64)
        for bad in (0, 3, -2, 6, 2.0, true, big(2)^70, typemax(Int))
            @test_throws ArgumentError lattice(T; subcycles = bad)
        end
        @test lattice(T; subcycles = Int32(4))[1].subcycles === 4

        # A resolved full step whose quarter substep is not resolved is
        # rejected before staging, leaving state and report untouched.
        st, species = lattice(T; subcycles = 4)
        init!(st, species)
        before = snapshot(st, species)
        failure = try
            step!(st, species, 4floatmin(T))
            nothing
        catch err
            err
        end
        @test failure isa ArgumentError && occursin("substep", sprint(showerror, failure))
        @test isequal(snapshot(st, species), before)

        # Two nodes have no odd Fourier symbol and B = 0, so particle travel,
        # 4/(1/2) per unit time, is the only rate: safety/rate = N/32.
        for N in (1, 4)
            st, species = lattice(T; Te = zero(T), masses = (2,), cells = 2, subcycles = N)
            for ps in species, v in ps.v
                fill!(v, zero(T))
            end
            foreach(a -> fill!(a, zero(T)), st.fields.B)
            species[1].v[1][1] = T(4)
            init!(st, species)
            @test isapprox(recommended_dt(st), T(N / 32); rtol = 32eps(T))
            if N == 4
                @test recommended_dt(st; max_dt = 8floatmin(T)) == 8floatmin(T)
                @test iszero(recommended_dt(st; max_dt = 4floatmin(T)))
            end
        end

        # With a guide field along k the coupled-wave rate dominates even the
        # undivided gyro rate, so subcycling leaves the advice at the wave cap.
        st, species = lattice(T; Te = zero(T), masses = (2,), cells = 8, subcycles = 4)
        for ps in species, v in ps.v
            fill!(v, zero(T))
        end
        foreach(a -> fill!(a, zero(T)), st.fields.B)
        fill!(st.fields.B[1], T(4))
        init!(st, species)
        k, n, alpha, B = 6π, 8.0, 0.5, 4.0
        half_hall = k^2 * B / (2n)
        wave = half_hall + hypot(half_hall, k * B * sqrt(alpha / n))
        @test isapprox(recommended_dt(st), T(0.25 / wave); rtol = 32eps(T))
    end
end
end # module
