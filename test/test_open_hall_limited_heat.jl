using Test
using Random
using HybridPlasmaPIC

const _LimitedQ = Rational{BigInt}

# One node-centred ion per mixed node, at rest, with unit density weight.
# Empty reservoirs keep the ion moments uniform along the periodic y axis.
function _limited_heat_model(::Type{T}, shape, conductivity, pe) where {T}
    op = MixedShockOperators((3, 3), (T(2), T(3)))
    p = ParticleSet{2,T}(prod(op.n))
    for (i, I) in enumerate(CartesianIndices(op.n))
        for d = 1:2
            p.x[d][i] = op.coordinates[d][I[d]]
        end
        p.weight[i] = op.sbp.H[I[1]] * op.dx[2]
    end
    closed = OpenHallReservoir(zero(T), zero(T), zero(T))
    species = [p]
    st = OpenHallHybrid(
        op,
        HybridModel(EvolvingElectrons(T(5 / 3))),
        species,
        [(closed, closed)];
        rng = Xoshiro(29),
        shape,
        max_levels = 2,
        max_births = 4,
        max_particles = 32,
        max_draws = 1024,
        pe = pe(op),
        electron_inflow_pressure = (T(5 / 4), T(9 / 8)),
        electron_conductivity = conductivity,
    )
    return st, species
end

# Independent hand loop for B = 0, n = 1, s(Θ) = 1, electron_mass = 1 and an
# x-only temperature profile. Each node takes a backward and a forward sample;
# an x endpoint reflects to its inward neighbor. With m the harmonic mean,
# g = 2σ(Θk-Θi)/(dx(Θi+Θk)), f = (dy/2)H_i κ g and q = mκ|g|, the limited
# transfer into i is λσ(m/dx)f with λ = cap/(cap+q) and cap = α p_i sqrt(Θ_i).
function _limited_heat_oracle(op, theta, κ, α)
    Q = _LimitedQ
    nx, ny = op.n
    dx, dy = Q(op.dx[1]), Q(op.dx[2])
    power = zeros(Q, op.n)
    entropy = zero(Q)
    samples = NamedTuple{(:factor, :flux, :cap),NTuple{3,Q}}[]
    for j = 1:ny, i = 1:nx, direction in (-1, 1)
        σ = (i == 1 && direction < 0) || (i == nx && direction > 0) ? -direction : direction
        k = i + σ
        θi, θk = theta[i], theta[k]
        m = 2θi * θk / (θi + θk)
        g = 2σ * (θk - θi) / (dx * (θi + θk))
        f = dy / 2 * Q(op.sbp.H[i]) * κ * g
        q = m * κ * abs(g)
        factor, cap = if α === nothing
            one(Q), zero(Q)
        else
            root = Q(isqrt(numerator(θi)))
            # Each chosen temperature is an integer square, so the rounded
            # root inside the kernel is exact.
            @assert denominator(θi) == 1 && root^2 == θi
            c = α * θi * root
            c / (c + q), c
        end
        transfer = factor * σ * m / dx * f
        power[i, j] += transfer
        power[k, j] -= transfer
        entropy += g * factor * f
        push!(samples, (factor = factor, flux = q, cap = cap))
    end
    return power, entropy, samples
end

@testset "Open Hall flux-limited aligned heat admission" begin
    for T in (Float32, Float64)
        aligned = HybridPlasmaPIC._open_hall_aligned_conductivity
        base = (
            parallel = one(T),
            perpendicular = T(1 / 2),
            reference_temperature = T(1 / 2),
            magnetic_scale = one(T),
        )
        full = merge(base, (electron_mass = one(T), alpha = T(1 / 4)))
        @test aligned(base, T) == base
        @test aligned(base, T; allow_limit = true) == base
        limited = aligned(full, T; allow_limit = true)
        @test keys(limited) == (
            :parallel,
            :perpendicular,
            :reference_temperature,
            :magnetic_scale,
            :electron_mass,
            :alpha,
        )
        @test limited == full
        # Key order in the input does not change the bound coefficient tuple.
        swapped = merge((alpha = T(1 / 4), electron_mass = one(T)), base)
        @test aligned(swapped, T; allow_limit = true) === limited
        # Native pencils call without allow_limit and must keep rejecting it.
        @test_throws ArgumentError aligned(full, T)
        @test_throws ArgumentError aligned(merge(base, (alpha = one(T),)), T)
        @test_throws ArgumentError aligned(
            merge(base, (electron_mass = one(T),)),
            T;
            allow_limit = true,
        )
        @test_throws ArgumentError aligned(merge(base, (alpha = one(T),)), T; allow_limit = true)
        @test_throws ArgumentError aligned(merge(full, (extra = one(T),)), T; allow_limit = true)
        for bad in (zero(T), -one(T), T(Inf), T(NaN))
            @test_throws ArgumentError aligned(
                merge(full, (electron_mass = bad,)),
                T;
                allow_limit = true,
            )
            @test_throws ArgumentError aligned(merge(full, (alpha = bad,)), T; allow_limit = true)
        end
        if T === Float32
            # A positive Float64 that underflows at grid precision is rejected.
            @test_throws ArgumentError aligned(
                merge(full, (electron_mass = 1e-50,)),
                T;
                allow_limit = true,
            )
        end
        pe(op) = fill(one(T), op.n)
        @test_throws ArgumentError _limited_heat_model(
            T,
            CIC(),
            merge(base, (alpha = one(T),)),
            pe,
        )
        @test_throws ArgumentError _limited_heat_model(
            T,
            CIC(),
            merge(full, (electron_mass = zero(T),)),
            pe,
        )
        @test !HybridPlasmaPIC._open_hall_limited_conduction(nothing)
        # Zero conductivities still disable the whole law.
        disabled = merge(full, (parallel = zero(T), perpendicular = zero(T)))
        st, _ = _limited_heat_model(T, CIC(), disabled, pe)
        @test HybridPlasmaPIC._open_hall_conduction(st) === nothing
        @test HybridPlasmaPIC._open_hall_checkpoint_schema(st) == 2
    end
end

@testset "Open Hall flux-limited aligned heat exact kernel" begin
    for T in (Float32, Float64)
        Q = _LimitedQ
        theta = (Q(4), Q(1), Q(9))
        κ = one(Q)
        base = (
            parallel = one(T),
            perpendicular = T(1 / 2),
            reference_temperature = T(1 / 2),
            magnetic_scale = one(T),
        )
        limited_spec = merge(base, (electron_mass = one(T), alpha = T(1 / 4)))
        profile(op) = T[theta[I[1]] for I in CartesianIndices(op.n)]
        st, _ = _limited_heat_model(T, CIC(), limited_spec, profile)
        op = st.op
        pe = profile(op)
        density = ones(T, op.n)
        B = ntuple(_ -> zeros(T, op.n), 3)
        work(spec) = HybridPlasmaPIC._open_hall_make_conduction(op, spec)
        edges!(conduction) =
            HybridPlasmaPIC._open_hall_aligned_edges!(st, conduction, pe, density, B)

        limited = work(limited_spec)
        @test HybridPlasmaPIC._open_hall_limited_conduction(limited)
        @test HybridPlasmaPIC._open_hall_conductive_policy(limited) ===
              :insulated_limited_spitzer_entropy_edges_v1
        entropy = edges!(limited)
        power, expected_entropy, samples = _limited_heat_oracle(op, theta, κ, Q(1 // 4))
        @test limited.power == power
        @test entropy == expected_entropy
        @test iszero(sum(limited.power))
        @test entropy > 0
        @test all(s -> s.factor * s.flux < s.cap, samples)
        # The interior cold node saturates strongly: cap 1/4 against q = 48/25.
        @test minimum(s -> s.factor, samples) < 1 // 4

        unlimited = work(base)
        @test !HybridPlasmaPIC._open_hall_limited_conduction(unlimited)
        @test HybridPlasmaPIC._open_hall_conductive_policy(unlimited) ===
              :insulated_spitzer_entropy_edges_v1
        unlimited_entropy = edges!(unlimited)
        classical, classical_entropy, _ = _limited_heat_oracle(op, theta, κ, nothing)
        @test unlimited.power == classical
        @test unlimited_entropy == classical_entropy
        @test limited.power != unlimited.power
        @test entropy < unlimited_entropy

        # A huge alpha recovers the classical law to within a relative 1e-20.
        loose = work(merge(base, (electron_mass = one(T), alpha = T(1e30))))
        loose_entropy = edges!(loose)
        scale = maximum(abs, unlimited.power)
        @test loose.power != unlimited.power
        @test maximum(abs, loose.power .- unlimited.power) <= scale / big(10)^20
        @test abs(loose_entropy - unlimited_entropy) <= unlimited_entropy / big(10)^20
        @test loose_entropy < unlimited_entropy
    end
end

@testset "Open Hall flux-limited aligned heat step and restart" begin
    for T in (Float32, Float64), shape in (CIC(), TSC())
        base = (
            parallel = T(1 / 16),
            perpendicular = T(1 / 32),
            reference_temperature = T(1 / 2),
            magnetic_scale = one(T),
        )
        limited_spec = merge(base, (electron_mass = one(T), alpha = T(1 / 64)))
        # Pressure varies only along x, so the stage temperature gradient does too.
        profile(op) = T[(T(5 / 4), one(T), T(9 / 8))[I[1]] for I in CartesianIndices(op.n)]
        st, species = _limited_heat_model(T, shape, limited_spec, profile)
        reference, reference_species = _limited_heat_model(T, shape, base, profile)
        schema = shape isa CIC ? 19 : 20
        @test HybridPlasmaPIC._open_hall_checkpoint_schema(st) == schema
        @test HybridPlasmaPIC._open_hall_checkpoint_schema(reference) == (shape isa CIC ? 7 : 14)
        config = HybridPlasmaPIC._open_hall_thermal_config(st.thermal)
        @test config.conductive_policy === :insulated_limited_spitzer_entropy_edges_v1
        @test config.electron_conductivity === HybridPlasmaPIC._open_hall_conduction(st).coefficient
        @test config.electron_conductivity.alpha == T(1 / 64)
        @test config.electron_conductivity.electron_mass == one(T)

        h = T(1 / 8)
        init!(st, species)
        init!(reference, reference_species)
        step!(st, species, h)
        step!(reference, reference_species, h)
        @test st.step[] == 1 && reference.step[] == 1
        history = HybridPlasmaPIC._open_hall_conduction(st).history[]
        classical = HybridPlasmaPIC._open_hall_conduction(reference).history[]
        @test history.last.ideal_entropy > 0
        @test history.cumulative.ideal_entropy == history.last.ideal_entropy
        # Saturation lowers the dissipation of the same initial state.
        @test history.last.ideal_entropy < classical.last.ideal_entropy
        @test all(>(zero(T)), st.fields.pe)
        diagnostics = open_hall_diagnostics(st)
        @test diagnostics.electron_pressure.conduction.coefficient.alpha == T(1 / 64)

        ledger(x) = map(name -> getfield(x, name), fieldnames(typeof(x)))
        snapshot() = (
            x = map(copy, species[1].x),
            v = map(copy, species[1].v),
            weight = copy(species[1].weight),
            id = copy(species[1].id),
            fields = deepcopy(HybridPlasmaPIC._hybrid_field_state(st.fields)),
            time = st.time[],
            step = st.step[],
            last_dt = st.last_dt[],
            conduction = map(
                ledger,
                (
                    HybridPlasmaPIC._open_hall_conduction(st).history[].last,
                    HybridPlasmaPIC._open_hall_conduction(st).history[].cumulative,
                ),
            ),
            thermal = map(ledger, (st.thermal.history[].last, st.thermal.history[].cumulative)),
            future = rand(deepcopy(st.rng), UInt64, 4),
        )
        mktempdir() do directory
            checkpoint = joinpath(directory, "limited.bin")
            save_checkpoint(checkpoint, st, species)
            saved = snapshot()
            step!(st, species, h)
            @test st.step[] == 2
            @test !isequal(snapshot(), saved)
            load_checkpoint!(st, species, checkpoint)
            @test isequal(snapshot(), saved)
            # The unlimited model binds a different schema and configuration.
            before = reference.step[]
            @test_throws ArgumentError load_checkpoint!(reference, reference_species, checkpoint)
            @test reference.step[] == before
        end
    end
end
