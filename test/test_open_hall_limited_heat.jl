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

# Exact heat gained by every cell from the stored edge transfers.
function _limited_heat_power(work)
    none = map(_ -> nothing, work.transfer)
    return map(CartesianIndices(first(work.transfer))) do I
        edges = HybridPlasmaPIC._open_hall_cell_heat(work.transfer, none, I)
        sum(pair -> _LimitedQ(pair[1]) + _LimitedQ(pair[2]), Iterators.flatten(edges))
    end
end

function _limited_heat_edges!(work, pe, density, B = ntuple(_ -> zero(pe), 3))
    none = map(_ -> nothing, work.transfer)
    total =
        HybridPlasmaPIC._open_hall_heat_edges!(work.transfer, none, work.law, pe, density, B, none)
    return HybridPlasmaPIC._exact_rational(total)
end

# Each transfer and entropy term is a double-double within a few units of 2^-106.
const _LIMITED_ROUNDING = _LimitedQ(1 // big(2)^98)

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

# Coefficient tuples shared by the testsets below.
_limited_heat_base(::Type{T}, parallel, perpendicular) where {T} = (
    parallel = T(parallel),
    perpendicular = T(perpendicular),
    reference_temperature = T(1 / 2),
    magnetic_scale = one(T),
)

@testset "Open Hall flux-limited aligned heat admission" begin
    T = Float64
    aligned = HybridPlasmaPIC._open_hall_aligned_conductivity
    base = _limited_heat_base(T, 1, 1 / 2)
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
    # The low-level parser requires explicit admission of saturation.
    @test_throws ArgumentError aligned(full, T)
    # Incomplete or extra limiter keys.
    @test_throws ArgumentError aligned(merge(base, (alpha = one(T),)), T; allow_limit = true)
    @test_throws ArgumentError aligned(merge(full, (extra = one(T),)), T; allow_limit = true)
    # Non-positive or non-finite limiter coefficients.
    @test_throws ArgumentError aligned(
        merge(full, (electron_mass = zero(T),)),
        T;
        allow_limit = true,
    )
    @test_throws ArgumentError aligned(merge(full, (alpha = T(NaN),)), T; allow_limit = true)
    # A positive Float64 that underflows at Float32 grid precision is rejected.
    full32 = merge(_limited_heat_base(Float32, 1, 1 / 2), (electron_mass = 1e-50, alpha = 0.25f0))
    @test_throws ArgumentError aligned(full32, Float32; allow_limit = true)
    pe(op) = fill(one(T), op.n)
    @test_throws ArgumentError _limited_heat_model(T, CIC(), merge(base, (alpha = one(T),)), pe)
    @test !HybridPlasmaPIC._open_hall_limited_conduction(nothing)
    # Zero conductivities still disable the whole law.
    disabled = merge(full, (parallel = zero(T), perpendicular = zero(T)))
    st, _ = _limited_heat_model(T, CIC(), disabled, pe)
    @test HybridPlasmaPIC._open_hall_conduction(st) === nothing
    @test HybridPlasmaPIC._open_hall_checkpoint_schema(st) == 2
end

@testset "Open Hall flux-limited aligned heat exact kernel" begin
    T = Float64
    Q = _LimitedQ
    theta = (Q(4), Q(1), Q(9))
    κ = one(Q)
    base = _limited_heat_base(T, 1, 1 / 2)
    limited_spec = merge(base, (electron_mass = one(T), alpha = T(1 / 4)))
    profile(op) = T[theta[I[1]] for I in CartesianIndices(op.n)]
    st, _ = _limited_heat_model(T, CIC(), limited_spec, profile)
    op = st.op
    pe = profile(op)
    density = ones(T, op.n)
    B = ntuple(_ -> zeros(T, op.n), 3)
    work(spec) = HybridPlasmaPIC._open_hall_make_conduction(op, spec)
    edges!(conduction) = _limited_heat_edges!(conduction, pe, density, B)

    limited = work(limited_spec)
    @test HybridPlasmaPIC._open_hall_limited_conduction(limited)
    @test HybridPlasmaPIC._open_hall_conductive_policy(limited) ===
          :insulated_limited_spitzer_entropy_edges_v1
    entropy = edges!(limited)
    power, expected_entropy, samples = _limited_heat_oracle(op, theta, κ, Q(1 // 4))
    gained, scale = _limited_heat_power(limited), maximum(abs, power)
    @test maximum(abs, gained .- power) <= scale * _LIMITED_ROUNDING
    @test abs(entropy - expected_entropy) <= expected_entropy * _LIMITED_ROUNDING
    @test iszero(sum(gained))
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
    unlimited_power, classical_scale = _limited_heat_power(unlimited), maximum(abs, classical)
    @test maximum(abs, unlimited_power .- classical) <= classical_scale * _LIMITED_ROUNDING
    @test abs(unlimited_entropy - classical_entropy) <= classical_entropy * _LIMITED_ROUNDING
    @test entropy < unlimited_entropy

    # A huge alpha recovers the classical law to within a relative 1e-20.
    loose = work(merge(base, (electron_mass = one(T), alpha = T(1e25))))
    loose_entropy = edges!(loose)
    loose_power = _limited_heat_power(loose)
    @test loose_power != unlimited_power
    @test maximum(abs, loose_power .- unlimited_power) <= classical_scale / big(10)^20
    @test abs(loose_entropy - unlimited_entropy) <= unlimited_entropy / big(10)^20
    @test loose_entropy < unlimited_entropy
end

@testset "Open Hall heat along grid axes" begin
    Q = _LimitedQ
    conductivity = (1.0, 0.5)
    st, _ = _limited_heat_model(Float64, CIC(), conductivity, op -> ones(op.n))
    op, rng = st.op, Xoshiro(31)
    dx, dy = Q.(op.dx)
    along_x = [((i, j), (i + 1, j), dy / dx) for i = 1:2 for j = 1:3]
    along_y = [((i, j), (i, mod1(j + 1, 3)), Q(op.sbp.H[i]) / dy / 2) for i = 1:3 for j = 1:3]
    work = HybridPlasmaPIC._open_hall_make_conduction(op, conductivity)
    # Ordinary and nearly equal temperatures, then a pressure outside the fast range.
    for (spread, size) in ((1.0, 1.0), (1.0e-14, 1.0), (1.0, 1.0e-80))
        pe, density = size .* (1 .+ spread .* rand(rng, 3, 3)), 1 .+ spread .* rand(rng, 3, 3)
        entropy = _limited_heat_edges!(work, pe, density)
        theta = Q.(pe) ./ Q.(density)
        power, expected = zeros(Q, 3, 3), zero(Q)
        for (axis, edges) in enumerate((along_x, along_y)), (a, b, conductance) in edges
            jump = theta[b...] - theta[a...]
            transfer = conductance * jump
            stored = sum(Q, work.transfer[axis][a...])
            @test abs(stored - transfer) <= abs(transfer) * _LIMITED_ROUNDING
            power[a...] += stored
            power[b...] -= stored
            expected += transfer * jump / (theta[a...] * theta[b...])
        end
        @test _limited_heat_power(work) == power && iszero(sum(power))
        @test abs(entropy - expected) <= expected * _LIMITED_ROUNDING && entropy > 0
        # An unrounded sum needs about 100 bits for each of the nine temperatures.
        size == 1 && @test ndigits(denominator(entropy); base = 2) <= 256
    end
end

# One node sample of the field-aligned law against its rational form, including
# temperatures whose rounded square root is exact.
@testset "Open Hall field-aligned sample in $T" for T in (Float32, Float64)
    H, Q = HybridPlasmaPIC, _LimitedQ
    op, rng = MixedShockOperators((5, 4, 4), (T(1), T(2), T(3))), Xoshiro(37)
    base = (parallel = T(1), perpendicular = T(1 / 64), reference_temperature = T(3 / 2))
    for limit in (NamedTuple(), (electron_mass = T(1 / 4), alpha = T(1 / 16)))
        law = H._open_hall_heat_law(op, merge(base, (magnetic_scale = T(1 / 8),), limit))
        settled = 0
        for k = 1:200
            draw() = k % 4 == 0 ? T(rand(rng, (1, 4, 9))) / 4 : 1 + rand(rng, T)
            p, n = draw(), k % 4 == 0 ? one(T) : draw()
            fields = ntuple(_ -> fill(randn(rng, T), 1), 3)
            neighbors = ntuple(d -> (rand(rng, (-1, 1)), Float64(draw()), Float64(draw())), 3)
            field = map(b -> Float64(only(b)), fields)
            pair, created, certain =
                H._open_hall_aligned_sample(law, 2, Float64(p), Float64(n), field, neighbors)
            exact, entropy = H._open_hall_exact_aligned_sample(law, 2, p, n, fields, 1, neighbors)
            settled += certain
            certain || continue
            value(x) = Q(x[1]) + Q(x[2])
            scale = maximum(abs ∘ value, exact)
            tolerance = scale / big(2)^90
            @test all(abs(value(a) - value(b)) <= tolerance for (a, b) in zip(pair, exact))
            @test abs(value(created) - entropy) <= entropy / big(2)^90
        end
        @test settled == 200
    end
end

# One checkpoint round trip per emitted schema (CIC 19, TSC 20), plus one
# Float32 run for the model's precision-specific conversions.
@testset "Multidimensional donor heat terms round to 128 bits" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    diffusion = (
        faces = [(1, 2, 1, Q(1))],
        conductance = Q(1),
        inverse_capacity = [Q(1, 3), Q(1, 5)],
        saturation = nothing,
        tensor_cap = nothing,
    )
    candidate = [Q(0), Q(0)]
    transfers = H._open_hall_multidim_diffuse!(candidate, [Q(2), Q(3)], diffusion, Q(1), Float64)
    # The heat is truncated, so that a cell can never give away more than its energy.
    expected = H._open_hall_donor_heat_term(Q(1, 15))
    @test 0 <= Q(1, 15) - expected < Q(1, 15) / big(2)^127
    @test transfers == [expected]
    @test candidate == [-expected, expected]
    @test ispow2(denominator(expected))
end

@testset "Open Hall flux-limited aligned heat step and restart" begin
    for (T, shape) in ((Float64, CIC()), (Float64, TSC()), (Float32, CIC()))
        base = _limited_heat_base(T, 1 / 16, 1 / 32)
        limited_spec = merge(base, (electron_mass = one(T), alpha = T(1 / 64)))
        # Pressure varies only along x, so the stage temperature gradient does too.
        profile(op) = T[(T(5 / 4), one(T), T(9 / 8))[I[1]] for I in CartesianIndices(op.n)]
        st, species = _limited_heat_model(T, shape, limited_spec, profile)
        reference, reference_species = _limited_heat_model(T, shape, base, profile)
        @test HybridPlasmaPIC._open_hall_checkpoint_schema(st) == (shape isa CIC ? 19 : 20)
        @test HybridPlasmaPIC._open_hall_checkpoint_schema(reference) == (shape isa CIC ? 7 : 14)
        config = HybridPlasmaPIC._open_hall_thermal_config(st.thermal)
        @test config.conductive_policy === :insulated_limited_spitzer_entropy_edges_v1
        @test config.electron_conductivity === HybridPlasmaPIC._open_hall_conduction(st).coefficient
        @test config.electron_conductivity.alpha == T(1 / 64)

        h = T(1 / 8)
        init!(st, species)
        init!(reference, reference_species)
        step!(st, species, h)
        step!(reference, reference_species, h)
        history = HybridPlasmaPIC._open_hall_conduction(st).history[]
        classical = HybridPlasmaPIC._open_hall_conduction(reference).history[]
        @test history.last.ideal_entropy > 0
        @test history.cumulative.ideal_entropy == history.last.ideal_entropy
        # Saturation lowers the dissipation of the same initial state.
        @test history.last.ideal_entropy < classical.last.ideal_entropy
        @test all(>(zero(T)), st.fields.pe)
        @test open_hall_diagnostics(st).electron_pressure.conduction.coefficient.alpha == T(1 / 64)

        ledger(x) = map(name -> getfield(x, name), fieldnames(typeof(x)))
        conduction_history = () -> HybridPlasmaPIC._open_hall_conduction(st).history[]
        snapshot() = (
            x = map(copy, species[1].x),
            v = map(copy, species[1].v),
            weight = copy(species[1].weight),
            id = copy(species[1].id),
            fields = deepcopy(HybridPlasmaPIC._hybrid_field_state(st.fields)),
            time = st.time[],
            step = st.step[],
            last_dt = st.last_dt[],
            conduction = map(ledger, (conduction_history().last, conduction_history().cumulative)),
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
