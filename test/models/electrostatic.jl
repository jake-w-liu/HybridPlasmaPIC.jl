# Periodic electrostatic models: the field of a charge, the time step of any populations, their
# charge, momentum and energy, restarts and invalid input.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/fourier_modes.jl")
include("support/saved_states.jl")
const H, Q = HybridPlasmaPIC, Rational{BigInt}

box(T, n, exponent = 0) = FourierGrid(n, ldexp.(T.((2, 3, 5)[1:length(n)]), exponent))

# The field without rotation whose divergence is the charge, in numbers with 256 bits. No
# derivative sees the modes with k = 0.
function field(charge, g)
    modes = transform(big.(charge), -1)
    waves = [map((axis, j) -> big(axis[j]), g.kvec, Tuple(m)) for m in CartesianIndices(modes)]
    return ntuple(3) do d
        d > ndims(modes) && return zero(big.(charge))
        part(a, k) = iszero(k[d]) ? zero(a) : -im * k[d] * a / sum(abs2, k)
        return inverse(map(part, modes, waves))
    end
end

const GRIDS = ((Float64, (3, 4)), (Float32, (4, 3, 2)))
@testset "The field of a charge is exact, $T on $n cells" for (T, n) in GRIDS
    rng, high, tiny = Xoshiro(2), exponent(floatmax(T)), nextfloat(zero(T))
    small, wide = exponent(eps(T)) ÷ 2, high ÷ 2 + 10
    # The exponents of the density and of the sides, the mean density and the background.
    cases = (
        (0, 0, 0, 1),
        # The sum with the background loses digits of the density.
        (0, 0, 0, 2.0^80),
        (small, 0, 1, 0.3),
        (small, 0, -1, 0.3),
        # The square of a wave number leaves the range.
        (0, wide, 0, 1),
        (0, -wide, 0, 1),
        # The density or the field lies near an end of the range.
        (high - 5, 0, 0, 0),
        (exponent(tiny) + 10, 0, 0, 0),
        (0, high - 5, 0, 0),
        (0, 4 - high, 0, 0),
    )
    # The largest error of each case as a part of the allowed one.
    errors = map(cases) do (a, l, mean, background)
        g = box(T, n, l)
        es = ElectrostaticPIC(g, 0; n0 = background)
        es.ne .= mean .+ ldexp.(randn(rng, T, n), a)
        exact = field(es.n0 .- big.(es.ne), g)
        ordinary = 16eps(T) * maximum(e -> maximum(abs, e), exact)
        # Near the ends the result is rounded only once, after its modes have lost what is below
        # an eighth of the smallest number.
        bound(x) = background == 0 ? 501 * big(eps(x)) / 1000 + big(tiny) / 4 : ordinary
        part(E, e) = Float64(maximum(abs.(E .- e) ./ bound.(E)))
        return maximum(map(part, poisson_E!(es), exact))
    end
    @test all(<=(1), errors)
    es = ElectrostaticPIC(box(T, n), 0)
    es.ne[1] = NaN
    @test all(isnan, poisson_E!(es)[1])
end

function population(rng, g::FourierGrid{D,T}, q, m, count) where {D,T}
    ps = ParticleSet{D,T}(count; q, m)
    foreach((x, L) -> x .= L .* rand(rng, T, count), ps.x, g.L)
    foreach(v -> randn!(rng, v), ps.v)
    rand!(rng, ps.weight)
    return ps
end
arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

# The same particles in arrays with gaps, which cannot grow.
function spaced(ps::ParticleSet{D,T}) where {D,T}
    a = map(a -> view(repeat(a; inner = 2), 1:2:2length(a)), arrays(ps))
    return ParticleSet{D,T}(a[1:D], a[D+1:D+3], a[D+4:end]..., ps.q, ps.m)
end

function electrons(Model, shape, g)
    ps = population(Xoshiro(3), g, -1, 1, 7)
    return init_espic!(Model(g, 0; shape, n0 = 0.7), ps), ps
end

# Charge, mass and number of the particles. One population is neutral and one has no particles.
# Unless the options say otherwise, a background balances the charge.
const MIXED = [(-2, 3, 6), (1, 5, 4), (3, 0.7, 3), (0, 7, 2), (4, 0.3, 0)]
function mixture(shape, g::FourierGrid{D,T}; options...) where {D,T}
    rng = Xoshiro(3)
    species = ParticleSet{D,T}[population(rng, g, kind...) for kind in MIXED]
    species[2] = spaced(species[2])
    background_charge = -sum(ps -> ps.q * sum(ps.weight), species) / prod(g.L)
    es = ElectrostaticPIC(g, species; shape, background_charge, options...)
    return init_espic!(es, species), species
end
const NEUTRALIZED = (; neutrality = :neutralize, background_charge = 1 / 4)

# The part of a particle that each cell holds. The shape functions follow from the one of the
# nearest cell by the recursion of the splines. On a short axis a cell can get several parts.
const DEGREES = IdDict(NGP() => 0, CIC() => 1, TSC() => 2, PCS() => 3)
function spline(n, r)
    n == 0 && return -1 / 2 <= r < 1 / 2
    left, right = (n + 1) / 2 + r, (n + 1) / 2 - r
    return (left * spline(n - 1, r + 1 / 2) + right * spline(n - 1, r - 1 / 2)) / n
end
function cloud(shape, x, g)
    along = map(x, g.dx, g.n) do place, dx, n
        part(i) = sum(k -> spline(DEGREES[shape], place / dx - i + k * n), -2:2)
        return part.(0:n-1)
    end
    return [prod(map(getindex, along, Tuple(I))) for I in CartesianIndices(g.n)]
end

deposited(species, shape, g) =
    sum(species) do ps
        parts = (w .* cloud(shape, getindex.(ps.x, p), g) for (p, w) in enumerate(ps.weight))
        return ps.q .* sum(parts; init = zeros(BigFloat, g.n)) ./ prod(big, g.dx)
    end

# The field at the old positions changes the velocities, which then move the particles.
function leap!(species, E, shape, g, kick, drift)
    for ps in species, p in eachindex(ps.weight)
        part = cloud(shape, getindex.(ps.x, p), g)
        for c = 1:3
            ps.v[c][p] += kick * ps.q / ps.m * sum(E[c] .* part)
        end
        for (x, v, L) in zip(ps.x, ps.v, g.L)
            x[p] = mod(x[p] + drift * v[p], L)
        end
    end
end

precise(ps::ParticleSet{D}) where {D} = ParticleSet{D,BigFloat}(
    map.(big, ps.x),
    map.(big, ps.v),
    big.(ps.weight),
    collect(ps.id),
    collect(ps.tag),
    ps.q,
    ps.m,
)

# Move half of the first particle to the place of the second one.
function divide!(ps)
    ps.weight[1] /= 2
    for (k, a) in enumerate(arrays(ps))
        push!(a, a[k <= length(ps.x) ? 2 : 1])
    end
end

const RUNS = (
    "Electrons in 1-D with PCS" => () -> electrons(Electrostatic1D, PCS(), box(Float64, (3,))),
    "Electrons in 2-D with NGP" =>
        () -> electrons(ElectrostaticPIC, NGP(), box(Float32, (4, 3))),
    "Populations in 2-D with TSC" => () -> mixture(TSC(), box(Float64, (3, 4)); NEUTRALIZED...),
    "Populations in 3-D with CIC" => () -> mixture(CIC(), box(Float64, (3, 4, 3))),
)
@testset "$name follow a second leapfrog" for (name, start) in RUNS
    es, particles = start()
    species = particles isa Vector ? particles : [particles]
    g, shape, T = es.g, es.shape, typeof(es.n0)
    # The largest error as a part of the largest value, or of the side of the box.
    largest(a, least = zero(T)) = maximum(abs, a; init = least)
    miss(a, b, scale = largest(b, floatmin(T))) = Float64(largest(a - b) / scale)
    small = <=(64eps(T))
    exact = map(precise, species)
    momentum = [sum(ps -> ps.m * sum(ps.weight .* ps.v[c]), exact) for c = 1:3]
    E, last = field(deposited(exact, shape, g), g), 0
    # The velocities lie halfway between the times of two steps, whatever their lengths.
    for (k, dt) in enumerate((0, 1 / 8, 0, 1 / 4, 1 / 16))
        if k == 4
            divide!(first(species))
            divide!(first(exact))
            particles isa Vector || density!(es.ne, particles, g, shape)
            poisson_E!(es)
            E = field(deposited(exact, shape, g), g)
        end
        step_espic!(es, particles, dt)
        iszero(dt) && continue
        leap!(exact, E, shape, g, (last + dt) / 2, dt)
        charge = deposited(exact, shape, g)
        E, last = field(charge, g), dt
        parts = es.E isa Tuple ? es.E : (es.E,)
        @test all(small, (miss(es.ne, -charge), map(miss, parts, E[1:length(parts)])...))
        for (ps, other) in zip(species, exact)
            @test all(small, (map(miss, ps.x, other.x, g.L)..., map(miss, ps.v, other.v)...))
        end
    end
    energy = sum(e -> sum(abs2, e), E) * prod(big, g.dx) / 2
    @test field_energy(es) ≈ energy rtol = 64eps(T)
    if particles isa Vector
        d = electrostatic_diagnostics(es, particles)
        charges = [Q(ps.q) * sum(Q, ps.weight; init = zero(Q)) for ps in species]
        background = Q(es.n0) * prod(Q, g.L)
        net = sum(charges) + background
        @test (d.particle_charge, d.background_charge) == (sum(charges), background)
        @test d.neutralizing_charge == (es.collection.neutrality == :neutralize ? -net : 0)
        @test d.net_charge == net + d.neutralizing_charge
        @test abs(d.deposited_charge - net) <= 64eps() * sum(abs, charges)
        @test small(miss(collect(d.momentum), momentum))
        kinetic = sum(ps -> ps.m / 2 * sum(v -> sum(ps.weight .* v .^ 2), ps.v), exact)
        @test d.kinetic ≈ kinetic rtol = 64eps()
        @test (d.field, d.total) == (field_energy(es), d.kinetic + d.field)
        @test d.velocity_time_offset == -1 / 32
    end
end

const PUSHES = Iterators.product((Float64, Float32), (1, 3))
@testset "A push is accurate for numbers of every size, $T in $D-D" for (T, D) in PUSHES
    rng, low, high = Xoshiro(4), exponent(floatmin(T)) + 8, exponent(floatmax(T)) - 8
    number(e) = ldexp(rand(rng, (-1, 1)) * (1 + rand(rng, T)), e)
    both(e) = [number(e), number(e - rand(rng, 0:60))]
    near(new, exact, size) = abs(new - exact) <= 16eps(T) * size + 4nextfloat(zero(T))
    count, failed = 0, 0
    while count < 200
        # Exponents of charge, mass, velocity and time step. The kick is as large as the velocity,
        # and the particles cross a box in about one step.
        q, m, v, t = rand(rng, low:high, 4)
        e, l = v + m - q - t, v + t
        all(x -> low <= x <= high, (e, l)) || continue
        count += 1
        ps = ParticleSet{D,T}(2; q = number(q), m = abs(number(m)))
        L = ntuple(_ -> abs(number(l)), D)
        foreach((x, L) -> x .= L .* rand(rng, T, 2), ps.x, L)
        foreach(a -> copyto!(a, both(v)), ps.v)
        E, before = ntuple(_ -> both(e), D), precise(ps)
        dt, last, primed = abs(number(t)), abs(number(t)), rand(rng, Bool)
        H._espic_push!(ps, E, (; L), dt, primed, primed ? last : zero(T))
        kick = (primed ? big(last) + dt : big(dt)) / 2 * ps.q / ps.m
        for p = 1:2
            changes = ntuple(c -> c <= D ? kick * E[c][p] : big(0), 3)
            size = 2maximum(abs, (changes..., getindex.(before.v, p)...))
            for c = 1:3
                failed += !near(ps.v[c][p], before.v[c][p] + changes[c], size)
            end
            for d = 1:D
                # The two ends of the box are the same place.
                path = big(dt) * ps.v[d][p]
                miss = rem(ps.x[d][p] - before.x[d][p] - path, L[d], RoundNearest)
                failed += !(0 <= ps.x[d][p] < L[d] && near(miss, 0, abs(path) + L[d]))
            end
        end
    end
    @test failed == 0
end

# The squares of these fields leave the range or lose their last digits, but not the energy.
const SIZES = ((Float64, 600), (Float64, -520), (Float32, 70), (Float32, -70))
@testset "The field energy is accurate for fields near 2^$e, $T" for (T, e) in SIZES
    rng, es = Xoshiro(5), ElectrostaticPIC(box(T, (4, 3), -e), 0)
    foreach(E -> E .= ldexp.(randn(rng, T, size(E)), e), es.E)
    exact = sum(E -> sum(abs2, big.(E)), es.E) * prod(big, es.g.dx) / 2
    @test field_energy(es) ≈ exact rtol = 8eps(T)
end

add(; values...) = state -> (; state..., values...)
without(name) = state -> Base.structdiff(state, NamedTuple{(name,)})
advance!(es, particles) = step_espic!(es, particles, 1 / 8)

@testset "A restart continues the run and refuses the records of another one" begin
    line = [
        "shape differs" => add(; shape = TSC(), schema_version = 2),
        "unsupported electrostatic checkpoint schema" => add(; schema_version = 2),
        "checkpoint integrator espic" => put(:espic, :integrator),
        "checkpoint E axes" => put(E -> E[1:3], :E),
    ]
    plane = [
        "a collection ElectrostaticPIC destination" => add(; particle_layout = :collection),
        "missing required fields: ne" => without(:ne),
        "shape differs" => without(:shape),
        "unsupported electrostatic checkpoint schema" => put(1, :schema_version),
        "checkpoint grid (3, 4)" => put((3, 4), :ncell),
        "checkpoint q type Int64" => put(-1, :q),
        "electrons with q = -1" => put(1.0, :q),
        "electrons with q = -1" => put(2.0, :m),
        "checkpoint background density" => put(0.5, :n0),
        "checkpoint background density" => put(big, :n0),
        "primed must be a Bool" => put(1, :primed),
        "positive exactly when primed" => put(false, :primed),
        "positive exactly when primed" => put(0.0, :last_dt),
        "positive exactly when primed" => put(Inf, :last_dt),
        "positive exactly when primed" => put(1, :last_dt),
        "checkpoint x2 length 3" => put(x -> x[1:3], :x, 2),
        "checkpoint ne axes" => put(ne -> ne[:, 1:2], :ne),
        "has 2 E arrays" => put(E -> E[1:2], :E),
    ]
    balanced = [
        "requires a collection checkpoint" => without(:particle_layout),
        "missing required fields: charge_rtol" => without(:charge_rtol),
        "shape differs" => add(; shape = TSC()),
        "unsupported electrostatic checkpoint schema" => put(2, :schema_version),
        "unsupported electrostatic collection" => put(:espic, :integrator),
        "unsupported electrostatic collection" => put(:other, :particle_layout),
        "checkpoint grid (5,)" => put((5,), :ncell),
        "background_charge does not match" => put(0.5, :n0),
        "policy does not match" => put(:neutralize, :neutrality),
        "charge_rtol does not match" => put(1.0, :charge_rtol),
        "charge_rtol does not match" => put(big, :charge_rtol),
        "primed must be a Bool" => put(1, :primed),
        "initialized must be a Bool" => put(1, :initialized),
        "must be initialized" => put(false, :initialized),
        "species must be an ordered vector" => put(nothing, :species),
        "neutral total charge" => put(w -> 2w, :species, 1, :weight),
        "checkpoint ne axes" => put(ne -> ne[1:3], :ne),
        "has 2 E arrays" => put(E -> E[1:2], :E),
        "fields must be finite" => put(ne -> NaN * ne, :ne),
        "fields must be finite" => put(E -> NaN * E, :E, 3),
    ]
    neutralized = ["background_charge does not match" => put(big, :n0)]
    for (start, refused) in (
        (() -> electrons(Electrostatic1D, CIC(), box(Float64, (4,))), line),
        (() -> electrons(ElectrostaticPIC, TSC(), box(Float64, (4, 3))), plane),
        (() -> mixture(CIC(), box(Float64, (4,))), balanced),
        (() -> mixture(NGP(), box(Float64, (4,)); NEUTRALIZED...), neutralized),
    )
        check_restart(start, advance!; refused)
    end
end

@testset "A restart replaces the particles, whatever their number and values" begin
    g = box(Float64, (4,))
    scalar, single = electrons(Electrostatic1D, CIC(), g)
    es, species = mixture(CIC(), g)
    foreach(run -> advance!(run...), ((scalar, single), (es, species)))
    in_directory() do directory
        one, many, idle = joinpath.(directory, ("one", "many", "idle"))
        save_checkpoint(one, scalar, single)
        save_checkpoint(many, es, species)
        for (run, path) in ((electrons(Electrostatic1D, CIC(), g), one), (mixture(CIC(), g), many))
            ps = last(run) isa Vector ? first(last(run)) : last(run)
            foreach(a -> resize!(a, 9), arrays(ps))
            fill!(ps.weight, NaN)
            load_checkpoint!(run..., path)
            original = path == one ? (scalar, single) : (es, species)
            @test isempty(differences(saved_state(run...), saved_state(original...)))
        end

        fixed = copy(species)
        fixed[2] = spaced(population(Xoshiro(1), g, 1, 5, 3))
        for (message, particles) in (
            "requires 4 particles, but destination" => fixed,
            "population count does not match" => species[1:4],
            "must match grid dimension and precision" => ParticleSet{1,Float32}[],
        )
            check_rejected(() -> load_checkpoint!(es, particles, many), message, es, species)
        end
        message = "requires a collection checkpoint"
        check_rejected(() -> load_checkpoint!(es, species, one), message, es, species)
        shared = electrons(Electrostatic1D, CIC(), g)[2]
        shared.x = (shared.v[1],)
        for (message, particles) in (
            "destination dimension and precision" => ParticleSet{2,Float64}(7),
            "components must not alias" => shared,
        )
            check_rejected(() -> load_checkpoint!(scalar, particles, one), message, scalar, single)
        end

        # A model that has not started is restored as such.
        background_charge = es.n0
        save_checkpoint(idle, ElectrostaticPIC(g, species; background_charge), species)
        load_checkpoint!(es, species, idle)
        @test_throws "before stepping" advance!(es, species)
    end
end

@testset "A refused step changes nothing" begin
    g = box(Float64, (4,))
    for run in (electrons(Electrostatic1D, CIC(), g), mixture(CIC(), g))
        advance!(run...)
        for (message, dt) in (
            "finite dt" => NaN,
            "nonnegative dt" => -1,
            "|dt| >= 2" => 1e-310,
            "before conversion" => big"1e-400",
            "before conversion" => prevfloat(BigFloat(2floatmin())),
        )
            check_rejected(() -> step_espic!(run..., dt), message, run...)
        end
    end
    # The first population has moved when the velocity of the third one leaves the range.
    es, species = run = mixture(CIC(), g; NEUTRALIZED...)
    fill!(species[3].weight, 0)
    species[3].q, species[3].m = floatmax(), floatmin()
    init_espic!(run...)
    check_rejected(() -> advance!(run...), "velocity exceeds the range", run...)
end

@testset "A subnormal weight carries finite charge, $T" for T in (Float32, Float64)
    g = FourierGrid((4,), (one(T),))
    ps = ParticleSet{1,T}(1; q = inv(floatmin(T)), m = 1)
    ps.weight[1] = floatmin(T) / 2
    @test Q(ps.q) * Q(only(ps.weight)) == 1 // 2
    without_subnormals() do
        @test_throws "neutral total charge" ElectrostaticPIC(g, [ps])
        @test ElectrostaticPIC(g, [ps]; background_charge = -1 / 2) isa ElectrostaticPIC
    end
end

struct OtherShape <: H.ShapeFunction end

@testset "Invalid options and altered models are rejected" begin
    g, four = box(Float64, (4,)), FourierGrid((2, 2, 2, 2), (1.0, 2.0, 3.0, 4.0))
    # Two populations with opposite charges, which need no background.
    function pair()
        rng = Xoshiro(6)
        a, b = population(rng, g, 2, 3, 4), population(rng, g, -2, 1, 4)
        copyto!(b.weight, a.weight)
        return [a, b]
    end
    build(species = pair(); options...) = () -> ElectrostaticPIC(g, species; options...)
    function weighted(weight)
        a = first(pair())
        return build([ParticleSet{1,Float64}(a.x, a.v, weight, a.id, a.tag, a.q, a.m)])
    end
    # The rounded product of 1/3 and 3 cancels the other charge, but the exact one does not.
    rounded = [ParticleSet{1,Float64}(1; q) for q in (1 / 3, -1)]
    foreach(ps -> fill!(ps.x[1], 0), rounded)
    fill!(rounded[1].weight, 3)
    @test ElectrostaticPIC(g, rounded) isa ElectrostaticPIC
    # A background may cancel the charge just as closely.
    against = (; background_charge = -1 / only(g.L))
    @test ElectrostaticPIC(g, rounded[1:1]; against...) isa ElectrostaticPIC
    # One particle, whose charge or whose field can be too large.
    function heavy(g, q, weight)
        ps = ParticleSet{1,Float64}(1; q)
        fill!(ps.x[1], 0)
        fill!(ps.weight, weight)
        return () -> init_espic!(ElectrostaticPIC(g, [ps]; neutrality = :neutralize), [ps])
    end
    check_inputs(
        "requires NGP, CIC, TSC or PCS" => () -> Electrostatic1D(g, 1; shape = OtherShape()),
        "requires NGP, CIC, TSC or PCS" => () -> ElectrostaticPIC(g, 1; shape = OtherShape()),
        "requires NGP, CIC, TSC or PCS" => build(; shape = OtherShape()),
        "supports D = 1, 2, or 3" => () -> ElectrostaticPIC(four, 1),
        "supports D = 1, 2, or 3" => () -> ElectrostaticPIC(four, ParticleSet{4,Float64}[]),
        "N must be ≥ 0" => () -> Electrostatic1D(g, -1),
        "N must be ≥ 0" => () -> ElectrostaticPIC(g, -1),
        "n0 must be finite and non-negative" => () -> Electrostatic1D(g, 1; n0 = -1),
        "n0 must be finite" => () -> ElectrostaticPIC(g, 1; n0 = Inf),
        "neutrality must be" => build(; neutrality = :ignore),
        "background_charge must be finite" => build(; background_charge = NaN),
        "charge_rtol must be finite and non-negative" => build(; charge_rtol = -1),
        "neutral total charge" => build(rounded; charge_rtol = 0),
        "neutral total charge" => build(rounded[1:1]; against..., charge_rtol = 0),
        "typed vector matching the grid" => build(ParticleSet{1,Float32}[]),
        "one-based axes" => build(view(pair(), Base.IdentityUnitRange(2:2))),
        "supporting ordinary writes" => weighted(Base.Experimental.Const(ones(4))),
        "injective CPU strided" => weighted(view(ones(4), [1, 2, 3, 4])),
        "injective CPU strided" => weighted(view(ones(4), StepRangeLen(1, 0, 4))),
        "deposited charge exceeds numeric range" => heavy(g, floatmax(), 8),
        "field exceeds numeric range" => heavy(box(Float64, (4,), 1010), 2.0^40, 2.0^1000),
    )

    # Edit a model of the two populations, then use it.
    function after(edit!; act! = advance!)
        return function ()
            sets = pair()
            model = init_espic!(ElectrostaticPIC(g, sets), sets)
            edit!(model, sets)
            return act!(model, sets)
        end
    end
    function staged(edit!)
        return after() do model, sets
            advance!(model, sets)
            edit!(model.collection.staged, model, sets)
        end
    end
    more!(_, species) = species[1].weight[1] *= 2
    species, slow = pair(), population(Xoshiro(7), g, -1, 2, 4)
    idle, es = ElectrostaticPIC(g, species), init_espic!(ElectrostaticPIC(g, species), species)
    scalar, line = ElectrostaticPIC(g, 4), Electrostatic1D(g, 4)
    check_inputs(
        "neutral total charge" => after(more!),
        "neutral total charge" => after(more!; act! = init_espic!),
        "neutral total charge" => after(more!; act! = electrostatic_diagnostics),
        "neutral total charge" => after(more!; act! = (es, _) -> poisson_E!(es)),
        "array v1 must use one-based axes" => after((_, sets) -> push!(sets[2].v[1], 0)),
        "components must not alias" => after((_, sets) -> sets[1].x = (sets[1].v[1],)),
        "must have independent storage" => after((_, sets) -> sets[1].weight = sets[2].weight),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.E[1],)),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.ne,)),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.g.kvec[1],)),
        "must not alias solver storage" => after((es, sets) -> sets[1].x = (es.collection.ne,)),
        "must not alias solver storage" => staged((_, es, sets) -> sets[1].v = es.Ep),
        "must not alias staged particles" => staged((ps, _, sets) -> ps[1].x = sets[2].x),
        "candidate components must not alias" => staged((ps, _, _) -> ps[1].x = (ps[1].v[1],)),
        "candidates must have independent storage" => staged((ps, _, _) -> ps[1].v = ps[2].v),
        "candidates must not alias solver storage" => staged((ps, es, _) -> ps[1].v = es.E),
        "mass m must be finite and positive" => after((_, sets) -> sets[1].m = 0),
        "position x[1][2] must be finite" => after((_, sets) -> sets[1].x[1][2] = NaN),
        "velocity component 3 must be finite" => after((_, sets) -> sets[2].v[3][1] = Inf),
        "weights must be finite and nonnegative" => after((_, sets) -> sets[1].weight[1] = -1),
        "weights must be finite and nonnegative" => after((_, sets) -> sets[1].weight[1] = NaN),
        "electrostatic field must be finite" => after((es, _) -> es.E[2][1] = NaN),
        "storage type changed" => () -> init_espic!(es, spaced.(species)),
        "membership/order changed" => () -> advance!(es, reverse(species)),
        "membership/order changed" => () -> advance!(es, [species; ParticleSet{1,Float64}(0)]),
        "membership/order changed" => () -> electrostatic_diagnostics(es, reverse(species)),
        "membership/order changed" => () -> save_checkpoint(tempname(), es, reverse(species)),
        "before stepping" => () -> advance!(idle, species),
        "before diagnostics" => () -> electrostatic_diagnostics(idle, species),
        "before refreshing its field" => () -> poisson_E!(idle),
        "requires the ordered species vector" => () -> init_espic!(es, slow),
        "requires the ordered species vector" => () -> advance!(es, slow),
        "requires the ordered species vector" => () -> save_checkpoint(tempname(), es, slow),
        "species vectors require" => () -> init_espic!(scalar, species),
        "species vectors require" => () -> advance!(scalar, species),
    )
    for model in (scalar, line), operation in (init_espic!, advance!)
        @test_throws "ParticleSet with q = -1" operation(model, first(species))
        @test_throws "ParticleSet with m = 1" operation(model, slow)
    end
end
