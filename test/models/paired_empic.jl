# Pairs of opposite charges that an external reservoir adds to a periodic electromagnetic
# plasma. A pair enters at one point at the end of the step in which it is due.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
using HybridPlasmaPIC.SHA: sha256
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")
include("support/watched_species.jl")

const Q = Rational{BigInt}
const CELL = 1 / 2
grid(cell = CELL) = FourierGrid((4,), (4cell,))

# Positions count cells. The identifiers and the seed need more than 32 bits.
function particles(x, ids; q, m, cell = CELL)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= cell .* x
    ps.id .= ids
    return ps
end
const LAST = 2^33 + 4
plasma(; cell = CELL) = [
    particles([1, 3], LAST .+ (-3:-2); q = -1, m = 1, cell),
    particles([2.5, 0.25], LAST .+ (-1:0); q = 1, m = 4, cell),
]
none() = [particles(1:0, 1:0; q = -1, m = 1), particles(1:0, 1:0; q = 1, m = 4)]
function seed_fields!(es)
    es.E[2] .= [1 / 4, 0, -1 / 4, 0]
    fill!(es.B[3], 1)
    return es
end

const VELOCITY = (1 / 8, 1 / 4, 0)
const SOURCE = (
    pair_rate = 24,
    pair_capacity = 4,
    pair_weight = 1 / 2,
    velocity = VELOCITY,
    birth_limit = 2,
    birth_tag = 7,
    seed = 2^35 + 11,
    n_sub = 2,
)
function paired(species = plasma(); cells = grid(), options...)
    st = PairedEMPICStepper(cells, species; SOURCE..., options...)
    seed_fields!(st.inner)
    return st
end

# The derivative on four cells, and linear interpolation between their centers.
slope(f) = pi / 4CELL .* (circshift(f, -1) .- circshift(f, 1))
function at(f, x)
    cell, rest = fldmod(x / CELL, 1)
    return (1 - rest) * f[Int(cell)+1] + rest * f[mod1(Int(cell) + 2, 4)]
end

# The positions as fractions of the domain. Another program computed them with ten rounds of
# Philox4x32 (Salmon et al., 2011) and reproduces the published test vectors. The counter
# holds the two halves of the electron's identifier, the direction and the word 0x50414952.
# The key holds the two halves of the seed.
const FRACTIONS =
    [0x1.f7164cd564cf6p-1, 0x1.fd1a1bafe2f9cp-1, 0x1.d10962032b0c5p-1, 0x1.97480eaa5e31ap-2]

@testset "A pair enters at one point with the velocity of the reservoir" begin
    st = init!(paired())
    es, species = st.inner, st.species
    h, v, born, time = 1 / 16, VELOCITY, 0, 0.0
    for due in (1, 3, 4, 4) # The times 24 * h, 48 * h, ... give 1.5, 3, 4.5 and 6 pairs.
        step!(st, h)
        report = electromagnetic_diagnostics(st).source
        birth, new = report.last_birth, (born+3):(due+2)
        @test (report.born, report.remaining) == (due, 4 - due)
        @test (birth.opening_time, birth.born) == (time, due - born)
        @test charge_conservation_residual(es, es.last_sub_dt[]) <= 1e-13
        @test species[1].x[1][new] == 4CELL .* FRACTIONS[(born+1):due]
        @test species[2].x[1][new] == species[1].x[1][new]

        # The stored velocities are half a field step older than the electric field. So is B.
        B = (es.B[1], es.B[2] .+ h / 4 .* slope(es.E[3]), es.B[3] .- h / 4 .* slope(es.E[2]))
        energy, momentum = zero(Q), zeros(Q, 3)
        for (row, ps) in enumerate(species)
            @test length(ps.weight) == 2 + due && ps.id[new] == LAST .+ 2 .* (new .- 3) .+ row
            @test all(==(1 / 2), ps.weight[new]) && all(==(7), ps.tag[new])
            for p in new
                e, b = map(f -> at(f, ps.x[1][p]), es.E), map(f -> at(f, ps.x[1][p]), B)
                force = e .+ (v[2] * b[3], -v[1] * b[3], v[1] * b[2] - v[2] * b[1])
                stored = map(u -> u[p], ps.v)
                @test maximum(abs, stored .- (v .- h / 4 * ps.q / ps.m .* force)) <= 4eps()
                energy += Q(ps.m) * (sum(abs2, Q.(stored)) - sum(abs2, Q.(v))) / 4
                momentum .+= Q(ps.m) .* (Q.(stored) .- Q.(v)) ./ 2
            end
        end
        @test birth.carried_energy_change == energy
        @test collect(birth.carried_momentum_change) == momentum
        # A pair of the masses 1 and 4 has the weight 1/2.
        for (transfer, count) in ((report.transfer, due), (report.last_transfer, due - born))
            @test transfer.weight_per_species == count // 2
            @test transfer.kinetic_energy == 5 // 2 * count * sum(abs2, Q.(v)) / 2
            @test transfer.momentum == 5 // 2 .* count .* Q.(v)
        end
        born, time = due, es.time[]
    end
end

@testset "The pairs do not depend on the steps and fill the domain evenly" begin
    many = (; pair_rate = 2^13, pair_capacity = 2^10, birth_limit = 2^10, n_sub = 1)
    function supply(steps...; options...)
        model = init!(paired(; many..., id_namespace = :per_species, options...))
        foreach(h -> step!(model, h), steps)
        return model.species
    end
    once, twice, other = supply(1 / 8), supply(3 / 32, 1 / 32), supply(1 / 8; seed = 12)
    for (a, b, origin) in zip(once, twice, (LAST - 2, LAST))
        @test a.id[3:end] == b.id[3:end] == origin .+ (1:2^10)
        # The last pairs have not moved yet.
        @test a.x[1][(end-255):end] == b.x[1][(end-255):end]
    end
    x = once[1].x[1][3:end] ./ 4CELL
    @test all(0 .<= x .< 1) && 4CELL .* x != other[1].x[1][3:end]
    # For even random points this exceeds 20 with a probability of exp(-20).
    @test all(k -> abs2(sum(cis, 2pi * k .* x)) / 2^10 <= 20, 1:3)

    # Without pairs the model is the plain collection, here with a small net charge. The charges
    # of a new pair cancel, and its current starts with the next step.
    function charged()
        populations = plasma()
        populations[1].weight[1] = 5 / 4
        return populations
    end
    charge_rtol, species = 1 / 4, charged()
    st = init!(paired(charged(); charge_rtol, pair_rate = 0))
    es = seed_fields!(EMPIC(grid(), species; charge_rtol, n_sub = 2))
    init_empic!(es, species)
    step!(st, 1 / 16)
    step_empic!(es, species, 1 / 16)
    phase(ps) = [ps.x..., ps.v...]
    final(es, sets) = [es.E..., es.B..., es.rho_np1, phase(sets[1])..., phase(sets[2])...]
    for (a, b) in zip(final(st.inner, st.species), final(es, species))
        @test a ≈ b atol = 1e-14
    end
    @test electromagnetic_diagnostics(st).source.remaining == 4
    first_pair = step!(init!(paired(charged(); charge_rtol)), 1 / 16)
    @test first_pair.born == 1 && first_pair.inner.rho_np1 == st.inner.rho_np1
    @test first_pair.inner.E == st.inner.E && first_pair.inner.B == st.inner.B
end

@testset "A large pair cannot erase the existing transverse current" begin
    function loaded(T)
        e, i = [ParticleSet{1,T}(3; q = q, m = 1) for q in (-1, 1)]
        i.id .= 4:6
        e.x[1] .= i.x[1] .= 0:2
        e.v[2] .= T(3 / 4)
        e.v[3] .= T(-3 / 4)
        st = PairedEMPICStepper(
            FourierGrid((3,), (T(3),)),
            [e, i];
            pair_rate = 2,
            pair_capacity = 1,
            pair_weight = ldexp(one(T), precision(T) + 1),
            velocity = (0, 1, -1),
            c = 1,
        )
        st.inner.E[2] .= T(-1 / 2)
        st.inner.E[3] .= T(1 / 2)
        return init!(st)
    end
    for T in (Float32, Float64)
        function advance_pair!(st)
            step!(st, T(1 / 2))
            # The first half kick leaves vy = 7/8 and -1/8. The resulting
            # Jy = -1 brings Ey to zero, so the new pair has equal velocities
            # and identical midpoint stencils on its first drift.
            @test st.born == 1
            @test all(iszero, st.inner.rho_np1)
            for (c, sign) in ((2, 1), (3, -1))
                @test st.inner.J[c] == fill(T(-sign), 3)
                @test st.inner.E[c] == fill(st.clock[2] == 1 ? zero(T) : T(sign / 2), 3)
                @test all(ps -> ps.v[c][end] == sign, st.species)
            end
        end
        check_restart(() -> loaded(T), advance_pair!)
    end
end

@testset "Reordering colocated rows cannot drive a neutral plasma" begin
    for T in (Float32, Float64), shape in (NGP(), CIC(), TSC(), PCS())
        e, i = [ParticleSet{1,T}(3; q = q, m = 1) for q in (-1, 1)]
        i.id .= 4:6
        e.weight .= (ldexp(one(T), precision(T)), 1, 1)
        i.weight .= reverse(e.weight)
        e.v[2] .= i.v[2] .= one(T)
        # The wider stencils visit the same node more than once.
        st = PairedEMPICStepper(
            FourierGrid((2,), (T(2),)),
            [e, i];
            shape,
            pair_rate = 0,
            pair_capacity = 0,
            pair_weight = 1,
            c = 1,
        )
        step!(init!(st), T(1 / 4))
        @test all(iszero, (st.inner.E..., st.inner.B..., st.inner.J...))
    end
end

@testset "A dense neutral beam carries no current through a paired birth" begin
    # Adding single units after 2^24 rounds every one away in Float32.
    # Enough such losses can masquerade as a resolved opposing current.
    n = 16384
    e, i = [ParticleSet{1,Float32}(n + 1; q, m = 1) for q in (-1, 1)]
    i.id .+= n + 1
    e.weight[1] = i.weight[end] = 2^24
    e.v[2] .= i.v[2] .= 1
    st = PairedEMPICStepper(
        FourierGrid((3,), (3.0f0,)),
        [e, i];
        pair_rate = 32,
        pair_weight = 1,
        pair_capacity = 2,
        velocity = (0, 1, 0),
        c = 1,
    )
    init!(st)
    for count = 1:2
        step!(st, 1 / 32)
        @test st.born == count
        @test all(iszero, (st.inner.E..., st.inner.J...))
    end
end

@testset "A live transfer must match the latest batch before observation or replacement" begin
    h = 1 / 16
    for operation in (electromagnetic_diagnostics, st -> step!(st, 0), st -> step!(st, h))
        for (message, edit!) in (
            "latest fast-clock transition differs" =>
                st -> (st.last_birth = put(h / 4, :opening_time)(st.last_birth)),
            "batch exceeds its birth limit" => st -> (st.last_birth = put(0, :born)(st.last_birth)),
            "birth transfer differs from replay" =>
                st -> (st.last_birth = put(raise, :carried_energy_change)(st.last_birth)),
            "birth transfer differs from replay" =>
                st -> (st.last_birth = put(raise, :carried_momentum_change, 2)(st.last_birth)),
            "newborn differs from replay" => st -> (st.species[2].v[3][end] += 1),
        )
            st = step!(init!(paired()), h)
            edit!(st)
            snapshot() = contents(H._checkpoint_state(st, st.species))
            before = snapshot()
            @test_throws message operation(st)
            @test !st.busy[]
            @test isempty(differences(snapshot(), before))
        end
    end
end

@testset "Replaying a birth must leave the source metadata and mobility intact" begin
    st = step!(init!(paired()), 1 / 16)
    saved = deepcopy(H._checkpoint_state(st, st.species))
    initial, mobile = deepcopy(st.initial), copy(st.work.mobile)
    # The first birth has one row, as does the packed backing of the mobility flags.
    row = first(st.new_rows)
    ids = row.id
    row.id = st.work.mobile.chunks
    @test_throws "aliases source metadata" electromagnetic_diagnostics(st)
    @test_throws "aliases source metadata" H._restore_checkpoint_state!(st, st.species, saved)
    row.id = ids
    @test st.work.mobile == mobile

    foreach(a -> resize!(a, length(initial[1].id)), H._paired_empic_arrays(row))
    row.id = st.initial[1].id
    @test_throws "aliases source metadata" step!(st, 0)
    row.id = ids
    first(st.work.staged).weight = st.initial[1].weight
    @test_throws "must not alias other solver storage" step!(st, 1 / 16)
    @test isequal(st.initial, initial)
    @test !st.busy[]
end

@testset "Every operation locks the model and releases it" begin
    in_directory() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        operations = (
            init!,
            (st, sets) -> step!(st, sets, 1 / 16),
            electromagnetic_diagnostics,
            (st, sets) -> save_checkpoint(raw, st, sets),
            (st, sets) -> load_checkpoint!(st, sets, raw),
            (st, sets) -> archive_run(archive, st, sets; rng_seed = 1),
            (st, sets) -> load_archive!(st, sets, archive),
        )
        st = paired()
        for operate in operations
            list = Watched(st.species, st, Bool[])
            operate(st, list)
            @test !isempty(list.locked) && all(list.locked) && !st.busy[]
        end
        st.busy[] = true
        @test_throws "state is already in use" step!(st, 1 / 16)
    end
end

@testset "The accepted fields survive even a step with no newborns" begin
    fresh() = init!(paired(; pair_rate = 0))
    h = 1 / 16
    message = "physical fields differ from the accepted state"
    record(st) = deepcopy(H._checkpoint_state(st, st.species))
    arrays(f) = (f.E..., f.B..., f.J..., f.rho_n, f.rho_np1)
    without_digest(s) = Base.structdiff(s, (; field_sha256 = nothing))
    st = step!(fresh(), h)
    accepted = record(st)
    @test accepted.schema === 2
    bytes = reduce(vcat, (reinterpret(UInt8, vec(a)) for a in arrays(accepted.inner.fields)))
    @test accepted.field_sha256 === Tuple(sha256(bytes))
    before = saved_state(st)
    for a in arrays(st.inner)
        original = a[1]
        a[1] = -original # Detect even the change from +0 to -0.
        @test_throws message step!(st, 0)
        @test_throws message step!(st, h)
        @test_throws message electromagnetic_diagnostics(st)
        @test !st.busy[]
        a[1] = original
        @test isempty(differences(saved_state(st), before))
    end
    check_restart(
        fresh,
        st -> step!(st, h);
        refused = [
            message => put(raise, :inner, :fields, :E, 1, 2),
            message => put(raise, :inner, :fields, :B, 3, 1),
            message => put(raise, :inner, :fields, :J, 2, 1),
            message => put(raise, :inner, :fields, :rho_n, 1),
            message => put(nothing, :field_sha256),
            "unsupported paired EMPIC checkpoint" => without_digest,
            "unsupported paired EMPIC checkpoint" => put(1, :schema),
        ],
    )
    in_directory() do directory
        file = joinpath(directory, "state")
        archive_run(file, st; rng_seed = 1)
        meta = H.load_run(file).meta
        original = read(file)
        st.inner.E[1][2] += 50
        @test_throws message save_checkpoint(file, st)
        @test_throws message archive_run(file, st; rng_seed = 1)
        @test read(file) == original
        # Loading an intact archive can replace damaged live fields.
        load_archive!(st, file)
        @test isempty(differences(saved_state(st), before))
        altered = put(raise, :inner, :fields, :E, 1, 2)(accepted)
        H.save_run(file, altered, meta)
        check_rejected(() -> load_archive!(st, file), message, st)

        # Schema 1 lacks the digest. Preserve its charge and birth checks.
        old = merge(without_digest(accepted), (schema = 1,))
        wrong = put(raise, :inner, :fields, :rho_np1, 1)(old)
        serialize(file, wrong)
        check_rejected(() -> load_checkpoint!(st, file), "density differs from replay", st)
        next = saved_state(step!(st, h))
        for (write!, load!) in
            ((serialize, load_checkpoint!), ((p, s) -> H.save_run(p, s, meta), load_archive!))
            write!(file, old)
            restored = fresh()
            load!(restored, file)
            @test isempty(differences(saved_state(restored), before))
            @test isempty(differences(saved_state(step!(restored, h)), next))
        end
    end
end

@testset "The first pair supply interval must reach the opening of the second" begin
    for T in (Float32, Float64)
        # After three intervals the represented rate is just below the fifth
        # deadline. Moving both ends of interval two up one ulp adds a pair.
        rate = T === Float32 ? T(0x1.45145p5) : T(0x1.4514514514514p5)
        a, b, c = T(3 / 32), T(3 / 128), T(3 / 512)
        @test Q(rate) * Q(a + b + c) < 5 <= Q(rate) * Q(nextfloat(a + b + c))
        species = [ParticleSet{1,T}(0; q, m = 1) for q in (-1, 1)]
        st = PairedEMPICStepper(
            FourierGrid((4,), (T(2),)),
            species;
            pair_rate = rate,
            pair_capacity = 8,
            pair_weight = 1,
            n_sub = 3,
            c = 1,
        )
        step!(init!(st), a)
        @test st.born == 3
        step!(st, b)
        @test st.born == 4
        altered = put(nextfloat, :last_birth, :opening_time) ∘ put(nextfloat, :inner, :time)
        message = "paired EMPIC opening cannot follow the first macro"
        check_damage((st, species), message => altered)
        step!(st, c)
        @test st.born == 4
    end
end

@testset "Restart, rejected steps and invalid input" begin
    # Two fine steps of length 2floatmin() form the earliest possible
    # opening of the next batch. The much larger last step hides that time.
    function early()
        st = init!(paired(none(); pair_rate = 0))
        step!(st, 4floatmin())
        return st
    end
    check_restart(
        early,
        st -> step!(st, 1 / 16);
        refused = [
            "latest fast-clock transition differs" => put(2floatmin(), :last_birth, :opening_time),
            "latest fast-clock transition differs" => put(typemax(Int), :inner, :step),
        ],
    )

    # Three steps deliver one pair, two pairs, then one pair. Erasing a
    # step leaves the latest interval intact but puts the first three
    # births in a single earlier step with a limit of two.
    for limit in (2, typemax(Int))
        st = init!(paired(; birth_limit = limit))
        foreach(_ -> step!(st, 1 / 16), 1:3)
        @test electromagnetic_diagnostics(st).source.born == 4
        if limit == 2
            saved = H._checkpoint_state(st, st.species)
            shorter = put(2, :inner, :step)(saved)
            check_rejected(
                () -> H._restore_checkpoint_state!(st, st.species, shorter),
                "earlier batches exceed their birth limit",
                st,
            )
        end
    end

    # A restart replaces the particles, whatever they hold.
    runs = [init!(paired()) for _ = 1:3]
    foreach(st -> fill!(st.species[1].weight, NaN), runs[2:3])
    check_restart(
        () -> popfirst!(runs),
        st -> step!(st, 1 / 16);
        refused = [
            "unsupported paired EMPIC checkpoint" => put(3, :schema),
            "source configuration differs" => put(UInt64(12), :configuration, :seed),
            "birth receipt or count differs" => put(5, :born),
            "requires native synchronous EMPIC state" => put((;), :inner),
            "numerical configuration differs" => put(2.0, :inner, :c),
            "inventory or species factors differ" => put(2, :born),
            "clock or accepted birth count differs" => put(NaN, :last_birth, :opening_time),
            "latest fast-clock transition differs" => put(1 / 64, :last_birth, :opening_time),
            "latest fast-clock transition differs" => put(raise, :inner, :step),
            "batch exceeds its birth limit" => put(0, :last_birth, :born),
            "endpoint density differs from replay" => put(raise, :inner, :fields, :rho_np1, 1),
            "birth transfer differs from replay" => put(raise, :last_birth, :carried_energy_change),
            # The first pair is the third row.
            "newborn differs from replay" => put(raise, :inner, :species, 1, :v, 1, 3),
        ],
    )
    st = init!(paired())
    # The work arrays for new pairs get the lengths of a field and of a species.
    for (row, count) in zip(st.new_rows, (4, 2)), a in H._paired_empic_arrays(row)
        fill!(resize!(a, count), 1)
    end
    for (message, change) in (
        "initial phase cannot contain births" => put(1 / 64, :inner, :time),
        "contains interval history" => put(1.0, :inner, :fields, :J, 1, 1),
        "alias private replay storage" => put(st.work.stage.rho_n, :inner, :fields, :rho_np1),
        "alias private replay storage" => put(st.new_rows[1].weight, :inner, :fields, :rho_np1),
        "particles alias newborn scratch" => put(st.new_rows[2].x, :inner, :species, 1, :x),
    )
        state = change(deepcopy(H._checkpoint_state(st, st.species)))
        check_rejected(() -> H._restore_checkpoint_state!(st, st.species, state), message, st)
    end
    check_rejected(() -> step!(st, 1 / 4), "exceeds its per-step birth limit", st)
    before = saved_state(st)
    step!(st, 0)
    @test isempty(differences(saved_state(st), before))

    electrons, ions = species = plasma()
    with(sets = species; options...) = () -> paired(sets; options...)
    named(ids; options...) = with([particles([1, 3], ids; q = -1, m = 1), ions]; options...)
    huge, tiny, top = typemax(Int), big"1e-400", typemax(UInt64)
    shifted(list) = view([list; list], Base.IdentityUnitRange(2:3))
    check_inputs(
        "offset arrays are not supported" => with(shifted(species)),
        "two host Vector-backed populations" => with([electrons]),
        "negative and equal opposite positive charge" => with([ions, electrons]),
        "negative and equal opposite positive charge" => with([electrons, electrons]),
        "pair capacity must be a nonnegative integer" => with(; pair_capacity = -1),
        "per-step birth limit must be a nonnegative" => with(; birth_limit = true),
        "n_sub must be positive" => with(; n_sub = 0),
        "pair rate must be finite and non-negative" => with(; pair_rate = -1),
        "pair rate underflows" => with(; pair_rate = tiny),
        "pair weight must be finite and positive" => with(; pair_weight = 0),
        "requires three Cartesian components" => with(; velocity = (1, 0)),
        "source velocity must be finite" => with(; velocity = (0, NaN, 0)),
        "nonzero source velocity" => with(; velocity = (0, -tiny, 0)),
        "within UInt32 range" => with(; birth_tag = 2^32),
        "must be :shared or :per_species" => with(; id_namespace = :other),
        "positive unique IDs in each namespace" => named([1, LAST]),
        "positive unique IDs in each namespace" => named([1, 0]),
        "overflows its particle ID namespace" => named([1, top - 7]),
        "overflows its particle ID namespace" => named([1, top - 3]; id_namespace = :per_species),
        "count exceeds Int capacity" => with(; pair_capacity = huge, id_namespace = :per_species),
    )
    # The last of the four pairs may have the largest identifier. An ion has the identifier LAST,
    # which an electron may have too if each species counts for itself.
    @test named([1, top - 8])().id_origin == (top - 8, top - 8)
    @test named([LAST, top - 4]; id_namespace = :per_species)().id_origin == (top - 4, LAST)
    @test isequal(
        paired(; velocity = (0, big(nextfloat(0.0)), -0.0)).velocity,
        (0.0, nextfloat(0.0), -0.0),
    )

    # Edit a model after its first birth, then advance it.
    function after(edit!; act! = st -> step!(st, 1 / 16), options...)
        return function ()
            model = step!(init!(paired(; options...)), 1 / 16)
            edit!(model)
            return act!(model)
        end
    end
    act(act!) = after(st -> nothing; act!)
    fresh(act!) = () -> act!(paired())
    # The model compares the clock of its fields with a copy.
    clocked(edit!) =
        after() do st
            edit!(st.inner)
            st.clock = H._paired_empic_clock(st.inner)
        end
    # Let the work arrays for new electrons share an array with the model.
    function share(array)
        return after() do model
            a, row = array(model), first(model.new_rows)
            foreach(b -> resize!(b, length(a)), H._paired_empic_arrays(row))
            row.x = (a,)
        end
    end
    # The first pair enters an empty domain with a prescribed field.
    function alone(edit!; cell = CELL, options...)
        model = paired(none(); cells = grid(cell), pair_rate = 8, n_sub = 1, options...)
        edit!(model.inner)
        return () -> step!(init!(model), 1 / 8)
    end
    heavy = plasma(; cell = 2.0^-8)
    foreach(ps -> fill!(ps.weight, 2.0^1020), heavy)
    check_inputs(
        "initialize paired EMPIC before stepping" => fresh(st -> step!(st, 1 / 16)),
        "initialize paired EMPIC before diagnostics" => fresh(electromagnetic_diagnostics),
        "initialize paired EMPIC before saving" => fresh(st -> save_checkpoint("unused", st)),
        "initial fields must be finite" => fresh(st -> (st.inner.E[1][1] = NaN; init!(st))),
        "uninitialized state retains live owners" =>
            fresh(st -> (append!(st.inner.collection.owners, st.species); init!(st))),
        "staging layout differs" =>
            fresh(st -> (st.inner.collection = paired().inner.collection; init!(st))),
        "already has an accepted phase" => act(init!),
        "offset arrays are not supported" => act(st -> step!(st, shifted(st.species), 1 / 16)),
        "must retain identity and order" =>
            act(st -> step!(st, [plasma()[1], st.species[2]], 1 / 16)),
        "must retain identity and order" =>
            act(st -> step!(st, [st.species[1], plasma()[2]], 1 / 16)),
        "phase or numerical configuration changed" => after(st -> st.inner.c = 3),
        "initial marker metadata changed" => after(st -> st.species[1].tag[1] = 1),
        "newborn ID, weight or tag differs" => after(st -> st.species[2].tag[end] = 1),
        "inventory or species factors differ" => after(st -> st.species[1].m = 2),
        "birth count exceeds reservoir" => after(st -> st.born = 5),
        "physical clock and reservoir differ" => clocked(es -> es.time[] = 1),
        "history is inconsistent with its phase" => clocked(es -> es.last_dt[] = 0),
        "physical fields must be finite" => after(st -> st.inner.E[1][1] = NaN),
        "opening rows differ from accepted charge" => after(st -> st.species[1].x[1][1] = 0),
        "scratch species factors differ" => after(st -> st.new_rows[1].m = 2),
        "scratch particle components must not share" =>
            after(st -> st.new_rows[1].v = ntuple(_ -> st.new_rows[1].v[1], 3)),
        "scratch populations must be independent" =>
            after(st -> st.new_rows[1].x = st.new_rows[2].x),
        "aliases live particles" => share(st -> st.species[1].v[1]),
        "aliases staged particles" => share(st -> st.work.staged[1].v[1]),
        "aliases midpoint storage" => share(st -> st.work.midpoints[1][1]),
        "aliases field storage" => share(st -> st.work.stage.Ep[1]),
        "aliases FFT storage" => share(st -> st.inner.g.kvec[1]),
        "requires a represented nonnegative duration" => act(st -> step!(st, tiny)),
        "fast interval underflows" => () -> step!(init!(paired(; n_sub = huge)), 2floatmin()),
        "signed charge density exceeds the numeric range" =>
            () -> init!(paired(heavy; cells = grid(2.0^-8))),
        "half-step backed-up velocity exceeds the range of Float64" =>
            alone(es -> fill!(es.E[2], 2.0^980); velocity = (0, floatmax(), 0)),
        # The step turns this wave over and multiplies it by 19.
        "closing centered magnetic field is nonfinite" =>
            alone(es -> es.B[3] .= floatmax() / 8 .* [1, 0, -1, 0]; cell = 2.0^-8, c = 1 / 8),
    )
    without_subnormals() do
        check_inputs(
            "requires nearest rounding and gradual underflow" => paired,
            "requires nearest rounding and gradual underflow" => () -> step!(st, 1 / 16),
        )
    end
end
