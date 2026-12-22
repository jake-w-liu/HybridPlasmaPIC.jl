# Pairs of opposite charges that an external reservoir adds to a periodic electromagnetic
# plasma. A pair enters at one point at the end of the step in which it is due.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
grid() = FourierGrid((4,), (4.0,))

function particles(x, ids; q, m)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    ps.id .= ids
    return ps
end
plasma() = [particles([1, 3], 1:2; q = -1, m = 1), particles([2.5, 0.25], 3:4; q = 1, m = 4)]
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
    seed = 11,
    n_sub = 2,
)
function paired(species = plasma(); options...)
    st = PairedEMPICStepper(grid(), species; SOURCE..., options...)
    seed_fields!(st.inner)
    return st
end

# The derivative on four cells of unit size, and linear interpolation between their centers.
slope(f) = pi / 4 .* (circshift(f, -1) .- circshift(f, 1))
function at(f, x)
    cell = floor(Int, x)
    return (cell + 1 - x) * f[cell+1] + (x - cell) * f[mod1(cell + 2, 4)]
end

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
        @test species[1].x[1][new] == species[2].x[1][new]

        # The stored velocities are half a field step older than the electric field. So is B.
        B = (es.B[1], es.B[2] .+ h / 4 .* slope(es.E[3]), es.B[3] .- h / 4 .* slope(es.E[2]))
        energy, momentum = zero(Q), zeros(Q, 3)
        for (row, ps) in enumerate(species)
            @test length(ps.weight) == 2 + due && ps.id[new] == 4 .+ 2 .* (new .- 3) .+ row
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
    many = (; pair_rate = 2^12, pair_capacity = 2^10, birth_limit = 2^10, n_sub = 1)
    function supply(steps...; options...)
        st = init!(paired(; many..., id_namespace = :per_species, options...))
        foreach(h -> step!(st, h), steps)
        return st.species
    end
    once, twice, other = supply(1 / 4), supply(3 / 16, 1 / 16), supply(1 / 4; seed = 12)
    for (a, b, origin) in zip(once, twice, (2, 4))
        @test a.id[3:end] == b.id[3:end] == origin .+ (1:2^10)
        # The last pairs have not moved yet.
        @test a.x[1][(end-255):end] == b.x[1][(end-255):end]
    end
    x = once[1].x[1][3:end]
    @test all(0 .<= x .< 4) && x != other[1].x[1][3:end]
    # For even random points this exceeds 20 with a probability of exp(-20).
    @test all(k -> abs2(sum(cis, pi / 2 * k .* x)) / 2^10 <= 20, 1:3)

    # Without pairs the model is the plain collection.
    st, species = init!(paired(; pair_rate = 0)), plasma()
    es = seed_fields!(EMPIC(grid(), species; n_sub = 2))
    init_empic!(es, species)
    step!(st, 1 / 4)
    step_empic!(es, species, 1 / 4)
    final(es, sets) = [es.E..., es.B..., map(ps -> ps.x[1], sets)..., sets[1].v..., sets[2].v...]
    for (a, b) in zip(final(st.inner, st.species), final(es, species))
        @test a ≈ b atol = 1e-14
    end
    @test electromagnetic_diagnostics(st).source.remaining == 4
end

# Replace one entry of nested named tuples.
damage(value, name, rest...) = state -> merge(
    state,
    (; name => isempty(rest) ? value : damage(value, rest...)(state[name])),
)
function receipt(; time = 0.0, born = 1, energy = 0)
    function change(state)
        old = state.last_birth
        new = old.carried_energy_change + energy, old.carried_momentum_change
        return merge(state, (; last_birth = H._PairedEMPICBirthReport(time, born, new...)))
    end
    return change
end
spoil(edit!) = state -> (edit!(state.inner); state)

@testset "Restart, rejected steps and invalid input" begin
    check_restart(
        () -> init!(paired()),
        st -> step!(st, 1 / 16);
        refused = [
            "unsupported paired EMPIC checkpoint" => damage(2, :schema),
            "source configuration differs" => damage(UInt64(12), :configuration, :seed),
            "birth receipt or count differs" => damage(5, :born),
            "requires native synchronous EMPIC state" => damage((;), :inner),
            "numerical configuration differs" => damage(2.0, :inner, :c),
            "inventory or species factors differ" => damage(2, :born),
            "clock or accepted birth count differs" => receipt(; time = NaN),
            "latest fast-clock transition differs" => receipt(; time = 1 / 64),
            "batch exceeds its birth limit" => receipt(; born = 0),
            "endpoint density differs from replay" => spoil(inner -> inner.fields.rho_np1[1] += 1),
            "birth transfer differs from replay" => receipt(; energy = 1),
            "newborn differs from replay" => spoil(inner -> inner.species[1].v[1][end] += 1),
        ],
    )
    st = init!(paired())
    for (message, change) in (
        "initial phase cannot contain births" => damage(1 / 64, :inner, :time),
        "contains interval history" => spoil(inner -> inner.fields.J[1][1] = 1),
        "alias private replay storage" => damage(st.work.stage.rho_n, :inner, :fields, :rho_np1),
    )
        state = change(deepcopy(H._checkpoint_state(st, st.species)))
        check_rejected(() -> H._restore_checkpoint_state!(st, st.species, state), message, st)
    end
    check_rejected(() -> step!(st, 1 / 4), "exceeds its per-step birth limit", st)
    before = saved_state(st)
    step!(st, 0)
    @test isempty(differences(saved_state(st), before))

    electrons, ions = species = plasma()
    twin, unnamed = particles([1, 3], [1, 1]; q = -1, m = 1), particles([1], [0]; q = -1, m = 1)
    with(sets = species; options...) = () -> paired(sets; options...)
    huge, tiny = typemax(Int), big"1e-400"
    check_inputs(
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
        "within UInt32 range" => with(; birth_tag = 2^32),
        "must be :shared or :per_species" => with(; id_namespace = :other),
        "positive unique IDs in each namespace" => with([twin, ions]),
        "positive unique IDs in each namespace" => with([unnamed, ions]),
        "overflows its particle ID namespace" => with(; pair_capacity = huge),
        "count exceeds Int capacity" =>
            with(; pair_capacity = huge, id_namespace = :per_species),
    )

    # Edit a model after its first birth, then advance it.
    function after(edit!; act! = st -> step!(st, 1 / 16), options...)
        return function ()
            st = step!(init!(paired(; options...)), 1 / 16)
            edit!(st)
            return act!(st)
        end
    end
    fresh(act!) = () -> act!(paired())
    unchanged(st) = nothing
    check_inputs(
        "initialize paired EMPIC before stepping" => fresh(st -> step!(st, 1 / 16)),
        "initialize paired EMPIC before diagnostics" => fresh(electromagnetic_diagnostics),
        "initialize paired EMPIC before saving" => fresh(st -> save_checkpoint("unused", st)),
        "initial fields must be finite" => fresh(st -> (st.inner.E[1][1] = NaN; init!(st))),
        "already has an accepted phase" => after(unchanged; act! = init!),
        "state is already in use" => after(st -> st.busy[] = true),
        "must retain identity and order" =>
            after(unchanged; act! = st -> step!(st, reverse(st.species), 1 / 16)),
        "phase or numerical configuration changed" => after(st -> st.inner.c = 3),
        "initial marker metadata changed" => after(st -> st.species[1].tag[1] = 1),
        "newborn ID, weight or tag differs" => after(st -> st.species[2].tag[end] = 1),
        "inventory or species factors differ" => after(st -> st.species[1].m = 2),
        "scratch populations must be independent" =>
            after(st -> st.new_rows[1].x = st.new_rows[2].x),
        "requires a represented nonnegative duration" =>
            after(unchanged; act! = st -> step!(st, tiny)),
        "fast interval underflows" => () -> step!(init!(paired(; n_sub = huge)), 2floatmin()),
    )
end
