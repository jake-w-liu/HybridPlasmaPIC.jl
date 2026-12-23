# What the electromagnetic slab accepts as input, as its live state and as a checkpoint. The tests
# of its collisions are in slab_gyrokinetic_em.jl.
include("support/slab_gyrokinetic_em.jl")

@testset "The start refuses a vector potential that it cannot solve or store" begin
    # The populations with other charges and numbers, and a tracer. It drives no current, but
    # its canonical velocity holds the potential times q/m.
    function extreme(; charge = 1, number = 1, tracer = (1, 1), permeability = 0.5)
        species = map(last(build((;)))) do p
            weight = number .* p.weight
            return GyrocentreSet{Float64}(p.X, p.vpar, p.mu, weight, p.id, p.tag, charge * p.q, p.m)
        end
        push!(species, GyrocentreSet{Float64}(1; q = tracer[1], m = tracer[2]))
        species[4].weight .= 0
        settings = (; B0, nring = 4, FIELDS..., permeability)
        return init!(SlabGyrokineticPIC(FourierGrid(CELLS, L), species; settings...))
    end
    # In an extremely long box, the smallest eigenvalue vanishes beside the largest one. The
    # two populations cancel their charges.
    function distant(speed)
        species = [GyrocentreSet{Float64}(2; q, m = 1e20) for q in (1, -1)]
        for p in species
            p.X[1] .= (2e8, 1.7e9)
            p.mu .= 1e-20
        end
        species[1].vpar .= (speed, -speed)
        settings = (; B0, nring = 4, FIELDS..., COUPLED..., collision_rng = Xoshiro(1))
        return init!(SlabGyrokineticPIC(FourierGrid(CELLS, (6e9, 2.0, 4.0)), species; settings...))
    end
    check_inputs(
        "gyrokinetic Ampère solve failed" => () -> distant(1.0),
        "vector potential is not finite" => () -> extreme(; number = 1e3, permeability = 1e308),
        "canonical parallel velocity is not finite" => () -> extreme(; tracer = (1e10, 1e-300)),
        "lost the supplied mechanical velocity" => () -> extreme(; tracer = (1, 1e-12)),
        "charge density is not representable" => () -> extreme(; charge = 1e10, number = 1e300),
    )
    # At rest there is no current, but no pair can find its common potential.
    st = distant(0.0)
    drawn = sum(1:4) do _
        step!(st, st.owners, 2.0^-70)
        r = st.pair.report[]
        @test r.rejected_pairs == r.sampled_pairs
        return r.sampled_pairs
    end
    @test drawn > 0 && all(iszero, canonical(st))
end

# Change the value at the end of a path of names and indices.
function edit(change, x, path...)
    isempty(path) && return change(x)
    name, rest = first(path), Base.tail(path)
    indexed = x isa Union{Tuple,NamedTuple,AbstractArray}
    new = edit(change, indexed ? x[name] : getfield(x, name), rest...)
    x isa AbstractArray && return setindex!(copy(x), new, name)
    indexed && return Base.setindex(x, new, name)
    return typeof(x)((f == name ? new : getfield(x, f) for f in fieldnames(typeof(x)))...)
end
# A damaged state, made from the saved one or from the one before the first step.
damage(change, path...) = (saved, _) -> edit(change, saved, path...)
up(x) = x + 1
negative(x) = -x - 1
gone(_) = nothing
# All sampled pairs are called rejected, but the receipt holds an impulse.
function idle(r)
    r = edit(up, edit(_ -> (0, 0), r, :relaxed_pairs), :mechanical_parallel_impulse)
    return edit(_ -> r.sampled_pairs, r, :rejected_pairs)
end
# One unit of energy moves from the perpendicular to the parallel motion.
exchanged(phase) = edit(x -> x - 1, edit(up, phase, :parallel), :perpendicular)

@testset "Checkpoints continue exactly, and damaged ones change nothing" begin
    receipt, opening, record = :last_pair_collision, :pair_opening, :free_energy
    for (options, cases) in (
        HEAT => (
            "initial electromagnetic pair state" => (s, fresh) -> (; fresh..., s.pair_opening),
            "cannot contain source field work" => damage(up, receipt, :field_energy_change),
            "requires typed coordinates, moments and RNG" => damage(gone, opening, :rng),
            "moments or marker counts differ" => damage(negative, opening, :mu, 1, 1),
            "outside the periodic chart" => damage(negative, opening, :X, 1, 1, 1),
            "moments, work or RNG differ" => damage(up, opening, :mu, 1, 1),
        ),
        FIXED => (
            "nonzero field work or impulse" => damage(up, receipt, :field_energy_change),
            "nonzero source work" => damage(up, receipt, :kinetic_rounding),
            "lacks its canonical source rows" => damage(gone, opening, :rng),
            "canonical endpoints or RNG differ" => damage(up, opening, :canonical, 1, 1),
        ),
        (; FIXED..., WEIGHTED...) => (
            "ring pair checkpoint counts differ" => damage(_ -> 9, receipt, :sampled_pairs),
            "pre-exchange potential differs" => damage(up, opening, :canonical, 1, 1),
        ),
        (; FIXED..., WEIGHTED..., FREE...) => (),
        # The third population has only three markers with a weight.
        (; COUPLED..., pair_collision_populations = (1, 3)) => (
            "pair collision counts are invalid" => damage(_ -> (0, 4), receipt, :relaxed_pairs),
            "counts or work bounds differ" => damage(_ -> 9, receipt, :rejected_pairs),
            "counts or work bounds differ" => damage(idle, receipt),
            "counts or work bounds differ" => damage(_ -> Q(Inf), receipt, :energy_work_bound),
            "endpoint potential differs" => damage(up, opening, :canonical, 1, 1),
            "canonical endpoints or RNG differ" => damage(_ -> Xoshiro(9), :pair_rng),
        ),
        (; HEAT..., FREE...) => (
            "history contains completed work" =>
                (s, fresh) -> edit(_ -> s.free_energy.opening, fresh, record, :opening),
            "history type differs" => damage(gone, record),
            "phase is invalid" => damage(negative, record, :initial, :parallel),
            "entropy scaling differs" => damage(up, record, :initial, :particle_free_energy),
            "Hamiltonian history differs" => damage(up, record, :initial, :parallel),
            "differs from its initialized phase" => damage(exchanged, record, :latest, :before),
            "lacks finite opening" => damage(gone, record, :opening),
            "differs from fixed geometry" => damage(negative, record, :opening, :mu, 1, 1),
            "pair replay operands differ" => damage(up, record, :opening, :mu, 1, 1),
            "stages differ from the replayed" =>
                damage(exchanged, record, :latest, :before_closing),
        ),
        (; COUPLED..., CHANNEL..., FREE...) => (
            "order or populations differ" => damage(_ -> (), receipt, :cross_population),
            "counts or work differ" => damage(_ -> 9, receipt, :same_population, :sampled),
            "counts or work differ" =>
                damage(_ -> Q(Inf), receipt, :same_population, :energy_work_bound),
            "totals do not reconcile" => damage(up, receipt, :total, :energy_work_bound),
            "changes fixed moments" => damage(up, record, :opening, :mu, 1, 1),
            "differs from its pre-exchange" => damage(up, opening, :canonical, 1, 1),
        ),
    )
        run, twin = model(options), build(options)
        fresh = H._checkpoint_state(run...)
        # A new model takes over the state before the first step and repeats this step.
        H._restore_checkpoint_state!(twin..., fresh)
        foreach(slab -> step!(slab..., 2.0^-4), (run, twin))
        saved, before = H._checkpoint_state(run...), state(run...)
        @test isempty(differences(state(twin...), before))
        for (message, change) in cases
            damaged = change(saved, fresh)
            @test_throws message H._restore_checkpoint_state!(run..., damaged)
            @test isempty(differences(state(run...), before))
        end
        # Another one takes over the later state with its random numbers.
        twin = build(options)
        H._restore_checkpoint_state!(twin..., saved)
        @test isempty(differences(state(twin...), before))
        foreach(slab -> step!(slab..., 2.0^-4), (run, twin))
        @test isempty(differences(state(twin...), state(run...)))
    end
end

@testset "The electromagnetic options name each unusable input" begin
    wrong(; options...) = build((; options...))
    function channels(list; pair_collision_rate = 0)
        return wrong(; COUPLED..., pair_collision_channels = list, pair_collision_rate)
    end
    link(populations, rate = 1.0) = (; populations, rate)
    free(; changes...) = wrong(; electromagnetic_free_energy = (; REFERENCE..., changes...))
    tiny = big"1e-400"
    check_inputs(
        "Ampère absolute tolerance must be finite" => () -> wrong(; ampere_atol = -1.0),
        "requires the electromagnetic slab" =>
            () -> wrong(; ampere_atol = 1.0, permeability = nothing),
        "permeability must be finite and positive" => () -> wrong(; permeability = 0.0),
        "positive represented Ampère tolerance" => () -> wrong(; ampere_atol = tiny),
        "positive represented Ampère tolerance" => () -> wrong(; field_rtol = 0, field_atol = 1),
        "must be an ordered tuple or vector" => () -> channels(1),
        "requires populations=(i,j) and rate" => () -> channels(((1, 2),)),
        "channel rate must be finite" => () -> channels((link((1, 2), -1.0),)),
        "channel rate underflowed" => () -> channels((link((1, 2), tiny),)),
        "must have disjoint populations" => () -> channels((link((1, 2)), link((2, 3)))),
        "same-population pair rate must be" =>
            () -> channels((link((1, 2)),); pair_collision_rate = -1.0),
        "same-population pair rate underflowed" =>
            () -> channels((link((1, 2)),); pair_collision_rate = tiny),
        "ring exchange probability" => () -> H._sg_ring_probability(Float64, 1e-200, 1e-200),
        "requires temperatures, parallel_edges" => () -> free(; edges = ()),
        "real temperatures in a tuple" => () -> free(; temperatures = 1.0),
        "offset arrays are not supported" =>
            () -> free(; moment_edges = view([1.0, 0.5], Base.IdentityUnitRange(2:2))),
        "one temperature and drift per population" => () -> free(; temperatures = (1.0, 1.0)),
        "reference temperature must be" => () -> free(; temperatures = (0.0, 1.0, 1.0)),
        "parallel drift must be finite" => () -> free(; drifts = (NaN, 0.0, 0.0)),
        "parallel cut must be finite" => () -> free(; parallel_edges = (Inf,)),
        "moment cut must be finite and positive" => () -> free(; moment_edges = (0.0,)),
        "must be strictly increasing" => () -> free(; parallel_edges = (1.0, 1.0)),
        "reference tail is out of range" => () -> free(; parallel_edges = (40.0,)),
        "unresolved bin mass" => () -> free(; moment_edges = (800.0,)),
    )
    # A law without a rate is no law.
    @test first(wrong(; COUPLED..., CROSS..., pair_collision_rate = 0)).pair === nothing
    @test first(channels((link((1, 2), 0.0),))).pair === nothing

    history(st) = st.electromagnetic.free.history
    function altered(st)
        h = history(st)[]
        budget = merge(h.latest, (; after = exchanged(h.latest.after)))
        history(st)[] = typeof(h)(h.initial, budget, h.opening)
    end
    run = model(FREE)
    altered(first(run))
    @test_throws "differs from the accepted endpoint" slab_gyrokinetic_diagnostics(run...)
    for (message, options, change) in (
        ("pair source witness geometry", HEAT, st -> pop!(st.pair.opening.mu)),
        ("ring parallel source witness", FIXED, st -> pop!(st.pair.opening.canonical)),
        ("lacks its history", FREE, st -> history(st)[] = nothing),
        ("differs from its accepted endpoint", FREE, altered),
    )
        run = model(options)
        change(first(run))
        @test_throws message step!(run..., 0.25)
    end
end
