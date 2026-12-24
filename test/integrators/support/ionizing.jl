# Particles that ionize neutral matter, and the laws of one batch of collisions.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The optical depth of a step exceeds 40, so that every electron above the threshold ionizes.
const CERTAIN = 2.0^20
const LINE = FourierGrid((4,), (0.5,))
const PLANE = FourierGrid((3, 2), (1.5, 0.8))

table(energy, cross_section, above_table = :hold) = (; energy, cross_section, above_table)
velocity(ps, p) = [Q(v[p]) for v in ps.v]
kinetic(ps, rows = eachindex(ps.weight)) =
    Q(ps.m) * sum(p -> Q(ps.weight[p]) * sum(abs2, velocity(ps, p)), rows; init = Q(0)) / 2
ionizing(g, species; rng = Xoshiro(3), options...) =
    IonizingElectrostaticPIC(g, species; rng, options...)

"""
Fast electrons and resting ions at the same places with the same weights. No charge is seen until
they move apart.
"""
function plasma(g::FourierGrid{D,T}, n; speed = 1, spread = 0.3, seed = 1) where {D,T}
    rng = Xoshiro(seed)
    places = map(L -> L .* rand(rng, T, n), g.L)
    electrons, ions = map([(-1, 1 / 2), (1, 3)]) do (q, m)
        ps = ParticleSet{D,T}(n; q = q / 8, m)
        foreach(copyto!, ps.x, places)
        ps.weight .= (16 .+ (1:n)) .// 64
        return ps
    end
    foreach((v, u) -> v .= u .+ T(spread) .* randn!(rng, v), electrons.v, (T(speed), 0, 0))
    electrons.id .= 1:n
    ions.id .= n .+ (1:n)
    return [electrons, ions]
end

"The particles after a first step without collisions."
function moved(g, species, dt; shape = CIC())
    ps = deepcopy(species)
    es = ElectrostaticPIC(g, ps; shape)
    step_espic!(init_espic!(es, ps), ps, dt)
    return ps
end

"""
The electrons that ionize and the number of the target of each. `rates(p)` lists the density times
the area times the relative speed for all targets of electron `p`.
"""
function chosen(rng, count, dt, rates)
    events = Tuple{Int,Int}[]
    for p = 1:count
        hazards = rates(p)
        total = sum(hazards)
        iszero(total) && continue
        rand(rng, typeof(dt)) < -expm1(-dt * total) || continue
        open = findall(>(0), hazards)
        draw = length(open) == 1 ? 0 : rand(rng, typeof(dt)) * total
        push!(events, (p, findfirst(>(draw), cumsum(hazards))))
    end
    return events
end

"""
Check the particles and the exact ledger after one batch. `before` holds the particles that moved
without collisions, and `events` lists each ionizing electron with the velocity of its target.
"""
function check_batch(st, species, before, events, dt)
    (; g, shape) = st.inner
    T, n, births = typeof(dt), nparticles(before[1]), length(events)
    r = electrostatic_diagnostics(st, species).last_ionization
    ends = deepcopy(species)
    field = init_espic!(ElectrostaticPIC(g, ends; shape), ends)
    miss(a, b) = maximum(maximum.(abs, map(-, a, b)); init = zero(T))
    @test miss(st.inner.E, field.E) <= 256eps(T) * maximum(maximum.(abs, field.E))
    @test nparticles.(species) == n .+ [births, births]
    electrons = species[1]
    loss, recoil, stock, momentum = Q(0), Q[0, 0, 0], Q(0), Q[0, 0, 0]
    masses = Q.(getfield.(species, :m))
    for (k, (p, u)) in enumerate(events)
        u, v, cooled = Q.(collect(u)), velocity(before[1], p), velocity(electrons, p)
        w, relative = Q(electrons.weight[p]), v .- u
        left = 1 - 2 * Q(st.E_iz) / (masses[1] * sum(abs2, relative))
        @test maximum(abs, cooled .- (u .+ sqrt(big(left)) .* relative)) <= 8eps(T)
        loss += w * masses[1] * (sum(abs2, relative) - sum(abs2, cooled .- u)) / 2
        recoil += w * masses[1] * (v .- cooled)
        stock += w * sum(masses) * sum(abs2, u) / 2
        momentum += w * sum(masses) * u
    end
    @test (r.events, r.kinetic_loss, collect(r.recoil)) == (births, loss, recoil)
    weights = Q.(electrons.weight[first.(events)])
    @test r.neutral == sum(weights; init = Q(0))
    @test r.binding == Q(st.E_iz) * r.neutral
    @test r.birth_phase_energy == sum(ps -> kinetic(ps, (n+1):(n+births)), species) - stock
    for (s, (ps, old)) in enumerate(zip(species, before))
        spared = s == 1 ? setdiff(1:n, first.(events)) : 1:n
        @test all(c -> ps.v[c][spared] == old.v[c][spared], 1:3)
        @test all(d -> ps.x[d][1:n] == old.x[d], eachindex(g.n))
        E = gather_vector!(ntuple(_ -> zeros(T, n + births), 3), field.E, ps, g, shape)
        for (k, (p, u)) in enumerate(events)
            new = n + k
            @test all(d -> ps.x[d][new] == electrons.x[d][p], eachindex(g.n))
            @test ps.weight[new] == electrons.weight[p]
            # The new pair starts with the velocity of the target, stored half a step earlier.
            start = [u[c] - dt / 2 * ps.q / ps.m * E[c][new] for c = 1:3]
            @test maximum(abs, [v[new] for v in ps.v] .- start) <= 256eps(T)
            momentum -= Q(ps.weight[new]) * masses[s] * velocity(ps, new)
        end
    end
    @test collect(r.birth_phase_momentum) == -momentum
    ids = [ps.id[(n+1):end] for ps in species]
    @test ids == [2n .+ (1:2:2births), 2n .+ (2:2:2births)]
    return r
end

const UNIT = FourierGrid((4,), (1.0,))

"Electrons and ions that move together, so that no charge appears until the first collision."
function together(g::FourierGrid{D,T}, places; speed = 1, weight = 1) where {D,T}
    n = length(places)
    return map([(-1, 1), (1, 4)]) do (q, m)
        ps = ParticleSet{D,T}(n; q, m)
        foreach(d -> ps.x[d] .= getindex.(places, d), 1:D)
        ps.v[1] .= speed
        ps.weight .= weight
        ps.id .= (q < 0 ? 0 : n) .+ (1:n)
        return ps
    end
end
spread(n) = [((2k - 1) / 2n,) for k = 1:n]

function started(g, species; options...)
    st = ionizing(g, species; options...)
    return init!(st, species), species
end

"""
Restart each source of a table `schema => start` after a step with births, and refuse the file of
the next source. Without subnormal numbers the exact rules decide every collision, and nothing
may change.
"""
function check_sources(cases...; dt = 1 / 16)
    runs = map(cases) do (schema, start)
        st, species = start()
        foreach(_ -> step!(st, species, dt), 1:2)
        @testset let schema = schema
            @test H._checkpoint_state(st, species).schema_version == schema
            @test electrostatic_diagnostics(st, species).total_ionization.events > 0
            exact = start()
            without_subnormals(() -> foreach(_ -> step!(exact..., dt), 1:2))
            @test isempty(differences(saved_state(exact...), saved_state(st, species)))
            check_restart(start, (model, ps) -> step!(model, ps, dt))
        end
        return st, species
    end
    load(run, other) = H._restore_checkpoint_state!(run..., H._checkpoint_state(other...))
    # A plain source cannot read the longer record of another one, and it knows its own number.
    refusal = r"unsupported ionizing ES|missing required fields"
    for (k, run) in enumerate(runs)
        @test_throws refusal load(run, runs[mod1(k + 1, end)])
    end
end

# A source that acts during two steps, and its integrals over them.
const PULSE = (times = (1 / 64, 1 / 16, 1 / 8), rates = (0, 2, 0))
const STEPS = (1 / 16, 1 / 8)
amount(::Nothing, k) = Q(0)
amount(rate::Real, k) = Q(rate) * Q(STEPS[k])
amount(::NamedTuple, k) = (Q(3 // 64), Q(1 // 16))[k]

bits(q) = ndigits(numerator(q); base = 2) + ndigits(denominator(q); base = 2)

# Matter of constant density in each cell overlaps two cells after a shift along an axis.
function shifted(w, shift)
    for (d, s) in enumerate(shift)
        whole = floor(Int, s)
        by(k) = ntuple(axis -> axis == d ? k : 0, ndims(w))
        w = (1 + whole - s) .* circshift(w, by(whole)) .+ (s - whole) .* circshift(w, by(whole + 1))
    end
    return w
end
