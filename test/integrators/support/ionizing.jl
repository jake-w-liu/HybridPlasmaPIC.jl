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
            @test all(x -> x[new] == x[p], ps.x) && ps.weight[new] == electrons.weight[p]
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
