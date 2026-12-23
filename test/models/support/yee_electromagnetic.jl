# One step of the electromagnetic cloud model, replayed in exact arithmetic from its equations.
# Only roots are rounded, to 256 bits.
using LinearAlgebra: cross, dot
include("../../coupling/support/yee_cloud.jl")
include("saved_states.jl")

diagnose(st, species) = yee_electromagnetic_diagnostics(st, species)

"Particles of one kind. Each row holds a place and a velocity."
function particles(T, rows...; q, m = 1, weight = 1 / 2)
    ps = ParticleSet{1,T}(length(rows); q, m)
    for (p, (x, v)) in enumerate(rows)
        ps.x[1][p] = x
        foreach((a, value) -> a[p] = value, ps.v, v)
    end
    ps.weight .= weight
    return ps
end

"A line of length 2 with eight cells and transverse fields, ready to step."
function start(species; T = Float64, waves = 1, options...)
    st = YeeElectromagneticPIC(
        YeeGrid((8,), (T(2),));
        shape = YeeTriangularCloud(3 / 8),
        c = 3 / 2,
        options...,
    )
    E, B = st.fields.E, st.fields.B
    E[2][2:8] .= waves .* (1:7) ./ 64
    E[3][2:8] .= waves .* (-3:-1:-9) ./ 128
    B[2] .= waves .* (1:8) ./ 256
    B[3] .= waves .* (-1:-2:-15) ./ 512
    last = 0
    for ps in species
        ps.id .= last .+ eachindex(ps.id)
        last += length(ps.id)
    end
    return init!(st, species), species
end
const LAYER = (cells = ((1, 3),), peak_rate = ((8, 4),))
root(x) = setprecision(() -> Q(sqrt(BigFloat(x))), BigFloat, 256)
total(f, items) = sum(f, items; init = Q(0))
exact(F) = [Q.(a) for a in F]

setup(st) = (;
    T = typeof(st.c),
    n = st.g.n[1],
    h = cell(st.g),
    dx = Q(st.g.dx[1]),
    L = Q(st.g.L[1]),
    a = half_width(st.shape),
    c = Q(st.c),
    st.relativistic,
)

"One row for each particle, with exact numbers."
function rows(species)
    row(s, ps, p) = (;
        population = s,
        slot = p,
        q = Q(ps.q),
        m = Q(ps.m),
        w = Q(ps.weight[p]),
        x = Q(ps.x[1][p]),
        v = [Q(v[p]) for v in ps.v],
    )
    return Any[row(s, ps, p) for (s, ps) in enumerate(species) for p in eachindex(ps.weight)]
end

"The parts of a cloud at `x` that belong to the nodes, and the weights of the edges it feels."
function nodes(s, x)
    beyond = [1; above.(x, 0:(s.n-1), s.h, s.a); 0]
    return beyond[1:(end-1)] .- beyond[2:end]
end
edges(s, x) = s.dx .* slope.(x, 0:(s.n-1), s.h, s.a)

"The mean of `nodes` over a uniform flight. It is cubic between the places of the cuts."
function swept(s, x, y)
    x == y && return nodes(s, x)
    lo, hi = minmax(x, y)
    corners = [j * s.h + shift for j = 0:s.n for shift in (-s.a, 0, s.a)]
    cuts = sort(unique([lo; hi; filter(z -> lo < z < hi, corners)]))
    simpson(l, r) = (r - l) / 6 .* (nodes(s, l) .+ 4 .* nodes(s, (l + r) / 2) .+ nodes(s, r))
    return sum(simpson.(cuts[1:(end-1)], cuts[2:end])) ./ (hi - lo)
end

lorentz(s, v) = s.relativistic ? 1 / root(1 - sum(abs2, v) / s.c^2) : Q(1)
"The velocity after a time `h` in the field at the place of the particle."
function kick(s, p, E, B, h)
    e, b = edges(s, p.x), nodes(s, p.x)
    pull = p.q / p.m * h / 2 .* [dot(e, E[1]), dot(b, E[2]), dot(b, E[3])]
    turn = p.q / p.m * h / 2 .* [Q(0), dot(e, B[2]), dot(e, B[3])]
    gamma(u) = s.relativistic ? root(1 + sum(abs2, u) / s.c^2) : Q(1)
    u = lorentz(s, p.v) .* p.v .+ pull
    turn = turn ./ gamma(u)
    u = u .+ 2 .* cross(u .+ cross(u, turn), turn) ./ (1 + sum(abs2, turn)) .+ pull
    return u ./ gamma(u)
end

function kinetic(s, p)
    s.relativistic && return p.m * p.w * s.c^2 * (lorentz(s, p.v) - 1)
    return p.m * p.w * sum(abs2, p.v) / 2
end
momentum(s, p) = p.m * p.w * lorentz(s, p.v) .* p.v

"The energy of the transverse field in the lower and the upper half, and all of the energy."
function halves(s, E, B)
    part(a, keep) = sum(abs2, a[keep])
    lower, upper = 1:(s.n÷2), (s.n÷2+1):s.n
    side(r) = s.dx / 2 * sum(c -> part(E[c], r) + s.c^2 * part(B[c], r), 2:3)
    return [side(lower), side(upper)]
end
energy(s, E, B) = s.dx / 2 * (sum(a -> sum(abs2, a), E) + s.c^2 * sum(a -> sum(abs2, a), B))

"Damping by the layers next to the walls."
function damp(s, layer, E, B, dt)
    layer === nothing && return E, B
    (left, right), (low, high) = only(layer.cells), Q.(only(layer.peak_rate))
    power = layer.profile === :quadratic ? 2 : 3
    function factor(place)
        rate = place < left ? low * ((left - place) / left)^power : Q(0)
        place > s.n - right && (rate += high * ((place - s.n + right) / right)^power)
        return (1 - dt * rate / 4) / (1 + dt * rate / 4)
    end
    node, edge = factor.(Q.(0:s.n)), factor.((0:(s.n-1)) .+ 1 // 2)
    return [E[1], node .* E[2], node .* E[3]], [B[1], edge .* B[2], edge .* B[3]]
end

"The field along the line from the charge that lies to the left of each edge."
function gauss(s, background, left, live)
    behind = cumsum(sum(p -> p.q * p.w .* nodes(s, p.x), live; init = zeros(Q, s.n + 1)))
    return left .+ background * s.h .* ((1:s.n) .- 1 // 2) .+ behind[1:s.n]
end

"Half a step of B, a step of E with a current, and half a step of B."
function maxwell(s, E, B, J, E1, h)
    half(E, B) = [B[1], B[2] .+ h / 2 / s.dx .* diff(E[3]), B[3] .- h / 2 / s.dx .* diff(E[2])]
    middle, inner = half(E, B), 2:s.n
    y = E[2][inner] .- h * s.c^2 / s.dx .* diff(middle[3]) .- J[2][inner]
    z = E[3][inner] .+ h * s.c^2 / s.dx .* diff(middle[2]) .- J[3][inner]
    after = [E1, [0; y; 0], [0; z; 0]]
    return after, half(after, middle)
end

"""
The straight legs of a flight. `turn(p, side, v, k)` gives the velocity after contact `k` with a
wall. Without it, the flight ends at the first contact.
"""
function fly(s, p, span, turn, contacts)
    x, v, now, legs = p.x, p.v, Q(0), []
    while true
        y = x + (span - now) * v[1]
        if turn === nothing || 0 < y < s.L
            push!(legs, (; p.population, p.slot, x, y, v, span = span - now))
            return legs
        end
        side = y <= 0 ? 1 : 2
        wall = (side - 1) * s.L
        push!(legs, (; p.population, p.slot, x, y = wall, v, span = (wall - x) / v[1]))
        now += last(legs).span
        after = turn(p, side, v, length(legs))
        push!(contacts, (; p..., side, now, before = v, after))
        x, v = wall, after
    end
end

"""
Replay a step: damping, half a kick, births at the walls, the flight between the arrivals with the
field along the line that it drives, a step of the waves, half a kick and damping. `births` are
rows at the walls.
"""
function replay(st, species, dt; births = (), turn = nothing)
    s, d = setup(st), diagnose(st, species)
    layer, terminal = get(d, :conductive_layer, nothing), haskey(d, :terminal_capture)
    stored(v) = Q.(s.T.(v))
    kicked(p, F, G) = merge(p, (; v = stored(kick(s, p, F, G, dt / 2))))
    left, E, B = d.left_plate_charge, exact(st.fields.E), exact(st.fields.B)
    F, G = damp(s, layer, E, B, dt)
    loss = halves(s, E, B) .- halves(s, F, G)
    J = [zeros(Q, length(a)) for a in E]
    # Charge that changes sides between a wall and its particles changes the field at once.
    function recharge(F, live)
        new = gauss(s, Q(st.background_charge), left, live)
        J[1] .+= F[1] .- new
        return [new, F[2], F[3]], s.dx / 2 * sum((F[1] .- new) .* (F[1] .+ new))
    end
    live = append!(Any[kicked(p, F, G) for p in rows(species)], births)
    left -= total(p -> iszero(p.x) * p.q * p.w, births)
    birth = death = moved = Q(0)
    isempty(births) || ((F, birth) = recharge(F, live))
    function hit(p)
        y = p.x + dt * p.v[1]
        turn === nothing && !(0 < y < s.L) || return nothing
        return ((y <= 0 ? 0 : s.L) - p.x) / p.v[1]
    end
    live = Any[merge(p, (; hit = hit(p))) for p in live]
    hits = sort(Q[p.hit for p in live if p.hit !== nothing])
    arrived, contacts, flights, now = [], [], [], Q(0)
    for time in sort(unique([hits; dt]))
        K = [zeros(Q, length(a)) for a in E]
        after = map(live) do p
            legs = fly(s, p, time - now, turn, contacts)
            length(legs) > 1 && append!(flights, legs)
            for leg in legs, c = 2:3
                K[c] .+= p.q * p.w * leg.span * leg.v[c] / s.dx .* swept(s, leg.x, leg.y)
            end
            return merge(p, (; x = last(legs).y, v = last(legs).v))
        end
        K[2][[1, end]] .= K[3][[1, end]] .= 0
        E1 = gauss(s, Q(st.background_charge), left, after)
        K[1] .= F[1] .- E1
        moved += s.dx / 2 * dot(K[1], F[1] .+ E1)
        foreach((a, b) -> a .+= b, J, K)
        F, now, waves = [E1, F[2], F[3]], time, F
        if time == dt
            # The arrivals do not divide the step of the waves.
            F, G = maxwell(s, F, G, J, E1, dt)
            moved += s.dx / 2 * sum(c -> dot(J[c], waves[c] .+ F[c]), 2:3)
        end
        came = [p for p in after if p.hit == time]
        live = Any[p for p in after if p.hit != time]
        time == dt && (live = Any[merge(p, (; x = Q(s.T(p.x)))) for p in live])
        if terminal
            came, live = map(group -> Any[kicked(p, F, G) for p in group], (came, live))
        end
        isempty(came) && continue
        append!(arrived, came)
        left += total(p -> iszero(p.x) * p.q * p.w, came)
        F, work = recharge(F, live)
        death += work
    end
    terminal || (live = Any[kicked(p, F, G) for p in live])
    loss .+= halves(s, F, G)
    F, G = damp(s, layer, F, G, dt)
    loss .-= halves(s, F, G)
    gain = total(p -> kinetic(s, p), live) + energy(s, F, G)
    gain -= total(p -> kinetic(s, p), rows(species)) + energy(s, E, B)
    live = sort(live; by = p -> p.population)
    before, work = energy(s, E, B), (; birth, death, moved, gain)
    return (; E = F, B = G, J, left, live, loss, before, work..., hits, arrived, contacts, flights)
end

# Sums over the particles at each wall.
at(side, s, p) = p.x == (side - 1) * s.L
const NOTHING = (; q = Q(0), m = Q(1), w = Q(0), x = Q(0), v = zeros(Q, 3))
function bywall(f, s, items)
    return [sum(f, filter(p -> at(side, s, p), items); init = f(NOTHING)) for side = 1:2]
end

"The rows of an inflow for the replay."
function births(st, species, inflow)
    return map(inflow) do b
        ps, x = species[b.population], b.side in (:left, 1) ? Q(0) : Q(st.g.L[1])
        v, w = Q.(collect(b.velocity)), Q(b.weight)
        (; b.population, slot = 0, q = Q(ps.q), m = Q(ps.m), w, x, v)
    end
end

"Compare a step with its replay. `births` are rows for the replay, `options` go to the step."
function check_step(st, species, dt; births = (), turn = nothing, options...)
    s, start, modified = setup(st), diagnose(st, species), yee_modified_energy(st, dt)
    r = replay(st, species, Q(dt); births, turn)
    step!(st, species, dt; options...)
    near(a, b, scale = 1) = abs(Q(a) - Q(b)) <= 64 * Q(eps(s.T)) * max(1, abs(Q(b)), scale)
    agree(a, b, scale = 1) = length(a) == length(b) && all(near.(a, b, scale))
    @test all(map(agree, st.fields.E, r.E))
    @test all(map(agree, st.fields.B, r.B))
    @test all(map(agree, st.last_impulse, r.J))
    live = rows(species)
    @test [(p.population, p.w) for p in live] == [(p.population, p.w) for p in r.live]
    @test all(((a, b),) -> near(a.x, b.x), zip(live, r.live))
    @test all(((a, b),) -> agree(a.v, b.v, maximum(abs, b.v)), zip(live, r.live))

    d = diagnose(st, species)
    @test d.left_plate_charge == r.left
    charge = Q(st.background_charge) * s.L + total(p -> p.q * p.w, live)
    @test d.right_plate_charge == -r.left - charge
    @test agree(d.gauss_residual, zeros(s.n + 1))
    K, U = total(p -> kinetic(s, p), live), energy(s, r.E, r.B)
    wall, supply = bywall(p -> kinetic(s, p), s, r.arrived), bywall(p -> kinetic(s, p), s, births)
    scale = K + U + sum(wall) + sum(supply) + abs(r.gain)
    close(a, b) = near(a, b, scale)
    @test close(d.kinetic_energy, K)
    @test close(d.field_energy, U)
    @test em_field_energy(st) == d.field_energy
    @test d.modified_field_energy == yee_modified_energy(st, dt)
    given = r.moved + r.birth + r.death
    @test close(d.last_work, given)
    @test close(d.last_physical_energy_change, r.gain)
    @test close(d.last_modified_energy_defect, K - Q(start.kinetic_energy) - given)
    if haskey(d, :conductive_layer)
        layer = d.conductive_layer
        @test all(close.(layer.last_face_loss, r.loss))
        @test close(layer.last_source_work, given)
        change = energy(s, exact(st.fields.E), exact(st.fields.B)) - r.before
        spent = sum(layer.last_face_loss) + layer.last_source_work
        @test layer.last_field_defect == change + spent
    elseif isempty(r.arrived) && isempty(births)
        # The energy of the discrete field changes by the work alone.
        @test close(Q(d.modified_field_energy) - Q(modified), -r.moved)
    end
    check_captures(s, start, d, r, close, wall, sum(supply) - r.birth)
    haskey(d, :open_boundary) && check_births(s, start, d, r, close, births, supply)
    haskey(d, :specular_wall) && check_contacts(s, d.specular_wall, r, near, close)
    haskey(d, :specular_wall) && check_places(s, d.specular_wall.contacts, live, Q(dt))
    return r, d
end

charges(s, items) = bywall(p -> p.q * p.w, s, items)
counts(s, items) = [count(p -> at(side, s, p), items) for side = 1:2]
function captures(d)
    haskey(d, :drift_capture) && return d.drift_capture
    return get(d, :terminal_capture, nothing)
end

function check_captures(s, start, d, r, close, wall, supplied)
    c, old = captures(d), captures(start)
    c === nothing && return @test isempty(r.arrived)
    @test close(c.last_transport_work, r.moved)
    @test close(c.last_total_defect, r.gain + sum(wall) + r.death - supplied + sum(r.loss))
    change = energy(s, r.E, r.B) - r.before
    @test close(c.last_field_defect, change + r.moved + r.birth + r.death + sum(r.loss))
    grown(name) = collect(getfield(c, name) .- getfield(old, name))
    @test grown(:cumulative_wall_count) == counts(s, r.arrived)
    @test grown(:cumulative_wall_charge) == charges(s, r.arrived)
    @test all(close.(grown(:cumulative_wall_kinetic), wall))
    @test close(sum(grown(:cumulative_death_work)), r.death)
    @test all(close.(grown(:cumulative_wall_energy), wall .+ grown(:cumulative_death_work)))
    impulse = bywall(p -> momentum(s, p), s, r.arrived)
    for side = 1:2
        change = c.cumulative_wall_impulse[side] .- old.cumulative_wall_impulse[side]
        @test all(close.(collect(change), impulse[side]))
    end
    last = c.last
    isempty(r.arrived) && return @test last === nothing || all(iszero, last.wall_count)
    @test close(sum(last.kinetic_energy), sum(wall))
    @test close(sum(last.death_work), r.death)
    @test close(sum(last.wall_energy), sum(wall) + r.death)
    @test sum(last.charge) == sum(charges(s, r.arrived))
    # What the rounding of the plate transfer leaves in the field and in its energy.
    if haskey(last, :event)
        @test close(last.death_row_residual, 0)
        @test close(last.death_field_defect, 0)
    end
    haskey(c, :flight) || return
    flight = c.flight
    groups(flight) = [group.elapsed for group in flight.clusters for _ in group.arrivals]
    times = haskey(last, :event) ? [flight.elapsed] : groups(flight)
    @test length(times) == length(r.hits)
    @test all(close.(times, r.hits))
    haskey(last, :event) && return
    @test all(group -> close(group.death_row_residual, 0), flight.clusters)
end

function check_births(s, start, d, r, close, births, supply)
    o, old, c = d.open_boundary, start.open_boundary, d.drift_capture
    @test o.last_issued_id == old.last_issued_id + length(births)
    @test collect(o.cumulative_birth_count .- old.cumulative_birth_count) == counts(s, births)
    @test collect(o.cumulative_birth_charge .- old.cumulative_birth_charge) == charges(s, births)
    @test collect(o.cumulative_birth_kinetic .- old.cumulative_birth_kinetic) == supply
    @test close(sum(o.cumulative_birth_work .- old.cumulative_birth_work), r.birth)
    impulse = bywall(p -> momentum(s, p), s, births)
    for side = 1:2
        born, gone = o.cumulative_birth_impulse[side], c.cumulative_wall_impulse[side]
        @test collect(born .- old.cumulative_birth_impulse[side]) == impulse[side]
        @test o.cumulative_reservoir_impulse[side] == gone .- born
    end
    @test o.cumulative_reservoir_charge == c.cumulative_wall_charge .- o.cumulative_birth_charge
    given = o.cumulative_birth_kinetic .- o.cumulative_birth_work
    @test o.cumulative_reservoir_energy == c.cumulative_wall_energy .- given
    isempty(births) && return @test o.last === nothing
    born = [(b.population, Q(b.weight), Q.(collect(b.velocity))) for b in o.last.births]
    @test born == [(p.population, p.w, p.v) for p in births]
    @test close(o.last.birth_row_residual, 0)
    @test close(o.last.birth_field_defect, 0)
    @test o.last.energy_from_reservoirs == o.last.kinetic_to_particles .- o.last.birth_work
end

event(contact) = get(contact, :contact, contact)

"The exact normal velocity with which a particle leaves a wall."
function departure(contact, p)
    haskey(contact, :ideal_outgoing_normal) && return contact.ideal_outgoing_normal
    haskey(contact, :ideal_outgoing) && return contact.ideal_outgoing[1]
    haskey(contact, :outgoing) && return contact.outgoing[1]
    # A mirror reports the momentum that it takes. The fast one leaves out the Lorentz factor.
    name = haskey(contact, :momentum_coefficient) ? :momentum_coefficient : :wall_momentum
    return -contact[name] / (2p.m * p.w)
end

# The place of a particle is rounded once, at the end of its last flight.
function check_places(s, contacts, live, dt)
    events = event.(contacts)
    for (i, e) in enumerate(events)
        same(other) = (other.population, other.slot) == (e.population, e.slot)
        p, wall = only(filter(same, live)), e.side === :left ? 0 : s.L
        rounding = p.x - wall - (dt - e.elapsed) * departure(contacts[i], p)
        @test e.position_rounding == (findlast(same, events) == i ? rounding : 0)
    end
end

"The energy that a particle gains when its last velocity of a step is rounded."
function rounding_work(p, contact)
    normal = haskey(contact, :stored_outgoing_normal)
    stored = normal ? contact.stored_outgoing_normal : contact.stored_outgoing
    stored === nothing && return Q(0)
    ideal = normal ? contact.ideal_outgoing_normal : contact.ideal_outgoing
    return p.m * p.w * (sum(abs2, stored) - sum(abs2, ideal)) / 2
end

function check_contacts(s, wall, r, near, close)
    place(e) = (e.population, e.slot, e.side === :left ? 1 : 2)
    events = map(event, wall.contacts)
    @test place.(events) == [(p.population, p.slot, p.side) for p in r.contacts]
    @test all(near.([e.elapsed for e in events], [p.now for p in r.contacts]))
    for side = 1:2
        here = filter(p -> p.side == side, r.contacts)
        incoming(p) = merge(p, (; v = p.before))
        outgoing(p) = merge(p, (; v = p.after))
        change(p) = momentum(s, incoming(p)) .- momentum(s, outgoing(p))
        given(p) = kinetic(s, incoming(p)) - kinetic(s, outgoing(p))
        impulse, heat = sum(change, here; init = zeros(Q, 3)), total(given, here)
        @test close(wall.wall_momentum[side], impulse[1])
        for name in (:wall_vector_impulse, :wall_impulse)
            haskey(wall, name) && @test all(close.(collect(wall[name][side]), impulse))
        end
        if !haskey(wall, :wall_heat)
            @test close(heat, 0)
            continue
        end
        @test close(wall.wall_heat[side], heat)
        @test close(wall.velocity_rounding_work[side], 0)
        if !s.relativistic
            # The slow models keep this work exactly.
            both = filter(pair -> first(pair).side == side, collect(zip(r.contacts, wall.contacts)))
            work = total(pair -> rounding_work(pair...), both)
            @test wall.velocity_rounding_work[side] == work
        end
        @test close(wall.wall_energy_transfer[side], heat)
    end
    haskey(wall, :legs) || return
    @test wall.represented_kinetic_loss == sum(wall.wall_energy_transfer)
    @test length(wall.legs) == length(r.flights)
    for (leg, flight) in zip(wall.legs, r.flights)
        @test (leg.population, leg.slot) == (flight.population, flight.slot)
        @test near(leg.start, flight.x) && near(leg.deposited_finish, flight.y)
        @test near(leg.closed - leg.opened, flight.span)
        velocity = haskey(leg, :velocity) ? collect(leg.velocity) : [leg.normal]
        @test all(near.(velocity, flight.v[1:length(velocity)], maximum(abs, flight.v)))
    end
end
