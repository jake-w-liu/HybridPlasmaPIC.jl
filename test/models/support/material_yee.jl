# A second evaluation of one step of particles in a conducting box with material walls, in
# rational numbers that are never rounded.
using LinearAlgebra
include("../../fields/support/yee.jl")
include("saved_states.jl")
# The code of these files runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

root(x) = Q(sqrt(BigFloat(x)))
total(f, rows) = sum(f, rows; init = Q(0))

"Particles from rows of a place and a velocity."
function particles(T, D, rows; q, m = 1, weight = 1 / 2)
    ps = ParticleSet{D,T}(length(rows); q, m)
    for (i, (x, v)) in enumerate(rows)
        foreach(d -> ps.x[d][i] = x[d], 1:D)
        foreach(c -> ps.v[c][i] = v[c], 1:3)
    end
    ps.weight .= weight
    ps.tag .= 1:length(rows)
    return ps
end

# --- Shares of the nodes and cells at a place.
hat(u) = max(0, 1 - abs(u))
"How much the entry `I` of a component contributes at the place `x`, counted in cells."
function share(x, I, nodal, n)
    return prod(eachindex(x)) do d
        nodal[d] && return hat(x[d] - (I[d] - 1))
        Q(min(floor(Int, x[d]), n[d] - 1) == I[d] - 1)
    end
end
nodals(electric, c, D) = ntuple(d -> nodal(electric, c, d), D)
gather(F, s, x, electric) =
    map(1:3) do c
        kinds = nodals(electric, c, s.D)
        total(I -> share(x ./ s.dx, I, kinds, s.n) * F[c][I], CartesianIndices(F[c]))
    end
function deposit!(charge, s, x, amount)
    for I in CartesianIndices(charge)
        charge[I] += amount * share(x ./ s.dx, I, ntuple(_ -> true, s.D), s.n)
    end
end
"Add the way of a charge from `x` to `y` in the time `h`, in pieces that stay in one cell."
function travel!(J, s, x, y, v, h, charge)
    parts = Q[0, 1]
    for d = 1:s.D, plane = 1:(s.n[d]-1)
        part = y[d] == x[d] ? Q(0) : (plane * s.dx[d] - x[d]) / (y[d] - x[d])
        0 < part < 1 && push!(parts, part)
    end
    sort!(unique!(parts))
    for (a, b) in zip(parts, parts[2:end]), c = 1:3
        way = (b - a) * (c <= s.D ? y[c] - x[c] : v[c] * h)
        kinds = nodals(true, c, s.D)
        # The shares are quadratic on the way, so Simpson's rule is exact. The cell is the one of
        # the middle.
        start, middle, stop = [(x + p * (y - x)) ./ s.dx for p in (a, (a + b) / 2, b)]
        for I in CartesianIndices(J[c])
            inside = c > s.D || floor(middle[c]) == I[c] - 1
            inside || continue
            ends = map((start, stop)) do z
                prod(d -> kinds[d] ? hat(z[d] - (I[d] - 1)) : Q(1), 1:s.D)
            end
            J[c][I] += charge * way * (sum(ends) + 4share(middle, I, kinds, s.n)) / 6
        end
    end
end

lorentz(s, v) = s.relativistic ? 1 / root(1 - sum(abs2, v) / s.c^2) : Q(1)
"The velocity after half of a step in the fields at `x`."
function kick(s, p, x, v, fields)
    E, B, ratio = gather(fields.E, s, x, true), gather(fields.B, s, x, false), p.q / p.m * s.h / 4
    gamma(u) = s.relativistic ? root(1 + sum(abs2, u) / s.c^2) : Q(1)
    u = lorentz(s, v) .* v .+ ratio .* E
    turn = ratio / gamma(u) .* B
    u = u .+ 2 .* cross(u .+ cross(u, turn), turn) ./ (1 + sum(abs2, turn)) .+ ratio .* E
    return u ./ gamma(u)
end
momentum(s, p, v) = p.m * p.w * lorentz(s, v) .* v
kinetic(s, p, v) =
    s.relativistic ? p.m * p.w * s.c^2 * (lorentz(s, v) - 1) : p.m * p.w * sum(abs2, v) / 2

# --- The step.
function rows(species)
    found = []
    for (population, ps) in enumerate(species), i in eachindex(ps.weight)
        numbers = (; q = Q(ps.q), m = Q(ps.m), w = Q(ps.weight[i]), id = ps.id[i], tag = ps.tag[i])
        x, v = [Q(a[i]) for a in ps.x], [Q(a[i]) for a in ps.v]
        push!(found, (; population, numbers..., x, v))
    end
    return found
end
field_energy(s, F) =
    prod(s.dx) / 2 * (total(a -> sum(abs2, Q.(a)), F.E) + s.c^2 * total(a -> sum(abs2, Q.(a)), F.B))

"""
Replay a step from the snapshot `old`. `turn(p, sides, v, k)` is the velocity after the contact
`k` of the step with the walls `sides`, or `nothing` if the particle stays there. `births` are
the particles that start at a wall in this step, as rows of the model.
"""
function replay(model, old, births, turn)
    g, cfg = old.fields_grid, model.configuration
    shape = (; D = length(g.n), g.n, dx = Q.(collect(g.dx)), L = Q.(collect(g.L)))
    s = (; shape..., c = Q(cfg.c), h = Q(cfg.dt), cfg.relativistic)
    J, surface = map(a -> zeros(Q, size(a)), old.fields.E), copy(old.surface)
    before, events = rows(old.species), []
    note(p, kind, t, x, sides, v, w, charge) = push!(
        events,
        (;
            p.population,
            p.id,
            p.tag,
            kind,
            numbers = [t; x; v; w; charge; momentum(s, p, v) - momentum(s, p, w)],
            energy = kinetic(s, p, v) - kinetic(s, p, w),
            sides,
        ),
    )
    entering = map(births) do b
        ps = old.species[b.population]
        numbers = (; q = Q(ps.q), m = Q(ps.m), w = Q(b.weight), b.id, b.tag)
        p = (; b.population, numbers..., x = Q.(collect(b.position)), v = Q.(collect(b.velocity)))
        deposit!(surface, s, p.x, -p.q * p.w)
        sides = [d == b.axis ? Int(b.side) : 0 for d = 1:s.D]
        note(p, :birth, Q(0), p.x, sides, zeros(Q, 3), p.v, -p.q * p.w)
        p
    end
    moving = [before; collect(entering)]
    order = sortperm([p.population for p in moving])
    moved = []
    for p in moving[order]
        x, v, t, stays, contacts = p.x, kick(s, p, p.x, p.v, old.fields), Q(0), false, 0
        while true
            goal = [v[d] > 0 ? s.L[d] : Q(0) for d = 1:s.D]
            times = [v[d] == 0 ? 2s.h : (goal[d] - x[d]) / v[d] for d = 1:s.D]
            span = min(minimum(times), s.h - t)
            y = x + span * v[1:s.D]
            sides = [times[d] == span ? Int(sign(v[d])) : 0 for d = 1:s.D]
            travel!(J, s, x, y, v, span, p.q * p.w)
            x, t = y, t + span
            all(iszero, sides) && break
            contacts += 1
            after = turn(p, sides, v, contacts)
            if after isa Tuple
                stays = true
                deposit!(surface, s, x, p.q * p.w)
                note(p, :capture, t, x, collect(after), v, zeros(Q, 3), p.q * p.w)
                break
            end
            note(p, :return, t, x, sides, v, after, Q(0))
            v = after
            t == s.h && break
        end
        stays || push!(moved, (; p..., x, v))
    end
    impulse = ntuple(3) do c
        walls(I) = any(d -> d != c && I[d] in (1, s.n[d] + 1), 1:s.D)
        [walls(I) ? Q(0) : J[c][I] / prod(s.dx) for I in CartesianIndices(J[c])]
    end
    E, B = leapfrog(g, old.fields.E, old.fields.B, s.c, s.h, impulse)
    after = [(; p..., v = kick(s, p, p.x, p.v, (; E, B))) for p in moved]
    mean = map((a, b) -> (Q.(a) + b) / 2, old.fields.E, E)
    gain = total(p -> kinetic(s, p, p.v), after) - total(p -> kinetic(s, p, p.v), before)
    work = (
        field_change = field_energy(s, (; E, B)) - field_energy(s, old.fields),
        kinetic_change = gain,
        current_work = total(c -> dot(J[c], mean[c]), 1:3),
        material_gain = total(e -> e.energy, events),
    )
    return (; s, E, B, J, surface, after, events, work)
end

# --- The comparison.
"Whether all numbers agree up to the rounding of the largest one."
function near(a, b, T, ulps = 64)
    a, b = Q.(collect(Iterators.flatten(a))), collect(Iterators.flatten(b))
    size = max(1, maximum(abs, b; init = Q(0)))
    return length(a) == length(b) && maximum(abs, a - b; init = Q(0)) <= ulps * eps(T) * size
end
snapshot(model) = (; material_yee_snapshot(model)..., fields_grid = model.configuration.g)

"Take a step and compare it with the replay. Without `turn` the recorded velocities are used."
function check_step(model, turn = nothing; births = ())
    old, before = snapshot(model), material_yee_diagnostics(model)
    @test step!(model) === model
    new, d = snapshot(model), material_yee_diagnostics(model)
    T, cfg = typeof(new.time), model.configuration
    if turn === nothing
        returned = filter(e -> e.kind === :return, d.events)
        turn = function (p, sides, v, k)
            mine = filter(e -> (e.population, e.id) == (p.population, p.id), returned)
            return k <= length(mine) ? collect(mine[k].outgoing) : Tuple(sides)
        end
    end
    r = replay(model, old, births, turn)
    (; s) = r
    @test (new.step, d.step) == (old.step + 1, old.step + 1)
    @test new.time == d.time == old.time + cfg.dt
    @test near(new.fields.E, r.E, T)
    @test near(new.fields.B, r.B, T)
    @test near(new.current, r.J, T)
    @test near(new.surface, r.surface, T)
    names(p) = (p.population, p.id, p.tag, p.q, p.m, p.w)
    live = rows(new.species)
    @test names.(live) == names.(r.after)
    @test near([p.x for p in live], [p.x for p in r.after], T)
    @test near([p.v for p in live], [p.v for p in r.after], T)

    # The charge of the stored places is exact, and so is the balance with the surface.
    charge = Q.(cfg.fixed)
    foreach(p -> deposit!(charge, s, p.x, p.q * p.w), live)
    @test new.charge == charge
    @test sum(new.charge) + sum(new.surface) == sum(old.charge) + sum(old.surface)

    labels(e) = (e.population, e.id, e.tag, e.kind, collect(Int, e.sides))
    numbers(e) = [e.elapsed; e.point...; e.incoming...; e.outgoing...; e.charge; e.momentum...]
    @test labels.(d.events) == labels.(r.events)
    @test all(e -> e.step == new.step, d.events)
    @test near(numbers.(d.events), [e.numbers for e in r.events], T)
    @test near([e.energy for e in d.events], [e.energy for e in r.events], T)
    # Each wall of a corner gets the same part of a contact.
    for axis = 1:s.D, (k, side) in enumerate((-1, 1))
        met = filter(e -> e.sides[axis] == side, d.events)
        part(f) = total(e -> f(e) / count(!iszero, e.sides), met)
        now, then = d.material[axis][k], before.material[axis][k]
        @test now.charge - then.charge == part(e -> e.charge)
        @test now.momentum .- then.momentum == ntuple(c -> part(e -> e.momentum[c]), 3)
        @test now.energy - then.energy == part(e -> e.energy)
    end

    @test near(collect(d.work)[1:4], collect(r.work), T)
    @test d.work.field_defect == d.work.field_change + d.work.current_work
    scattered = d.collisions === nothing ? 0 : total(t -> t.energy, d.collisions)
    defect = d.work.kinetic_change - d.work.current_work + d.work.material_gain - scattered
    @test d.work.particle_defect == defect
    @test d.field_energy == field_energy(s, new.fields)
    @test near(d.kinetic_energy, total(p -> kinetic(s, p, p.v), live), T)
    check_constraints(new, d, s, T)
    return r, d
end

"Compare the outflow of E from each node with its charge, and check that B has no sources."
function check_constraints(new, d, s, T)
    E, B = new.fields.E, new.fields.B
    entry(a, I) = checkbounds(Bool, a, I) ? Q(a[I]) : Q(0)
    outflow(F, I, step) =
        total(1:s.D) do axis
            unit = CartesianIndex(ntuple(k -> Int(k == axis), s.D))
            step * (entry(F[axis], I) - entry(F[axis], I - step * unit)) / s.dx[axis]
        end
    walls(I) = any(axis -> I[axis] in (1, s.n[axis] + 1), 1:s.D)
    flux = [prod(s.dx) * outflow(E, I, 1) for I in CartesianIndices(new.charge)]
    inside = filter(!walls, CartesianIndices(new.charge))
    @test d.gauss_error == maximum(abs, flux[inside] - new.charge[inside]) < 64eps(T)
    induced = flux - new.charge - new.surface
    induced[inside] .= 0
    @test d.induced_charge == induced
    @test d.magnetic_error == maximum(I -> abs(outflow(B, I, -1)), CartesianIndices(s.n)) < 64eps(T)
end
