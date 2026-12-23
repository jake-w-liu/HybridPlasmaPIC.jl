# The midpoint equations of triangular clouds on Yee grids, evaluated without the code of the
# models. All arrays have three axes, and an axis without extent has one cell. The first axis
# may end at two conducting plates. All other axes are periodic.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const C = 3.0
# The code of these files runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The models round each Lorentz factor to about 1e-32 and no other number before the end of a
# sum. Their sums are compared with numbers of 256 bits.
const TINY = 1e-25

outer(a, b, c) = a .* b' .* reshape(c, 1, 1, :)
# E lies in the cells (2) of its own axis and at the nodes (1) of the others, B vice versa.
const KINDS = [ntuple(d -> 1 + xor(d == c, magnetic), 3) for magnetic in (false, true) for c = 1:3]

# An axis with nodes from zero to the period or from plate to plate, and the clouds on it.
function make_axis(nodes, half_width, closed)
    widths = diff(nodes)
    duals = closed ? ([0; widths] + [widths; 0]) / 2 : widths
    return (; nodes, a = Q(half_width), closed, widths, duals)
end

# The state of a model in plain numbers. Substeps end between the represented positions.
function snapshot(st, species, density)
    g, D = st.g, length(st.g.n)
    closed = g isa NonuniformYeeGrid || !g.periodic[1]
    clouds = st.shape isa Tuple ? st.shape : ntuple(_ -> st.shape, D)
    axes = ntuple(3) do d
        d > D && return make_axis(Q[0, 1], 1 // 2, false)
        nodes = g isa NonuniformYeeGrid ? Q.(g._nodes) : [Q(g.dx[d]) * j for j = 0:g.n[d]]
        return make_axis(nodes, clouds[d].half_width, closed)
    end
    measure = map(KINDS) do kinds
        return outer(map((axis, kind) -> (axis.duals, axis.widths)[kind], axes, kinds)...)
    end
    volume = outer(map(x -> x.duals, axes)...)

    substeps, particles = st.orbit_schedule !== nothing, []
    places = substeps ? H._pyee_orbit_axes(H._pyee_orbit_state(st.orbit_phase).positions) : ()
    for (s, ps) in enumerate(species), i in eachindex(ps.weight)
        row = length(particles) + 1
        stored = [d <= D ? ps.x[d][i] : 0.0 for d = 1:3]
        x = [d <= length(places) ? places[d][row] : Q(stored[d]) for d = 1:3]
        charge, u = Q(ps.q) * Q(ps.weight[i]), [v[i] for v in ps.v]
        marker = (; ps.q, ps.m, w = ps.weight[i], id = ps.id[i], tag = ps.tag[i])
        push!(particles, (; s, i, marker..., charge, stored, x, u))
    end

    cubic(F) = reshape(copy(F), ntuple(d -> size(F, d), 3))
    E, B, J = map(F -> map(cubic, F), (st.fields.E, st.fields.B, st.J))
    counts = something(st.orbit_schedule, map(_ -> 1, Tuple(species)))
    relativistic = st._kinematics isa Val{:relativistic}
    mirrors, charge = st.work.specular !== nothing, cubic(st.charge_np1)
    model = (; D, axes, measure, volume, fixed = volume .* Q.(density), counts, substeps)
    return (; model..., relativistic, mirrors, particles, E, B, J, charge)
end

# All nodes between two places. A periodic axis repeats itself.
function nodes_between(axis, low, high)
    (; nodes, closed) = axis
    inside(X) = low <= X <= high
    closed && return filter(inside, nodes)
    turns = floor(Int, low / nodes[end]):floor(Int, high / nodes[end])
    return filter(inside, [X + turn * nodes[end] for X in nodes[1:(end-1)], turn in turns])
end
# Shares of a cloud at x in the nodes and in the cells. The integrands are quadratic between
# their kinks, where Simpson's rule is exact. All that lies behind a plate belongs to its node.
function shares(axis, x)
    nodes, a, n = typeof(x).(axis.nodes), typeof(x)(axis.a), length(axis.widths)
    at_nodes, in_cells = zeros(typeof(x), n + 1), zeros(typeof(x), n)
    kinks = sort!([x - a; x; x + a; nodes_between(axis, x - a, x + a)])
    for (low, high) in zip(kinks, kinks[2:end])
        middle = (low + high) / 2
        start = axis.closed ? zero(x) : floor(middle / nodes[end]) * nodes[end]
        j = searchsortedlast(nodes, middle - start)
        for (s, part) in ((low, 1 // 6), (middle, 4 // 6), (high, 1 // 6))
            mass = (high - low) * part * (a - abs(s - x)) / a^2
            if 1 <= j <= n
                right = (s - start - nodes[j]) / (nodes[j+1] - nodes[j])
                in_cells[j] += mass
                at_nodes[j] += (1 - right) * mass
                at_nodes[j+1] += right * mass
            else
                at_nodes[clamp(j, 1, n + 1)] += mass
            end
        end
    end
    axis.closed || (at_nodes[1] += pop!(at_nodes))
    return at_nodes, in_cells
end
function deposit(state, particles)
    return state.fixed + sum(particles) do p
        p.charge * outer(map(first, map(shares, state.axes, Tuple(p.x)))...)
    end
end

# Nodes and weights of Gauss's rule with five points on [0, 1], exact up to the degree nine.
const GAUSS = let root = 2sqrt(big(10) / 7), share = 13sqrt(big(70)), middle = big(1) / 2
    far, close = sqrt(5 + root) / 6, sqrt(5 - root) / 6
    light, heavy = (322 - share) / 1800, (322 + share) / 1800
    [
        (middle - far, light),
        (middle - close, heavy),
        (middle, big(64) / 225),
        (middle + close, heavy),
        (middle + far, light),
    ]
end
# Averages along the way from x to y of the shares in the components of E and then of B. While
# no edge and no center of the cloud passes a node, each axis adds a cubic factor.
function path_means(axes, x, y)
    times = [big(0.0), big(1.0)]
    for d = 1:3, offset in (-axes[d].a, 0, axes[d].a)
        x[d] == y[d] && continue
        low, high = minmax(x[d], y[d]) .+ offset
        passed = nodes_between(axes[d], low, high)
        append!(times, [(X - offset - x[d]) / (y[d] - x[d]) for X in passed])
    end
    sort!(clamp!(times, 0, 1))
    samples = []
    for (start, stop) in zip(times, times[2:end]), (point, weight) in GAUSS
        start == stop && continue
        place = x + (start + (stop - start) * point) * (y - x)
        push!(samples, ((stop - start) * weight, map(shares, axes, Tuple(place))))
    end
    return map(KINDS) do kinds
        sum(((weight, rows),) -> weight * outer(map(getindex, rows, kinds)...), samples)
    end
end

# The place at which y is stored. A number that rounds up to the period is stored as zero.
function landing(axis, y)
    axis.closed && return big(Float64(y))
    period = axis.nodes[end]
    start = floor(y / period) * period
    stored = Float64(y - start)
    return start + (stored >= period ? period : stored)
end
# The straight pieces of an orbit that turns back at the plates, with their shares of the time.
function pieces(state, x, travel)
    path, left, direction = [], abs(travel[1]), sign(travel[1])
    while state.mirrors && direction != 0
        plate = direction > 0 ? state.axes[1].nodes[end] : 0
        distance = abs(plate - x[1])
        left < distance && break
        push!(path, (x, [plate, 0, 0], distance / abs(travel[1])))
        x, left, direction = [big(plate), 0, 0], left - distance, -direction
    end
    isempty(path) && return Any[(x, x + travel, 1)]
    return push!(path, (x, x + [direction * left, 0, 0], left / abs(travel[1])))
end

# Slopes along an axis, from the nodes to the cells or back. Behind a plate there is nothing.
function slope(axes, F, d, to_cells)
    if axes[d].closed
        to_cells && return diff(F; dims = 1) ./ axes[d].widths
        nothing_there = zero(F[1:1, :, :])
        return diff([nothing_there; F; nothing_there]; dims = 1) ./ axes[d].duals
    end
    step = ntuple(e -> Int(e == d), 3)
    return (to_cells ? circshift(F, .-step) - F : F - circshift(F, step)) / axes[d].widths[1]
end
function curl(axes, F, c, to_cells)
    next, last = mod1(c + 1, 3), mod1(c + 2, 3)
    return slope(axes, F[last], next, to_cells) - slope(axes, F[next], last, to_cells)
end
# Charges that errors of the current along an axis can bring to each node: a current divided
# by the width of its cell changes the charges at both ends.
function strays(axes, F, d)
    F = abs.(F) ./ (d == 1 ? axes[1].widths : axes[d].widths[1])
    axes[d].closed || return F + circshift(F, ntuple(e -> Int(e == d), 3))
    nothing_there = zero(F[1:1, :, :])
    return [F; nothing_there] + [nothing_there; F]
end
# The plates admit no tangential field, and the model has no current in them.
function ground!(axes, F)
    axes[1].closed && foreach(c -> F[c][[1, end], :, :] .= 0, 2:3)
    return F
end

gamma(state, u) = state.relativistic ? sqrt(1 + dot(u, u) / C^2) : big(1.0)
# The component of B along a line cannot change, so it is no unknown.
first_magnetic(state) = state.D == 1 ? 2 : 1

# The midpoint equations for the velocities after each substep of tau and for the new fields,
# with means of the shares along the orbit and means of the old and the new fields:
#
#     u1 = u0 + tau*q/m*(E + V x B),   E1 = E0 + dt*(c^2*curl(B) - J),   B1 = B0 - dt*curl(E).
#
# The mean velocity is V = (u0 + u1)/(g0 + g1) with g = sqrt(1 + u^2/c^2), or g = 1 without
# relativity. The current has the same shares as the force. The vector z holds the velocities
# after each substep and then the new fields. The velocities are those of a particle that flies
# on behind the plates, where a mirror image of the cavity follows. Return the right-hand sides
# in the order of z.
function midpoint(old, z, new, dt)
    (; D, axes, measure, particles) = old
    E, B = map((old.E, old.B), (new.E, new.B)) do before, after
        [(big.(a) + b) / 2 for (a, b) in zip(before, after)]
    end
    J, slipped = [zeros(BigFloat, size(F)) for F in E], zeros(BigFloat, size(old.charge))
    rhs, ends, contacts, impulse = big.(z), [], [], zeros(BigFloat, 3)
    base, work, path_error = 0, big(0.0), big(0.0)
    for (s, count) in enumerate(old.counts)
        group, tau = filter(p -> p.s == s, particles), big(dt) / count
        N = length(group)
        for p in group
            x, u, mirror, ordinal = BigFloat.(p.x), big.(p.u), [1, 1, 1], 0
            for leg = 1:count
                rows = base + 3N * (leg - 1) + p.i .+ (0:N:2N)
                next, charge = big.(z[rows]), p.charge / count
                V = (u + next) / (gamma(old, u) + gamma(old, next))
                path = pieces(old, x, tau * mirror .* V .* ((1:3) .<= D))
                ideal = path[end][2]
                goal = old.substeps ? ideal : [landing(axes[d], ideal[d]) for d = 1:3]
                # A straight orbit leads to the stored place, and a reflected one jumps there.
                length(path) == 1 && (path[1] = (x, goal, 1))
                jump = path_means(axes, length(path) == 1 ? x : ideal, goal)
                slip, time = goal - ideal, leg - 1
                path_error = max(path_error, maximum(abs, slip))
                slipped += sum(d -> strays(axes, charge * slip[d] * jump[d], d), 1:D)
                for (k, (from, to, share)) in enumerate(path)
                    means = path_means(axes, from, to)
                    electric = mirror .* [dot(E[c], means[c]) for c = 1:3]
                    magnetic = mirror[1] * mirror .* [dot(B[c], means[c+3]) for c = 1:3]
                    kick = share * tau * p.q / p.m * (electric + cross(V, magnetic))
                    for c = 1:3
                        J[c] += share * charge * mirror[c] * V[c] * means[c] ./ measure[c]
                    end
                    work += share * tau * p.charge * dot(V, electric)
                    impulse += p.m * p.w * mirror .* kick
                    u, time = u + kick, time + share
                    k == length(path) && continue
                    ordinal, incoming = ordinal + 1, mirror .* u
                    push!(
                        contacts,
                        (;
                            population = s,
                            slot = p.i,
                            p.id,
                            p.tag,
                            ordinal,
                            side = iszero(to[1]) ? 1 : 2,
                            fraction = time / count,
                            incoming,
                            impulse = 2 * p.m * p.w * incoming[1],
                        ),
                    )
                    mirror = [-mirror[1], 1, 1]
                end
                rhs[rows], x, u = u, goal, next
            end
            push!(ends, (; x, u = mirror .* u))
        end
        base += 3N * count
    end
    ground!(axes, J)
    electric = [old.E[c] + dt * (C^2 * curl(axes, B, c, false) - Float64.(J[c])) for c = 1:3]
    magnetic = [old.B[c] - dt * curl(axes, E, c, true) for c = first_magnetic(old):3]
    rhs[(base+1):end] = reduce(vcat, map(vec, [ground!(axes, electric); magnetic]))
    return (; rhs, E, J, ends, contacts, impulse, work, path_error, slipped)
end

largest(arrays) = maximum(a -> maximum(abs, a), arrays)
near(a, b, limit) = maximum(abs, a .- b) <= limit
momentum(state) = sum(p -> Q(p.m) * Q(p.w) * Q.(p.u), state.particles)
function kinetic(state)
    return sum(state.particles) do p
        u = big.(p.u)
        p.m * big(p.w) * dot(u, u) / (1 + gamma(state, u))
    end
end
function field(state)
    squares(F, offset) = sum(c -> sum(state.measure[offset+c] .* abs2.(Q.(F[c]))), 1:3)
    return (squares(state.E, 0) + Q(C)^2 * squares(state.B, 3)) / 2
end
# What leaves the cell around each node along each axis, for the electric field or the current.
fluxes(state, F) = [state.volume .* slope(state.axes, Q.(F[d]), d, false) for d = 1:state.D]
# Gauss's law defines the charges on the plates, so it is no condition there.
inner(state, F) = state.axes[1].closed ? F[2:(end-1), :, :] : F
gauss(state) = maximum(abs, inner(state, sum(fluxes(state, state.E)) - state.charge))
# Charges are compared with the largest of one, the sum of all moving charges, the charge of a
# node, and the sum of the fluxes around a node.
function charge_unit(state)
    around = inner(state, sum(f -> abs.(f), fluxes(state, state.E)))
    return max(1, sum(p -> abs(p.charge), state.particles), largest((state.charge, around)))
end
# The charge on each plate, from the field in front of it.
function plate_charges(state)
    normal, charge = Q.(vec(state.E[1])), vec(state.charge)
    return (normal[1] - charge[1], -normal[end] - charge[end])
end

# Take one step, compare it with these equations and check the books.
function check_step(st, species, dt; density = 0.0)
    old, clock = snapshot(st, species, density), (st.step[] + 1, st.time[] + dt, dt)
    step!(st, species, dt)
    new, z, report = snapshot(st, species, density), st.work.z, st.last_report
    solve = report isa RelativisticYeeSolveReport ? report.solve : report
    (; D, axes, measure) = old
    mid, closed = midpoint(old, z, new, dt), axes[1].closed

    # Each residual is measured in units of the largest old value, but at least of one. The
    # stored fields also satisfy Gauss's law, so they may differ from the solution.
    units = [max(1, largest(F)) for F in ([p.u for p in old.particles], old.E, old.B)]
    fields = [reduce(vcat, map(vec, new.E)); reduce(vcat, map(vec, new.B[first_magnetic(old):3]))]
    velocities = length(z) - length(fields)
    electric = velocities + sum(length, new.E)
    stored = [z[1:velocities]; fields]
    blocks = (1:velocities, (velocities+1):electric, (electric+1):length(z))
    for (k, rows) in enumerate(blocks)
        solution, state = map(a -> (a[rows] - mid.rhs[rows]) / units[k], (z, stored))
        @test near(st.work.residual[rows], solution, eps() * solve.tolerance)
        @test near(solve.exact_residuals[k], largest((solution, state)), TINY)
    end
    @test solve.scales == Tuple(units)
    @test solve.tolerance ≈ 64eps() + st.controls.rtol * solve.initial_residual
    @test all(solve.exact_residuals .<= solve.tolerance)
    for (p, e) in zip(new.particles, mid.ends)
        @test p.u == e.u && p.stored == Float64.(p.x)
        @test all(d -> near(p.x[d], closed ? e.x[d] : mod(e.x[d], axes[d].nodes[end]), TINY), 1:3)
    end
    @test largest(new.J .- mid.J) <= eps() * largest(mid.J)

    # The charges are exact numbers. Only rounded positions and currents can violate their
    # conservation law.
    unit = charge_unit(old)
    growth = new.charge - old.charge + Q(dt) * sum(fluxes(old, new.J))
    lost = sum(d -> strays(axes, dt * measure[d] .* (new.J[d] - mid.J[d]), d), 1:D)
    @test new.charge == deposit(old, new.particles)
    @test (solve.charge_scale, solve.gauss) == (unit, gauss(new) / unit)
    @test solve.continuity == maximum(abs, growth) / unit
    @test near(solve.current_rounding_bound, maximum(lost) / unit, TINY)
    @test near(solve.kinematic_bound, maximum(mid.slipped) / unit, TINY)
    @test near(solve.path_error, mid.path_error, TINY)

    # The particles gain the work that the fields lose, up to the residuals of the equations.
    limit, K, U = TINY * maximum(units), (kinetic(old), kinetic(new)), (field(old), field(new))
    mass = sum(p -> p.m * p.w, old.particles)
    power = sum(c -> sum(measure[c] .* mid.E[c] .* new.J[c]), 1:3)
    @test solve.delta_field == U[2] - U[1]
    @test near(solve.delta_kinetic, K[2] - K[1], limit)
    @test near((solve.particle_work, solve.exact_current_work), mid.work, limit)
    @test near(solve.current_work, dt * power, limit)
    @test near(solve.energy_change, 0, 100 * solve.tolerance * maximum(units) * max(1, mass))
    @test solve.momentum_change == Tuple(momentum(new) - momentum(old))
    @test (solve.step, solve.time, solve.dt) == clock == (st.step[], st.time[], st.last_dt[])

    d = implicit_yee_em_diagnostics(st)
    fixed, charge = sum(old.fixed), sum(new.charge)
    @test isempty(differences(contents(d.last_report), contents(report)))
    @test (d.kinetic, d.field, d.total) == Float64.((K[2], U[2], K[2] + U[2]))
    @test d.momentum == Tuple(Float64.(momentum(new)))
    @test (d.charge, d.gauss) == (charge, gauss(new) / charge_unit(new))
    @test (d.velocity_time_offset, d.magnetic_time_offset, d.current_time_offset) == (0, 0, -dt / 2)
    @test (get(d, :background_charge, 0), get(d, :mobile_charge, charge)) == (fixed, charge - fixed)
    @test get(d, :orbit_subcycles, map(_ -> 1, old.counts)) == old.counts
    if old.relativistic
        for (energy, (low, high)) in zip(K, (report.kinetic_before, report.kinetic_after))
            @test low <= energy <= high <= low + TINY * energy
        end
        miss = abs(K[2] - K[1] - solve.delta_kinetic)
        @test miss <= report.kinetic_change_error_bound <= TINY * K[2]
        @test d.kinematics === :relativistic_proper_velocity
        @test d.kinetic_bounds == report.kinetic_after
        @test d.total_bounds == report.kinetic_after .+ U[2]
    end
    if closed
        check_plates(old, new, mid, d, solve)
    elseif D > 1
        outflow = old.volume .* sum(c -> slope(axes, Q.(new.B[c]), c, true), 1:D)
        faces = maximum(c -> maximum(abs, old.volume .* Q.(new.B[c]) / axes[c].widths[1]), 1:D)
        @test d.magnetic_gauss == maximum(abs, outflow) / max(1, faces)
    end
    return solve
end

# The charges on the plates end the field. Together with the plasma they are neutral, up to the
# rounding of Gauss's law. The plates receive no charge, up to the residual of the field, but
# twice the normal momentum of each contact.
function check_plates(old, new, mid, d, solve)
    plates, change = plate_charges(new), plate_charges(new) .- plate_charges(old)
    rounded = inner(new, sum(fluxes(new, new.E)) - new.charge)
    @test d.field_boundary === :homogeneous_pec
    @test (d.surface_charge, d.surface_charge_change) == (plates, change)
    @test d.conductor_charge_balance == -sum(rounded)
    @test near(change, 0, 2 * solve.tolerance * solve.scales[2])
    old.mirrors || return @test !haskey(d, :specular_wall)

    wall, scale = d.specular_wall, TINY * maximum(solve.scales)
    sides = [filter(contact -> contact.side == side, mid.contacts) for side = 1:2]
    impulses = [sum(contact -> contact.impulse, side; init = big(0.0)) for side in sides]
    @test (length(wall.contacts), wall.counts) == (length(mid.contacts), Tuple(length.(sides)))
    for (a, b) in zip(wall.contacts, mid.contacts)
        labels = (:population, :slot, :id, :tag, :ordinal, :side)
        @test map(name -> getfield(a, name), labels) == map(name -> getfield(b, name), labels)
        flight = ([a.fraction; a.incoming...; a.impulse], [b.fraction; b.incoming; b.impulse])
        @test near(flight..., scale)
    end
    @test near(wall.wall_impulse, impulses, scale) && wall.wall_work == (0, 0)
    @test near(wall.lorentz_impulse, mid.impulse, scale)
    gain = momentum(new) - momentum(old) + [sum(wall.wall_impulse), 0, 0]
    @test gain == collect(wall.lorentz_impulse .+ wall.residual_impulse)
end

# The trial points of a solve use numbers with twice the digits of Float64. Near the start of a
# step they must give the residuals of exact numbers.
function check_trial(st, species, dt)
    H._pyee_stage!(st, species, dt)
    z = st.work.z .* (1 .+ sin.(eachindex(st.work.z)) / 2^10)
    exact, trial = zero(z), zero(z)
    largest_parts = H._pyee_trial_residual!(trial, st, z)
    H._pyee_residual!(exact, st, z; exact = true)
    parts = map(x -> Q(x.value[1]) + Q(x.value[2]), largest_parts)
    @test near(parts, st.work.exact_residuals, TINY)
    @test near(trial, exact, eps() * largest((exact,)))
end

# Copy a structure with some fields replaced. Some types find their parameters themselves.
function replaced(x; changes...)
    T, changed = typeof(x), (; changes...)
    values = map(name -> get(changed, name, getfield(x, name)), fieldnames(T))
    return applicable(T, values...) ? T(values...) : Base.typename(T).wrapper(values...)
end
edit(; changes...) = state -> merge(state, (; changes...))
const unstepped = (; time = 0.0, step = 0, last_dt = 0.0, last_report = nothing)
