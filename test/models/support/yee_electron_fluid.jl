# A second evaluation of one step of the electron fluid on a periodic Yee line, in rational
# numbers that are never rounded. The electrons are a fluid at the nodes, the ions are clouds.
using LinearAlgebra
include("../../fields/support/yee.jl")
include("saved_states.jl")
# The code of these files runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

root(x) = Q(sqrt(BigFloat(x)))
total(f, rows) = sum(f, rows; init = Q(0))
diagnose(model) = yee_cold_electron_diagnostics(model)
const PAIRS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
matrix(P) = [P[1] P[4] P[5]; P[4] P[2] P[6]; P[5] P[6] P[3]]
components(P) = [P[a, b] for (a, b) in PAIRS]

"Two kinds of ions. The first particle crosses the end of the line."
function ions(T)
    light, heavy = ParticleSet{1,T}(2; q = 0.5, m = 3), ParticleSet{1,T}(2; q = 1, m = 5)
    rows = (
        (light, 1, [3.5, 0.25], [4 1; 0.5 -1; 0.25 0.5]),
        (heavy, 7 / 16, [1, 2.875], [-2 0; 1 0.5; 0 -0.75]),
    )
    for (ps, weight, x, v) in rows
        ps.x[1] .= x
        ps.weight .= weight
        foreach(c -> ps.v[c] .= v[c, :], 1:3)
        ps.id .= (4, 9)
        ps.tag .= (1, 2)
    end
    return [light, heavy]
end

# The charges of the electrons, the fixed ions and the clouds cancel exactly.
const MASS, CHARGE, SPEED = 3 / 4, -5 / 4, 3 / 2
"A line of five cells of 3/4. `laws` are options of the model, and `magnetic` scales B."
function start(; T = Float64, clouds = false, magnetic = 1, laws...)
    fixed = clouds ? [1, 3 / 4, 5 / 4, 1 / 2, 3 / 2] : [3 / 2, 5 / 4, 7 / 4, 1, 2]
    moving = clouds ? (; mobile_ions = ions(T), ion_shape = YeeTriangularCloud(T(5 / 8))) : (;)
    model = YeeColdElectronFluid(
        grid(T, (5,), (3 / 4,), (:periodic,));
        ion_charge = fixed,
        electron_mass = MASS,
        electron_charge = CHARGE,
        c = SPEED,
        mean_electric_x = 1 / 4,
        moving...,
        laws...,
    )
    model.density .= [1, 5 / 4, 3 / 2, 1, 5 / 4]
    model.momentum[1] .= [1 / 2, 1 / 4, -1 / 2, -3 / 8, 1 / 8]
    model.momentum[2] .= [1 / 4, -1 / 2, 1 / 8, 0, 3 / 8]
    model.momentum[3] .= [0, 1 / 8, 1 / 2, -1 / 4, -1 / 8]
    fill_fields!(model.fields, 1 / 4, magnetic, model.g)
    model.fields.B[1] .= magnetic / 2
    model.internal_energy === nothing || (model.internal_energy .= [1, 3 / 4, 2, 3 / 2, 1 / 2])
    if get(laws, :ten_moment, false)
        P = yee_electron_pressure_tensor(model)
        P[1] .= [1, 3 / 4, 1, 1 / 2, 5 / 4]
        P[2] .= [1 / 2, 1, 3 / 4, 3 / 2, 1]
        P[3] .= [3 / 4, 1 / 2, 5 / 4, 1, 1 / 2]
        P[4] .= [1 / 4, -1 / 4, 0, 1 / 8, 1 / 2]
        P[5] .= [-1 / 8, 1 / 4, 1 / 2, 0, 1 / 4]
        P[6] .= [1 / 8, 0, -1 / 4, 1 / 2, -1 / 8]
    end
    return init!(model)
end

# --- Clouds. The share of a cloud in a node or a cell is a difference of powers of its distance.
second(f, a) = u -> (f(u + a) - 2f(u) + f(u - a)) / a^2
"Mean shares of the nodes or cells in a cloud on its way from `x` to `y`."
function shares(s, x, y, cells)
    a, h, n = s.a, s.dx, s.n
    share(f) = cells ? (u -> f(u + h / 2) - f(u - h / 2)) : (u -> h * second(f, h)(u))
    still = cells ? (u -> u * abs(u) / 4) : (u -> abs(u)^3 / 12)
    moving = cells ? (u -> abs(u)^3 / 12) : (u -> u * abs(u)^3 / 48)
    return map(1:n) do j
        total(-2:2) do turn
            center = (j - 1 + (cells ? 1 // 2 : 0) + turn * n) * h
            x == y && return share(second(still, a))(x - center)
            path = share(second(moving, a))
            (path(y - center) - path(x - center)) / (y - x)
        end
    end
end

# --- One node or particle.
"The velocity after the time `h`, first with half of the electric pull and then with the other."
function kick(v, E, B, ratio, h)
    turn = ratio * h / 2 .* B
    v = v .+ ratio * h / 2 .* E
    v = v .+ 2 .* cross(v .+ cross(v, turn), turn) ./ (1 + sum(abs2, turn))
    return v .+ ratio * h / 2 .* E
end
"The electric and magnetic field at node `i`."
function nodal_fields(E, B, i)
    k = mod1(i - 1, length(E[1]))
    mean(F) = (Q(F[k]) + Q(F[i])) / 2
    return [mean(E[1]), Q(E[2][i]), Q(E[3][i])], [Q(B[1][i]), mean(B[2]), mean(B[3])]
end

"What is left of a difference of pressures after the time `h`."
kept(::Nothing, n, trace, h) = Q(1)
kept(rate::Real, n, trace, h) = 1 / (1 + Q(rate) * h + (Q(rate) * h)^2 / 2)
function kept(law, n, trace, h)
    rate = Q(law.coefficient) * n / root(trace / 3n)^3
    haskey(law, :maximum_rate) && (rate = min(rate, Q(law.maximum_rate)))
    return 1 / (1 + rate * h + (rate * h)^2 / 2)
end
"The pressure tensor turns about B and relaxes toward symmetry about B and in all directions."
function relax(P, n, B, laws, ratio, h)
    turn = reduce(hcat, [kick(Q.(axis), zero(B), B, ratio, h) for axis in eachcol(I(3))])
    P, trace = turn * P * turn', tr(P)
    if haskey(laws, :electron_gyrotropization_rate) && any(!iszero, B)
        part = kept(laws.electron_gyrotropization_rate, n, trace, h)
        axis = B * B' / sum(abs2, B)
        along = tr(axis * P)
        P = part * P + (1 - part) * (along * axis + (trace - along) / 2 * (I - axis))
    end
    part = kept(get(laws, :electron_isotropization_rate, nothing), n, trace, h)
    return part * P + (1 - part) * trace / 3 * I
end

# --- The fluid. A node has a density n, a momentum p and what its pressure needs in `heat`.
around(rows, i) = (rows[i], rows[mod1(i + 1, length(rows))])
"Change the sums over each cell by the differences of what passes its faces."
spread(rows, passed, dx) =
    [rows[i] - (passed[i] - passed[mod1(i - 1, length(rows))]) / dx for i in eachindex(rows)]

"Move the fluid without pressure. Both nodes of a face send fluid with all that it carries."
function move_cold(s, nodes, h)
    m = Q(MASS)
    way = [h * p[1] / (m * n) for (n, p) in nodes]
    longest = maximum(abs, way)
    passed = map(1:s.n) do i
        (left, right), shift = around(nodes, i), sum(around(way, i)) / 2
        mixed = min(left[1], right[1]) * (longest - abs(shift))^2 / 4longest
        go, come = max(shift, 0) * left[1] + mixed, max(-shift, 0) * right[1] + mixed
        [go - come; go / left[1] * left[2] - come / right[1] * right[2]]
    end
    moved = spread([[n; p] for (n, p) in nodes], passed, s.dx)
    return [(U[1], U[2:4], nothing) for U in moved], first.(passed)
end

"Move the fluid with the Rusanov flux of the conserved sums `U`."
function move_warm(s, nodes, h)
    m, laws = Q(MASS), s.laws
    pressure((n, p, heat)) =
        haskey(laws, :pressure_coefficient) ? Q(laws.pressure_coefficient) * n^2 * I(3) :
        heat isa Matrix ? heat : (s.gamma - 1) * heat * I(3)
    speeds = map(nodes) do node
        P, stiffness = pressure(node)[1, 1], node[3] isa Matrix ? 3 : s.gamma
        abs(node[2][1]) / (m * node[1]), stiffness * P / (m * node[1])
    end
    fastest = maximum(first, speeds) + root(maximum(last, speeds))
    rows = map(nodes) do node
        n, p, heat = node
        u, P = p / (m * n), pressure(node)
        sums, flux = [n; p], [p[1] / m; u[1] * p + P[:, 1]]
        if heat isa Matrix
            stress = P + p * u'
            pull = P[:, 1] * u'
            sums = [sums; vec(stress)]
            flux = [flux; vec(u[1] * stress + pull + pull')]
        elseif heat !== nothing
            energy = heat + dot(p, u) / 2
            sums, flux = [sums; energy], [flux; u[1] * energy + P[1, 1] * u[1]]
        end
        sums, flux
    end
    passed = map(1:s.n) do i
        (a, f), (b, g) = around(rows, i)
        h / 2 * (f + g - fastest * (b - a))
    end
    moved = map(spread(first.(rows), passed, s.dx)) do U
        n, p = U[1], U[2:4]
        length(U) == 4 && return n, p, nothing
        length(U) == 5 && return n, p, U[5] - sum(abs2, p) / 2(m * n)
        return n, p, reshape(U[5:13], 3, 3) - p * p' / (m * n)
    end
    return moved, first.(passed)
end

"The conductivity at each face, without a limit of the flux."
function conductivity(s, B, warmth)
    law = s.laws.electron_conductivity
    law isa Real && return fill(Q(law), s.n)
    return map(1:s.n) do i
        scale = Q(law.magnetic_scale)^2 + B[1][i]^2
        part = scale / (scale + B[2][i]^2 + B[3][i]^2)
        value = part * Q(law.parallel) + (1 - part) * Q(law.perpendicular)
        haskey(law, :reference_temperature) || return value
        cool = min(1, sum(around(warmth, i)) / 2 / Q(law.reference_temperature))
        value * cool^2 * root(cool)
    end
end
"Conduct heat between the nodes. Return also the transfers and conductivities at the faces."
function conduct(s, nodes, B, h)
    temperature = [heat isa Matrix ? heat / n : (s.gamma - 1) * heat / n for (n, _, heat) in nodes]
    tensor = first(temperature) isa Matrix
    warmth = tensor ? tr.(temperature) / 3 : temperature
    conducting = conductivity(s, B, warmth)
    fractions = zeros(Q, s.n)
    passed = map(1:s.n) do i
        left, right = around(temperature, i)
        flux = (tensor ? Q(2 // 3) : 1) * h * conducting[i] / s.dx * (left - right)
        if haskey(s.laws, :electron_heat_flux_cap)
            limit, size = 2h * Q(s.laws.electron_heat_flux_cap), root(3 * sum(abs2, flux))
            size > limit && (conducting[i] *= limit / size; flux *= limit / size)
        elseif haskey(s.laws, :electron_heat_flux_limit)
            hot = left > right ? nodes[i] : nodes[mod1(i + 1, s.n)]
            warm = max(left, right)
            limit =
                h * Q(s.laws.electron_heat_flux_limit) * hot[1] * warm * root(warm / Q(MASS))
            flux *= limit / (limit + abs(flux))
            fractions[i] = (flux / limit)^2
        end
        flux
    end
    heats = spread(last.(nodes), passed, s.dx)
    warmed = [(n, p, heat) for ((n, p, _), heat) in zip(nodes, heats)]
    return warmed, (; passed, conducting, fraction = maximum(fractions))
end

# --- The whole step.
"The numbers of a model that a step changes, and those that it needs."
function setup(model, laws)
    exact(F) = map(a -> Q.(a), F)
    P = haskey(laws, :ten_moment) ? yee_electron_pressure_tensor(model) : nothing
    nodes = map(1:only(model.g.n)) do i
        heat =
            P !== nothing ? matrix([Q(a[i]) for a in P]) :
            model.internal_energy === nothing ? nothing : Q(model.internal_energy[i])
        Q(model.density[i]), [Q(p[i]) for p in model.momentum], heat
    end
    clouds = []
    for ps in (haskey(laws, :clouds) ? yee_fluid_ions(model) : ()), i in eachindex(ps.weight)
        numbers = (; q = Q(ps.q), m = Q(ps.m), w = Q(ps.weight[i]), x = Q(ps.x[1][i]))
        push!(clouds, (; numbers..., v = [Q(v[i]) for v in ps.v]))
    end
    fields = (; E = exact(model.fields.E), B = exact(model.fields.B))
    # The pressure grows with this power of the density in a sound wave.
    gamma = haskey(laws, :pressure_coefficient) ? Q(2) : Q(model.adiabatic_index)
    shape = (; n = length(nodes), dx = Q(model.g.dx[1]), a = Q(5 // 8), model.g)
    return (; nodes, clouds, fields..., shape..., gamma, laws, model)
end

kinetic(s) = s.dx * total(((n, p, _),) -> sum(abs2, p) / 2(Q(MASS) * n), s.nodes)
ion_kinetic(s) = total(p -> p.m * p.w * sum(abs2, p.v) / 2, s.clouds)
function internal(s)
    haskey(s.laws, :pressure_coefficient) &&
        return s.dx * Q(s.laws.pressure_coefficient) * total(node -> node[1]^2, s.nodes)
    return s.dx * total(s.nodes) do (_, _, heat)
        heat === nothing ? Q(0) : heat isa Matrix ? tr(heat) / 2 : heat
    end
end
field(s) = s.dx / 2 * (total(F -> sum(abs2, F), s.E) + Q(SPEED)^2 * total(F -> sum(abs2, F), s.B))
"The difference between the outflow of E and the charge at each node."
function gauss(s)
    charge = Q.(collect(s.model.ion_charge)) + [Q(CHARGE) * node[1] for node in s.nodes]
    for p in s.clouds
        charge += p.q * p.w / s.dx * shares(s, p.x, p.x, false)
    end
    return (s.E[1] - circshift(s.E[1], 1)) / s.dx - charge
end

"Half of a step of all velocities and pressures. Return also the work on electrons and ions."
function force(s, h)
    m, ratio, works = Q(MASS), Q(CHARGE) / Q(MASS), [Q(0), Q(0)]
    nodes = map(enumerate(s.nodes)) do (i, (n, p, heat))
        E, B = nodal_fields(s.E, s.B, i)
        after = m * n * kick(p / (m * n), E, B, ratio, h)
        works[1] += s.dx * ratio * h * dot(E, p + after) / 2
        n, after, heat isa Matrix ? relax(heat, n, B, s.laws, ratio, h) : heat
    end
    clouds = map(s.clouds) do p
        at_nodes, in_cells = shares(s, p.x, p.x, false), shares(s, p.x, p.x, true)
        E = [dot(in_cells, s.E[1]), dot(at_nodes, s.E[2]), dot(at_nodes, s.E[3])]
        B = [dot(at_nodes, s.B[1]), dot(in_cells, s.B[2]), dot(in_cells, s.B[3])]
        v = kick(p.v, E, B, p.q / p.m, h)
        works[2] += p.q * p.w * h * dot(E, p.v + v) / 2
        (; p..., v)
    end
    return (; s..., nodes, clouds), works...
end

function replay(model, laws, dt)
    old, h, m, charge = setup(model, laws), Q(dt), Q(MASS), Q(CHARGE)
    kicked, work, ion_work = force(old, h / 2)
    cold = !haskey(laws, :pressure_coefficient) && kicked.nodes[1][3] === nothing
    pushed, passed = (cold ? move_cold : move_warm)(kicked, kicked.nodes, h)
    moved = (; kicked..., nodes = pushed)
    electron = [charge * passed]
    for c = 2:3
        both = [a[2][c] + b[2][c] for (a, b) in zip(kicked.nodes, pushed)]
        push!(electron, charge * h / 2m * both)
    end
    ion = [zeros(Q, old.n) for _ = 1:3]
    clouds = map(kicked.clouds) do p
        x = p.x + h * p.v[1]
        ion[1] += p.q * p.w * h * p.v[1] / old.dx * shares(old, p.x, x, true)
        for c = 2:3
            ion[c] += p.q * p.w * h * p.v[c] / old.dx * shares(old, p.x, x, false)
        end
        (; p..., x = mod(x, old.n * old.dx))
    end
    impulse = Tuple(electron + ion)
    E, B = leapfrog(old.g, old.E, old.B, Q(SPEED), h, impulse)
    heated, heat =
        haskey(laws, :electron_conductivity) ? conduct(old, pushed, B, h) : (pushed, nothing)
    new, more_work, more_ion_work = force((; old..., nodes = heated, clouds, E, B), h / 2)
    source(J) = old.dx * total(c -> dot(J[c], old.E[c] + E[c]) / 2, 1:3)
    last = (
        kinetic_change = kinetic(new) - kinetic(old),
        field_change = field(new) - field(old),
        lorentz_work = work + more_work,
        kick_storage = Q(0),
        transport_storage = Q(0),
        field_source = source(impulse),
        charge_change = Q(0),
    )
    # Mixing turns motion into heat, which only a fluid with an energy keeps.
    lost = kinetic(kicked) + internal(kicked) - kinetic(moved) - internal(moved)
    last =
        cold ? (; last..., transport_loss = lost) :
        (; last..., internal_change = internal(new) - internal(old), transport_work = -lost)
    ion_last = (
        kinetic_change = ion_kinetic(new) - ion_kinetic(old),
        lorentz_work = ion_work + more_ion_work,
        kick_storage = Q(0),
        ion_current_work = source(ion),
        electron_current_work = source(electron),
        source_roundoff_work = Q(0),
    )
    return (; old, new, impulse, heat, last, ion_last, h)
end

# --- The comparison.
"Whether all numbers agree up to the rounding of the largest one."
function near(a, b, T, ulps = 64)
    a, b = Q.(collect(Iterators.flatten(a))), collect(Iterators.flatten(b))
    size = max(1, maximum(abs, b; init = Q(0)))
    return length(a) == length(b) && maximum(abs, a - b; init = Q(0)) <= ulps * eps(T) * size
end

"Take a step of a model with the options `laws` and compare it with the replay."
function check_step(model, laws, dt)
    T = eltype(model.density)
    before = diagnose(model)
    r = replay(model, laws, T(dt))
    @test step!(model, dt) === model
    @test (model.step[], model.last_dt[]) == (before.step + 1, dt)
    @test model.time[] == before.time + T(dt)
    (; new) = r
    @test near(model.density, first.(new.nodes), T)
    @test near(model.momentum, [[node[2][c] for node in new.nodes] for c = 1:3], T)
    @test near(model.last_impulse, r.impulse, T)
    @test near(model.fields.E, new.E, T)
    @test near(model.fields.B, new.B, T)
    heats = last.(new.nodes)
    model.internal_energy === nothing || @test near(model.internal_energy, heats, T)
    if haskey(laws, :ten_moment)
        P = yee_electron_pressure_tensor(model)
        @test near(P, [[heat[a, b] for heat in heats] for (a, b) in PAIRS], T)
    end
    if !isempty(new.clouds)
        kinds = yee_fluid_ions(model)
        @test near([ps.x[1] for ps in kinds], [p.x for p in new.clouds], T)
        for c = 1:3
            @test near([ps.v[c] for ps in kinds], [p.v[c] for p in new.clouds], T)
        end
    end

    d, stored = diagnose(model), setup(model, laws)
    @test (d.time, d.step) == (model.time[], model.step[])
    @test near(d.kinetic_energy, kinetic(stored), Float64)
    @test d.field_energy == field(stored)
    @test near(get(d, :internal_energy, 0), internal(stored), Float64)
    @test d.gauss_error == maximum(abs, gauss(stored)) < 64eps(T)
    @test d.continuity_error < 64eps(T)
    @test d.longitudinal_ampere_error < 8eps(T)
    @test abs(d.charge) < 64eps(T)
    parts = r.last
    # The scheme keeps the field energy less (c dt)^2/8 |curl E|^2.
    bend(s) = s.dx / 8 * (Q(SPEED) * r.h)^2 * total(F -> sum(abs2, F), curl(s.E, s.g, true))
    residuals = (
        field_residual = bend(new) - bend(r.old),
        force_source_residual = parts.lorentz_work - parts.field_source,
        physical_total_change = parts.kinetic_change +
                                parts.field_change +
                                get(parts, :internal_change, 0),
    )
    if !isempty(new.clouds)
        work, change = r.ion_last.lorentz_work, r.ion_last.kinetic_change
        add = (Q(0), work, change)
        residuals = map(+, residuals, NamedTuple{keys(residuals)}(add))
        @test near(d.ion_kinetic_energy, ion_kinetic(stored), Float64)
        check_work(d.ion_last, r.ion_last, before.ion_cumulative, d.ion_cumulative, T)
    end
    check_work(d.last, merge(parts, residuals), before.cumulative, d.cumulative, T)
    haskey(laws, :electron_conductivity) && check_heat(d.conduction, r, T)
    return r, d
end
function check_work(found, expected, before, after, T)
    @test Set(keys(found)) == Set(keys(expected))
    for name in keys(found)
        @testset let name = name
            @test near(found[name], expected[name], T)
            @test after[name] == before[name] + found[name]
        end
    end
end
function check_heat(found, r, T)
    tensor = first(r.heat.passed) isa Matrix
    @test near(found.last_face_energy, tensor ? tr.(r.heat.passed) / 2 : r.heat.passed, T)
    @test near(found.last_storage_energy, 0, T)
    @test found.last_duration == r.h
    aligned = r.old.laws.electron_conductivity isa NamedTuple
    if tensor && (aligned || haskey(r.old.laws, :electron_heat_flux_cap))
        @test near(found.last_face_conductivity, r.heat.conducting, T)
        faces = [[flux[a, b] for flux in r.heat.passed] for (a, b) in PAIRS]
        @test near(found.last_face_pressure_transfer, faces, T)
    elseif aligned
        @test near(found.last_face_classical_conductivity, r.heat.conducting, T)
    end
    haskey(found, :last_max_cap_fraction_squared) &&
        @test near(found.last_max_cap_fraction_squared, r.heat.fraction, T)
end
