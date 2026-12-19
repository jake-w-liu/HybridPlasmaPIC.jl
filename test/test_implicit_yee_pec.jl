# PEC cavities of equal and unequal cells with one or more legs per step, checked against
# direct cloud integrals.
module ImplicitYeePECTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const N = 4                                 # cells between plates at 0 and 4
const HALF = 0.625
const C = 3.0
const BACKGROUND = 0.125

struct Mesh
    nodes::Vector{Float64}
    width::Vector{Float64}
    dual::Vector{Float64}
end
function Mesh(nodes)
    width = diff(nodes)
    return Mesh(nodes, width, ([0.0; width] .+ [width; 0.0]) ./ 2)
end
const UNIT = Mesh([0.0, 1.0, 2.0, 3.0, 4.0])
const UNEQUAL = Mesh([0.0, 0.5, 1.5, 2.25, 4.0])
grid(mesh) =
    mesh === UNIT ? YeeGrid((N,), (Float64(N),); boundaries = (:pec,)) :
    NonuniformYeeGrid(mesh.nodes)

# Simpson's rule is exact for the cubic integrands between breakpoints.
function simpson(f, low, high, breaks)
    high > low || return 0.0
    points = sort!(unique!([low; filter(b -> low < b < high, collect(Float64, breaks)); high]))
    return sum(1:(length(points)-1)) do i
        a, b = points[i], points[i+1]
        (b - a) * (f(a) + 4 * f((a + b) / 2) + f(b)) / 6
    end
end

cloud(s) = (HALF - abs(s)) / HALF^2
# Linear nodal basis, continued as a constant beyond each plate.
function hat(mesh, i, s)
    distance = s - mesh.nodes[i]
    beyond = (i == 1 && distance < 0) || (i == N + 1 && distance > 0)
    (beyond || iszero(distance)) && return 1.0
    return max(0.0, 1 - abs(distance) / mesh.width[distance < 0 ? i - 1 : i])
end
function cell_share(mesh, i, x)
    low, high = max(mesh.nodes[i], x - HALF), min(mesh.nodes[i+1], x + HALF)
    return simpson(s -> cloud(s - x), low, high, (x,))
end
node_share(mesh, i, x) =
    simpson(s -> cloud(s - x) * hat(mesh, i, s), x - HALF, x + HALF, [x; mesh.nodes])
function path_mean(f, mesh, x, y)
    x == y && return f(x)
    breaks = [mesh.nodes; mesh.nodes .- HALF; mesh.nodes .+ HALF]
    return simpson(f, min(x, y), max(x, y), breaks) / abs(y - x)
end

# Straight legs (from, to, fraction of the interval, normal parity) between reflections.
function reflected_legs(x, travel)
    stop = x + travel
    low, high = minmax(x, stop)
    walls = filter(wall -> low < wall < high, N .* (floor(Int, low / N):ceil(Int, high / N)))
    travel < 0 && reverse!(walls)
    cuts = [x; walls; stop]
    legs = NamedTuple{(:from, :to, :fraction, :parity),Tuple{Float64,Float64,Float64,Int}}[]
    from, parity = x, 1
    for i = 1:(length(cuts)-1)
        span = cuts[i+1] - cuts[i]
        to = from + parity * span
        push!(legs, (; from, to, fraction = iszero(travel) ? 1.0 : span / travel, parity))
        from, parity = to, -parity
    end
    return legs
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
gamma(u, relativistic) = relativistic ? sqrt(1 + sum(abs2, u) / C^2) : 1.0
velocity(v, p) = ntuple(c -> v[c][p], 3)
momentum(species) =
    sum(species) do ps
        sum(p -> ps.m * ps.weight[p] .* collect(velocity(ps.v, p)), eachindex(ps.weight))
    end
function energy(mesh, species, E, B, relativistic)
    kinetic = sum(species) do ps
        sum(eachindex(ps.weight)) do p
            u = velocity(ps.v, p)
            ps.m * ps.weight[p] * sum(abs2, u) / (1 + gamma(u, relativistic))
        end
    end
    electric = sum(mesh.width .* E[1] .^ 2) + sum(mesh.dual .* (E[2] .^ 2 .+ E[3] .^ 2))
    return kinetic + (electric + C^2 * sum(mesh.width .* (B[2] .^ 2 .+ B[3] .^ 2))) / 2
end
function charge(mesh, species)
    return map(1:(N+1)) do i
        mobile = sum(species) do ps
            share(p) = node_share(mesh, i, ps.x[1][p])
            sum(p -> ps.q * ps.weight[p] * share(p), eachindex(ps.weight))
        end
        mobile + mesh.dual[i] * BACKGROUND
    end
end

function population(q, m, x, v, weights)
    ps = ParticleSet{1,Float64}(length(x); q, m)
    ps.x[1] .= x
    ps.weight .= weights
    foreach(c -> ps.v[c] .= getindex.(v, c), 1:3)
    return ps
end
# The plasma carries a net charge, which the plates balance.
function plasma(fast; counts = (3, 2))
    electrons = [(-2.0, 0.2, 0.3), (0.5, 0.4, 0.2), (fast, 0.6, 0.1)]
    ions = [(-0.3, 0.0, 0.3), (0.3, 0.2, 0.2)]
    e, i = map(n -> 1:n, counts)
    return [
        population(-1.0, 1.0, [0.3, 1.45, 3.7][e], electrons[e], 0.25 .+ e ./ 32),
        population(1.0, 2.0, [0.9, 2.4][i], ions[i], 0.25 .+ i ./ 32),
    ]
end
function cavity(species; mesh = UNIT, normal = 0.1, options...)
    st = ImplicitYeeEMPICStepper(
        grid(mesh),
        species;
        shape = YeeTriangularCloud(HALF),
        c = C,
        background_charge = BACKGROUND,
        particle_boundary = :specular,
        nonlinear_rtol = 1e-13,
        options...,
    )
    st.fields.E[1] .= normal
    st.fields.E[2][2:N] .= [0.2, -0.1, 0.15]
    st.fields.E[3][2:N] .= [-0.05, 0.1, 0.2]
    st.fields.B[2] .= [0.02, -0.04, 0.03, 0.01]
    st.fields.B[3] .= [0.05, 0.01, -0.03, 0.04]
    return init!(st, species)
end
orbits(st) = H._pyee_orbit_state(st.orbit_phase)
receipt(st, species) = get(implicit_yee_em_diagnostics(st, species), :specular_wall, nothing)
state(st, species) = deepcopy((
    st.fields.E,
    st.fields.B,
    st.J,
    st.charge_np1,
    st.time[],
    st.step[],
    [(ps.x, ps.v, ps.weight) for ps in species],
    receipt(st, species),
    st.orbit_schedule === nothing ? nothing : orbits(st).positions,
))

function check_step(st, species, fields, opening, dt, relativistic; mesh = UNIT)
    close(a) = maximum(abs, a) <= 1e-10
    E0, B0 = fields
    E, B = map((a, b) -> (a .+ b) ./ 2, (E0, B0), (st.fields.E, st.fields.B))
    current = map(zero, E0)
    schedule = something(st.orbit_schedule, map(_ -> 1, species))
    single = st.orbit_schedule === nothing
    solution = single ? orbits(st).opening.solution : orbits(st).interval.solution
    result = implicit_yee_em_diagnostics(st, species)
    wall = receipt(st, species)
    impulses, lorentz = [0.0, 0.0], zeros(3)
    contact = row = 0
    for (s, (old, new, count)) in enumerate(zip(opening, species, schedule))
        n = nparticles(old)
        for p = 1:n
            # The unknowns keep the normal direction that the marker had at the opening.
            x, u, direction, ordinal = old.x[1][p], velocity(old.v, p), 1, 0
            mass, amount = old.m * old.weight[p], old.q * old.weight[p] / count
            for leg = 1:count
                block = row + 3n * (leg - 1)
                next = ntuple(c -> solution[block+(c-1)*n+p], 3)
                V = (u .+ next) ./ (gamma(u, relativistic) + gamma(next, relativistic))
                chart, elapsed = u, (leg - 1) / count
                pieces = reflected_legs(x, direction * dt / count * V[1])
                for (k, piece) in enumerate(pieces)
                    along(share) = path_mean(share, mesh, piece.from, piece.to)
                    cells = [along(x -> cell_share(mesh, i, x)) for i = 1:N]
                    nodes = [along(x -> node_share(mesh, i, x)) for i = 1:(N+1)]
                    parity = direction * piece.parity
                    flip = (parity, 1, 1)
                    electric = flip .* (sum(cells .* E[1]), sum(nodes .* E[2]), sum(nodes .* E[3]))
                    magnetic = parity .* (0.0, sum(cells .* B[2]), sum(cells .* B[3]))
                    factor = piece.fraction * dt / count * old.q / old.m
                    kick = factor .* (electric .+ cross3(V, magnetic))
                    chart = chart .+ kick
                    lorentz .+= mass .* flip .* kick
                    current[1] .+= (amount * piece.fraction * parity * V[1]) .* cells ./ mesh.width
                    for c = 2:3
                        flux = amount * piece.fraction * V[c]
                        current[c][2:N] .+= flux .* nodes[2:N] ./ mesh.dual[2:N]
                    end
                    elapsed += piece.fraction / count
                    k == length(pieces) && continue
                    ordinal += 1
                    event = wall.contacts[contact+=1]
                    side = piece.to < N / 2 ? 1 : 2
                    incoming = flip .* chart
                    @test (event.population, event.slot, event.ordinal) == (s, p, ordinal)
                    @test event.side == side && close(event.fraction - elapsed)
                    @test close(event.incoming .- incoming)
                    @test close(event.impulse - 2 * mass * incoming[1])
                    impulses[side] += 2 * mass * incoming[1]
                end
                @test close(next .- chart)
                x, u = last(pieces).to, next
                direction *= last(pieces).parity
            end
            @test close(new.x[1][p] - x)
            @test velocity(new.v, p) == (direction, 1, 1) .* u
        end
        row += 3n * count
    end
    if wall === nothing
        @test iszero(contact)
    else
        @test contact == length(wall.contacts) == sum(wall.counts)
        @test close(wall.wall_impulse .- impulses) && close(wall.lorentz_impulse .- lorentz)
        @test all(iszero, wall.wall_work)
    end
    change = momentum(species) .- momentum(opening)
    @test close(change .+ [sum(impulses), 0.0, 0.0] .- lorentz)

    inner = 2:N
    @test all(c -> close(st.J[c] .- current[c]), 1:3)
    @test close(st.fields.E[1] .- E0[1] .+ dt .* current[1])
    for (c, rotation) in ((2, -diff(B[3])), (3, diff(B[2])))
        expected = dt .* (C^2 .* rotation ./ mesh.dual[inner] .- current[c][inner])
        @test close((st.fields.E[c].-E0[c])[inner] .- expected)
        @test iszero(st.fields.E[c][1]) && iszero(st.fields.E[c][N+1])
    end
    @test close(st.fields.B[2] .- B0[2] .- dt .* diff(E[3]) ./ mesh.width)
    @test close(st.fields.B[3] .- B0[3] .+ dt .* diff(E[2]) ./ mesh.width)
    rho = charge(mesh, species)
    @test close(st.charge_np1 .- rho)
    @test close(diff(st.fields.E[1]) .- rho[inner])
    # Reflections carry no charge onto the plates.
    plates = (st.fields.E[1][1] - rho[1], -st.fields.E[1][N] - rho[N+1])
    @test close(result.surface_charge .- plates) && close(result.surface_charge_change)
    @test close(result.conductor_charge_balance)
    after = energy(mesh, species, st.fields.E, st.fields.B, relativistic)
    @test close(after - energy(mesh, opening, E0, B0, relativistic))
    return wall === nothing ? (0, 0) : wall.counts
end

@testset "Cavity, $cells cells, $kinematics $particle_boundary, subcycles $subcycles" for (
        kinematics,
        particle_boundary,
        fast,
        subcycles,
        steps,
        contacts,
    ) in (
        (:nonrelativistic, :specular, 36.0, 1, (1 / 4, 1 / 8), ((2, 2), (1, 0))),
        (:relativistic, :specular, 30.0, 1, (1 / 4, 1 / 8), ((1, 1), (0, 0))),
        (:nonrelativistic, :specular, 36.0, (4, 2), (1 / 4, 1 / 8), ((2, 2), (1, 0))),
        (:relativistic, :specular, 30.0, (4, 2), (1 / 4, 1 / 8), ((1, 1), (0, 0))),
        (:relativistic, :reject, 1.0, (4, 2), (1 / 16, 1 / 16), ((0, 0), (0, 0))),
    ),
    cells in (:equal, :unequal)

    mesh = cells === :equal ? UNIT : UNEQUAL
    relativistic = kinematics === :relativistic
    options = (; mesh, kinematics, particle_boundary, subcycles)
    species = plasma(fast)
    st = cavity(species; options...)
    function checked_step(dt)
        fields, opening = deepcopy((st.fields.E, st.fields.B)), deepcopy(species)
        step!(st, species, dt)
        return check_step(st, species, fields, opening, dt, relativistic; mesh)
    end
    @test checked_step(steps[1]) == contacts[1]

    twins = map(1:2) do _
        others = plasma(fast; counts = (1, 2))
        (cavity(others; options...), others)
    end
    strays = plasma(fast)
    event_free = particle_boundary === :reject
    change = event_free ? (; subcycles = (2, 4)) : (; max_wall_contacts = 8)
    wrong = cavity(strays; options..., change...)
    untouched = state(wrong, strays)
    mktempdir() do directory
        raw, archive = joinpath(directory, "cavity.chk"), joinpath(directory, "cavity.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(twins[1]..., raw)
        load_archive!(twins[2]..., archive)
        @test_throws ArgumentError load_checkpoint!(wrong, strays, raw)
    end
    @test isequal(state(wrong, strays), untouched)
    @test all(twin -> isequal(state(twin...), state(st, species)), twins)
    @test checked_step(steps[2]) == contacts[2]
    foreach(twin -> step!(twin..., steps[2]), twins)
    @test all(twin -> isequal(state(twin...), state(st, species)), twins)
    if event_free
        # The first electron would cross the left plate.
        settled = state(st, species)
        @test_throws ImplicitEMConvergenceError step!(st, species, 1 / 4)
        @test isequal(state(st, species), settled)
    end
end

@testset "Contact budget" begin
    # The fastest electron meets the plates three times.
    species = plasma(36.0)
    st = cavity(species; max_wall_contacts = 3)
    step!(st, species, 1 / 4)
    @test receipt(st, species).counts == (2, 2)
    strays = plasma(36.0)
    short = cavity(strays; max_wall_contacts = 2)
    before = state(short, strays)
    @test_throws ImplicitEMConvergenceError step!(short, strays, 1 / 4)
    @test isequal(state(short, strays), before)
end

@testset "A later leg returns to the same plate" begin
    # A strong normal field pulls a light marker back after its first reflection. The
    # contact limit counts both legs.
    marker() = [population(1.0, 1 / 64, [1 / 16], [(-1.0, 0.2, 0.3)], [2.0^-10])]
    options = (; normal = -0.75, subcycles = 4)
    species = marker()
    st = cavity(species; options..., max_wall_contacts = 2)
    fields, opening = deepcopy((st.fields.E, st.fields.B)), deepcopy(species)
    step!(st, species, 1 / 4)
    @test check_step(st, species, fields, opening, 1 / 4, false) == (2, 0)
    @test [ceil(Int, 4 * event.fraction) for event in receipt(st, species).contacts] == [1, 3]
    strays = marker()
    short = cavity(strays; options..., max_wall_contacts = 1)
    before = state(short, strays)
    @test_throws ImplicitEMConvergenceError step!(short, strays, 1 / 4)
    @test isequal(state(short, strays), before)
end

@testset "Contacts at the ends of a leg, $legs per step" for legs in (1, 2)
    # Heavy markers keep their speed. One reaches a plate exactly as its first leg ends
    # and the other starts on a plate while moving outward.
    weights = [1 / 4, 1 / 2]
    markers = population(1.0, 2.0^60, [3.0, 0.0], [(4.0, 0.0, 0.0), (-2.0, 0.0, 0.0)], weights)
    species = [markers]
    st = cavity(species; subcycles = legs)
    step!(st, species, legs / 4)
    wall = receipt(st, species)
    @test wall.counts == (1, 1)
    @test [(event.side, event.fraction) for event in wall.contacts] == [(2, 1 // legs), (1, 0)]
    @test all(wall.wall_impulse .≈ 2.0^61 .* (-2 * weights[2], 4 * weights[1]))
    if legs == 1
        @test markers.x[1] == [4.0, 0.5] && markers.v[1] == [-4.0, 2.0]
        step!(st, species, 1 / 4)
        @test receipt(st, species).counts == (0, 0)
    end
    @test markers.x[1] == [3.0, 1.0] && markers.v[1] == [-4.0, 2.0]
end

@testset "Vacuum modes of a uniform cavity" begin
    # Mode k of the discrete curl pair has frequency 2c sin(kπ/2n) on unit cells. The
    # midpoint rule turns its phase by 2 atan(ω dt/2) per step.
    n, dt, steps = 8, 1 / 8, 3
    vacuum = [ParticleSet{1,Float64}(0; q = 1.0, m = 1.0)]
    st = ImplicitYeeEMPICStepper(
        YeeGrid((n,), (Float64(n),); boundaries = (:pec,)),
        vacuum;
        shape = YeeTriangularCloud(0.5),
        c = C,
        particle_boundary = :reject,
        nonlinear_rtol = 1e-13,
    )
    modes = map(k -> [0.0; sinpi.(k .* (1:(n-1)) ./ n); 0.0], (1, 3))
    foreach((c, mode) -> copyto!(st.fields.E[c], mode), (2, 3), modes)
    init!(st, vacuum)
    foreach(_ -> step!(st, vacuum, dt), 1:steps)
    for (c, k, mode, sign) in zip((2, 3), (1, 3), modes, (-1, 1))
        frequency = 2 * C * sinpi(k / 2n)
        phase = 2 * steps * atan(frequency * dt / 2)
        @test st.fields.E[c] ≈ cos(phase) .* mode atol = 1e-10
        @test st.fields.B[5-c] ≈ (sign * sin(phase) / frequency) .* diff(mode) atol = 1e-10
    end
end
end
