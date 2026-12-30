# The open Hall model with isothermal or adiabatic electrons: field, ions, walls, sources and
# receipts.
include("support/open_hall.jl")

# The cells have the sizes 1/2 and 4 and the volume 2, and both x faces cut theirs in half.
# With two cells across, every transverse derivative vanishes, and both rows along x obey
# one-dimensional equations.
const CELLS, LENGTHS, STEP, TE, RTOL = (5, 2), (2.0, 8.0), 1 / 8, 1 / 2, 1e-7
const DX, VOLUME, AREA = derivative(5, 1 / 2), [1, 2, 2, 2, 1], 4
const TARGETS, SPEEDS = ((1 / 4, 1.0), (1 / 2, 5 / 4)), (1 / 2, 1 / 4)
const WAVE = [1 + cos(i + j) / 4 for i = 1:5, j = 1:2]
# The namespace of the second species is the largest one.
const SPACES = (3, 65535)

# A cold beam and a warm vapor enter on the left. The right wall reflects all ions.
const COLD = (tangent_drift = (1 / 4, -1 / 4), weight = 1 / 4, tag = 0x00000009)
const BEAM = OpenHallReservoir(5 / 4, 1 / 2, 0.0; COLD...)
const VAPOR = OpenHallReservoir(1 / 2, 0.0, 1.0; tangent_spread = (1 / 2, 1 / 4), weight = 1 / 8)

function plasma(T = Float64, D = 2)
    return map([(40, 2.0, 4.0, SPACES[1]), (16, 1.0, 1.0, SPACES[2])]) do (count, q, m, namespace)
        ps, k, lengths = ParticleSet{D,T}(count; q, m), 1:count, (LENGTHS..., 1.0)
        foreach((x, L, a) -> x .= L .* mod.(a .* k, 1), ps.x, lengths, (0.618, 0.755, 0.57))
        foreach((v, c) -> v .= 0.6 .* sin.(c .* k .+ m), ps.v, 1:3)
        ps.v[1] .+= 0.3
        # These two ions start exactly on the walls and move outwards.
        ps.x[1][1:2] .= (0, 2)
        ps.x[2][1] = 0
        ps.v[1][1:2] .= (-2, 2)
        ps.weight .= (3 .+ cos.(k)) ./ 8
        ps.tag .= k
        return assign_global_particle_ids!(ps; species = namespace)
    end
end

function model(;
    op = MixedShockOperators(CELLS, LENGTHS),
    physics = HybridModel(IsothermalElectrons(TE)),
    species = plasma(),
    sources = [(BEAM, CLOSED), (VAPOR, CLOSED)],
    options...,
)
    defaults = (
        rng = MersenneTwister(4),
        namespaces = collect(SPACES),
        shape = TSC(),
        ion_boundary = (:absorbing, :specular),
        targets = TARGETS,
        sat_speeds = SPEEDS,
        B = (zeros(CELLS), WAVE ./ 2, WAVE),
        field_rtol = RTOL,
        max_levels = 5,
        max_births = 5,
        max_particles = 80,
        max_draws = typemax(Int),
    )
    return OpenHallHybrid(op, physics, species, sources; defaults..., options...), species
end
ready(; options...) = ((st, species) = model(; options...); init!(st, species); (st, species))
advance!(st, species) = foreach(_ -> step!(st, species, STEP), 1:2)

# The quadratic B-spline. Nodes beyond an x face count for the last node, and y is periodic.
spline(t) = abs(t) < 1 / 2 ? 3 / 4 - t^2 : abs(t) < 3 / 2 ? (3 / 2 - abs(t))^2 / 2 : 0.0
function shape(ps, p, I, across = CELLS[2])
    x, y = 2 * ps.x[1][p], ps.x[2][p] / 8 * across
    nodes = I[1] == 1 ? (-1:1) : I[1] == 5 ? (5:7) : (I[1]:I[1])
    images = I[2] .+ across .* (-1:1)
    return sum(i -> spline(x - (i - 1)), nodes) * sum(j -> spline(y - (j - 1)), images)
end

# Charge density and mean velocity of all ions on a grid with so many cells across.
function moments(species, across = CELLS[2])
    n, flow = zeros(5, across), [zeros(5, across) for _ = 1:3]
    for ps in species, p in eachindex(ps.weight), I in CartesianIndices(n)
        charge = ps.q * ps.weight[p] * shape(ps, p, I, across)
        density = charge / VOLUME[I[1]] * across / 2
        n[I] += density
        foreach((a, v) -> a[I] += density * v[p], flow, ps.v)
    end
    return n, map(a -> a ./ n, flow)
end

# The current J = curl(B) and Ohm's law E = -(u - J/n) x B - grad(pe)/n.
isothermal(n) = TE .* n
function ohm(n, u, B, law = isothermal)
    J = [zeros(CELLS), -DX * B[3], DX * B[2]]
    electrons = map((u, J) -> u .- J ./ n, u, J)
    Ex = electrons[3] .* B[2] .- electrons[2] .* B[3] .- (DX * law(n)) ./ n
    return [Ex, u[1] .* B[3], -u[1] .* B[2]], J
end

function check_fields(st, species, law = isothermal)
    n, u = moments(species)
    E, J = ohm(n, u, st.fields.B, law)
    @test near(st.fields.n, n) && near(st.fields.ui, u) && near(st.fields.ninv, 1 ./ n)
    @test near(st.fields.pe, law(n)) && near(st.fields.gradp, [DX * law(n), zeros(CELLS)])
    @test near(st.fields.E, E) && near(st.fields.J, J)
    return n, u
end

inner(a, b) = sum(VOLUME .* a .* b)
outward(a) = AREA * (sum(a[5, :]) - sum(a[1, :]))

# The rate of By and Bz and of four integrals: the work of the flow on the field, the work
# J*E on the plasma, the outward Poynting flux and the work of the penalty. The penalty pulls
# the field at both x faces towards its target.
function field_rate((By, Bz, _), ux)
    B, rate = (By, Bz), map(b -> -DX * (ux .* b), (By, Bz))
    penalty = map((1, 2)) do c
        pull = zeros(CELLS)
        for (side, i) in ((1, 1), (2, 5))
            pull[i, :] .= -SPEEDS[side] * AREA / VOLUME[i] .* (B[c][i, :] .- TARGETS[side][c])
        end
        return pull
    end
    current = -sum(b -> inner(DX * b, ux .* b), B)
    works = [sum(map(inner, B, rate)), current, outward(ux .* (By .^ 2 .+ Bz .^ 2))]
    return [map(+, rate, penalty)..., [works..., sum(map(inner, B, penalty))]]
end

# Number, mass, charge, momentum and energy of ions that enter or leave together.
event(ps, w, v) = [1, ps.m * w, ps.q * w, (ps.m * w .* v)..., ps.m * w * sum(abs2, v) / 2]
numbers(x) = [x.count, x.mass, x.charge, x.momentum..., x.kinetic]
columns(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
table(ps) = hcat(columns(ps)...)

# The first step of all ions in the fields E and B, then the births: two from the beam and
# one from the vapor. Return the tables of both species and the receipts.
function move(old, E, B, rng)
    kick, born, left, impulse = zeros(5), zeros(7, 2), zeros(7, 2), zeros(2)
    rows = [Vector{Float64}[] for _ = 1:2]
    for (s, ps) in enumerate(old), p in eachindex(ps.weight)
        v, w = getindex.(ps.v, p), ps.weight[p]
        weights = [shape(ps, p, I, size(E[1], 2)) for I in CartesianIndices(E[1])]
        e, b = map(field -> Tuple(sum(weights .* a) for a in field), (E, B))
        new = boris(v, e, b, STEP * ps.q / ps.m)
        work, gain = ps.q * STEP * sum(e .* (v .+ new)) / 2, ps.m .* (new .- v)
        kick .+= w .* [ps.m * (sum(abs2, new) - sum(abs2, v)) / 2, work, gain...]
        x, y = ps.x[1][p] + STEP * new[1], mod(ps.x[2][p] + STEP * new[2], 8)
        if x < 0
            left[:, s] .+= event(ps, w, new)
            continue
        elseif x > 2
            impulse[s] += 2 * ps.m * w * new[1]
            x, new = 4 - x, (-new[1], new[2], new[3])
        end
        push!(rows[s], [x, y, new..., w, ps.id[p], ps.tag[p]])
    end
    for (s, source) in enumerate((BEAM, VAPOR)), k = 1:(3-s)
        speed = s == 1 ? 1 / 2 : sqrt(-2 * log1p(-rand(rng)))
        age, y = STEP * rand(rng), 8 * rand(rng)
        tangent = source.tangent_drift .+ source.tangent_spread .* (randn(rng), randn(rng))
        v = (speed, tangent...)
        born[:, s] .+= event(old[s], source.weight, v)
        id = global_particle_id(length(old[s].weight) + k; species = SPACES[s])
        push!(rows[s], [speed * age, mod(y + v[2] * age, 8), v..., source.weight, id, source.tag])
    end
    return map(r -> stack(r; dims = 1), rows), (; kick, born, left, impulse)
end

magnetic(B) = sum(b -> sum(Q.(VOLUME) .* Q.(b) .^ 2), B) / 2
kinetic(ps) = Q(ps.m) * sum(v -> sum(Q.(ps.weight) .* Q.(v) .^ 2), ps.v) / 2
electronic(n) = TE * sum(VOLUME .* big.(n) .* log.(big.(n)))
energy(species, f) = sum(kinetic, species) + magnetic(f.B) + electronic(f.n)
encloses((low, high), x) = low <= x <= high && high - low < 1e-15

@testset "A step follows the equations of the field, the ions and the sources" begin
    st, species = model()
    @test init!(st, species) === st
    old, f0 = deepcopy(species), deepcopy(st.fields)
    n, u = check_fields(st, species)
    step!(st, species, STEP)
    r, f = st.last_report, st.fields
    @test (r.step, r.time, r.dt, r.level, r.segments) == (1, STEP, STEP, 2, 4)
    advance(y, h) = rk4(y -> field_rate(y, u[1]), y, h)
    field(y) = y[1:2]
    runs = map(0:2) do level
        segments(advance, field, [f0.B[2:3]..., zeros(4)], STEP, level, RTOL)
    end
    @test [run.failed for run in runs] == [1, 1, 0]
    (By, Bz, works), (gap, limit) = runs[3].fine, runs[3].worst
    @test near(f.B, (zeros(CELLS), By, Bz))
    @test isapprox(r.error, gap; rtol = 1e-6) && isapprox(r.tolerance, limit; rtol = 1e-12)
    # A segment takes 11 rates and 12 projections. The first segment after a rejected level
    # finds the whole step and the first rate of its half step already done.
    @test r.rhs_evaluations == r.rate_projections == 11 + 8 + 8 + 3 * 11
    @test r.field_projections == 12 + 8 + 8 + 3 * 12

    # The kick uses the new magnetic field with the old density and velocity.
    rng = MersenneTwister(4)
    rows, sums = move(old, first(ohm(n, u, f.B)), f.B, rng)
    @test all(map((ps, row) -> near(table(ps), row), species, rows))
    # The model has used up the same random numbers.
    @test rand(copy(st.rng)) == rand(rng)
    check_fields(st, species)
    @test near((r.kick_energy, r.kick_work, r.kick_momentum...), sums.kick)
    for s = 1:2
        @test near(numbers(st.last_births[2s-1]), sums.born[:, s])
        @test near(numbers(st.last_exits[2s-1]), sums.left[:, s])
        @test all(iszero, [numbers(st.last_births[2s]); numbers(st.last_exits[2s])])
        walls = st.ion_wall_history.last[2s-1:2s]
        @test near([wall.normal_impulse for wall in walls], (0, sums.impulse[s]))
    end
    # A birth draws its age, its place and two normals, and the vapor also its speed.
    @test (r.births, r.exits, r.uniform_requests) == (3, sum(sums.left[1, :]), 2 * 4 + 5)

    # The ledger of the field, with nothing but rounding errors in the last terms.
    ledger, gain = r.field, magnetic(f.B) - magnetic(f0.B)
    flows = (ledger.raw_power, ledger.current_work, ledger.outward_poynting, ledger.sat_work)
    @test near(flows, works) && ledger.delta_magnetic == gain
    @test near(ledger.rk_defect, gain - works[1] - works[4])
    projection = (ledger.rate_projection_work, ledger.endpoint_projection_work)
    rest = (ledger.raw_identity_defect, ledger.assembly_work, ledger.stage_projection_energy)
    @test near((projection..., rest...), zeros(5))
    @test all(x -> 0 <= x <= 1e-13, (r.worst_constraint, r.worst_equation, r.worst_work))

    # The electrons carry the enthalpy Te*n*(log(n) + 1) through the open left face. No ion crosses
    # the wall on the right, and without a current also no electron.
    before, after = energy(old, f0), energy(species, f)
    enthalpy(f) = -AREA * sum((f.ui[1].*TE.*f.n.*(1 .+ log.(f.n)))[1, :])
    flow, sources = STEP / 2 * (enthalpy(f0) + enthalpy(f)), sum(sums.born[7, :] - sums.left[7, :])
    @test encloses(r.energy_before, before) && encloses(r.energy_after, after)
    @test encloses(r.energy_change, after - before)
    @test near(r.electron_enthalpy, (flow, flow)) && near(r.event_energy, sources)
    residual = after - before - sources + works[3] + flow
    @test near(r.energy_residual, (residual, residual))
    charges(species, f) =
        (sum(Q.(VOLUME) .* Q.(f.n)), sum(ps -> Q(ps.q) * sum(Q, ps.weight), species))
    @test (r.grid_charge_before, r.physical_charge_before) == charges(old, f0)
    @test (r.grid_charge_after, r.physical_charge_after) == charges(species, f)

    # The second step adds to all totals. Its length and the sum of the times are rounded.
    births = numbers.(st.last_births)
    step!(st, species, 0.05)
    s, total, elapsed = st.last_report, st.cumulative, Q(STEP) + Q(0.05)
    @test s.clock_rounding == Q(st.time[]) - elapsed != 0
    @test total.duration == st.source_elapsed == elapsed
    @test H._checkpoint_state(st, species).source.source_elapsed == elapsed
    added(names, total, a, b) =
        all(names) do name
            getfield(total, name) == getfield(a, name) .+ getfield(b, name)
        end
    names = (:kick_energy, :kick_work, :kick_momentum, :event_energy)
    @test added((names..., :electron_enthalpy, :energy_residual), total, r, s)
    @test added(fieldnames(typeof(ledger)), total.field, ledger, s.field)
    @test numbers.(st.births) == births .+ numbers.(st.last_births)
    # The beam sends 5/4 * 1/2 * 8 ions of the weight 1/4 in a unit of time, and the vapor
    # 1/2 * 8 / sqrt(2pi) of the weight 1/8. The fractions wait for the next step.
    vapor = 32 * Q(flux_per_density(0.0, 1.0))
    @test st.alpha + [x.count for x in st.births] == elapsed .* [20, 0, vapor, 0]
    @test all(x -> 0 <= x < 1, st.alpha) && near(vapor, 32 / sqrt(2pi))

    d, (grid, particles) = open_hall_diagnostics(st), charges(species, f)
    @test (d.time, d.step, d.phase) == (st.time[], 2, :synchronous_integer)
    @test d.kinetic == sum(kinetic, species) && d.magnetic == magnetic(f.B)
    @test encloses(d.total_energy_interval, energy(species, f))
    @test (r.energy_after, s.energy_after) == (s.energy_before, d.total_energy_interval)
    @test d.certified_total == Float64(energy(species, f)) && d.log_bits == 53 + 16
    @test (d.represented_grid_charge, d.physical_particle_charge) == (grid, particles)
    @test d.grid_charge_defect == grid - particles
    @test d.last_kick_defect == s.kick_energy - s.kick_work
    @test d.cumulative_kick_defect == total.kick_energy - total.kick_work
    @test contents(d.last_report) == contents(s)
    @test contents(d.source.cumulative, d.source.ion_wall) == contents(total, st.ion_wall_history)
    @test d.scope == :qualified_perpendicular_numerical_reservoir
end

@testset "A step with waves across the domain follows the equations in the plane" begin
    cells, op = (5, 3), MixedShockOperators((5, 3), LENGTHS)
    DY = [j == k ? 0.0 : pi / 8 * cospi(j - k) / sinpi((j - k) / 3) for j = 1:3, k = 1:3]
    ddx(f) = DX * f
    ddy(f) = f * DY'
    curl(F) = [ddy(F[3]), -ddx(F[3]), ddx(F[2]) - ddy(F[1])]
    flat(F) = reduce(vcat, map(vec, F))
    split(y) = [reshape(y[(15c-14):15c], cells) for c = 1:3]
    # The field has no divergence, and neither the field nor its current crosses an x face. The
    # projection finds the nearest such field in the norm of the cells.
    function constraints(y)
        local B = split(y)
        return [vec(ddx(B[1]) + ddy(B[2])); vec(B[1][[1, 5], :]); vec(curl(B)[1][[1, 5], :])]
    end
    C, weight = stack(constraints, eachcol(Matrix(1.0I, 45, 45))), repeat(VOLUME, 9)
    projection = I - (C' ./ weight) * pinv(C * (C' ./ weight)) * C
    waves = ntuple(c -> [cos(i * c + 2j^2) / 2 for i = 1:5, j = 1:3], 3)
    B = map(similar, waves)
    project_mixed_field!(B, waves, op, MixedHallProjectionWorkspace(op))
    @test near(B, split(projection * flat(waves)))

    function electric(n, u, B)
        electrons, slope = map((u, J) -> u .- J ./ n, u, curl(B)), [ddx(n), ddy(n), zeros(cells)]
        return map(((1, 2, 3), (2, 3, 1), (3, 1, 2))) do (c, i, j)
            @. electrons[j] * B[i] - electrons[i] * B[j] - TE * slope[c] / n
        end
    end
    st, species = ready(; op, B)
    function check(st, species)
        local n, u = moments(species, 3)
        @test near(st.fields.n, n) && near(st.fields.ui, u)
        @test near(st.fields.E, electric(n, u, st.fields.B)) && near(st.fields.J, curl(st.fields.B))
        return n, u
    end
    n, u = check(st, species)
    function rate(y)
        local B = split(y)
        change = map(a -> -a, curl(electric(n, u, B)))
        for c = 2:3, (side, i) in ((1, 1), (2, 5))
            change[c][i, :] .-= 4 * SPEEDS[side] .* (B[c][i, :] .- TARGETS[side][c-1])
        end
        return projection * flat(change)
    end
    expected = foldl((y, _) -> rk4(rate, y, STEP / 64), 1:64; init = flat(B))
    old = deepcopy(species)
    step!(st, species, STEP)
    @test isapprox(flat(st.fields.B), expected; rtol = 20RTOL)
    @test maximum(abs, st.fields.B[1] - B[1]) > 1e-3
    rows, _ = move(old, electric(n, u, st.fields.B), st.fields.B, MersenneTwister(4))
    @test all(map((ps, row) -> near(table(ps), row), species, rows))
    check(st, species)
end

@testset "A step in three dimensions and single precision repeats the planar one" begin
    # The third axis has one cell of the width 1, which changes neither volumes nor areas.
    function numbers_after_step(T, D)
        to(x) = x isa Tuple ? map(to, x) : T.(x)
        cells, closed = (CELLS..., 1)[1:D], OpenHallReservoir(to((0.0, 1.0, 0.0))...)
        drift, weight = to(COLD.tangent_drift), T(COLD.weight)
        beam = OpenHallReservoir(to((5 / 4, 1 / 2, 0.0))...; tangent_drift = drift, weight)
        st, species = ready(;
            op = MixedShockOperators(cells, to((LENGTHS..., 1.0)[1:D])),
            physics = HybridModel(IsothermalElectrons(T(TE))),
            species = plasma(T, D),
            sources = [(beam, closed), (closed, closed)],
            targets = to(TARGETS),
            sat_speeds = to(SPEEDS),
            B = map(b -> reshape(to(b), cells), (zeros(CELLS), WAVE ./ 2, WAVE)),
            field_rtol = 1e-3,
        )
        r = step!(st, species, STEP).last_report
        # Two newborn ions with random places are at the end of the first species.
        ions = map(species, (2, 0)) do ps, born
            return hcat(ps.x[1:2]..., ps.v..., ps.weight)[1:(end-born), :]
        end
        kick = [r.kick_energy, r.kick_work, r.kick_momentum...]
        events = numbers.([st.last_births; st.last_exits])
        return Any[r.level, r.births, r.exits, kick, events..., st.fields.B..., ions...]
    end
    lists = zip(numbers_after_step(Float32, 3), numbers_after_step(Float64, 2))
    @test all(((a, b),) -> length(a) == length(b) && maximum(abs, a .- b) < 1e-5, lists)
end

@testset "Newborn ions that cross the whole domain leave it in the same step" begin
    # The four ions of a fast beam turn around at the right wall and leave on the left. Besides
    # them there are only five ions, and the second species has none before its first birth.
    fast = OpenHallReservoir(2.0^-20, 2.0^20, 0.0; COLD...)
    still, moving = map((CLOSED, fast)) do source
        species = plasma()
        foreach((ps, count) -> foreach(a -> resize!(a, count), columns(ps)), species, (5, 0))
        st, _ = ready(; species, sources = [(source, CLOSED), (VAPOR, CLOSED)])
        return step!(st, STEP)
    end
    @test open_hall_diagnostics(moving).step == 1
    born = numbers(moving.last_births[1])
    @test born[1] == 4 && numbers(still.last_births[1]) == zeros(7)
    gone = numbers(moving.last_exits[1]) - numbers(still.last_exits[1])
    @test gone == born .* [1, 1, 1, -1, 1, 1, 1]
    impulse(st) = st.ion_wall_history.last[2].normal_impulse
    @test impulse(moving) - impulse(still) == 2 * born[4]
end

# Uniform random numbers can be exactly zero, although this happens rarely.
struct Zeros <: AbstractRNG end
Random.rand(::Zeros, ::Type{Float64}) = 0.0
Random.randn(::Zeros, ::Type{Float64}) = 0.0

@testset "A birth accepts random numbers that are zero" begin
    birth = H._open_hall_sample_birth(Zeros(), BEAM, 2, LENGTHS)
    @test birth == (position = (2, 0), velocity = (-1 / 2, 1 / 4, -1 / 4), age_draw = 0)
end

@testset "The entropy of the electrons is a sum of logarithms of odd numbers and of two" begin
    # The cells inside have the volume 2, and those at both faces 1. With Te = 1/2 the terms
    # Te*V*n*log(n) of 3 = 3*2^0, 6 = 3*2^1, 1/2 = 2^-1 and 3/4 = 3*2^-2 add up to
    #     log(3): (2 * 3 + 6)/2 + 6 * 3/4 = 21/2,  log(2): 6/2 - 1/4 - 2 * 6 * 3/4 = -25/4.
    n = [i == 1 ? 3.0 : i == 5 ? (6.0, 1 / 2)[j] : 3 / 4 for i = 1:5, j = 1:2]
    terms(n) = H._open_hall_electron_terms(first(model()), (; n))
    @test terms(n) == Dict(3 => 21 // 2, 2 => -25 // 4)
    @test_throws "require positive represented density" terms(0 * n)
end

@testset "The penalty at a face bounds the energy that an inflow brings" begin
    # The charges 2 and 1 enter with the densities 5/4 and 1/2 and the drifts 1/2 and 0.
    st, _ = model(; sat_speeds = nothing)
    @test st.sat_speeds == (5 / 12, 0.0)
    unseeded, _ = model(; targets = nothing, sat_speeds = nothing, B = nothing)
    @test unseeded.sat_speeds == st.sat_speeds
    # Uniform plasma moves the field energy at its own speed. The Hall force does no work.
    op, V = MixedShockOperators((5, 4), LENGTHS), 3 / 4
    waves = (zeros(5, 4), [cos(i * j) for i = 1:5, j = 1:4], [sin(i + 2j^2) for i = 1:5, j = 1:4])
    B, rate = map(similar, waves), map(similar, waves)
    project_mixed_field!(B, waves, op, MixedHallProjectionWorkspace(op))
    zero_field = ((0.0, 0.0), (0.0, 0.0))
    st, _ = model(; op, B, targets = zero_field, sat_speeds = (V / 2, 0.0))
    flow = (fill(V, 5, 4), zeros(5, 4), zeros(5, 4))
    none = (nothing, nothing, nothing, nothing)
    power = H._open_hall_rate!(st, rate, B, ones(5, 4), flow, none...)
    # The cells across have the size 2.
    entering, leaving = [V * sum(c -> sum(abs2, B[c][i, :]), 2:3) for i in (1, 5)]
    @test Float64(power.raw) ≈ entering - leaving rtol = 1e-12
    @test Float64(power.sat) ≈ -entering rtol = 1e-12
    @test Float64(power.total) ≈ -leaving rtol = 1e-12
end

@testset "The pressure of adiabatic electrons follows from the density" begin
    p0, n0, γ = 3 / 4, 5 / 4, 5 / 3
    law(n) = p0 .* (n ./ n0) .^ γ
    physics = HybridModel(PolytropicElectrons(p0, n0, γ))
    st, species = ready(; physics)
    old, f0 = deepcopy(species), deepcopy(st.fields)
    n, u = check_fields(st, species, law)
    step!(st, species, STEP)
    r, f = st.last_report, st.fields
    # The gradient of this pressure drives the ions.
    rows, _ = move(old, first(ohm(n, u, f.B, law)), f.B, MersenneTwister(4))
    @test all(map((ps, row) -> near(table(ps), row), species, rows))
    check_fields(st, species, law)
    # The electrons hold the energy pe/(γ - 1), and carry the enthalpy γ*pe/(γ - 1) through the
    # open left face.
    internal(f) = sum(Q.(VOLUME) .* Q.(f.pe)) / (Q(γ) - 1)
    energy(species, f) = sum(kinetic, species) + magnetic(f.B) + internal(f)
    before, after = energy(old, f0), energy(species, f)
    @test r.energy_before == (before, before) && r.energy_after == (after, after)
    @test r.energy_change == (after - before, after - before)
    enthalpy(f) = -AREA * γ / (γ - 1) * sum(f.ui[1][1, :] .* f.pe[1, :])
    flow = STEP / 2 * (enthalpy(f0) + enthalpy(f))
    @test near(r.electron_enthalpy, (flow, flow))
    @test open_hall_diagnostics(st).total_energy_interval == (after, after)
    # A restart continues exactly, and only in a model with the same electrons.
    saved, twin = H._checkpoint_state(st, species), ready(; physics)
    H._restore_checkpoint_state!(twin..., saved)
    step!(st, species, STEP)
    step!(twin..., STEP)
    @test isempty(differences(saved_state(twin...), saved_state(st, species)))
    @test_throws "fixed configuration must match" H._restore_checkpoint_state!(ready()..., saved)
end

@testset "With a normal field the Hall term moves no energy through either face" begin
    op, Bx, V = MixedShockOperators((5, 4), LENGTHS), 5 / 4, 3 / 4
    waves = (zeros(5, 4), [cos(i * j) for i = 1:5, j = 1:4], [sin(i + 2j^2) for i = 1:5, j = 1:4])
    none, zero_field = (nothing, nothing, nothing, nothing), ((0.0, 0.0), (0.0, 0.0))
    function evaluate(walls, density, speed)
        local b, rate = map(similar, waves), map(similar, waves)
        free_current = map(==(:specular), walls)
        project_mixed_field!(b, waves, op, MixedHallProjectionWorkspace(op; free_current))
        st, _ = model(;
            op,
            physics = HybridModel(IsothermalElectrons(0.0)),
            sources = [(CLOSED, CLOSED), (CLOSED, CLOSED)],
            ion_boundary = walls,
            targets = zero_field,
            sat_speeds = (V, V),
            normal_field = Bx,
            B = (b[1] .+ Bx, b[2], b[3]),
        )
        flow = (fill(speed, 5, 4), zeros(5, 4), zeros(5, 4))
        return H._open_hall_rate!(st, rate, st.fields.B, density, flow, none...), b, st.work.hall
    end
    # At rest only the Hall term acts, and its force does no work for any density.
    density = [1 + cos(i + j) / 4 for i = 1:5, j = 1:4]
    for walls in ((:absorbing, :absorbing), (:absorbing, :specular), (:specular, :absorbing))
        power, b, hall = evaluate(walls, density, 0.0)
        @test abs(power.raw) < 1e-12
        @test abs(power.current) < 1e-12
        @test abs(power.poynting) < 1e-12
        for (i, wall) in zip((1, 5), walls)
            still = all(E -> all(iszero, E[i, :]), hall.E)
            @test still == (wall === :specular)
            # Only a wall admits a current along the normal.
            @test (maximum(abs, hall.J[1][i, :]) > 1e-3) == (wall === :specular)
        end
        # The plain curl instead of the current of the face would move energy.
        @test sum(abs2, b[2][1, :]) > 1e-3
    end
    # A uniform flow carries the energy of the disturbance as without a normal field.
    power, b, _ = evaluate((:absorbing, :absorbing), ones(5, 4), V)
    entering, leaving = [V * sum(c -> sum(abs2, b[c][i, :]), 2:3) for i in (1, 5)]
    @test Float64(power.raw) ≈ entering - leaving rtol = 1e-12
end

@testset "With a normal field a step follows the equations along x" begin
    Bx, options = 3 / 4, (; normal_field = 3 / 4, B = (fill(3 / 4, CELLS), WAVE ./ 2, WAVE))
    st, species = ready(; options...)
    # The current at the inflow uses the target instead of the field of the face, whose cell has
    # the width 1/4. At the wall only the pressure leaves an electric field.
    function electric(n, u, By, Bz)
        Jy, Jz, slope = -DX * Bz, DX * By, TE .* (DX * n) ./ n
        Jy[1, :] .-= 4 .* (Bz[1, :] .- TARGETS[1][2])
        Jz[1, :] .+= 4 .* (By[1, :] .- TARGETS[1][1])
        uy, uz = u[2] .- Jy ./ n, u[3] .- Jz ./ n
        E = [uz .* By .- uy .* Bz .- slope, u[1] .* Bz .- uz .* Bx, uy .* Bx .- u[1] .* By]
        foreach((a, value) -> a[5, :] .= value, E, (-slope[5, :], 0, 0))
        return E, [zeros(CELLS), Jy, Jz]
    end
    function check(st, species)
        local n, u = moments(species)
        E, J = electric(n, u, st.fields.B[2], st.fields.B[3])
        @test near(st.fields.E, E)
        @test near(st.fields.J, J)
        @test near(st.fields.B[1], fill(Bx, CELLS))
        return n, u
    end
    n, u = check(st, species)
    function rate((By, Bz))
        E, _ = electric(n, u, By, Bz)
        pull = map((By, Bz), 1:2) do b, c
            a = zeros(CELLS)
            a[1, :] .= -4 * SPEEDS[1] .* (b[1, :] .- TARGETS[1][c])
            a[5, :] .= -4 * SPEEDS[2] .* (b[5, :] .- TARGETS[2][c])
            a
        end
        return [DX * E[3] .+ pull[1], -DX * E[2] .+ pull[2]]
    end
    expected = foldl((y, _) -> rk4(rate, y, STEP / 64), 1:64; init = [WAVE ./ 2, WAVE])
    step!(st, species, STEP)
    @test isapprox(st.fields.B[2], expected[1]; rtol = 20RTOL)
    @test isapprox(st.fields.B[3], expected[2]; rtol = 20RTOL)
    check(st, species)
    # Without a seed, the normal field fills the domain.
    unseeded, _ = model(; normal_field = Bx, B = nothing)
    @test unseeded.fields.B[1] == fill(Bx, CELLS)
    # A restart continues exactly, and only in a model with the same normal field.
    saved, twin = H._checkpoint_state(st, species), ready(; options...)
    H._restore_checkpoint_state!(twin..., saved)
    step!(st, species, STEP)
    step!(twin..., STEP)
    @test isempty(differences(saved_state(twin...), saved_state(st, species)))
    other = ready(; normal_field = 1 / 2, B = (fill(1 / 2, CELLS), WAVE ./ 2, WAVE))
    @test_throws "fixed configuration must match" H._restore_checkpoint_state!(other..., saved)
end

@testset "Without a seed the magnetic field joins both targets linearly" begin
    # The spacings 2/3 and 8/3 are rounded, so the cells do not fill the domain exactly.
    st, _ = ready(; op = MixedShockOperators((4, 3), LENGTHS), B = nothing)
    line = [(1 - i / 3) .* TARGETS[1] .+ i / 3 .* TARGETS[2] for i = 0:3, _ = 1:3]
    @test near(st.fields.B, (zeros(4, 3), first.(line), last.(line)))
    d, face = open_hall_diagnostics(st), 3 * Q(8 / 3)
    @test (d.declared_volume, d.declared_face_area) == (16, 8)
    @test (d.stored_norm_volume, d.quadrature_face_area) == (3 * Q(2 / 3) * face, face)
    @test d.volume_discrepancy == 3 * Q(2 / 3) * face - 16 != 0
    @test d.face_area_discrepancy == face - 8 != 0
    @test d.last_report === nothing && iszero(d.last_kick_defect)
    before = saved_state(st, st.owners)
    @test step!(st, 0) === st && isempty(differences(saved_state(st, st.owners), before))
end

# The same for the last step and for the total.
both(change, last, total, path...) =
    in_order(damage(change, :source, last, path...), damage(change, :source, total, path...))
wall(change, part, path...) = damage(change, :source, :ion_wall, part, path...)

@testset "Counterstreaming Hall ions keep their source and species on restart" begin
    opposite = OpenHallReservoir(5 / 4, 1 / 2, 0.0; tangent_drift = (-1 / 4, 1 / 4), weight = 1 / 4)
    fresh() = ready(;
        sources = [(BEAM, opposite), (CLOSED, CLOSED)],
        ion_boundary = (:absorbing, :absorbing),
        max_births = 6,
    )
    # Exactly two births at each face on step one. Both have the same
    # mass and energy, and their momenta cancel component by component.
    paired(change, axis) = in_order(
        both(change, :last_births, :births, 1, :momentum, axis),
        both(change, :last_births, :births, 2, :momentum, axis),
    )
    swap(x) = x[[2, 1, 3, 4]]
    wrong_species = in_order(
        damage(down, :source, :initial_totals, 1, :count),
        damage(up, :source, :initial_totals, 2, :count),
        both(up, :initial_next_index, :next_index, 2),
    )
    check_restart(
        fresh,
        (st, species) -> step!(st, species, STEP);
        refused = [
            "wrong face direction" => paired(-, 1),
            "cold source momentum differs" => paired(x -> x / 2, 1),
            "cold source momentum differs" => paired(-, 2),
            "wrong face direction" =>
                in_order(damage(swap, :source, :last_exits), damage(swap, :source, :exits)),
            "species inventory does not balance" => wrong_species,
        ],
    )
    # A change to just the old beam leaves both cumulative signs
    # correct. The previous direction must still be checked separately.
    check_restart(
        fresh,
        advance!;
        refused = [
            "wrong face direction" => in_order(
                damage(x -> x / 5, :source, :births, 1, :momentum, 1),
                damage(x -> x / 5, :source, :births, 2, :momentum, 1),
            ),
        ],
    )
    single = H._open_hall_event_exact(Q(1), Q(1), (Q(1), Q(0), Q(0)))
    @test H._open_hall_checkpoint_stream(single, 1, VAPOR) === nothing
    @test_throws "excess energy" H._open_hall_checkpoint_stream(
        edit(up, single, :kinetic),
        1,
        VAPOR,
    )
end

@testset "The first report accounts for every accumulated exchange" begin
    energy = "first step differs from cumulative energy or momentum"
    check_restart(
        ready,
        (st, species) -> step!(st, species, STEP);
        refused = [
            # Neither interval width nor the balance of the last step changes.
            energy => damage(up, :source, :cumulative, :energy_residual),
            energy => damage(up, :source, :cumulative, :electron_enthalpy),
            energy => damage(up, :source, :cumulative, :kick_work),
            energy => damage(up, :last_report, :kick_energy),
            "first field step differs" =>
                damage(up, :source, :cumulative, :field, :stage_projection_energy),
            # A fictitious zero-weight seed and exit leave the ion totals
            # unchanged but put an exit before the very first step.
            "first face events differ" => in_order(
                damage(up, :source, :initial_totals, 1, :count),
                damage(up, :source, :initial_next_index, 1),
                damage(up, :source, :next_index, 1),
                damage(up, :source, :exits, 1, :count),
            ),
            # The age and position cost six draws. Both normals are mandatory
            # for all three births, including the two from the cold beam.
            "uniform requests disagree" => damage(_ -> 11, :last_report, :uniform_requests),
        ],
    )
end

@testset "The resistive opening state fixes charge, energy and boundary enthalpy" begin
    physics = HybridModel(IsothermalElectrons(TE); η = 1 / 16)
    check_restart(
        () -> ready(; physics),
        advance!;
        refused = [
            "opening grid charge differs" => damage(up, :last_report, :grid_charge_before),
            "opening energy or change differs" => damage(down, :last_report, :kick_energy),
            # Shift both terms so the signed residual equation still balances.
            "boundary enthalpy differs" => in_order(
                damage(up, :last_report, :electron_enthalpy),
                damage(up, :last_report, :energy_residual),
            ),
        ],
    )
end

@testset "Both restart formats continue exactly, and damaged files are refused" begin
    totals = "retained-record/source/kick ledger identities differ"
    clock = "requires initialized positive clock/history"
    # A segment takes 8 to 12 evaluations. Together with all lower levels, a level with s
    # segments has tried at most 2s - 1 of them.
    calls(count) = [
        "invalid field-controller metrics" =>
            damage(r -> edit(_ -> count(r.segments), r, name), :last_report) for
        name in (:rhs_evaluations, :field_projections, :rate_projections)
    ]
    check_restart(
        ready,
        advance!;
        refused = [
            "contains unsupported fields" => damage(s -> merge(s, (; extra = 1))),
            "family, schema or phase" => damage(up, :schema),
            "fixed configuration must match" => damage(up, :configuration, :sat_speeds, 1),
            "same Julia runtime" => damage(_ -> nothing, :runtime),
            "stock RNG algorithm" => damage(_ -> Xoshiro(1), :rng),
            "invalid live Float64 cache" =>
                damage(rng -> (rng = copy(rng); rng.vals[end] = 3; rng), :rng),
            "clock types or values are invalid" => damage(-, :time),
            clock => damage(up, :last_dt),
            clock => damage(zero, :last_dt),
            "must match its completed clock" => damage(up, :last_report, :step),
            "source clock disagrees" => damage(up, :last_report, :clock_rounding),
            "source clock disagrees" =>
                in_order(damage(up, :time), damage(up, :last_report, :time)),
            "exact scalar must be finite" => damage(infinite, :last_report, :kick_work),
            "exact scalar must be finite" => damage(infinite, :source, :cumulative, :kick_work),
            "report counters exceed" => damage(_ -> 9, :last_report, :births),
            "uniform requests disagree" => damage(one, :last_report, :uniform_requests),
            # A grid magnitude and both tolerances are binary fractions.
            "invalid field-controller metrics" => damage(x -> x + 1 // 3, :last_report, :tolerance),
            calls(s -> 8s - 1)...,
            calls(s -> 12 * (2s - 1) + 1)...,
            "endpoints are reversed" => damage(x -> (x[2] + 1, x[1]), :last_report, :energy_after),
            "ledger identities are inconsistent" => damage(up, :last_report, :field, :raw_power),
            "ledger identities are inconsistent" =>
                damage(up, :source, :cumulative, :field, :raw_power),
            "energy-change interval is inconsistent" => damage(up, :last_report, :energy_change),
            "signed reservoir definition" => damage(up, :last_report, :energy_residual),
            "inactive density floor" => damage(up, :floor_count),
            "ordered population count" => damage(x -> x[1:1], :species),
            "contains unsupported fields" =>
                damage(x -> map(ps -> (; ps..., extra = 1), x), :species),
            "fixed original charges/masses" => damage(up, :species, 1, :q),
            "unique nonzero indices" =>
                s -> damage(_ -> s.species[1].id[2], :species, 1, :id, 1)(s),
            "positions must lie in" => damage(_ -> 3.0, :species, 1, :x, 1, 1),
            "positions must lie in" => damage(_ -> 8.0, :species, 1, :x, 2, 1),
            "unsupported layout" => damage(x -> (; x..., extra = 1), :source),
            "storage/types differ" => damage(x -> x[1:3], :source, :alpha),
            "source/controller duration differs" => damage(up, :source, :source_elapsed),
            "invalid count/mass/charge/kinetic" => damage(-, :source, :births, 1, :mass),
            # The ions of the cold beam have no more energy than their momentum needs.
            "invalid count/mass/charge/kinetic" =>
                damage(x -> 9x / 10, :source, :last_births, 1, :kinetic),
            "zero-count/zero-mass exchange" => damage(up, :source, :births, 2, :charge),
            "invalid count/mass/charge/kinetic" => damage(x -> 9x, :source, :last_births, 1, :mass),
            "invalid count/mass/charge/kinetic" => damage(x -> 9x, :source, :last_exits, 1, :mass),
            "sentinel is invalid" => damage(zero, :source, :next_index, 1),
            "initial population cannot fit" => damage(one, :source, :initial_next_index, 1),
            "carry must lie in" => damage(up, :source, :alpha, 1),
            "source/count/duration identity" => damage(x -> x / 2, :source, :alpha, 3),
            "fixed source weight/factors" => both(x -> 2x, :last_births, :births, 1, :mass),
            "cached original factors" => damage(up, :source, :initial_totals, 1, :charge),
            "differs from reserved births" => damage(up, :source, :next_index, 1),
            # The beam has sent 5 ions, so the next one would get the index 46.
            "outside the consumed provenance" =>
                damage(_ -> global_particle_id(46; species = 3), :species, 1, :id, 1),
            "exceed their fixed policy" => damage(x -> x + 100, :source, :exits, 1, :count),
            "last event counts exceed" =>
                s -> damage(_ -> s.source.births, :source, :last_births)(s),
            # Halving the last duration preserves the clock but cannot reserve three beam ions.
            "last births disagree" =>
                in_order(damage(x -> x / 2, :last_dt), damage(x -> x / 2, :last_report, :dt)),
            "require the configured wall history" => damage(_ -> nothing, :source, :ion_wall),
            "wall supply exceeds" => both(x -> x + 30, :last_exits, :exits, 1, :count),
            "invalid impulse" => wall(-, :last, 2, :normal_impulse),
            "invalid impulse" => wall(-, :cumulative, 2, :normal_impulse),
            "invalid impulse" => wall(x -> x / 9, :cumulative, 2, :normal_impulse),
            "does not close with its wall impulse" => wall(up, :opening_momentum),
            "differ from the completed scalar" => damage(x -> x - 1, :last_report, :births),
            "charge differs from the retained" => damage(up, :last_report, :physical_charge_before),
            "charge differs from the retained" => damage(up, :last_report, :physical_charge_after),
            "deposited charge differs" => damage(up, :last_report, :grid_charge_after),
            totals => damage(up, :source, :cumulative, :kick_energy),
            totals => damage(up, :source, :cumulative, :kick_momentum),
            "cumulative interval endpoints" =>
                damage(x -> (x[1] + 1, x[2]), :source, :cumulative, :electron_enthalpy),
            "contains unsupported fields" => damage(x -> (; x..., extra = 1), :fields),
            "finite ordinary matching Arrays" => damage(_ -> NaN, :fields, :E, 1, 1),
            "strict density" => damage(_ -> 1e-9, :fields, :n, 1),
            "checkpoint n differs from deposited particles" => damage(up, :fields, :n, 1),
            "checkpoint ui differs from deposited particles" => damage(up, :fields, :ui, 2, 1),
            "checkpoint E differs from completed" => damage(up, :fields, :E, 1, 1),
            "checkpoint J differs from completed" => damage(up, :fields, :J, 3, 1),
            "checkpoint pe differs from completed" => damage(up, :fields, :pe, 1),
            "endpoint energy differs from its report" => in_order(
                damage(up, :last_report, :energy_before),
                damage(up, :last_report, :energy_after),
            ),
            "normal magnetic faces" => damage(up, :fields, :B, 1, 1),
            "arrays must be independent" => s -> damage(_ -> s.fields.E[1], :fields, :J, 1)(s),
            "constraint gate" => damage(up, :fields, :B, 1, 3),
        ],
    )

    # A state before the first step, and references to the storage of the model itself.
    st, species = ready()
    start = H._checkpoint_state(st, species)
    advance!(st, species)
    load(state) = H._validate_checkpoint_state(state, st)
    @test load(start) === nothing
    # Energy that moves between the species keeps the total.
    gain(s, amount) = damage(x -> x + amount, :source, :initial_totals, s, :kinetic)
    moved = in_order(gain(1, 1 // 9), gain(2, -1 // 9))
    # Moving the first marker from the left wall to the centre keeps every particle total.
    relocated = damage(_ -> 1.0, :species, 1, :x, 1, 1)
    grown = both(up, :initial_next_index, :next_index, 1)
    check_inputs(
        "requires zero clock" => () -> load(damage(up, :time)(start)),
        "carry last-step events" => () -> load(both(up, :last_exits, :exits, 1, :count)(start)),
        "differs from the seed momentum" => () -> load(wall(up, :opening_momentum)(start)),
        "initial particle totals differ" => () -> load(moved(start)),
        "checkpoint n differs from deposited particles" => () -> load(relocated(start)),
        "does not follow its actual IDs" => () -> load(grown(start)),
        "ledgers must be zero" => () -> load(damage(up, :source, :cumulative, :kick_work)(start)),
        "detached from destination" => () -> load(damage(_ -> st.fields.n, :fields, :n)(start)),
        "owner identity/order/storage" =>
            () -> H._restore_checkpoint_state!(st, reverse(species), start),
    )
    # Loading replaces all values and numbers of ions, also those that somebody has changed.
    species[1].q = 3
    foreach(empty!, columns(species[2]))
    H._restore_checkpoint_state!(st, species, start)
    @test isempty(differences(contents(H._checkpoint_state(st, species)), contents(start)))
end

@testset "A step that cannot be taken leaves the model unchanged" begin
    far = (targets = ((1e308, 0.0), (0.0, 0.0)), sat_speeds = (4.0, 0.0))
    # Every second sum of such a drift and a random part exceeds the number range.
    wide = (floatmax(), floatmax())
    wild = OpenHallReservoir(2.0, 1 / 2, 0.0; COLD..., tangent_drift = wide, tangent_spread = wide)
    # These limits are just enough for one step, and each of the first rows lowers one of them.
    enough = (max_levels = 2, max_births = 3, max_draws = 13, max_particles = 59, log_bits = 4096)
    full, _ = ready(; enough...)
    @test open_hall_diagnostics(step!(full, STEP)).log_bits == 4096
    for (message, dt, options) in (
        ("rejected level 1 (trial_limit): (segment = 1, ", STEP, (; enough..., max_levels = 1)),
        ("exceed max_births", STEP, (; enough..., max_births = 2)),
        ("budget exhausted (limit 12)", STEP, (; enough..., max_draws = 12)),
        ("exceeds max_particles before", STEP, (; enough..., max_particles = 58)),
        ("materialized SAT", STEP, far),
        ("sampled tangent velocity", STEP, (; sources = [(wild, CLOSED), (VAPOR, CLOSED)])),
        ("finite and nonnegative", -STEP, (;)),
        ("finite and nonnegative", NaN, (;)),
        ("disappears at grid precision", big"1e-400", (;)),
        ("preserve the complete external interval", 5e-324, (;)),
    )
        st, species = ready(; options...)
        check_rejected(() -> step!(st, species, dt), message, st, species)
    end
end

@testset "Fields beyond the number range or without a projection are refused" begin
    op, rng = MixedShockOperators((4, 3), LENGTHS), Xoshiro(2)
    st, _ = model(; op, B = nothing, projection_rtol = 1e-300)
    noise() = [randn(rng, 4, 3) for _ = 1:3]
    B, out, large = Tuple(noise()), Tuple(noise()), Tuple(fill(floatmax(), 4, 3) for _ = 1:3)
    function kick(E, h)
        st, _ = ready()
        fill!(st.work.force.E[1], E)
        opening = H._open_hall_particle_totals(st.owners)
        return H._open_hall_transport!(st, h, H._open_hall_birth_plan(st, STEP), opening)
    end
    check_inputs(
        ":projection" => () -> H._open_hall_project_field!(st, out, B),
        ":projection" => () -> H._open_hall_project_rate!(st, out, B, map(copy, B)),
        ":affine_range" => () -> H._open_hall_affine!(out, large, 1.0, 1, (large,), (1,)),
        "Boris velocity exceeds its finite" => () -> kick(1e308, 100.0),
    )
end

@testset "Changes behind the back of the model are found" begin
    function step_after(change!; options...)
        st, species = ready(; options...)
        change!(st, species)
        return step!(st, species, STEP)
    end
    function start_after(change!)
        st, species = model()
        change!(st, species)
        return init!(st, species)
    end
    busy, owners = ready()
    busy.busy = true
    calls = (
        () -> init!(busy, owners),
        () -> step!(busy, owners, STEP),
        () -> open_hall_diagnostics(busy),
        () -> save_checkpoint("no/file", busy, owners),
        () -> load_checkpoint!(busy, owners, "no/file"),
        () -> archive_run("no/file", busy, owners; rng_seed = 1),
        () -> load_archive!(busy, owners, "no/file"),
    )
    double!(ps) = foreach(a -> append!(a, a), columns(ps))
    # The two births of the first step get the last indices, 2^48 - 2 and 2^48 - 1.
    last_id = global_particle_id(2^48 - 3; species = 3)
    used = step!(start_after((_, species) -> species[1].id[end] = last_id), STEP)
    # A completed step cannot vouch for the next call's particles, even on a read-only path.
    altered = step!(ready()..., STEP)
    altered.owners[1].v[2][1] += 1
    check_inputs(
        "latest ion momentum" => () -> step!(altered, 0),
        "latest ion momentum" => () -> open_hall_diagnostics(altered),
        map(call -> "one nonreentrant caller" => call, calls)...,
        "model is not initialized" => () -> step!(model()..., STEP),
        "init! is one-time" => () -> init!(ready()...),
        "bound ordered ordinary population" => () -> step_after((_, species) -> pop!(species)),
        "owner identity/order/storage" => () -> step_after((_, species) -> reverse!(species)),
        "charge/mass binding" => () -> step_after((_, species) -> species[1].q = 3),
        "counts changed outside" => () -> step_after((_, species) -> double!(species[1])),
        "population limit exceeded" => () -> start_after((_, species) -> double!(species[1])),
        "unique nonzero indices" =>
            () -> start_after((_, species) -> species[1].id[2] = species[1].id[1]),
        "index is exhausted" => () -> step!(used, STEP),
        "seed B crosses a finite" => () -> start_after((st, _) -> st.fields.B[2][1] = NaN),
        "immutable configuration" => () -> step_after((st, _) -> st.namespaces[1] = 4),
        "cached source flux changed" => () -> step_after((st, _) -> st.fluxes[1] = (1.0, 0.0)),
        "binding/cache length differs" => () -> step_after((st, _) -> pop!(st.next_index)),
        "face-source cache length differs" => () -> step_after((st, _) -> pop!(st.alpha)),
        "fields must be finite" => () -> step_after((st, _) -> st.fields.E[1][1] = NaN),
        "positive reciprocal" => () -> step_after((st, _) -> st.fields.ninv[1] = 0),
        "invalid cache storage" => () -> step_after((st, _) -> pop!(st.rng.vals)),
        "invalid cache storage" => () -> step_after((st, _) -> pop!(st.rng_candidate.vals)),
        "ordinary mixed-grid storage" => () -> step_after((st, _) -> st.fields.n = zeros(4, 2)),
        "public/private storage roles must be independent" =>
            () -> step_after((st, _) -> st.fields.n = st.work.endpoint.n),
        "phase/field references must be independent" =>
            () -> step_after((st, _) -> st.fields.floor_count = st.work.force.floor_count),
    )
end

@testset "Invalid arguments are refused" begin
    electrons(Te; options...) = HybridModel(IsothermalElectrons(Te); options...)
    closed, light = [(CLOSED, CLOSED)], [ParticleSet{2,Float32}(1)]
    source(numbers...; options...) = () -> OpenHallReservoir(numbers...; options...)
    negative = plasma()
    negative[1].q = -1
    # The lowest density may be the floor, but not less than it.
    dense(nfloor) = ready(; physics = electrons(TE; nfloor))
    lowest = minimum(first(ready()).fields.n)
    @test minimum(first(dense(lowest)).fields.n) == lowest
    check_inputs(
        "ion density at CartesianIndex(" => () -> dense(nextfloat(lowest)),
        "CIC, TSC or PCS" => () -> model(; shape = NGP()),
        "require EvolvingElectrons" => () -> model(; pe = ones(CELLS)),
        "same-grid-precision Vector-backed" => () -> model(; species = light),
        "one fixed same-precision source pair" => () -> model(; sources = closed),
        "tangent targets/speeds" => () -> model(; sat_speeds = (-1.0, 0.0)),
        "needs magnetic targets" => () -> model(; targets = nothing, sat_speeds = nothing),
        "normal field must be finite" => () -> model(; normal_field = Inf),
        "normal field is not representable" => () -> model(; normal_field = big"1e-400"),
        "needs a specular wall or an inflow" =>
            () -> model(; normal_field = 1, sat_speeds = (0.0, 0.0)),
        "partial or sheathed ion faces" =>
            () -> model(;
                normal_field = 1,
                ion_boundary = (1 / 2, :specular),
                sources = [(CLOSED, CLOSED), (CLOSED, CLOSED)],
            ),
        "constraint gate" => () -> ready(; normal_field = 1),
        "namespace count differs" => () -> model(; namespaces = [3]),
        "distinct species namespaces" => () -> model(; namespaces = [3, 3]),
        "positive original ion charge" => () -> model(; species = negative),
        "initial population exceeds" => () -> model(; max_particles = 55),
        "zero injector rate" => () -> model(; sources = [(CLOSED, BEAM), closed...]),
        "requires Xoshiro or MersenneTwister" => () -> model(; rng = RandomDevice()),
        "seed B requires matching" => () -> model(; B = (zeros(CELLS), zeros(CELLS))),
        "magnetic seed crosses a finite" =>
            () -> model(; B = (zeros(CELLS), WAVE, fill(NaN, CELLS))),
        "isothermal, polytropic or evolving" => () -> model(; physics = electrons(1.0f0)),
        "gamma must exceed one" =>
            () -> model(; physics = HybridModel(PolytropicElectrons(1.0, 1.0, 1.0))),
        "zero hyperresistivity" => () -> model(; physics = electrons(TE; ηH = 1)),
        "define a positive gate" => () -> model(; field_rtol = 0),
        "define a positive gate" => () -> model(; field_rtol = 1),
        "define a positive gate" => () -> model(; field_rtol = big"1e-400", field_atol = 1),
        "define a positive gate" => () -> model(; field_atol = big"1e-400"),
        "checked segment-count range" => () -> model(; max_levels = 62),
        "log_bits must lie between" => () -> model(; log_bits = 68),
        "max_draws must be a nonnegative" => () -> model(; max_draws = -1),
        "tolerance disappears" => () -> model(; projection_rtol = big"1e-400", projection_atol = 1),
        "one Float32/64 precision" => source(1.0, 1.0, 1.0; tangent_drift = (1, 1)),
        "must be finite" => source(NaN, 1.0, 1.0),
        "nonnegative and weight positive" => source(1.0, 1.0, 1.0; weight = 0.0),
        "finite represented boundary" => source(1.0, floatmax(), floatmax()),
    )
end

@testset "The boundary penalty is its exact value rounded once" begin
    for T in (Float32, Float64), wide in (false, true)
        # The wide numbers leave the range of double-double arithmetic in Float64.
        limits = wide ? (exponent(floatmin(T)):(exponent(floatmax(T))-1)) : (-8:8)
        rng, settled = Xoshiro(61), 0
        draw() = ldexp(1 + rand(rng, T), rand(rng, limits)) * rand(rng, (-1, 1))
        for k = 1:100
            B, speed, width = draw(), k % 7 == 0 ? zero(T) : abs(draw()), abs(draw())
            target = k % 5 == 0 ? B : k % 5 == 1 ? nextfloat(B) : draw()
            exact = H._from_exact(T, -Q(speed) * (Q(B) - Q(target)) / Q(width))
            @test H._open_hall_sat_row(B, target, speed, width) === exact
            settled += last(H._open_hall_sat_certified(B, target, speed, width))
            total = H._from_exact(T, Q(target) + Q(B))
            @test H._open_hall_sat_assemble(target, B) === total
            @test without_subnormals(() -> H._open_hall_sat_assemble(target, B)) === total
        end
        wide || @test settled == 100
        @test H._open_hall_sat_assemble(-zero(T), -zero(T)) === zero(T)
    end
    # Halfway between two numbers, an error of any size decides about the rounding.
    for target in (-eps() / 2, eps() / 4)
        @test !last(H._open_hall_sat_certified(1.0, target, 1.0, 1.0))
    end
end
