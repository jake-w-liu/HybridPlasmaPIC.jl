# A plasma in a conducting box with every kind of wall, in two and three dimensions, below and
# near the speed of light. The runs measure what the steps of MaterialYeePIC must keep.
#
#   julia --project=. benchmark/material_yee_walls.jl NAME...
#
# The names are returning and collecting, with the endings _box in three dimensions and
# _relativistic. Returning walls keep every particle in the box, and at collecting walls also edges
# and corners take particles out of it. Each run ends with an error if
#  - a charge or an identifier gets lost or appears twice,
#  - the law of Gauss inside of the box is off by more than the rounding of its steps,
#  - the energy of field, particles and walls is ever off by more than 1% of the thermal energy of
#    the plasma at the finest step, or the errors of all steps, added without their signs, are not
#    smaller there than at the coarsest one,
#  - a run that continues from a file differs from the first one,
#  - a kind of contact never happened: several walls in one step, an edge, a capture there, and
#    electrons that pass the sheath or turn before it.
# These limits were set before the first run. That run compared the energy at the end only, which
# can agree by chance because its error changes sign.
using HybridPlasmaPIC, Printf
using Random: Xoshiro

const DURATION, STEPS = 2.0, (1 / 16, 1 / 32, 1 / 64)
const LIGHT, LENGTH, CELLS, COUNT = 4.0, 4.0, 8, 256
const ENERGY_LIMIT = 0.01

exact(x) = Rational{BigInt}(x)

function thermal_plasma(D, q, m; seed)
    rng, ps = Xoshiro(seed), ParticleSet{D,Float64}(COUNT; q, m)
    for p = 1:COUNT
        foreach(x -> x[p] = LENGTH * rand(rng), ps.x)
        # The temperature is one. Faster particles than light may not enter.
        while true
            foreach(v -> v[p] = randn(rng) / sqrt(m), ps.v)
            sum(v -> v[p]^2, ps.v) < (0.9 * LIGHT)^2 && break
        end
    end
    ps.weight .= LENGTH^D / COUNT
    return ps
end

# Particles without a charge on the diagonals, which reach edges and corners exactly. Below the
# speed of light nothing limits their speed, and they cross the box several times in a step.
function tracers(D, relativistic)
    ps = ParticleSet{D,Float64}(16; q = 0.0, m = 1.0)
    for p = 1:16
        near = p / 32
        speed = relativistic ? 2.0 : 16.0 * p
        foreach(d -> ps.x[d][p] = isodd(p) ? near : LENGTH - near, 1:D)
        foreach(d -> ps.v[d][p] = isodd(p) ? -speed : speed, 1:D)
    end
    ps.weight .= 1 / 256
    return ps
end

function walls(D, collecting, relativistic)
    warm(t) = (; law = :thermal, temperature = (t, t, t))
    soft = (; law = :restitution, coefficient = 1 / 2)
    if relativistic
        collecting && return ((:capture, warm(1.0)), (:capture, soft), (:capture, :specular))[1:D]
        return ((warm(1.0), soft), (:specular, soft), (soft, warm(0.5)))[1:D]
    end
    rough = (; soft..., tangential = 3 / 4)
    sheath = (; law = :sheath, temperature = (1.0, 0.5, 1.0), wall_potential = -0.5)
    collector = (; law = :sheath_capture, wall_potential = -0.5)
    collecting && return ((:capture, collector), (:capture, warm(1.0)), (:capture, sheath))[1:D]
    return ((sheath, rough), (warm(1.0), :specular), (:specular, soft))[1:D]
end

# One electron leaves the lower wall of the first axis every 1/16.
function births(D, dt)
    every = round(Int, 1 / 16 / dt)
    return map(1:round(Int, DURATION * 16)) do k
        position = ntuple(d -> d == 1 ? 0.0 : LENGTH * (k + d) / 40, D)
        velocity = (1.0 + k / 32, 0.25, -0.5)
        label = (; id = UInt64(1000 + k), tag = UInt32(k))
        place = (; axis = 1, side = -1, position, velocity)
        (; step = every * k, population = 1, place..., weight = LENGTH^D / COUNT, label...)
    end
end

function build(D, collecting, relativistic, dt)
    species = [
        thermal_plasma(D, -1.0, 1.0; seed = 1),
        thermal_plasma(D, 1.0, 25.0; seed = 2),
        tracers(D, relativistic),
    ]
    grid = YeeGrid(ntuple(_ -> CELLS, D), ntuple(_ -> LENGTH, D))
    wall_laws = walls(D, collecting, relativistic)
    options = (; c = LIGHT, wall_seed = 7, births = births(D, dt), relativistic)
    return MaterialYeePIC(grid, species; dt, wall_laws, options...)
end

require(condition, message) = condition || error(message)

# Compare values in inventory order. The optional predicate restricts the
# serial particles to one slab without changing the replicated grid data.
function state_values(state, keep = Returns(true))
    fields = (state.fields.E, state.fields.B)
    species = map(state.species) do ps
        indices = findall(keep, ps.x[1])
        components = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        (ps.q, ps.m, map(a -> a[indices], components))
    end
    return merge(state, (; fields, species))
end

function same_run(a, b)
    snapshot(model) = state_values(material_yee_snapshot(model))
    return isequal(snapshot(a), snapshot(b)) &&
           isequal(material_yee_diagnostics(a), material_yee_diagnostics(b))
end

function measure(name, D, collecting, relativistic, dt)
    model = build(D, collecting, relativistic, dt)
    steps = round(Int, DURATION / dt)
    first_state, first_report = material_yee_snapshot(model), material_yee_diagnostics(model)
    total(state) = sum(state.charge) + sum(state.surface)
    charge = total(first_state)
    live = [Set(ps.id) for ps in first_state.species]
    issued = deepcopy(live)
    kinds = (:contacts, :several, :edges, :edge_captures, :captures, :turned, :passed)
    tally = Dict(kind => 0 for kind in kinds)
    # The first axis has the sheath on its upper wall if the walls collect, and else below.
    sheath = collecting ? 1 : -1
    gauss, saved, seconds = 0.0, nothing, 0.0
    drift, largest, errors = exact(0), exact(0), exact(0)
    directory = mktempdir()
    for step = 1:steps
        seconds += @elapsed step!(model)
        report, state = material_yee_diagnostics(model), material_yee_snapshot(model)
        require(total(state) == charge, "the charge changed in step $step")
        defect = report.work.field_defect + report.work.particle_defect
        drift += defect
        largest, errors = max(largest, abs(drift)), errors + abs(defect)
        kept = sum(sum(face -> face.charge, axis) for axis in report.material)
        require(kept == sum(state.surface), "the walls and their surface differ in step $step")
        contacts = Dict{Tuple{Int,UInt64},Int}()
        for e in report.events
            key = (e.population, e.id)
            if e.kind === :birth
                require(!(e.id in issued[e.population]), "the identifier $key appeared twice")
                push!(issued[e.population], e.id)
                push!(live[e.population], e.id)
                continue
            end
            contacts[key] = get(contacts, key, 0) + 1
            tally[:contacts] += 1
            edge = count(!iszero, e.sides) > 1
            tally[:edges] += edge
            if e.kind === :capture
                require(e.id in live[e.population], "the particle $key was captured twice")
                delete!(live[e.population], e.id)
                tally[:captures] += 1
                tally[:edge_captures] += edge
            end
            if !relativistic && e.population == 1 && e.sides[1] == sheath
                turned = e.kind === :return && e.outgoing[1] == -e.incoming[1]
                tally[turned ? :turned : :passed] += 1
            end
        end
        tally[:several] += count(>(1), values(contacts))
        require(all(ps -> allunique(ps.id), state.species), "a repeated live ID in step $step")
        present = [Set(ps.id) for ps in state.species]
        require(present == live, "the identifiers differ in step $step")
        # Each step rounds the fields of the 2D faces around a node a few times.
        E = maximum(a -> maximum(abs, a), state.fields.E)
        faces = 2D * (LENGTH / CELLS)^(D - 1) * E
        gauss = max(gauss, Float64(report.gauss_error) / faces / eps() / step)
        if 2step == steps
            saved = joinpath(directory, "half")
            save_checkpoint(saved, model)
        end
    end
    require(gauss < 4, "the law of Gauss is off by $gauss roundings in each step")

    again = load_checkpoint!(build(D, collecting, relativistic, dt), saved)
    foreach(_ -> step!(again), 1:(steps-steps÷2))
    require(same_run(again, model), "the continued run differs")

    last_report = material_yee_diagnostics(model)
    energy(r) = r.field_energy + r.kinetic_energy
    gained = sum(sum(face -> face.energy, axis) for axis in last_report.material)
    change = energy(last_report) + gained - energy(first_report)
    require(change == drift, "the steps do not add up to the change of the energy")
    # Electrons and ions have the temperature and the density one.
    share(x) = Float64(x) / (3 * LENGTH^D)
    @printf("%s dt 1/%d  energy error %.2e", name, 1 / dt, share(largest))
    @printf("  sum of steps %.2e  given to walls %+.3f", share(errors), share(gained))
    @printf("  Gauss %.2f roundings per step  %.1f ms per step\n", gauss, 1e3seconds / steps)
    println("    ", join(("$key $(tally[key])" for key in sort!(collect(keys(tally)))), "  "))
    return share(largest), share(errors), tally
end

const RUNS = (;
    returning = (2, false, false),
    collecting = (2, true, false),
    returning_box = (3, false, false),
    collecting_box = (3, true, false),
    returning_relativistic = (2, false, true),
    collecting_relativistic = (2, true, true),
    returning_box_relativistic = (3, false, true),
    collecting_box_relativistic = (3, true, true),
)

function check(name)
    D, collecting, relativistic = RUNS[name]
    results = [measure(name, D, collecting, relativistic, dt) for dt in STEPS]
    largest, errors = first.(results), getindex.(results, 2)
    require(last(largest) <= ENERGY_LIMIT, "$name: the energy is off by $(last(largest))")
    require(last(errors) < first(errors), "$name: a finer step does not reduce the errors")
    tally = mergewith(+, last.(results)...)
    met = collecting ? [:captures, :edge_captures] : [:several, :edges]
    relativistic || append!(met, (:turned, :passed))
    require(all(kind -> tally[kind] > 0, met), "$name: a kind of contact is missing: $tally")
    println(name, " passed")
    flush(stdout)
    return nothing
end

# material_yee_ranks.jl uses the same plasmas.
if abspath(PROGRAM_FILE) == @__FILE__
    foreach(check, isempty(ARGS) ? keys(RUNS) : Symbol.(ARGS))
end
