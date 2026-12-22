# Particles and conservation checks for the tests of the adaptive Yee EMPIC model.
include("adaptive_maxwell.jl")

const STEP = 1 / 64
# Conducting walls close the x axis of the box, or its x and y axes.
const PLATES, EDGES = (false, true, true), (false, false, true)

"One population. Each row holds the place and the velocity of a particle."
function swarm(rows...; q = 1, m = 1, weight = 1 / 2, first_id = 1)
    ps = ParticleSet{3,Float64}(length(rows); q = Float64(q), m = Float64(m))
    for (p, (x, v)) in enumerate(rows), d = 1:3
        ps.x[d][p] = x[d]
        ps.v[d][p] = v[d]
    end
    ps.weight .= weight
    ps.id .= first_id .+ (0:(length(rows)-1))
    return ps
end
pair(a = ((0.9, 0.62, 0.86), (16, 4, -8)), b = ((1.53, 0.71, 1.27), (-24, -8, -4))) =
    [swarm(a; m = 4), swarm(b; q = -1 / 2, weight = 1, first_id = 2)]

# Models never change a mesh, so that all tests can share it.
const COUPLINGS = Dict()
function coupling_of(mesh)
    key = (mesh.refinements, mesh.L, mesh.periodic_axes)
    return get!(() -> AdaptiveYeeCoupling(mesh), COUPLINGS, key)
end
empic(species; refinements = (), periodic = PLATES, options...) =
    AdaptiveYeeEMPIC(coupling_of(box(refinements; periodic)), species; options...)

place(ps, p) = ntuple(d -> Q(ps.x[d][p]), 3)
kinetic(species) =
    total(species) do ps
        total(p -> Q(ps.m) * Q(ps.weight[p]) * sum(v -> Q(v[p])^2, ps.v) / 2, eachindex(ps.weight))
    end
"Everything that a step changes, as a list that `differences` compares."
function physical(model)
    r = diagnose(model)
    return contents(adaptive_yee_particles(model), (r.electric, r.magnetic, r.charge))
end
agree(a, b) = isempty(differences(physical(a), physical(b)))

function material_moment(model)
    charge = get(diagnose(model), :material_charge, nothing)
    return charge === nothing ? (0, 0, 0) : moment(model.coupling.topology, charge)
end

"The sums of D over the box, and the sums of the absolute terms."
function displacement(model)
    edges, field = model.coupling.topology.edges, model._sourced._field
    D = H._ayh_apply(field._hodge.electric, map(Q, field.electric))
    terms(d) = [D[i] * (e.upper[d] - e.lower[d]) for (i, e) in enumerate(edges) if e.axis == d]
    return ntuple(d -> sum(terms(d)), 3), ntuple(d -> sum(abs, terms(d)), 3)
end

"""
Take one step and check it without any routine of the deposition. A particle that moves by s
changes the first moment of the nodal charge by q*w*s and the mean of D by -q*w*s. A launch and a
capture leave their charge on the wall. No cell that a path visits may reach over a period, unless
`wraps` is set.
"""
function check_step(model, dt = STEP; wraps = false, options...)
    topology = model.coupling.topology
    lengths, periodic = Q.(SIZE), topology.periodic_axes
    places(species) = Dict(
        ps.id[p] => (Q(ps.q) * Q(ps.weight[p]), place(ps, p)) for ps in species for
        p in eachindex(ps.id)
    )
    old, before = diagnose(model), adaptive_yee_particles(model)
    (mean, size), material = displacement(model), material_moment(model)
    step!(model, dt; options...)
    new, after = diagnose(model), adaptive_yee_particles(model)
    start, finish = places(before), places(after)
    if model.particle_boundary in (:capture, :open)
        charge(event) = Q(after[event.population].q) * Q(event.weight)
        launches = haskey(new, :emitted) ? new.emitted.events : ()
        foreach(e -> start[e.id] = (charge(e), Q.(e.point)), launches)
        foreach(e -> finish[e.id] = (charge(e), e.point), new.wall_events)
    end
    @test keys(start) == keys(finish)
    moved = map(-, material_moment(model), material)
    for (id, (charge, x)) in start
        way = finish[id][2] .- x
        moved = moved .+ charge .* (way .- periodic .* lengths .* round.(way ./ lengths))
    end
    @test sum(new.charge) == sum(old.charge)
    shift = moment(topology, new.charge) .- moment(topology, old.charge)
    wraps || @test shift == moved
    mean_after, size_after = displacement(model)
    for d = 1:3
        # A uniform field along d must not be tangential to a wall.
        all(j -> j == d || periodic[j], 1:3) || continue
        @test abs(mean_after[d] - mean[d] + moved[d]) <= 64eps() * (size[d] + size_after[d])
    end
    @test largest(new.electric_gauss_defect) <= 64eps() * sum(abs, new.charge)
    @test new.last_kinetic_change == kinetic(after) - kinetic(before)
    if haskey(new, :modified_energy) && new.last_dt == old.last_dt
        change = new.modified_energy - old.modified_energy + new.last_kinetic_change
        @test change == new.last_modified_total_energy_defect
    end
    return new
end

"The mean of the values lies within five standard errors of the expected one."
near(values, mean, deviation) =
    abs(sum(values) / length(values) - mean) <= 5 * deviation / sqrt(length(values))
