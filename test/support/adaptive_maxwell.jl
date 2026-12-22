# A refined box and smooth fields for the tests of Maxwell's equations on adaptive meshes.
include("adaptive_yee.jl")

# The cells have the sides 1, 1/2 and 3/4. INNER divides the only one that touches no wall.
const SIZE = (3.0, 1.5, 2.25)
const INNER = ((0, (2, 2, 2)),)
const PEC, PERIODIC = (false, false, false), (true, true, true)
box(refinements = INNER; periodic = PEC, T = Float64) =
    CartesianAMRHierarchy((3, 3, 3), T.(SIZE), refinements; periodic)
topology_of(refinements = INNER; options...) = AdaptiveYeeTopology(box(refinements; options...))

middle(entity, d) = (entity.lower[d] + entity.upper[d]) / 2
total(f, items) = sum(f, items; init = Q(0))
moment(topology, charge) = ntuple(d -> sum(charge .* getindex.(topology.vertices, d)), 3)

"Edge integrals of a smooth field that vanishes along every wall."
function smooth_edges(topology, strengths = (1, 1 / 2, 1 / 4))
    bump(x, d) = x * (Q(SIZE[d]) - x)
    return map(topology.edges) do e
        across = prod(d -> bump(middle(e, d), d), filter(!=(e.axis), 1:3))
        Q(strengths[e.axis]) * across * (e.upper[e.axis] - e.lower[e.axis])
    end
end
"The longest step of a power of two below the limit of the model."
safe_step(model) = exp2(floor(log2(prevfloat(maxwell_cfl(model)))))
