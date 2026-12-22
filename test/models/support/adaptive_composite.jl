# Adaptive electrostatic particles on 2×2 unit cells.
include("saved_states.jl")

function population(q, m, w, X, V)
    ps = ParticleSet{2,Float64}(length(w); q, m)
    rows = (eachrow(stack(X))..., eachrow(stack(V))..., w)
    foreach(copyto!, (ps.x..., ps.v..., ps.weight), rows)
    return ps
end
# An ion with a weightless companion and an electron, with opposite charges that are no binary
# fractions. Both charges pass the lines x = 1 and y = 1 in the first two steps. In a periodic
# direction, these lines are moved to the seam.
function motion(walls)
    X = [mod.(x .+ (walls .== :periodic), 2) for x in ([0.8, 0.85], [0.3, 1.6], [1.45, 0.4])]
    return X, [[1.5, 1.25, 0.5], [0.5, -0.8, 0], [-1.2, 0.2, 0]]
end
function pair(walls = (:grounded, :grounded))
    X, V = motion(walls)
    ions = population(0.6, 2.4, [0.7, 0], X[1:2], V[1:2])
    return [ions, population(-0.7, 0.7, [0.6], X[3:3], V[3:3])]
end
function build(walls, species; cells = (2, 2), L = Float64.(cells), split = (), options...)
    periodic, neumann = walls .== :periodic, walls .== :insulated
    mesh = CartesianAMRHierarchy(cells, L, split; periodic, neumann)
    clouds = YeeTriangularCloud.((1 / 16, 1 / 8))
    return AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, rtol = 1e-13, options...)
end
function model(walls = (:grounded, :grounded); species = pair(walls), options...)
    return init!(build(walls, species; options...), species), species
end
