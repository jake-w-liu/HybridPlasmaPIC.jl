module AdaptiveYeeOracle
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# These checks use no deposition or gather routine. Whitney nodal shapes
# reproduce linear functions, so the total and first moment of the nodal charge
# follow from positions on every refinement. With x as the only conducting
# axis, the uniform x field has no curl and no part tangential to a plate, so
# the total x displacement changes by -sum(q w dx). Keep y and z below 2, where
# no cell wraps around the period.
const LENGTH = 3
const DT = 1 / 64
const PLATES = (false, true, true)
const EDGES = (false, false, true)
# Refine one cell on the lower x plate.
const REFINED = ((0, (1, 2, 2)),)

hierarchy(periodic, refinements = ()) =
    CartesianAMRHierarchy((3, 3, 3), ntuple(_ -> Float64(LENGTH), 3), refinements; periodic)

exact(values) = map(Q, values)
moment(q, w, x) = map(value -> Q(q) * Q(w) * value, x)
position(ps, p) = ntuple(d -> Q(ps.x[d][p]), 3)

function same(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,AbstractString,Nothing,AbstractDict} && return isequal(a, b)
    a isa AbstractArray && return axes(a) == axes(b) && all(splat(same), zip(a, b))
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

rows(ps) = (ps.x, ps.v, ps.weight, ps.id, ps.tag)
state(model) =
    deepcopy((map(rows, adaptive_yee_particles(model)), adaptive_maxwell_diagnostics(model)))

function markers(n, q, m, x, v; first_id = 1)
    ps = ParticleSet{3,Float64}(n; q, m)
    fill!(ps.weight, 1 / 2)
    ps.id .= first_id:(first_id+n-1)
    foreach(fill!, ps.x, x)
    foreach(fill!, ps.v, v)
    return ps
end

kinetic(species) =
    sum(species) do ps
        sum(eachindex(ps.weight); init = zero(Q)) do p
            Q(ps.m) * Q(ps.weight[p]) * sum(v -> Q(v[p])^2, ps.v) / 2
        end
    end

# Total and first moment of the nodal charge.
function nodal_charge(model)
    charge = adaptive_maxwell_diagnostics(model).charge
    vertices = model.coupling.topology.vertices
    return sum(charge), ntuple(d -> sum(charge .* getindex.(vertices, d)), 3)
end

# Total x displacement and the sum of its absolute terms.
function displacement(model)
    edges = model.coupling.topology.edges
    electric = exact(adaptive_maxwell_diagnostics(model).electric)
    pairing = H._ayh_apply(model._sourced._field._hodge.electric, electric)
    terms = [
        pairing[i] * (edge.upper[1] - edge.lower[1]) for
        (i, edge) in enumerate(edges) if edge.axis == 1
    ]
    return sum(terms), sum(abs, terms)
end

function gauss_holds(model)
    result = adaptive_maxwell_diagnostics(model)
    bound = 64 * eps() * sum(abs, result.charge)
    return all(r -> abs(r) <= bound, result.electric_gauss_defect)
end

# Sample mean within five standard errors of its expected value.
near(values, mean, deviation) =
    abs(sum(values) / length(values) - mean) <= 5 * deviation / sqrt(length(values))
end
