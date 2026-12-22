# Meshes, magnetic fluxes and edge integrals for the tests of the adaptive Yee hybrid model.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Eight cells with the unequal sides 1, 3/2 and 1/2. CORNER divides the first one into eight.
const BOX = (2.0, 3.0, 1.0)
const CORNER = ((0, (1, 1, 1)),)
yee_mesh(refinements = (); periodic = true, T = Float64) =
    CartesianAMRHierarchy((2, 2, 2), T.(BOX), refinements; periodic)

# Integrals over the faces and edges of a field that is constant on each of them.
function flux(topology, field)
    return map(topology.faces) do face
        area = prod(face.upper[d] - face.lower[d] for d = 1:3 if d != face.axis)
        Q(field(face.lower)[face.axis]) * area
    end
end
along(topology, field) =
    [Q(field[e.axis]) * (e.upper[e.axis] - e.lower[e.axis]) for e in topology.edges]
