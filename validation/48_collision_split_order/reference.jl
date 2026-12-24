# Waves in two cold species that rub against each other at a constant rate, solved exactly for the
# grid of the simulation and without the simulated models.
using LinearAlgebra

# The species of the waves with electrons and of those in the hybrid model. Each pair is neutral,
# or has the charge density one, and both of its members have the same number of particles.
const _SPLIT_ELECTRONS = (q = (-1, 1), m = (1, 4), density = 1.0)
const _SPLIT_IONS = (q = (1, 2), m = (1, 4), density = 1 / 3)
_split_plasma(family) = family === :hybrid ? _SPLIT_IONS : _SPLIT_ELECTRONS

"""
    _split_generator(family, k, dx, rate)

Return the matrix A of the linear equations ∂y/∂t = A y of a wave with the wave number `k`. The
particles sit in the middle of cells of the width `dx`, whose corners hold the fields. The linear
shape function then multiplies every field at a particle, and every current, by c = cos(k dx/2).
D is the difference of the two velocities, and friction lets it decay at the `rate`.

- `:electrostatic`: the displacement X of the first species against the second, and D. The grid
  makes the field sin(k dx)/(k dx) of the true one.
- `:electromagnetic` and `:coupled`: E, B and D across the wave vector, as complex numbers
  F_y + iF_z of a helical wave exp(ikx), for which the curl is a factor -k. The speed of light is
  one.
- `:hybrid`: B and both velocities of the ions, in a field of one along the wave vector. Electrons
  without mass carry the current -kB.
"""
function _split_generator(family, k, dx, rate)
    (; q, m, density) = _split_plasma(family)
    c = cos(k * dx / 2)
    pull = q[1] / m[1] - q[2] / m[2]
    if family === :electrostatic
        return ComplexF64[0 1; density*pull*sin(k * dx)/(k*dx) -rate]
    elseif family === :electromagnetic || family === :coupled
        return ComplexF64[0 -k density*c; k 0 0; pull*c 0 -rate]
    elseif family === :hybrid
        # The velocity of the electrons is `electrons` times (B, w₁, w₂).
        electrons = [k c * density * q[1] c * density * q[2]]
        A = zeros(ComplexF64, 3, 3)
        A[1:1, :] = im * k * electrons
        for (s, sign) in ((1, 1), (2, -1))
            A[s+1:s+1, :] = im * q[s] / m[s] * c * electrons
            A[s+1, s+1] -= im * q[s] / m[s]
            share = sign * rate * m[3-s] / sum(m)
            A[s+1, 2] -= share
            A[s+1, 3] += share
        end
        return A
    end
    throw(ArgumentError("unknown family of waves $family"))
end

"""
    _split_reference(family, k, dx, rate, times)

Return the observed amplitude at each of the `times` for a wave that starts with moving particles
and without fields. It is E for the first three families and B for the hybrid model. The initial
velocity of the first species relative to the second is one.
"""
function _split_reference(family, k, dx, rate, times)
    A = _split_generator(family, k, dx, rate)
    start = zeros(ComplexF64, size(A, 1))
    start[family === :hybrid ? 2 : end] = 1
    # On the corners of the cells, the field of a displacement is weaker than the true one.
    scale = family === :electrostatic ? sin(k * dx / 2) / (k * dx / 2) : 1.0
    return [scale * first(exp(A * t) * start) for t in times]
end
