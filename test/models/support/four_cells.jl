# The discrete Maxwell equations on a periodic grid with four cells along each axis, and particles
# at random places. The files that test the models with these equations include this fixture.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
cells(Model, T = Float64) =
    Model === EMPIC1D ? FourierGrid((4,), (T(2),)) : FourierGrid((4, 4), (T(2), T(3)))

# The planar model stores only the components of a wave along x with E along y.
electric(es::EMPIC) = es.E
electric(es::EMPIC1D) = (es.Ex, es.Ey, zero(es.Ex))
magnetic(es::EMPIC) = es.B
magnetic(es::EMPIC1D) = (zero(es.Bz), zero(es.Bz), es.Bz)
current(es::EMPIC) = es.J
current(es::EMPIC1D) = (es.Jx, es.Jy, zero(es.Jx))

largest(parts) = maximum(part -> maximum(abs, part), parts)
cross(a, b) =
    ntuple(3) do c
        i, j = mod1(c + 1, 3), mod1(c + 2, 3)
        return a[i] * b[j] - a[j] * b[i]
    end

# On four cells the central difference, scaled by half of the first wave number, is the exact
# derivative of every mode. It cannot see the mean over the cells of equal parity.
function slope(f, d, g)
    d <= ndims(f) || return zero(f)
    shift = ntuple(j -> Int(j == d), ndims(f))
    half = eltype(f) === Q ? Q(g.kvec[d][2]) / 2 : pi / g.L[d]
    return half .* (circshift(f, .-shift) .- circshift(f, shift))
end
curl(F, g) =
    ntuple(3) do c
        i, j = mod1(c + 1, 3), mod1(c + 2, 3)
        return slope(F[j], i, g) .- slope(F[i], j, g)
    end
function hidden(f)
    shifts = CartesianIndices(map(_ -> 0:1, size(f)))
    return sum(shift -> circshift(f, 2 .* Tuple(shift)), shifts) ./ length(shifts)
end

# Electrons and ions. The particles of the planar model do not leave their plane.
function scattered(rng, g::FourierGrid{D,T}, mi; counts = (7, 5)) where {D,T}
    return map(((-1, 1, counts[1]), (1, mi, counts[2]))) do (q, m, count)
        ps = ParticleSet{D,T}(count; q, m)
        foreach((x, L) -> x .= L .* rand(rng, T, count), ps.x, g.L)
        foreach(v -> randn!(rng, v), ps.v)
        D == 1 && fill!(ps.v[3], 0)
        rand!(rng, ps.weight)
        return ps
    end
end
