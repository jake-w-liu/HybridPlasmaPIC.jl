function _tsm_chart_point(mesh::ToroidalSolidGrid{T}, point) where {T}
    meridian = ntuple(d -> _tah_exact_cartesian_component(T, point[d]), Val(2))
    turn = _require_finite_real("solid toroidal turn", point[3], T)
    0 <= turn < 1 || throw(ArgumentError("solid toroidal turn must lie in [0,1)"))
    return meridian, turn
end

function to_cartesian(mesh::ToroidalSolidGrid{T}, point::NTuple{3,Real}) where {T}
    p, turn = _tsm_chart_point(mesh, point)
    _tsm_locate(mesh, p)
    Q = _exact_rational
    sine, cosine = _exact_unit_circle(_tah_trig(turn)...)
    major = Q(mesh.R0) + p[1]
    return map(
        x -> _tah_round(T, x, "solid toroidal Cartesian point"),
        (major * cosine, major * sine, Q(mesh.Z0) + p[2]),
    )
end

function _tsm_deposit_marker!(charge, mesh, point, marker_charge)
    element, shape = _tsm_locate(mesh, point)
    for i = 1:3
        charge[element.nodes[i]] += marker_charge * shape[i]
    end
    return nothing
end

"""
    toroidal_solid_charge(mesh, populations)
    toroidal_solid_charge(mesh, population)

Deposit exact integrated charge at the mesh vertices with element barycentric
weights. Particles store `(R-R0,Z-Z0,toroidal_turn)` and physical number
weights. A point on the magnetic axis deposits to the single axis vertex.
Wall vertex charges are included in the Poisson boundary reaction.
"""
function toroidal_solid_charge(mesh::ToroidalSolidGrid{T}, populations::AbstractVector) where {T}
    charge = zeros(_CompositeQ, length(mesh._meridian))
    Q = _exact_rational
    for population in populations
        _tah_particle_storage(population, T)
        isfinite(population.q) ||
            throw(ArgumentError("solid toroidal particle charge must be finite"))
        factor = Q(population.q)
        for p in eachindex(population.weight)
            w = population.weight[p]
            isfinite(w) && w >= 0 ||
                throw(ArgumentError("solid toroidal number weights must be finite and nonnegative"))
            point, _ = _tsm_chart_point(mesh, ntuple(d -> population.x[d][p], Val(3)))
            _tsm_deposit_marker!(charge, mesh, point, factor * Q(w))
        end
    end
    return charge
end

toroidal_solid_charge(mesh::ToroidalSolidGrid, population::ParticleSet) =
    toroidal_solid_charge(mesh, [population])

"""
    toroidal_solid_gather(mesh, scalar, point)

Evaluate a nodal scalar at a solid toroidal chart point with the same weights
as charge scatter. The return value is the exact pairing of the represented
finite nodal values and the point's weights.
"""
function toroidal_solid_gather(
    mesh::ToroidalSolidGrid,
    scalar::AbstractVector{<:Real},
    point::NTuple{3,Real},
)
    Base.require_one_based_indexing(scalar)
    length(scalar) == length(mesh._meridian) ||
        throw(DimensionMismatch("solid toroidal scalar must match its vertex count"))
    p, _ = _tsm_chart_point(mesh, point)
    element, shape = _tsm_locate(mesh, p)
    values = map(i -> scalar[i], element.nodes)
    all(isfinite, values) || throw(ArgumentError("solid toroidal gathered values must be finite"))
    return sum(i -> shape[i] * _exact_rational(values[i]), 1:3)
end

"""
    load_toroidal_solid_cold!(population, mesh; number_density,
        velocity=(0,0,0), toroidal_samples=1)

Load one axis marker and one strict-interior marker per meridian triangle at
each toroidal sample. The represented quadrature is constructed from the
exact vertex-lumped physical volume. Each fan element assigns one quarter of
its volume to the axis marker and represents its remaining vertex moments
with a positive interior barycentric load. Requires
`(number_of_triangles+1)*toroidal_samples` ordinary host markers.
Cartesian velocities, chart positions and positive number weights must
materialize before publication. IDs and tags are preserved.
"""
function load_toroidal_solid_cold!(
    population::ParticleSet{3,T},
    mesh::ToroidalSolidGrid{T};
    number_density,
    velocity = (0, 0, 0),
    toroidal_samples = 1,
) where {T}
    _mixed_mode(T)
    _tah_particle_storage(population, T)
    _tah_independent(_tah_particle_arrays(population))
    isfinite(population.q) && population.q > 0 && isfinite(population.m) && population.m > 0 ||
        throw(ArgumentError("solid toroidal ion loading requires finite positive charge and mass"))
    repeats = _require_positive_intlike("solid toroidal samples", toroidal_samples)
    elements = mesh._elements
    count = (BigInt(length(elements)) + 1) * repeats
    count == nparticles(population) ||
        throw(DimensionMismatch("solid toroidal load requires $count existing particles"))
    velocity isa Union{Tuple,AbstractVector} && length(velocity) == 3 ||
        throw(DimensionMismatch("solid toroidal loading velocity requires three components"))
    velocity isa AbstractVector && Base.require_one_based_indexing(velocity)
    drift = ntuple(
        d -> _tah_initial_scalar("solid toroidal Cartesian velocity", velocity[d], T),
        Val(3),
    )
    density =
        _tah_initial_scalar("solid toroidal number density", number_density, T; positive = true)

    Q = _exact_rational
    factor = Q(density) / repeats
    meridian_count = length(elements) + 1
    positions = Vector{NTuple{2,T}}(undef, meridian_count)
    weights = Vector{T}(undef, meridian_count)
    axis_volume = zero(_CompositeQ)
    positions[1] = (zero(T), zero(T))
    for (i, element) in enumerate(elements)
        # A fan's axis lump is strictly greater than V/4 because R_axis>0.
        axis_share = first(element.nodes) == 1 ? element.volume / 4 : zero(_CompositeQ)
        axis_volume += axis_share
        remaining = element.volume - axis_share
        local_lump = (element.lump[1] - axis_share, element.lump[2], element.lump[3])
        node = ntuple(Val(2)) do d
            coordinate =
                sum(j -> local_lump[j] * mesh._meridian[element.nodes[j]][d], 1:3) / remaining
            _tah_round(T, coordinate, "solid toroidal meridian load point")
        end
        all(>(0), _tsm_barycentric(mesh, element, map(Q, node))) || throw(
            ArgumentError(
                "solid toroidal load point left its strict element interior after rounding",
            ),
        )
        positions[i+1] = node
        weights[i+1] =
            _tah_round(T, factor * remaining, "solid toroidal weight"; preserve_nonzero = true)
    end
    weights[1] =
        _tah_round(T, factor * axis_volume, "solid toroidal axis weight"; preserve_nonzero = true)
    turns = Vector{T}(undef, repeats)
    for k in eachindex(turns)
        midpoint = (2BigInt(k) - 1) // (2BigInt(repeats))
        turns[k] = _tah_round(T, midpoint, "solid toroidal load turn")
        BigInt(k - 1) // repeats < Q(turns[k]) < BigInt(k) // repeats ||
            throw(ArgumentError("solid toroidal load turn left its strict sector after rounding"))
    end
    for (k, turn) in enumerate(turns), j in eachindex(weights)
        i = (k - 1) * meridian_count + j
        population.x[1][i], population.x[2][i] = positions[j]
        population.x[3][i] = turn
        population.weight[i] = weights[j]
        for d = 1:3
            population.v[d][i] = drift[d]
        end
    end
    return population
end
