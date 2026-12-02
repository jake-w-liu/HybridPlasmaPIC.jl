# Setup helpers use the same represented point/node geometry as the coupled RHS.
function _tah_initial_scalar(name, value, ::Type{T}; positive = false) where {T}
    value isa Real && isfinite(value) || throw(ArgumentError("$name must be a finite real scalar"))
    positive && !(value > 0) && throw(ArgumentError("$name must be positive"))
    result = _require_finite_real(name, value, T)
    !iszero(value) &&
        iszero(result) &&
        throw(ArgumentError("$name must not disappear during conversion to $T"))
    positive && !(result > zero(T)) && throw(ArgumentError("$name must be positive in $T"))
    return result
end

function _tah_load_setup(p, mesh, particles_per_cell, velocity_count)
    T = eltype(p.weight)
    _tah_geometry(mesh)
    _tah_particle_storage(p, T)
    isfinite(p.q) && p.q > zero(T) && isfinite(p.m) && p.m > zero(T) ||
        throw(ArgumentError("annular loading requires finite positive retained charge and mass"))
    particles_per_cell isa Union{Tuple,AbstractVector} && length(particles_per_cell) == 3 ||
        throw(DimensionMismatch("annular particles_per_cell requires three counts"))
    particles_per_cell isa AbstractVector && Base.require_one_based_indexing(particles_per_cell)
    M = ntuple(d -> _require_positive_intlike("particles_per_cell[$d]", particles_per_cell[d]), 3)
    cells = (mesh.n[1] - 1, mesh.n[2], mesh.n[3])
    markers_per_cell = prod(BigInt, M)
    required = prod(BigInt, cells) * markers_per_cell * velocity_count
    required == nparticles(p) ||
        throw(DimensionMismatch("annular load requires $required existing particles"))

    # Include unchanged provenance leaves so publication preserves IDs and tags.
    arrays = _tah_particle_arrays(p)
    geometry = _tah_mesh_arrays(mesh)
    _tah_independent(arrays)
    for array in arrays
        any(a -> _particle_arrays_mightalias(array, a), geometry) &&
            throw(ArgumentError("annular load storage overlaps mesh or operator storage"))
    end
    return M, cells, markers_per_cell
end

function _tah_visit_load_points(visit, mesh::ToroidalAnnulusGrid{T}, layout) where {T}
    M, cells, markers_per_cell = layout
    Q = _exact_rational
    for cell in CartesianIndices(cells)
        lo = ntuple(d -> Q(mesh.op.coordinates[d][cell[d]]), 3)
        hi = ntuple(3) do d
            (d == 1 || cell[d] < mesh.n[d]) ? Q(mesh.op.coordinates[d][cell[d]+1]) : Q(mesh.L[d])
        end
        widths = ntuple(d -> hi[d] - lo[d], 3)
        all(>(zero(_CompositeQ)), widths) ||
            throw(ArgumentError("annular logical cell edges must remain distinct"))
        logical_weight = prod(widths) / markers_per_cell
        for offset in CartesianIndices(M)
            point = ntuple(3) do d
                fraction = (BigInt(2) * offset[d] - 1) // (BigInt(2) * M[d])
                coordinate = _tah_round(
                    T,
                    lo[d] + widths[d] * fraction,
                    "annular quiet-load coordinate";
                    preserve_nonzero = true,
                )
                lower = lo[d] + widths[d] * (BigInt(offset[d]) - 1) / M[d]
                upper = lo[d] + widths[d] * BigInt(offset[d]) / M[d]
                lower < Q(coordinate) < upper || throw(
                    ArgumentError(
                        "annular quiet-load marker must remain strictly inside its logical subcell",
                    ),
                )
                coordinate
            end
            geo = _tah_point_geometry(mesh, point)
            visit(point, geo, geo.J * logical_weight)
        end
    end
    return nothing
end

"""
    load_toroidal_annulus_cold!(population, mesh; number_density,
        velocity=(0,0,0), particles_per_cell=(1,1,1))

Prepare a deterministic cold load in the actual logical cell interiors, with
Cartesian velocity and physical number weight `n0*J(point)*cell_volume/prod(M)`.
Requires `(Nr-1)*Nu*Nv*prod(M)` existing ordinary 3D host particles. All input,
alias, coordinate and weight checks precede publication; IDs and tags are kept.
Retained charge and mass must be finite positive values.
Call before binding a simulation. Deposited density and equilibrium residuals
are measurements, not values assigned by this loader.
"""
function load_toroidal_annulus_cold!(
    p::ParticleSet{3,T},
    mesh::ToroidalAnnulusGrid{T};
    number_density,
    velocity = (0, 0, 0),
    particles_per_cell = (1, 1, 1),
) where {T}
    layout = _tah_load_setup(p, mesh, particles_per_cell, 1)
    density = _tah_initial_scalar("annular number_density", number_density, T; positive = true)
    velocity isa Union{Tuple,AbstractVector} && length(velocity) == 3 ||
        throw(DimensionMismatch("annular Cartesian loading velocity requires three components"))
    velocity isa AbstractVector && Base.require_one_based_indexing(velocity)
    drift = ntuple(c -> _tah_initial_scalar("annular loading velocity[$c]", velocity[c], T), 3)

    Q = _exact_rational
    density_exact = Q(density)
    positions = ntuple(_ -> Vector{T}(undef, nparticles(p)), 3)
    weights = Vector{T}(undef, nparticles(p))
    marker = 0
    _tah_visit_load_points(mesh, layout) do point, _, volume
        marker += 1
        weights[marker] = _tah_round(
            T, density_exact * volume, "annular physical number weight"; preserve_nonzero = true,
        )
        for d = 1:3
            positions[d][marker] = point[d]
        end
    end
    for c = 1:3
        copyto!(p.x[c], positions[c])
        fill!(p.v[c], drift[c])
    end
    copyto!(p.weight, weights)
    return p
end

function _tah_rotating_density(::Type{T}, reference, R0, R, scale) where {T}
    exponent = scale * (R - R0) * (R + R0)
    iszero(exponent) && return reference
    # The ratio of two positive Float64 values fits well within exp(±2048).
    # Evaluate one quarter to keep the exponential normal, then combine the
    # represented factor with the density before rounding to the grid type.
    abs(exponent) <= 2048 ||
        throw(ArgumentError("annular rotation density exceeds its represented range"))
    factor = _exact_rational(exp(_from_exact(Float64, exponent / 4)))
    density = _tah_round(T, _exact_rational(reference) * factor^4, "annular rotation density";
                         preserve_nonzero = true)
    return density
end

"""
    load_toroidal_annulus_rotating!(population, mesh; number_density,
        ion_temperature, electron_temperature, angular_velocity=0,
        particles_per_cell=(1,1,1)) -> electron_pressure

Load one classical ion population for a toroidal rigid-rotation profile with
`u=angular_velocity*R*e_phi`. Use 27 quiet velocity quadrature markers at each
logical subcell point. Return a detached electron-pressure seed for `pe0`.
The reference physical ion number density is defined at `R=mesh.R0`. Supply
a positive ion temperature and a nonnegative electron temperature. Particle
counts are fixed and all checks precede publication.
"""
function load_toroidal_annulus_rotating!(
    p::ParticleSet{3,T},
    mesh::ToroidalAnnulusGrid{T};
    number_density,
    ion_temperature,
    electron_temperature,
    angular_velocity = 0,
    particles_per_cell = (1, 1, 1),
) where {T}
    layout = _tah_load_setup(p, mesh, particles_per_cell, 27)
    reference = _tah_initial_scalar("annular number_density", number_density, T; positive = true)
    Ti = _tah_initial_scalar("annular ion_temperature", ion_temperature, T; positive = true)
    Te = _tah_initial_scalar("annular electron_temperature", electron_temperature, T)
    Te >= 0 || throw(ArgumentError("annular electron_temperature must be nonnegative"))
    omega = _tah_initial_scalar("annular angular_velocity", angular_velocity, T)
    Q = _exact_rational
    thermal = _sqrt_from_exact(T, 3 * Q(Ti) / Q(p.m))
    isfinite(thermal) && thermal > 0 ||
        throw(ArgumentError("annular thermal quadrature speed must be finite and positive"))

    R0, drift_scale = Q(mesh.R0), Q(omega)
    thermal_exact = Q(thermal)
    density_scale = Q(p.m) * drift_scale^2 / (2 * (Q(Ti) + Q(p.q) * Q(Te)))
    pressure_scale = Q(p.q) * Q(Te)
    pressure = Array{T,3}(undef, mesh.n)
    for J in CartesianIndices(mesh.R)
        density = _tah_rotating_density(T, reference, R0, Q(mesh.R[J]), density_scale)
        value = _tah_round(T, pressure_scale * Q(density), "annular rotation electron pressure";
                           preserve_nonzero = true)
        for k = 1:mesh.n[3]
            pressure[J[1], J[2], k] = value
        end
    end

    count = nparticles(p)
    positions = ntuple(_ -> Vector{T}(undef, count), 3)
    velocities = ntuple(_ -> Vector{T}(undef, count), 3)
    weights = Vector{T}(undef, count)
    # Standard-normal three-node Gauss–Hermite quadrature, already scaled
    # through the represented thermal speed for each Cartesian component.
    numerators = (1, 4, 1)
    marker = 0
    _tah_visit_load_points(mesh, layout) do point, geo, volume
        R = Q(geo.R)
        density = _tah_rotating_density(T, reference, R0, R, density_scale)
        weight_unit = Q(density) * volume / 216
        drift = map(x -> x * drift_scale * R, geo.basis[3])
        speeds = ntuple(3) do c
            v = ntuple(k -> _tah_round(T, drift[c] + (k - 2) * thermal_exact,
                                       "annular rotation velocity"), 3)
            v[1] < v[2] < v[3] ||
                throw(ArgumentError("annular thermal velocities collapse after rounding"))
            return v
        end
        for sample in CartesianIndices((3, 3, 3))
            marker += 1
            weights[marker] = _tah_round(
                T,
                weight_unit * prod(numerators[sample[c]] for c = 1:3),
                "annular rotation particle weight";
                preserve_nonzero = true,
            )
            for c = 1:3
                positions[c][marker] = point[c]
                velocities[c][marker] = speeds[c][sample[c]]
            end
        end
    end
    for c = 1:3
        copyto!(p.x[c], positions[c])
        copyto!(p.v[c], velocities[c])
    end
    copyto!(p.weight, weights)
    return pressure
end

"""
    toroidal_annulus_vacuum_flux(mesh; strength=one(T))

Return detached primary flux arrays for the analytic profile
`B=(strength/R)*e_phi`, using the actual represented nodal metric factors.
Its only nonzero component is `beta[3]=J*strength/(h[3]*R)`. This seed does not
assign measured zero current, force balance or a discrete equilibrium.
"""
function toroidal_annulus_vacuum_flux(mesh::ToroidalAnnulusGrid{T}; strength = one(T)) where {T}
    _tah_geometry(mesh)
    C = _tah_initial_scalar("annular vacuum strength", strength, T)
    Q = _exact_rational
    beta = ntuple(_ -> zeros(T, mesh.n), 3)
    for I in CartesianIndices(mesh.n)
        h, J = _tah_metric(mesh, I)
        beta[3][I] = _tah_round(
            T,
            J * Q(C) / (h[3] * Q(mesh.R[I[1], I[2]])),
            "annular vacuum primary flux";
            preserve_nonzero = true,
        )
    end
    return beta
end
