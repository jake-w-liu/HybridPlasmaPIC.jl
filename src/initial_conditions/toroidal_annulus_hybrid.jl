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

function _tah_load_setup(
    p::ParticleSet{3,T},
    mesh::ToroidalAnnulusGrid{T},
    particles_per_cell,
    velocity_count::Int,
) where {T}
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
            T,
            density_exact * volume,
            "annular physical number weight";
            preserve_nonzero = true,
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

const _TAH_FAST_EXPONENT_LIMIT = 2048

# A quarter of the fast-path exponent always yields a normal Float64 factor.
# Keep the complete factor outside floating-point range until it is used.
_tah_load_exponential(exponent) =
    _exact_rational(exp(_from_exact(Float64, exponent / 4)))^4

function _tah_rotating_density(::Type{T}, reference, R0, R, scale) where {T}
    exponent = scale * (R - R0) * (R + R0)
    iszero(exponent) && return reference
    abs(exponent) <= _TAH_FAST_EXPONENT_LIMIT ||
        throw(ArgumentError("annular rotation density exceeds its represented range"))
    density = _tah_round(
        T,
        _exact_rational(reference) * _tah_load_exponential(exponent),
        "annular rotation density";
        preserve_nonzero = true,
    )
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
        value = _tah_round(
            T,
            pressure_scale * Q(density),
            "annular rotation electron pressure";
            preserve_nonzero = true,
        )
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
        drift = map(x -> x * drift_scale * R, geo.toroidal)
        speeds = ntuple(3) do c
            v = ntuple(
                k -> _tah_round(T, drift[c] + (k - 2) * thermal_exact, "annular rotation velocity"),
                3,
            )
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

function _tah_equilibrium_number(value, label)
    value isa Union{Integer,Rational,Float16,Float32,Float64,BigFloat} && isfinite(value) ||
        throw(ArgumentError("$label must be a finite real sample"))
    return _exact_rational(value)
end

function _tah_equilibrium_axis(values, label)
    values isa AbstractVector && length(values) >= 2 ||
        throw(ArgumentError("$label needs at least two ordinates"))
    Base.require_one_based_indexing(values)
    axis = _CompositeQ[_tah_equilibrium_number(x, label) for x in values]
    order = if first(axis) > last(axis)
        reverse!(axis)
        length(axis):-1:1
    else
        eachindex(axis)
    end
    all(i -> axis[i] < axis[i+1], 1:(length(axis)-1)) ||
        throw(ArgumentError("$label must be strictly monotone"))
    return axis, order
end

function _tah_equilibrium_bracket(axis, coordinate, label, what = "node")
    first(axis) <= coordinate <= last(axis) ||
        throw(ArgumentError("annular equilibrium $what is outside the imported $label domain"))
    i = min(searchsortedlast(axis, coordinate), length(axis) - 1)
    return i, (coordinate - axis[i]) / (axis[i+1] - axis[i])
end

function _tah_equilibrium_profile(profile, label)
    profile isa NamedTuple &&
        length(profile) == 2 &&
        hasproperty(profile, :psi) &&
        hasproperty(profile, :values) ||
        throw(ArgumentError("annular equilibrium $label requires a (psi, values) table"))
    axis, order = _tah_equilibrium_axis(profile.psi, "annular equilibrium $label flux axis")
    profile.values isa AbstractVector && length(profile.values) == length(axis) ||
        throw(DimensionMismatch("annular equilibrium $label requires one value per flux ordinate"))
    Base.require_one_based_indexing(profile.values)
    values = _CompositeQ[
        _tah_equilibrium_number(profile.values[i], "annular equilibrium $label") for i in order
    ]
    return (axis = axis, values = values)
end

_tah_equilibrium_value(value::_CompositeQ, psi, label, what = "node") = value
function _tah_equilibrium_value(profile, psi, label, what = "node")
    i, f = _tah_equilibrium_bracket(profile.axis, psi, label, what)
    return (1 - f) * profile.values[i] + f * profile.values[i+1]
end

# Parse and admit an imported axisymmetric table once. Only the exact
# rational samples are retained; the mesh is not needed for admission.
function _tah_equilibrium_table(equilibrium)
    equilibrium isa NamedTuple &&
        length(equilibrium) == 4 + hasproperty(equilibrium, :pressure) &&
        all(key -> hasproperty(equilibrium, key), (:R, :Z, :psi, :F)) || throw(
        ArgumentError("axisymmetric_equilibrium requires R, Z, psi and F with optional pressure"),
    )
    R, R_order = _tah_equilibrium_axis(equilibrium.R, "annular equilibrium R axis")
    Z, Z_order = _tah_equilibrium_axis(equilibrium.Z, "annular equilibrium Z axis")
    first(R) >= 0 || throw(ArgumentError("annular equilibrium R ordinates must be nonnegative"))
    input = equilibrium.psi
    input isa AbstractMatrix && size(input) == (length(R), length(Z)) ||
        throw(DimensionMismatch("annular equilibrium psi must be a matrix indexed by R and Z"))
    Base.require_one_based_indexing(input)
    table = _CompositeQ[
        _tah_equilibrium_number(input[i, j], "annular poloidal flux") for i in R_order, j in Z_order
    ]
    toroidal_profile = equilibrium.F
    F =
        toroidal_profile isa Real ?
        _tah_equilibrium_number(toroidal_profile, "annular equilibrium F") :
        _tah_equilibrium_profile(toroidal_profile, "F")
    pressure_profile = if hasproperty(equilibrium, :pressure)
        profile = _tah_equilibrium_profile(equilibrium.pressure, "electron pressure")
        all(>=(0), profile.values) ||
            throw(ArgumentError("annular equilibrium electron pressure must be nonnegative"))
        profile
    else
        nothing
    end
    return (; R, Z, psi = table, F, pressure = pressure_profile)
end

# Exact bilinear flux at one represented cylindrical sample. `what` names the
# sampled object (a mesh node or a load marker) in an uncovered-domain error.
function _tah_equilibrium_psi(equilibrium, R, Z, what = "node")
    a, x = _tah_equilibrium_bracket(equilibrium.R, R, "R", what)
    b, y = _tah_equilibrium_bracket(equilibrium.Z, Z, "Z", what)
    table = equilibrium.psi
    lower = (1 - x) * table[a, b] + x * table[a+1, b]
    upper = (1 - x) * table[a, b+1] + x * table[a+1, b+1]
    return (1 - y) * lower + y * upper
end

# The represented physical height Z = kappa*r*sin(theta) of a node or marker,
# from its represented radius and poloidal sine.
_tah_equilibrium_height(::Type{T}, elongation, radius, sine, what) where {T} = _tah_round(
    T,
    _exact_rational(elongation) * _exact_rational(radius) * _exact_rational(sine),
    "annular equilibrium $what Z",
)

function _tah_equilibrium_node_samples(mesh::ToroidalAnnulusGrid{T}, equilibrium) where {T}
    Q = _exact_rational
    psi, toroidal = similar(mesh.R, _CompositeQ), similar(mesh.R, _CompositeQ)
    for J in CartesianIndices(psi)
        i, j = Tuple(J)
        sine = _tah_poloidal(mesh, j)[1]
        z = _tah_equilibrium_height(T, mesh.elongation, mesh.r[i], sine, "node")
        psi[J] = _tah_equilibrium_psi(equilibrium, Q(mesh.R[J]), Q(z))
        toroidal[J] = _tah_equilibrium_value(equilibrium.F, psi[J], "toroidal F flux")
    end
    return psi, toroidal, equilibrium.pressure
end

_tah_equilibrium_flux_samples(mesh::ToroidalAnnulusGrid, equilibrium) =
    _tah_equilibrium_node_samples(mesh, _tah_equilibrium_table(equilibrium))

function _tah_axisymmetric_equilibrium_seed(mesh::ToroidalAnnulusGrid{T}, equilibrium) where {T}
    psi, toroidal, pressure_profile = _tah_equilibrium_flux_samples(mesh, equilibrium)
    Q = _exact_rational
    minimum_psi, maximum_psi = extrema(psi)
    span = maximum_psi - minimum_psi
    dpsi = ntuple(_ -> zeros(T, size(psi)), 2)
    scale = one(_CompositeQ)
    if !iszero(span)
        # Remove the flux-label gauge before materializing any samples. The
        # binary scale also keeps the represented SBP/Fourier input order one.
        center = (minimum_psi + maximum_psi) / 2
        power = ndigits(numerator(span); base = 2) - ndigits(denominator(span); base = 2)
        scale = _exact_binary_scale(one(_CompositeQ), power)
        normalized = map(psi) do value
            _tah_round(
                T,
                (value - center) / scale,
                "annular normalized poloidal flux";
                preserve_nonzero = true,
            )
        end
        op = MixedShockOperators(size(psi), (mesh.L[1], mesh.L[2]))
        mixed_gradient!(dpsi, normalized, op)
        for i in axes(psi, 1)
            # A constant flux row has only its zeroth Fourier mode.
            all(j -> psi[i, j] == psi[i, 1], axes(psi, 2)) || continue
            for j in axes(psi, 2)
                dpsi[2][i, j] = zero(T)
            end
        end
    end

    # A_v = tau*psi; the left-handed annulus stores beta = -curl(A_cov).
    # The third component is seeded from F(psi)/R in the actual nodal metric.
    gain = Q(mesh.tau) * scale
    beta = ntuple(_ -> Array{T,3}(undef, mesh.n), 3)
    for J in CartesianIndices(psi)
        i, j = Tuple(J)
        metric, volume = _tah_metric(mesh, CartesianIndex(i, j, 1))
        poloidal = (-gain * Q(dpsi[2][J]), gain * Q(dpsi[1][J]))
        ring = volume * toroidal[J] / (metric[3] * Q(mesh.R[J]))
        flux = map(
            x -> _tah_round(T, x, "annular imported primary flux"; preserve_nonzero = true),
            (poloidal..., ring),
        )
        for c = 1:3, k = 1:mesh.n[3]
            beta[c][i, j, k] = flux[c]
        end
    end
    pressure = if pressure_profile === nothing
        nothing
    else
        field = Array{T,3}(undef, mesh.n)
        for J in CartesianIndices(psi)
            i, j = Tuple(J)
            p = _tah_equilibrium_value(pressure_profile, psi[J], "electron pressure flux")
            stored =
                _tah_round(T, p, "annular imported electron pressure"; preserve_nonzero = true)
            for k = 1:mesh.n[3]
                field[i, j, k] = stored
            end
        end
        field
    end
    return (; beta, pressure)
end

# Ion number density N(psi_star) of the canonical load. A constant density
# ignores the label; `:edge_constant` clamps it onto the tabulated interval.
function _tah_canonical_density(profile, label, exterior, what)
    profile isa _CompositeQ && return profile
    if exterior === :edge_constant
        label = clamp(label, first(profile.axis), last(profile.axis))
    end
    return _tah_equilibrium_value(profile, label, "ion density flux", what)
end

function _tah_canonical_factor(flow, radius_squared, psi, what)
    potential = _tah_equilibrium_value(flow.potential, psi, "electrostatic potential flux", what)
    exponent =
        flow.centrifugal * (radius_squared - flow.radius_squared) +
        flow.charge_over_temperature *
        (flow.omega * (psi - flow.psi) - (potential - flow.reference_potential))
    iszero(exponent) && return nothing
    abs(exponent) <= _TAH_FAST_EXPONENT_LIMIT && return _tah_load_exponential(exponent)

    # Keep a separate scale until the density, volume and other physical
    # factors have been applied. Reuse the initial enclosure at this point.
    return _tah_canonical_exponential_bounds(exponent, precision(Float64) + 8)
end

function _tah_canonical_exponential_bounds(exponent, bits)
    while true
        interval = _polytropic_scaled_exp_bounds(exponent, exponent, bits)
        if interval !== nothing
            lo, hi, scale = interval
            return (; exponent, lo, hi, scale, bits)
        end
        bits = Base.checked_mul(bits, 2)
    end
end

_tah_canonical_materialize(::Type{T}, value, ::Nothing, context) where {T} =
    _tah_round(T, value, context; preserve_nonzero = true)

_tah_canonical_materialize(::Type{T}, value, factor::_CompositeQ, context) where {T} =
    _tah_round(T, value * factor, context; preserve_nonzero = true)

function _tah_round_scaled_load(::Type{T}, value, scale) where {T}
    binade = scale + ndigits(numerator(value); base = 2) - ndigits(denominator(value); base = 2)
    # The true binade is this estimate or one below it. A representable
    # endpoint therefore has a scale bounded by the existing integer sizes.
    binade < exponent(nextfloat(zero(T))) - 1 && return zero(T)
    binade > exponent(floatmax(T)) + 1 && return T(Inf)
    return _from_exact(T, value, Int128(scale))
end

function _tah_canonical_materialize(::Type{T}, value, bounds::NamedTuple, context) where {T}
    iszero(value) && return zero(T)
    while true
        lower = _tah_round_scaled_load(T, value * bounds.lo, bounds.scale)
        upper = _tah_round_scaled_load(T, value * bounds.hi, bounds.scale)
        if isequal(lower, upper)
            isfinite(lower) && lower > 0 ||
                throw(ArgumentError("$context is outside its materialized range"))
            return lower
        end
        # An exact nonzero rational times exp(x) for nonzero rational x
        # cannot land exactly on a dyadic rounding boundary.
        bits = Base.checked_mul(bounds.bits, 2)
        bounds = _tah_canonical_exponential_bounds(bounds.exponent, bits)
    end
end

"""
    load_toroidal_annulus_canonical!(population, mesh; equilibrium,
        ion_density, ion_temperature, electron_temperature,
        particles_per_cell=(1,1,1), density_exterior=:strict,
        angular_velocity=0, electrostatic_potential=0) -> electron_pressure

Load one classical ion population with the canonical Maxwellian
`f ∝ N(psi_star) * exp(-(H - angular_velocity*P_phi)/Ti)` in the imported
axisymmetric field `B = grad(psi) × grad(phi) + F*grad(phi)`, where
`psi_star = P_phi/q = psi(R,Z) + (m/q)*(x*v_y - y*v_x)` and
`H = m*|v|²/2 + q*Phi`. Both `P_phi` and `H` are invariants of the prescribed
static axisymmetric fields. Supply `electrostatic_potential` as a finite scalar
or a `(psi=labels, values=Phi)` profile. Completing the square centers the
velocity quadrature at `angular_velocity*R*e_phi` and adds a spatial weight
from the centrifugal, poloidal-flux and electrostatic terms. Its multiplier
is one at the first radial/poloidal mesh node.

`equilibrium` is the table admitted by the constructor's
`axisymmetric_equilibrium` (`R`, `Z`, `psi`, `F`, optional `pressure`); the
whole table is validated, and the annular nodes must also cover `F`. Only
`psi` is sampled here, bilinearly at each marker's represented `(R, Z)`.
`ion_density` is a finite positive number or a `(psi=labels, values=N)` table
of nonnegative values. With `density_exterior=:edge_constant` labels outside
the table take its end values; the default `:strict` rejects them.

Each quiet logical subcell point carries 27 markers. The three-node
Gauss–Hermite speeds `(-1,0,1)*sqrt(3*Ti/m)` with weights `(1,4,1)/6` act along
the local `(e_R, e_phi, e_Z)` frame. The canonical label uses the stored
Cartesian velocity. Each weight is `N(psi_star)` times the spatial multiplier,
physical subcell volume and quadrature weight. The returned
detached array is `q*Te*n_i` at every node, with `n_i` the same quadrature of
`N` times the nodal multiplier. Use the array as `pe0`. All admission, coverage
and rounding checks precede publication. IDs and tags are kept. The supplied
potential defines the targeted static equilibrium. The evolved electric field
follows the hybrid Ohm closure. Measure coupled force and wall balance.
"""
function load_toroidal_annulus_canonical!(
    p::ParticleSet{3,T},
    mesh::ToroidalAnnulusGrid{T};
    equilibrium,
    ion_density,
    ion_temperature,
    electron_temperature,
    particles_per_cell = (1, 1, 1),
    density_exterior = :strict,
    angular_velocity = 0,
    electrostatic_potential = 0,
) where {T}
    layout = _tah_load_setup(p, mesh, particles_per_cell, 27)
    density_exterior === :strict ||
        density_exterior === :edge_constant ||
        throw(ArgumentError("annular density_exterior must be :strict or :edge_constant"))
    Ti = _tah_initial_scalar("annular ion_temperature", ion_temperature, T; positive = true)
    Te = _tah_initial_scalar("annular electron_temperature", electron_temperature, T)
    Te >= 0 || throw(ArgumentError("annular electron_temperature must be nonnegative"))
    Q = _exact_rational
    omega = Q(_tah_initial_scalar("annular angular_velocity", angular_velocity, T))
    potential = electrostatic_potential isa Real ?
                _tah_equilibrium_number(electrostatic_potential, "annular electrostatic potential") :
                _tah_equilibrium_profile(electrostatic_potential, "electrostatic potential")
    profile = if ion_density isa Real
        Q(_tah_initial_scalar("annular ion_density", ion_density, T; positive = true))
    else
        table = _tah_equilibrium_profile(ion_density, "ion density")
        all(>=(0), table.values) ||
            throw(ArgumentError("annular ion density profile must be nonnegative"))
        table
    end
    imported = _tah_equilibrium_table(equilibrium)
    node_psi, _, _ = _tah_equilibrium_node_samples(mesh, imported)
    rotating = !iszero(omega)
    flow = if !rotating && potential isa _CompositeQ
        nothing
    else
        psi = first(node_psi)
        (
            omega = omega,
            potential = potential,
            radius_squared = Q(first(mesh.R))^2,
            psi = psi,
            reference_potential =
                _tah_equilibrium_value(potential, psi, "electrostatic potential flux"),
            centrifugal = Q(p.m) * omega^2 / (2 * Q(Ti)),
            charge_over_temperature = Q(p.q) / Q(Ti),
        )
    end
    thermal = _sqrt_from_exact(T, 3 * Q(Ti) / Q(p.m))
    isfinite(thermal) && thermal > 0 ||
        throw(ArgumentError("annular thermal quadrature speed must be finite and positive"))

    # Standard-normal three-node Gauss–Hermite rule scaled by the represented
    # thermal speed; the numerators sum to six, so a product weight sums to 216.
    numerators = (1, 4, 1)
    speeds = ntuple(k -> (k - 2) * Q(thermal), 3)
    vertical_speeds = (-thermal, zero(T), thermal)
    gyration = Q(p.m) / Q(p.q)
    pressure_scale = Q(p.q) * Q(Te)
    pressure = Array{T,3}(undef, mesh.n)
    for J in CartesianIndices(node_psi)
        major = Q(mesh.R[J])
        flux = node_psi[J]
        drift = omega * major
        # Radial and vertical speeds leave psi_star unchanged; their weights
        # sum to one, leaving the toroidal-speed quadrature.
        density = zero(_CompositeQ)
        for b = 1:3
            label = flux + gyration * major * (speeds[b] + drift)
            density +=
                numerators[b] * _tah_canonical_density(profile, label, density_exterior, "node")
        end
        factor = flow === nothing ? nothing : _tah_canonical_factor(flow, major^2, flux, "node")
        value = _tah_canonical_materialize(
            T,
            pressure_scale * density / 6,
            factor,
            "annular canonical electron pressure",
        )
        for k = 1:mesh.n[3]
            pressure[J[1], J[2], k] = value
        end
    end

    count = nparticles(p)
    positions = ntuple(_ -> Vector{T}(undef, count), 3)
    velocities = ntuple(_ -> Vector{T}(undef, count), 3)
    weights = Vector{T}(undef, count)
    velocity_plane = CartesianIndices((3, 3))
    marker = 0
    _tah_visit_load_points(mesh, layout) do point, geo, volume
        # The marker flux uses the same represented (R, Z) rule as the nodes.
        height = _tah_equilibrium_height(T, mesh.elongation, geo.r, geo.trig[1], "marker")
        major = Q(geo.R)
        flux = _tah_equilibrium_psi(imported, major, Q(height), "marker")
        sine, cosine = _exact_unit_circle(geo.trig[3], geo.trig[4])
        position = _tah_cartesian_point(mesh, geo)
        weight_unit = volume / 216
        factor = flow === nothing ? nothing :
                 _tah_canonical_factor(flow, position[1]^2 + position[2]^2, flux, "marker")
        drift = (-omega * position[2], omega * position[1])
        plane = ntuple(9) do index
            a, b = Tuple(velocity_plane[index])
            velocity = map(
                x -> _tah_round(T, x, "annular canonical velocity"; preserve_nonzero = true),
                (
                    drift[1] + speeds[a] * cosine - speeds[b] * sine,
                    drift[2] + speeds[a] * sine + speeds[b] * cosine,
                ),
            )
            momentum = position[1] * Q(velocity[2]) - position[2] * Q(velocity[1])
            label = flux + gyration * momentum
            density = _tah_canonical_density(profile, label, density_exterior, "marker")
            return (; velocity, density = density * numerators[a] * numerators[b])
        end
        if rotating && !allunique(map(row -> row.velocity, plane))
            throw(ArgumentError("annular rotating canonical velocities collapse after rounding"))
        end
        for c = 1:3, row in plane
            marker += 1
            weights[marker] = _tah_canonical_materialize(
                T,
                row.density * weight_unit * numerators[c],
                factor,
                "annular canonical particle weight",
            )
            velocity = (row.velocity..., vertical_speeds[c])
            for d = 1:3
                positions[d][marker] = point[d]
                velocities[d][marker] = velocity[d]
            end
        end
    end
    for d = 1:3
        copyto!(p.x[d], positions[d])
        copyto!(p.v[d], velocities[d])
    end
    copyto!(p.weight, weights)
    return pressure
end
