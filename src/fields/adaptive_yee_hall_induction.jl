# The exact Hall form of one leaf: the integral of w_i . (w_j x v_f) over the leaf for the
# Whitney shapes w of its edges and the Raviart-Thomas shapes v of its faces. It changes sign
# when i and j change places, so only the terms with i < j are kept. The indices are places in
# the leaf's lists of edges and faces, and the values are integers over one denominator.
struct _AyhiTensor
    terms::Vector{Tuple{Int,Int,Int,BigInt}}
    denominator::BigInt
end

"""
    AdaptiveYeeHallInduction(mesh::CartesianAMRHierarchy{3}; resistivity=nothing)

Prepare the exact Whitney edge and Raviart–Thomas face mass forms on a
fixed adaptive Yee fan. The Hall spatial operator uses normalized unit
magnetic permeability and the topology's homogeneous PEC and periodic masks.
Pass positive prescribed ion charge density to `adaptive_yee_hall_induction`.
`resistivity` accepts a nonnegative scalar or one intensive value per
canonical leaf. Resistive electric work uses the same Whitney mass as Ampère.
"""
struct AdaptiveYeeHallInduction{T<:Union{Float32,Float64}}
    topology::AdaptiveYeeTopology{T}
    _hodge::_AdaptiveYeeHodge{_AdaptiveYeeFanForm}
    _hall::Vector{_AyhiTensor}
    _resistivity::Union{Nothing,_CompositeQ,Vector{_CompositeQ}}

    function AdaptiveYeeHallInduction{T}(
        coupling::AdaptiveYeeCoupling{T};
        resistivity = nothing,
    ) where {T}
        topology = coupling.topology
        tetrahedra = coupling.tetrahedra
        resistance = _ayhi_resistivity(resistivity, length(topology.addresses))
        geometry = _amv_hodge(topology, nothing, nothing)
        electric = _ayh_fan_form(geometry.electric, tetrahedra, nothing, Val(:electric))
        magnetic = _ayh_fan_form(geometry.magnetic, tetrahedra, nothing, Val(:magnetic))
        hodge = _AdaptiveYeeHodge(
            electric,
            magnetic,
            geometry.free_edges,
            geometry.free_faces,
            geometry.free_vertices,
        )
        hall = map(tetrahedra, electric.blocks, magnetic.blocks) do fan, edges, faces
            _ayhi_cell_tensor(fan, edges.entities, faces.entities)
        end
        return new{T}(topology, hodge, hall, resistance)
    end
end

function AdaptiveYeeHallInduction(mesh::CartesianAMRHierarchy{3,T}; resistivity = nothing) where {T}
    return AdaptiveYeeHallInduction{T}(AdaptiveYeeCoupling(mesh); resistivity)
end

_ayhi_resistivity(::Nothing, count) = nothing

function _ayhi_resistivity(profile, count)
    values = _amv_leaf_values(profile, count, "Hall resistivity")
    all(>=(zero(_CompositeQ)), values) ||
        throw(ArgumentError("adaptive Hall resistivity must be nonnegative"))
    value = first(values)
    all(==(value), values) || return values
    return iszero(value) ? nothing : value
end

# The degree-three rule of a tetrahedron as barycentric coordinates times 12 and weights
# times 20. The product of an affine test field, the affine Whitney current and the affine
# RT field is cubic.
const _AYHI_CUBATURE = (
    ((3, 3, 3, 3), -16),
    ((6, 2, 2, 2), 9),
    ((2, 6, 2, 2), 9),
    ((2, 2, 6, 2), 9),
    ((2, 2, 2, 6), 9),
)

function _ayhi_edge_solve(operator::AdaptiveYeeHallInduction, load::Vector{_CompositeQ}, quantity)
    hodge = operator._hodge
    free = hodge.free_edges
    values = _ayh_inverse(hodge, load)
    represented = _ayh_apply(hodge.electric, values)
    for i in eachindex(load)
        valid = free[i] ? represented[i] == load[i] : iszero(values[i]) && iszero(load[i])
        valid || throw(ArgumentError("adaptive Hall $(quantity) violates its free edge equation"))
    end
    return values
end

# The Hall form of one tetrahedron for its own six edges and four faces, as integers
# values[face, i, j] with i < j over the returned unit. The shape of face k is
# (x-p_k)/(3V), so the volume cancels.
function _ayhi_tetra_tensor(tet::_AycTetrahedron)
    shapes = _ayc_gradients(tet)
    gradients, gradient_unit = _common_integers([shapes[i][d] for d = 1:3, i = 1:4])
    corners, length_unit = _common_integers([tet.points[i][d] for d = 1:3, i = 1:4])
    values = [BigInt(0) for _ = 1:4, _ = 1:6, _ = 1:6]
    for (barycentric, weight) in _AYHI_CUBATURE
        basis = map(_AYC_TETRA_EDGES) do (i, j)
            ntuple(Val(3)) do d
                barycentric[i] * gradients[d, j] - barycentric[j] * gradients[d, i]
            end
        end
        point = ntuple(d -> sum(a -> barycentric[a] * corners[d, a], 1:4), Val(3))
        arms = ntuple(k -> ntuple(d -> weight * (point[d] - 12corners[d, k]), Val(3)), Val(4))
        for j = 2:6, i = 1:(j-1)
            normal = _ayc_cross(basis[i], basis[j])
            for k = 1:4
                values[k, i, j] += _ayc_dot(normal, arms[k])
            end
        end
    end
    # Two basis vectors and one arm carry a factor 12 each, the weights 20 and the shape 3.
    return values, 12^3 * 20 * 3 * gradient_unit^2 * length_unit
end

# The lifts of a tetrahedron with the places of their edges or faces in the leaf's list and
# with integer weights over the returned unit.
function _ayhi_integer_lifts(rows, places)
    unit = mapreduce(row -> mapreduce(denominator ∘ last, lcm, row; init = BigInt(1)), lcm, rows)
    lifts = map(rows) do row
        [(places[id], numerator(weight) * div(unit, denominator(weight))) for (id, weight) in row]
    end
    return lifts, unit
end

# Sum the forms of a leaf's tetrahedra over the edges and faces of the leaf, in integers.
function _ayhi_cell_tensor(fan, edges, faces)
    mpz = Base.GMP.MPZ
    edge_places = Dict(edge => i for (i, edge) in enumerate(edges))
    face_places = Dict(face => i for (i, face) in enumerate(faces))
    parts = map(fan) do tet
        values, value_unit = _ayhi_tetra_tensor(tet)
        edge_lifts, edge_unit = _ayhi_integer_lifts(tet.edges, edge_places)
        face_lifts, face_unit = _ayhi_integer_lifts(tet.magnetic, face_places)
        (; values, edge_lifts, face_lifts, unit = value_unit * edge_unit^2 * face_unit)
    end
    unit = mapreduce(part -> part.unit, lcm, parts)
    zeros_of(sizes...) = [BigInt(0) for _ in CartesianIndices(sizes)]
    by_face = zeros_of(length(faces), 6, 6)
    by_edge = zeros_of(length(faces), length(edges), 6)
    total = zeros_of(length(faces), length(edges), length(edges))
    scaled, product = BigInt(0), BigInt(0)
    for part in parts
        (; edge_lifts, face_lifts) = part
        factor = div(unit, part.unit)
        touched = sort!(unique!([place for lift in edge_lifts for (place, _) in lift]))
        foreach(x -> mpz.set_si!(x, 0), by_face)
        for (k, lift) in enumerate(face_lifts), (face, weight) in lift
            mpz.mul!(scaled, factor, weight)
            for j = 2:6, i = 1:(j-1)
                mpz.mul!(product, scaled, part.values[k, i, j])
                mpz.add!(by_face[face, i, j], product)
            end
        end
        foreach(x -> mpz.set_si!(x, 0), by_edge)
        for (i, lift) in enumerate(edge_lifts), (edge, weight) in lift, j = 1:6
            i == j && continue
            low, high = minmax(i, j)
            # The form of the edges j and i is the negative of that of i and j.
            for f in eachindex(faces)
                iszero(by_face[f, low, high]) && continue
                mpz.mul!(product, weight, by_face[f, low, high])
                entry = by_edge[f, edge, j]
                i < j ? mpz.add!(entry, product) : mpz.sub!(entry, product)
            end
        end
        for (j, lift) in enumerate(edge_lifts), (column, weight) in lift, i in touched
            i < column || continue
            for f in eachindex(faces)
                iszero(by_edge[f, i, j]) && continue
                mpz.mul!(product, weight, by_edge[f, i, j])
                mpz.add!(total[f, i, column], product)
            end
        end
    end
    common = reduce(gcd, total; init = unit)
    terms = [
        (i, j, f, div(total[f, i, j], common)) for j in eachindex(edges) for i = 1:(j-1) for
        f in eachindex(faces) if !iszero(total[f, i, j])
    ]
    return _AyhiTensor(terms, div(unit, common))
end

# Set the outputs to the integer Hall loads of two edge cochains of one leaf in the same
# flux. An absent cochain is `nothing` and gives zeros.
function _ayhi_apply!(outputs, tensor::_AyhiTensor, flux, cochains)
    mpz = Base.GMP.MPZ
    pair, product = BigInt(0), BigInt(0)
    foreach(output -> foreach(x -> mpz.set_si!(x, 0), output), outputs)
    (; terms) = tensor
    for (n, (i, j, f, value)) in enumerate(terms)
        mpz.mul!(product, value, flux[f])
        mpz.add!(pair, product)
        # The terms of one pair of edges follow each other.
        n < length(terms) && terms[n+1][1] == i && terms[n+1][2] == j && continue
        for (output, cochain) in zip(outputs, cochains)
            cochain === nothing && continue
            mpz.mul!(product, pair, cochain[j])
            mpz.add!(output[i], product)
            mpz.mul!(product, pair, cochain[i])
            mpz.sub!(output[j], product)
        end
        mpz.set_si!(pair, 0)
    end
    return nothing
end

function _ayhi_velocity_components(velocity)
    velocity isa NTuple{3,_AycScalar} && all(isfinite, velocity) || throw(
        ArgumentError("adaptive Hall ion velocity requires three finite Cartesian components"),
    )
    return map(_exact_rational, velocity)
end

function _ayhi_ion_velocity(operator, velocity)
    velocity === nothing && return nothing
    if velocity isa AbstractVector
        Base.require_one_based_indexing(velocity)
        length(velocity) == length(operator.topology.addresses) ||
            throw(DimensionMismatch("adaptive Hall requires one ion velocity triple per leaf"))
        values = _AdaptiveYeeVector[_ayhi_velocity_components(value) for value in velocity]
        return all(value -> all(iszero, value), values) ? nothing : values
    end
    value = _ayhi_velocity_components(velocity)
    return all(iszero, value) ? nothing : value
end

struct _AdaptiveYeeWeakIonCurrent
    rate::Vector{_CompositeQ}
    cochain::Vector{_CompositeQ}
end

function _ayhi_ion_sources(operator, ion_velocity, weak_ion_current)
    if weak_ion_current === nothing
        return _ayhi_ion_velocity(operator, ion_velocity), nothing
    end
    ion_velocity === nothing ||
        throw(ArgumentError("choose either ion_velocity or weak_ion_current"))
    weak_ion_current isa AbstractVector ||
        throw(ArgumentError("weak_ion_current must be an edge vector of current rates"))
    free = operator._hodge.free_edges
    rate = collect(_ayt_values(weak_ion_current, length(free)))
    all(i -> free[i] || iszero(rate[i]), eachindex(rate)) ||
        throw(ArgumentError("weak_ion_current must be zero on constrained PEC edges"))
    return nothing, rate
end

_ayhi_reconstruct_ion_current(operator, ::Nothing) = nothing

function _ayhi_reconstruct_ion_current(operator, rate::Vector{_CompositeQ})
    cochain = _ayhi_edge_solve(operator, rate, "prescribed ion current")
    return _AdaptiveYeeWeakIonCurrent(rate, cochain)
end

_ayhi_leaf_velocity(::Nothing, cell) = nothing
_ayhi_leaf_velocity(velocity::_AdaptiveYeeVector, cell) = velocity

function _ayhi_leaf_velocity(velocity::Vector{_AdaptiveYeeVector}, cell)
    value = velocity[cell]
    return all(iszero, value) ? nothing : value
end

# The circulation of a uniform velocity along each edge of a leaf.
_ayhi_circulation(geometry, edges, velocity) =
    [velocity[geometry.directions[edge]] * geometry.measures[edge] for edge in edges]

function _ayhi_scatter_load!(load, free, edges, integers, factor)
    for (edge, value) in zip(edges, integers)
        free[edge] && !iszero(value) && (load[edge] += value * factor)
    end
    return nothing
end

function _ayhi_load(operator, current, magnetic, inverse_density, ion_velocity, ion_current)
    hodge = operator._hodge
    free = hodge.free_edges
    hall_load = fill(zero(_CompositeQ), length(free))
    motional_load = copy(hall_load)
    ion_mechanical_power = zero(_CompositeQ)
    current_nonzero = any(!iszero, current)
    ion_cochain = if ion_current === nothing || all(iszero, ion_current.cochain)
        nothing
    else
        ion_current.cochain
    end
    if ion_velocity === nothing && ion_cochain === nothing && !current_nonzero
        return (; hall_load, motional_load, ion_mechanical_power)
    end
    # Integers over common denominators need no greatest common divisor in the sums below.
    fluxes, flux_unit = _common_integers(magnetic)
    currents, current_unit = _common_integers(current)
    ion_currents, ion_unit =
        ion_cochain === nothing ? (nothing, BigInt(1)) : _common_integers(ion_cochain)
    largest = maximum(block -> length(block.entities), hodge.electric.blocks)
    hall, motional = ntuple(_ -> [BigInt(0) for _ = 1:largest], 2)
    for (cell, tensor) in enumerate(operator._hall)
        edges = hodge.electric.blocks[cell].entities
        velocity = _ayhi_leaf_velocity(ion_velocity, cell)
        # The ions move at `gain/unit` times the reconstruction of these integers.
        ions, unit, gain = if velocity !== nothing
            circulation = _ayhi_circulation(hodge.electric.geometry, edges, velocity)
            _common_integers(circulation)..., one(_CompositeQ)
        elseif ion_currents !== nothing
            view(ion_currents, edges), ion_unit, inverse_density[cell]
        else
            nothing, ion_unit, zero(_CompositeQ)
        end
        local_current = current_nonzero ? view(currents, edges) : nothing
        flux = view(fluxes, hodge.magnetic.blocks[cell].entities)
        _ayhi_apply!((hall, motional), tensor, flux, (local_current, ions))
        scale = tensor.denominator * flux_unit
        if current_nonzero
            factor = inverse_density[cell] / (scale * current_unit)
            _ayhi_scatter_load!(hall_load, free, edges, hall, factor)
        end
        if ions !== nothing
            # The motional load is -u_i x B, the Hall load of the opposite current.
            factor = -gain / (scale * unit)
            _ayhi_scatter_load!(motional_load, free, edges, motional, factor)
            # The force J x B does work on the ions.
            power = sum(i -> ions[i] * hall[i], eachindex(edges))
            ion_mechanical_power += power * gain / (scale * current_unit * unit)
        end
    end
    return (; hall_load, motional_load, ion_mechanical_power)
end

"""
    adaptive_yee_hall_induction(operator, magnetic, ion_charge_density;
                                ion_velocity=nothing, weak_ion_current=nothing)

Return exact edge current and electric cochains, separate Hall and motional
dual loads, the face magnetic tendency and the work and divergence rates.
`magnetic` supplies oriented face fluxes. Ion charge density is a finite
strictly positive scalar or an intensive leaf vector in canonical address
order. An optional prescribed Cartesian velocity triple or leaf vector of
triples contributes the ideal `-u_i × B` electric load. Alternatively,
pass the weak ion edge current rate, in canonical edge order, with zero
constrained PEC rows. Its Whitney reconstruction contributes
`-(J_i × B)/nq`, and the result includes the input rate and reconstructed
edge current. Divide any deposited current impulse by its path interval
before supplying the rate. A resistive operator includes the exact
`resistive_electric`, `resistive_load` and nonnegative `joule_power`.
Its magnetic energy rate includes that loss, and the reported ion
mechanical power remains the ideal Hall pairing. Evaluation leaves the
inputs untouched.
"""
function adaptive_yee_hall_induction(
    operator::AdaptiveYeeHallInduction,
    magnetic::AbstractVector,
    ion_charge_density;
    ion_velocity = nothing,
    weak_ion_current = nothing,
)
    b = _ayhi_magnetic_values(operator, magnetic)
    inverse_density = _ayhi_inverse_density(operator, ion_charge_density)
    velocity, rate = _ayhi_ion_sources(operator, ion_velocity, weak_ion_current)
    ion_current = _ayhi_reconstruct_ion_current(operator, rate)
    evaluation = _ayhi_induction(operator, b, inverse_density, velocity, ion_current)
    ion_current === nothing && return evaluation
    return (; evaluation..., ion_current = ion_current.cochain, weak_ion_current = ion_current.rate)
end

function _ayhi_magnetic_values(operator::AdaptiveYeeHallInduction, magnetic::AbstractVector)
    b = _ayt_values(magnetic, length(operator.topology.faces))
    free = operator._hodge.free_faces
    all(i -> free[i] || iszero(b[i]), eachindex(b)) ||
        throw(ArgumentError("adaptive Hall PEC requires zero normal magnetic flux"))
    return b
end

function _ayhi_inverse_density(operator::AdaptiveYeeHallInduction, ion_charge_density)
    density = _amv_leaf_values(
        ion_charge_density,
        length(operator.topology.addresses),
        "ion charge density",
    )
    all(>(zero(_CompositeQ)), density) ||
        throw(ArgumentError("adaptive Hall requires strictly positive ion charge density"))
    return map(inv, density)
end

function _ayhi_ampere_load(operator, b)
    magnetic_dual = _ayh_apply(operator._hodge.magnetic, b)
    return (; magnetic_dual, current_load = _amv_adjoint_curl_rows(operator, magnetic_dual))
end

function _ayhi_ampere(operator, b)
    (; magnetic_dual, current_load) = _ayhi_ampere_load(operator, b)
    current = _ayhi_edge_solve(operator, current_load, "Ampère current")
    return (; magnetic_dual, current_load, current)
end

_ayhi_ohmic(operator, ampere, ::Nothing) = nothing

function _ayhi_ohmic(operator, ampere, η::_CompositeQ)
    electric = η * ampere.current
    load = η * ampere.current_load
    power = _ayh_dot(ampere.current, load)
    power >= 0 || throw(ArgumentError("adaptive Hall Joule power is negative"))
    return (; electric, load, power)
end

function _ayhi_ohmic(operator, ampere, η::Vector{_CompositeQ})
    form = operator._hodge.electric
    free = operator._hodge.free_edges
    load = fill(zero(_CompositeQ), length(free))
    for cell in eachindex(form.blocks, η)
        block, weight = form.blocks[cell], η[cell]
        iszero(weight) && continue
        for (j, source) in enumerate(block.entities)
            value = weight * ampere.current[source]
            iszero(value) && continue
            for (i, target) in enumerate(block.entities)
                free[target] && (load[target] += block.matrix[i, j] * value)
            end
        end
    end
    electric = _ayhi_edge_solve(operator, load, "resistive electric load")
    power = _ayh_dot(ampere.current, load)
    power >= 0 || throw(ArgumentError("adaptive Hall Joule power is negative"))
    return (; electric, load, power)
end

function _ayhi_leaf_joule_work(
    operator::AdaptiveYeeHallInduction,
    current::Vector{_CompositeQ},
    h::_CompositeQ,
)
    resistance = operator._resistivity
    resistance === nothing &&
        throw(ArgumentError("adaptive Hall leaf Joule work requires resistivity"))
    blocks = operator._hodge.electric.blocks
    work = Vector{_CompositeQ}(undef, length(blocks))
    z = zero(_CompositeQ)
    for (k, block) in enumerate(blocks)
        η = resistance isa _CompositeQ ? resistance : resistance[k]
        if iszero(η)
            work[k] = z
            continue
        end
        power = z
        for (j, source) in enumerate(block.entities)
            input = current[source]
            iszero(input) && continue
            row = z
            for (i, target) in enumerate(block.entities)
                output = current[target]
                iszero(output) || (row += output * block.matrix[i, j])
            end
            power += input * row
        end
        power >= 0 || throw(ArgumentError("adaptive Hall leaf Joule power is negative"))
        work[k] = h * η * power
    end
    return work
end

function _ayhi_ideal_induction(
    operator::AdaptiveYeeHallInduction,
    b,
    inverse_density,
    ion_velocity,
    ion_current::Union{Nothing,_AdaptiveYeeWeakIonCurrent},
    ampere,
)
    topology, hodge = operator.topology, operator._hodge
    (; magnetic_dual, current_load, current) = ampere
    loads = _ayhi_load(operator, current, b, inverse_density, ion_velocity, ion_current)
    hall_load, motional_load = loads.hall_load, loads.motional_load
    motion_active = ion_velocity !== nothing || ion_current !== nothing
    electric_load = motion_active ? hall_load + motional_load : hall_load
    electric = _ayhi_edge_solve(operator, electric_load, "electric induction load")
    magnetic_rate = map(-, adaptive_yee_curl(topology, electric))
    divergence_rate = adaptive_yee_divergence(topology, magnetic_rate)
    all(iszero, divergence_rate) &&
        all(i -> hodge.free_faces[i] || iszero(magnetic_rate[i]), eachindex(magnetic_rate)) ||
        throw(ArgumentError("adaptive Hall tendency violates magnetic divergence or PEC"))

    # J·(B×u) = u·(J×B). The paired curl transfers the same power out
    # of the magnetic field.
    hall_work = _ayh_dot(current, hall_load)
    motional_work = motion_active ? _ayh_dot(current, motional_load) : zero(_CompositeQ)
    motional_magnetic_rate = -motional_work
    magnetic_energy_rate = _ayh_dot(magnetic_dual, magnetic_rate)
    iszero(hall_work) &&
        motional_work == loads.ion_mechanical_power &&
        _ayh_dot(current_load, electric) == hall_work + motional_work &&
        magnetic_energy_rate == motional_magnetic_rate ||
        throw(ArgumentError("adaptive Hall violated the exact Hall or motional work pairing"))
    if ion_current !== nothing
        # The paired original rows and the common cubature give the same
        # power for j and j_i because (J-J_i) is orthogonal to its Hall field.
        ion_primal_work = _ayh_dot(ion_current.cochain, electric_load)
        ion_dual_work = _ayh_dot(ion_current.rate, electric)
        total_primal_work = _ayh_dot(current, electric_load)
        iszero(_ayh_dot(ion_current.cochain, motional_load)) &&
            total_primal_work == ion_primal_work == ion_dual_work == loads.ion_mechanical_power ||
            throw(ArgumentError("adaptive Hall violated the prescribed ion current work pairing"))
    end
    return (;
        current,
        current_load,
        electric,
        hall_load,
        magnetic_rate,
        divergence_rate,
        hall_work,
        magnetic_energy_rate,
        motional_load,
        motional_magnetic_rate,
        ion_mechanical_power = loads.ion_mechanical_power,
    )
end

_ayhi_complete_induction(operator, ideal, ampere, ::Nothing) = ideal

function _ayhi_complete_induction(operator, ideal, ampere, ohmic)
    electric = ideal.electric + ohmic.electric
    magnetic_rate = map(-, adaptive_yee_curl(operator.topology, electric))
    divergence_rate = adaptive_yee_divergence(operator.topology, magnetic_rate)
    magnetic_energy_rate = _ayh_dot(ampere.magnetic_dual, magnetic_rate)
    all(iszero, divergence_rate) &&
        all(
            i -> operator._hodge.free_faces[i] || iszero(magnetic_rate[i]),
            eachindex(magnetic_rate),
        ) &&
        _ayh_dot(ampere.current_load, ohmic.electric) == ohmic.power &&
        magnetic_energy_rate == ideal.magnetic_energy_rate - ohmic.power ||
        throw(ArgumentError("adaptive Hall induction violated its exact resistive work pairing"))
    return (;
        ideal...,
        electric,
        magnetic_rate,
        divergence_rate,
        magnetic_energy_rate,
        ideal_electric = ideal.electric,
        resistive_electric = ohmic.electric,
        resistive_load = ohmic.load,
        joule_power = ohmic.power,
    )
end

function _ayhi_induction(operator, b, inverse_density, ion_velocity, ion_current)
    ampere = _ayhi_ampere(operator, b)
    ideal = _ayhi_ideal_induction(operator, b, inverse_density, ion_velocity, ion_current, ampere)
    ohmic = _ayhi_ohmic(operator, ampere, operator._resistivity)
    return _ayhi_complete_induction(operator, ideal, ampere, ohmic)
end

_ayhi_maxabs(values) = maximum(abs, values; init = zero(_CompositeQ))

function _ayhi_midpoint_result(
    operator::AdaptiveYeeHallInduction,
    before,
    after,
    electric,
    inverse_density,
    ion_velocity,
    ion_current,
    dt,
    tolerance,
    iterations,
)
    topology, hodge = operator.topology, operator._hodge
    magnetic_energy_before = _amv_square_sum(hodge.magnetic, before) / 2
    joule_work = zero(_CompositeQ)
    if iszero(dt)
        magnetic_energy_after = magnetic_energy_before
        energy_change =
            residual_work =
                applied_magnetic_work = midpoint_hall_work = max_residual = zero(_CompositeQ)
        midpoint_motional_magnetic_work = midpoint_ion_mechanical_work = zero(_CompositeQ)
        spatial_evaluations = 0
    else
        exact_electric = _ayt_values(electric, length(topology.edges))
        _amv_pec(hodge, exact_electric, after)
        adaptive_yee_divergence(topology, after) == adaptive_yee_divergence(topology, before) ||
            throw(ArgumentError("adaptive Hall midpoint changed magnetic divergence"))

        # Reconstruct and reevaluate the original equation from the accepted
        # endpoints. The Picard evaluation and its convergence flag are scratch.
        h = _exact_rational(dt)
        increment = after - before
        increment == -h * adaptive_yee_curl(topology, exact_electric) ||
            throw(ArgumentError("adaptive Hall midpoint changed the accepted curl increment"))
        midpoint = (before + after) / 2
        original = _ayhi_induction(operator, midpoint, inverse_density, ion_velocity, ion_current)
        residual = increment - h * original.magnetic_rate
        max_residual = _ayhi_maxabs(residual)
        max_residual <= tolerance ||
            throw(ErrorException("adaptive Hall midpoint failed the fresh residual check"))

        magnetic_energy_after = _amv_square_sum(hodge.magnetic, after) / 2
        energy_change = magnetic_energy_after - magnetic_energy_before
        midpoint_dual = _ayh_apply(hodge.magnetic, midpoint)
        residual_work = _ayh_dot(midpoint_dual, residual)
        applied_magnetic_work = -h * _ayh_dot(original.current_load, exact_electric)
        midpoint_hall_work = h * original.hall_work
        midpoint_motional_magnetic_work = h * original.motional_magnetic_rate
        midpoint_ion_mechanical_work = h * original.ion_mechanical_power
        joule_work = h * get(original, :joule_power, zero(_CompositeQ))
        paired_energy_change = midpoint_motional_magnetic_work + residual_work - joule_work
        iszero(midpoint_hall_work) &&
            midpoint_motional_magnetic_work == -midpoint_ion_mechanical_work &&
            energy_change == paired_energy_change == applied_magnetic_work ||
            throw(ArgumentError("adaptive Hall midpoint violated its exact residual-work identity"))
        spatial_evaluations = Base.checked_add(iterations, 1)
    end
    receipt = (;
        dt,
        iterations,
        spatial_evaluations,
        max_residual,
        tolerance,
        magnetic_energy_before,
        magnetic_energy_after,
        energy_change,
        applied_magnetic_work,
        residual_work,
        midpoint_hall_work,
        midpoint_motional_magnetic_work,
        midpoint_ion_mechanical_work,
    )
    if operator._resistivity !== nothing
        receipt = (; receipt..., joule_work)
    end
    return (; magnetic = after, electric, receipt)
end

"""
    adaptive_yee_hall_midpoint(operator, magnetic, ion_charge_density, dt;
                               atol, rtol, max_iterations, ion_velocity=nothing,
                               weak_ion_current=nothing)

Return a pure bounded midpoint magnetic step on a fixed adaptive Yee mesh.
The returned `electric` is the stored IEEE edge field used for the update.
The returned `magnetic` is the exact face cochain after applying its curl.
Set an absolute tolerance in face-flux units, a dimensionless relative
tolerance in `[0, 1)`, and a positive Int-sized Picard budget with room for
one final spatial evaluation. Acceptance uses the original face equation
and an independently recomputed receipt of motional and residual work.
A resistive operator also reports the nonnegative midpoint Joule work.
The optional ion velocity or weak ion current rate has the spatial
operator's prescribed semantics and stays fixed throughout the step.
A true zero duration returns the input flux in detached exact storage.
"""
function adaptive_yee_hall_midpoint(
    operator::AdaptiveYeeHallInduction{T},
    magnetic::AbstractVector,
    ion_charge_density,
    dt::Real;
    atol::_AycScalar,
    rtol::_AycScalar,
    max_iterations::Integer,
    ion_velocity = nothing,
    weak_ion_current = nothing,
) where {T}
    _amv_mode(T)
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("adaptive Hall midpoint requires finite nonnegative dt"))
    stored_dt = _validated_nonnegative_dt(T, dt; name = "adaptive Hall midpoint")
    iszero(dt) ||
        !iszero(stored_dt) ||
        throw(ArgumentError("adaptive Hall midpoint nonzero dt must survive conversion"))
    isfinite(atol) && atol >= 0 && isfinite(rtol) && 0 <= rtol < 1 ||
        throw(ArgumentError("adaptive Hall midpoint requires finite atol >= 0 and 0 <= rtol < 1"))
    1 <= max_iterations < typemax(Int) ||
        throw(ArgumentError("adaptive Hall midpoint iteration limit must be in 1:(typemax(Int)-1)"))
    limit = Int(max_iterations)

    before = collect(_ayhi_magnetic_values(operator, magnetic))
    inverse_density = _ayhi_inverse_density(operator, ion_charge_density)
    velocity, rate = _ayhi_ion_sources(operator, ion_velocity, weak_ion_current)
    tolerance = _exact_rational(atol) + _exact_rational(rtol) * _ayhi_maxabs(before)
    electric = fill!(Vector{T}(undef, length(operator.topology.edges)), zero(T))
    if iszero(stored_dt)
        return _ayhi_midpoint_result(
            operator,
            before,
            before,
            electric,
            inverse_density,
            velocity,
            nothing,
            stored_dt,
            tolerance,
            0,
        )
    end

    h = _exact_rational(stored_dt)
    ion_current = _ayhi_reconstruct_ion_current(operator, rate)
    proposed_electric = Vector{T}(undef, length(electric))
    for iteration = 1:limit
        increment = -h * adaptive_yee_curl(operator.topology, electric)
        midpoint = before + increment / 2
        trial = _ayhi_induction(operator, midpoint, inverse_density, velocity, ion_current)
        residual = increment - h * trial.magnetic_rate
        if _ayhi_maxabs(residual) <= tolerance
            return _ayhi_midpoint_result(
                operator,
                before,
                before + increment,
                electric,
                inverse_density,
                velocity,
                ion_current,
                stored_dt,
                tolerance,
                iteration,
            )
        end

        iteration == limit && break
        changed = false
        for i in eachindex(electric)
            value = _from_exact(T, trial.electric[i])
            isfinite(value) ||
                throw(OverflowError("adaptive Hall midpoint electric edge $i overflows $T"))
            proposed_electric[i] = value
            changed |= value != electric[i]
        end
        changed || throw(ErrorException("adaptive Hall midpoint Picard stagnated above tolerance"))
        electric, proposed_electric = proposed_electric, electric
    end
    throw(ErrorException("adaptive Hall midpoint did not converge within its iteration limit"))
end
