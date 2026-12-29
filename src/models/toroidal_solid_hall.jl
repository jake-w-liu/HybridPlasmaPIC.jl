const _TSHVector = NTuple{3,_CompositeQ}
const _TSHRows = Vector{Vector{Tuple{Int,_CompositeQ}}}

# Each geometric factor and each quotient is rounded once to a binary number of 128 bits. The
# sums over the mesh and the ions then stay exact without a common divisor of all the radii.
# Their balances hold for any factors, as long as every term uses the same ones.
const _TSH_BITS = 128
_tsh_short(x::_CompositeQ) = _round_significant(x, _TSH_BITS)

struct _TSHPoint
    chart::_SolidMeridianPoint
    volume::_CompositeQ
    inverse_radius::_CompositeQ
    barycentric::NTuple{3,_CompositeQ}
    electric::NTuple{6,_TSHVector}
    poloidal::NTuple{3,_TSHVector}
end

struct _TSHElement
    nodes::NTuple{3,Int}
    edges::NTuple{3,Int}
    orientation::NTuple{3,Int}
    gradient::NTuple{3,_SolidMeridianPoint}
    toroidal_normalization::_CompositeQ
    flux_mass::_CompositeQ
    points::NTuple{3,_TSHPoint}
end

struct _TSHOperators
    elements::Vector{_TSHElement}
    edges::Vector{NTuple{2,Int}}
    electric_mass::_TSHRows
    poloidal_mass::_TSHRows
    mass_scale::_CompositeQ

    function _TSHOperators(
        elements::Vector{_TSHElement},
        edges::Vector{NTuple{2,Int}},
        electric_mass::_TSHRows,
        poloidal_mass::_TSHRows,
        mass_scale::_CompositeQ,
    )
        return new(elements, edges, electric_mass, poloidal_mass, mass_scale)
    end
end

# The mass matrix divided by `scale`, whose product with a stored vector is rounded once.
# `scaled` holds the certified values of the scaled entries.
struct _TSHMassOperator{T}
    rows::_TSHRows
    scale::_CompositeQ
    scaled::Vector{Vector{Tuple{Int,_BoundedDouble}}}

    function _TSHMassOperator{T}(rows::_TSHRows, scale::_CompositeQ) where {T}
        scaled = [[(j, _bounded(value / scale)) for (j, value) in row] for row in rows]
        return new{T}(rows, scale, scaled)
    end
end

const _TSHWork =
    @NamedTuple{ohmic_heat::_CompositeQ, solve_defect::_CompositeQ, time_defect::_CompositeQ}

const _TSHDrivenWork = @NamedTuple{
    ohmic_heat::_CompositeQ,
    solve_defect::_CompositeQ,
    time_defect::_CompositeQ,
    rotation_work::_CompositeQ,
    pressure_work::_CompositeQ,
}

struct _TSHDrive
    rotation::_TSHRows
    pressure::Vector{_CompositeQ}

    function _TSHDrive(rotation::_TSHRows, pressure::Vector{_CompositeQ})
        return new(rotation, pressure)
    end
end

struct _TSHState{T}
    magnetic::Vector{_CompositeQ}
    current::Vector{T}
    electric::Vector{T}
    energy::_CompositeQ
    ampere_residual::_CompositeQ
    ohm_residual::_CompositeQ
    current_divergence::_CompositeQ
    rate::Vector{_CompositeQ}
    power::_CompositeQ
    heat::_CompositeQ
    solve_defect::_CompositeQ
    rotation_power::_CompositeQ
    pressure_power::_CompositeQ
end

"""
    ToroidalSolidHall(mesh; poloidal_flux, toroidal_flux, electron_density=1,
                      elementary_charge=1, permeability=1, resistivity=0,
                      angular_velocity=nothing, electron_pressure=nothing,
                      rtol=sqrt(eps(T)), ampere_atol=0, ohm_atol=0, maxiter=0)

Axisymmetric electron-MHD induction on a generated or imported solid torus.
Electron density is prescribed. Optionally set toroidal ion angular velocity
and electron pressure as scalars or nodal P1 profiles in canonical order.
They enter Ohm's law as external drives with separate signed work.
Supply `R*A_phi` at canonical vertices with zero trace on the conducting
wall and signed physical toroidal magnetic flux on each canonical triangle.
Both fields default to zero. Resistivity is a constant and electron density
may be a scalar or a vector in canonical triangle order. The constructor
publishes a checked initial field. `step!` advances the Hall and resistive
terms and `toroidal_solid_hall_fields` returns detached cochains and samples.
"""
mutable struct ToroidalSolidHall{T,C,S,W<:Union{_TSHWork,_TSHDrivenWork}} <: AbstractIntegrator
    const mesh::ToroidalSolidGrid{T}
    const configuration::C
    const op::_TSHOperators
    const drive::Union{Nothing,_TSHDrive}
    const mass::_TSHMassOperator{T}
    const solver::S
    state::_TSHState{T}
    time::T
    step::Int
    last_dt::T
    opening_time::T
    _accepted_clock::Tuple{T,Int,T,T}
    opening::Union{Nothing,Vector{_CompositeQ}}
    initial_energy::_CompositeQ
    initial_toroidal_flux::_CompositeQ
    prior_work::W
    last_work::W
    total_work::W
    const _busy::Threads.Atomic{Bool}
end

_tsh_edge(a, b) = minmax(a, b)
_tsh_dots(a, b) = sum(map(*, a, b))
_tsh_cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
_tsh_zero_work(::Nothing) = _TSHWork(ntuple(_ -> zero(_CompositeQ), 3))
_tsh_zero_work(::_TSHDrive) = _TSHDrivenWork(ntuple(_ -> zero(_CompositeQ), 5))
_tsh_add_work(a::W, b::W) where {W<:Union{_TSHWork,_TSHDrivenWork}} = W(map(+, Tuple(a), Tuple(b)))
_tsh_input(work::_TSHWork) = zero(_CompositeQ)
_tsh_input(work::_TSHDrivenWork) = work.rotation_work + work.pressure_work
_tsh_balanced(change, work) =
    change + work.ohmic_heat == _tsh_input(work) + work.solve_defect + work.time_defect
_tsh_value(values, index) = iszero(index) ? zero(_CompositeQ) : values[index]

# The material and assembled drives are fixed over the whole history. A missing
# load does no work, even if a compensating solve defect would close the ledger.
function _tsh_valid_work(st, work)
    all(isfinite, work) && work.ohmic_heat >= 0 || return false
    iszero(st.configuration.resistivity) && !iszero(work.ohmic_heat) && return false
    drive = st.drive
    drive === nothing && return true
    return (iszero(work.rotation_work) || any(!isempty, drive.rotation)) &&
           (iszero(work.pressure_work) || any(!iszero, drive.pressure))
end

function _tsh_edges(mesh)
    incidence = Dict{NTuple{2,Int},Tuple{Int,Int}}()
    for cell in mesh._elements, i = 1:3
        a, b = cell.nodes[i], cell.nodes[mod1(i + 1, 3)]
        edge = _tsh_edge(a, b)
        count, orientation = get(incidence, edge, (0, 0))
        incidence[edge] = (count + 1, orientation + (a < b ? 1 : -1))
    end
    wall = Set(
        _tsh_edge(mesh.free + j, mesh.free + mod1(j + 1, mesh.poloidal_cells)) for
        j = 1:mesh.poloidal_cells
    )
    length(wall) == mesh.poloidal_cells && all(e -> haskey(incidence, e), wall) ||
        throw(ArgumentError("solid Hall boundary edge inventory differs from the wall"))
    free = NTuple{2,Int}[]
    for (edge, (count, orientation)) in incidence
        if edge in wall
            count == 1 || throw(ArgumentError("solid Hall wall edge must have one triangle"))
        else
            count == 2 && iszero(orientation) ||
                throw(ArgumentError("solid Hall interior edge requires opposing triangle traces"))
            push!(free, edge)
        end
    end
    return sort!(free)
end

function _tsh_electric_basis(gradient, orientation, coordinates, inv_r)
    z = zero(_CompositeQ)
    toroidal = map(l -> (z, l * inv_r, z), coordinates)
    meridian = ntuple(3) do i
        j = mod1(i + 1, 3)
        value = ntuple(
            d ->
                orientation[i] *
                (coordinates[i] * gradient[j][d] - coordinates[j] * gradient[i][d]),
            2,
        )
        return (value[1], z, value[2])
    end
    return (toroidal..., meridian...)
end

function _tsh_poloidal_basis(gradient, inv_r)
    z = zero(_CompositeQ)
    return map(grad -> (-grad[2] * inv_r, z, grad[1] * inv_r), gradient)
end

function _tsh_element(mesh, e, edge_slots, tau)
    corners = map(i -> mesh._meridian[i], e.nodes)
    a, b, c = corners
    area = _tsm_cross(map(-, b, a), map(-, c, a)) / 2
    area > 0 || throw(ArgumentError("solid Hall requires positively oriented triangles"))
    nodes = map(i -> i <= mesh.free ? i : 0, e.nodes)
    pairs = ntuple(i -> (e.nodes[i], e.nodes[mod1(i + 1, 3)]), 3)
    orientation = map(e -> e[1] < e[2] ? 1 : -1, pairs)
    edges = map(e -> get(edge_slots, _tsh_edge(e...), 0), pairs)
    major = _exact_rational(mesh.R0)
    # The gradients of the three barycentric coordinates have no sum.
    second, third = map(g -> map(_tsh_short, g), Base.tail(e.gradient))
    gradient = (map((a, b) -> -(a + b), second, third), second, third)
    points = ntuple(3) do q
        # Positive degree-two triangle quadrature. All paired operations
        # use the same represented toroidal volume weight at each sample.
        coordinates = ntuple(i -> _CompositeQ(i == q ? 2 // 3 : 1 // 6), 3)
        chart = ntuple(d -> sum(i -> coordinates[i] * corners[i][d], 1:3), 2)
        radius = major + chart[1]
        radius > 0 ||
            throw(ArgumentError("solid Hall quadrature reaches a nonpositive major radius"))
        inv_r = _tsh_short(inv(radius))
        round_all(basis) = map(v -> map(_tsh_short, v), basis)
        electric = round_all(_tsh_electric_basis(gradient, orientation, coordinates, inv_r))
        poloidal = round_all(_tsh_poloidal_basis(gradient, inv_r))
        volume = _tsh_short(tau * area * radius / 3)
        return _TSHPoint(chart, volume, inv_r, coordinates, electric, poloidal)
    end
    # Normalize the toroidal B_phi = I/R basis to one meridional flux
    # with the same quadrature. Constant I is then a discrete vacuum mode.
    normalization = _tsh_short(inv(area * sum(p -> p.inverse_radius, points) / 3))
    flux_mass = tau * normalization
    return _TSHElement(nodes, edges, orientation, gradient, normalization, flux_mass, points)
end

function _tsh_assemble!(rows, slots, basis, volume)
    for (i, row) in enumerate(slots)
        iszero(row) && continue
        for (j, col) in enumerate(slots)
            iszero(col) && continue
            term = volume * _tsh_dots(basis[i], basis[j])
            iszero(term) && continue
            entries = rows[row]
            entries[col] = get(entries, col, zero(_CompositeQ)) + term
        end
    end
    return nothing
end

function _tsh_finalize_mass(rows)
    result = _TSHRows(undef, length(rows))
    for (i, row) in enumerate(rows)
        get(row, i, zero(_CompositeQ)) > 0 ||
            throw(ArgumentError("solid Hall mass has an unsupported degree of freedom"))
        columns = sort!(collect(keys(row)))
        result[i] = [(j, _tsh_short(row[j])) for j in columns if !iszero(row[j])]
    end
    return result
end

function _tsh_operators(mesh::ToroidalSolidGrid{T}) where {T}
    edges = _tsh_edges(mesh)
    count = Base.checked_add(mesh.free, length(edges))
    slots = Dict(e => mesh.free + i for (i, e) in enumerate(edges))
    tau = _exact_rational(T(2pi))
    elements = [_tsh_element(mesh, cell, slots, tau) for cell in mesh._elements]
    electric = [Dict{Int,_CompositeQ}() for _ = 1:count]
    poloidal = [Dict{Int,_CompositeQ}() for _ = 1:mesh.free]
    for cell in elements, p in cell.points
        _tsh_assemble!(electric, (cell.nodes..., cell.edges...), p.electric, p.volume)
        _tsh_assemble!(poloidal, cell.nodes, p.poloidal, p.volume)
    end
    emass = _tsh_finalize_mass(electric)
    pmass = _tsh_finalize_mass(poloidal)
    scale = maximum(row -> sum(v -> abs(v[2]), row), emass)
    return _TSHOperators(elements, edges, emass, pmass, scale)
end

function _tsh_apply!(out, rows, values)
    for (i, row) in enumerate(rows)
        out[i] = sum(entry -> entry[2] * values[entry[1]], row)
    end
    return out
end

Base.eltype(::_TSHMassOperator{T}) where {T} = T
Base.size(A::_TSHMassOperator) = (length(A.rows), length(A.rows))
Base.size(A::_TSHMassOperator, d::Integer) = d <= 2 ? length(A.rows) : 1

function LinearAlgebra.mul!(out::Vector{T}, A::_TSHMassOperator{T}, input::Vector{T}) where {T}
    nearest = _boris_accuracy_mode()
    for (i, row) in enumerate(A.scaled)
        total = _BOUNDED_ZERO
        for (j, value) in row
            total += value * _bounded(input[j])
        end
        value, certain = _bounded_round(T, total)
        if nearest && certain && isfinite(value) && (!iszero(value) || iszero(total.value[1]))
            out[i] = value
        else
            exact = sum(entry -> entry[2] * _exact_rational(input[entry[1]]), A.rows[i])
            out[i] = _tah_round(T, exact / A.scale, "solid Hall mass action")
        end
    end
    return out
end

function _tsh_mass_solve(st, rhs, atol, name)
    Q, A, cfg = _exact_rational, st.mass, st.configuration
    T = eltype(A)
    norm = maximum(abs, rhs)
    tolerance = atol + cfg.rtol * norm
    n = length(rhs)
    values = fill(zero(T), n)
    if norm > tolerance
        magnitude = norm / A.scale
        power = ndigits(numerator(magnitude); base = 2) - ndigits(denominator(magnitude); base = 2)
        value_scale = _exact_binary_scale(one(_CompositeQ), power)
        rhs_scale = A.scale * value_scale
        source = [_tah_round(T, f / rhs_scale, "solid Hall scaled source") for f in rhs]
        goal = min(tolerance, 8Q(eps(T)) * norm) / (4rhs_scale)
        target = _tah_round(T, goal, "solid Hall scaled solve tolerance")
        Q(target) > goal && (target = prevfloat(target))
        solver = st.solver
        solution = _conjugate_gradients!(solver, A, source; atol = target, itmax = cfg.maxiter)
        solver.curvature_lost &&
            throw(ArgumentError("solid Hall $name solve failed: $(_solver_status(solver))"))
        all(isfinite, solution) || throw(ArgumentError("solid Hall $name solution is not finite"))
        for i in eachindex(values)
            values[i] = _tah_round(T, value_scale * Q(solution[i]), "solid Hall $name coefficients")
        end
    end
    exact = map(Q, values)
    action = _tsh_apply!(similar(rhs), A.rows, exact)
    defect = map(-, action, rhs)
    residual = maximum(abs, defect)
    residual <= tolerance ||
        throw(ArgumentError("solid Hall $name exceeds its original mass-row residual tolerance"))
    return (; values, exact, action, defect, residual)
end

function _tsh_magnetic_hodge(st, magnetic)
    free = st.mesh.free
    action = _tsh_apply!(similar(magnetic), st.op.poloidal_mass, magnetic)
    for (i, cell) in enumerate(st.op.elements)
        j = free + i
        action[j] = cell.flux_mass * magnetic[j]
    end
    return action ./ st.configuration.permeability
end

function _tsh_ampere(st, hodge)
    free = st.mesh.free
    rhs = zeros(_CompositeQ, length(st.op.electric_mass))
    copyto!(rhs, 1, hodge, 1, free)
    for (k, cell) in enumerate(st.op.elements), (edge, sign) in zip(cell.edges, cell.orientation)
        iszero(edge) && continue
        # Positive B_phi flux uses the opposite oriented normal to the
        # (R,Z) triangle. This is the negative adjoint of its Faraday rate.
        rhs[edge] -= sign * hodge[free+k]
    end
    return rhs
end

function _tsh_faraday(st, electric)
    free = st.mesh.free
    rate = Vector{_CompositeQ}(undef, free + length(st.op.elements))
    for i = 1:free
        rate[i] = -electric[i]
    end
    for (k, cell) in enumerate(st.op.elements)
        rate[free+k] = sum(i -> cell.orientation[i] * _tsh_value(electric, cell.edges[i]), 1:3)
    end
    return rate
end

function _tsh_evaluate(basis, coefficients, slots)
    return ntuple(
        d -> sum(i -> basis[i][d] * _tsh_value(coefficients, slots[i]), eachindex(basis)),
        Val(3),
    )
end

function _tsh_sample_b(cell, p, magnetic, flux)
    radial, _, vertical = _tsh_evaluate(p.poloidal, magnetic, cell.nodes)
    return (radial, flux * cell.toroidal_normalization * p.inverse_radius, vertical)
end

function _tsh_hall_load(st, magnetic, current)
    cfg = st.configuration
    inverse = map(n -> _tsh_short(inv(cfg.elementary_charge * n)), cfg.electron_density)
    return _tsh_hall_load(st, magnetic, current, (k, _) -> inverse[k])
end

function _tsh_hall_load(st, magnetic, current, inverse_charge_density)
    out = zeros(_CompositeQ, length(current))
    free = st.mesh.free
    for (k, cell) in enumerate(st.op.elements)
        slots = (cell.nodes..., cell.edges...)
        for p in cell.points
            j = _tsh_evaluate(p.electric, current, slots)
            b = _tsh_sample_b(cell, p, magnetic, magnetic[free+k])
            hall = _tsh_cross(j, b)
            scale = p.volume * inverse_charge_density(k, p)
            for (local_slot, index) in enumerate(slots)
                iszero(index) && continue
                out[index] += scale * _tsh_dots(p.electric[local_slot], hall)
            end
        end
    end
    return out
end

_tsh_pairing(a, b) = sum(i -> a[i] * b[i], eachindex(a, b))
_tsh_flux(st, b) = sum(view(b, st.mesh.free+1:length(b)))

function _tsh_current_divergence(st, load)
    free = st.mesh.free
    out = zeros(_CompositeQ, free)
    # Testing the edge load against the gradient of a zero-wall P1
    # vertex function gives the signed discrete current divergence.
    for (k, (a, b)) in enumerate(st.op.edges)
        value = load[free+k]
        a <= free && (out[a] += value)
        b <= free && (out[b] -= value)
    end
    return out
end

_tsh_weak_current_divergence(st, load) = maximum(abs, _tsh_current_divergence(st, load))

function _tsh_seed_value(::Type{T}, x, name) where {T}
    stored = _tah_initial_scalar(name, x, T)
    return _exact_rational(x isa Union{Integer,Rational,AbstractFloat} ? x : stored)
end

function _tsh_nodal_drive(mesh::ToroidalSolidGrid{T}, input, name) where {T}
    n = length(mesh._meridian)
    if input isa Real
        return fill(_tsh_seed_value(T, input, name), n)
    end
    return _tsh_seed(T, input, n, name)
end

function _tsh_drives(mesh, op, cfg, angular_velocity, electron_pressure)
    angular_velocity === nothing && electron_pressure === nothing && return cfg, nothing
    omega = _tsh_nodal_drive(mesh, angular_velocity, "solid Hall angular velocity")
    pressure = _tsh_nodal_drive(mesh, electron_pressure, "solid Hall electron pressure")
    all(>=(zero(_CompositeQ)), pressure) ||
        throw(ArgumentError("solid Hall electron pressure must be nonnegative"))
    all(iszero, omega) && all(iszero, pressure) && return cfg, nothing

    # For a toroidal flow u_phi = R Ω, -u × B = -Ω ∇ψ. Both drives
    # have only meridian components. Assemble once in the constrained
    # Whitney test space, retaining the stage dependence on ψ.
    rotation = [Dict{Int,_CompositeQ}() for _ in op.edges]
    load = zeros(_CompositeQ, length(op.edges))
    for (k, cell) in enumerate(op.elements)
        element = mesh._elements[k]
        inverse_charge = inv(cfg.elementary_charge * cfg.electron_density[k])
        for p in cell.points
            # The first three basis vectors have toroidal value λ_i/R.
            speed = sum(i -> omega[element.nodes[i]] * p.electric[i][2], 1:3) / p.inverse_radius
            for (j, edge) in enumerate(cell.edges)
                iszero(edge) && continue
                row = edge - mesh.free
                test = p.electric[3+j]
                for i = 1:3
                    node = element.nodes[i]
                    gradient = element.gradient[i]
                    pairing = -p.volume * (test[1] * gradient[1] + test[3] * gradient[2])
                    load[row] += pairing * pressure[node] * inverse_charge
                    if node <= mesh.free && !iszero(speed)
                        terms = rotation[row]
                        terms[node] = get(terms, node, zero(_CompositeQ)) + pairing * speed
                    end
                end
            end
        end
    end
    rows = map(rotation) do row
        [(i, _tsh_short(row[i])) for i in sort!(collect(keys(row))) if !iszero(row[i])]
    end
    driven = merge(
        cfg,
        (
            angular_velocity = omega,
            electron_pressure = pressure,
            drive = :prescribed_toroidal_rotation_and_pressure_v1,
        ),
    )
    return driven, _TSHDrive(rows, map(_tsh_short, load))
end

_tsh_drive_load!(rhs, ::Nothing, b, current, free) = (zero(_CompositeQ), zero(_CompositeQ))

function _tsh_drive_load!(rhs, drive::_TSHDrive, b, current, free)
    rotation = pressure = zero(_CompositeQ)
    for (i, terms) in enumerate(drive.rotation)
        edge = free + i
        flow = sum(t -> t[2] * b[t[1]], terms; init = zero(_CompositeQ))
        load = drive.pressure[i]
        rhs[edge] += flow + load
        rotation -= current[edge] * flow
        pressure -= current[edge] * load
    end
    return rotation, pressure
end

function _tsh_stage(st::ToroidalSolidHall{T}, b) where {T}
    for value in b
        _tah_round(T, value, "solid Hall magnetic cochain"; preserve_nonzero = true)
    end
    cfg = st.configuration
    hodge = _tsh_magnetic_hodge(st, b)
    ampere = _tsh_ampere(st, hodge)
    iszero(_tsh_weak_current_divergence(st, ampere)) || throw(
        ArgumentError(
            "solid Hall curl-adjoint current is outside the compatible gradient nullspace",
        ),
    )
    current = _tsh_mass_solve(st, ampere, cfg.ampere_atol, "Ampère")
    divergence = _tsh_weak_current_divergence(st, current.action)
    hall = _tsh_hall_load(st, b, current.exact)
    iszero(_tsh_pairing(current.exact, hall)) ||
        throw(ArgumentError("solid Hall cross product does work in its paired quadrature"))
    resistivity = cfg.resistivity
    rhs = map((f, j) -> f + resistivity * j, hall, current.action)
    rotation, pressure = _tsh_drive_load!(rhs, st.drive, b, current.exact, st.mesh.free)
    electric = _tsh_mass_solve(st, rhs, cfg.ohm_atol, "Ohm")
    rate = _tsh_faraday(st, electric.exact)
    iszero(_tsh_flux(st, rate)) ||
        throw(ArgumentError("solid Hall Faraday rate changes net toroidal flux"))
    energy = _tsh_pairing(b, hodge) / 2
    power = _tsh_pairing(hodge, rate)
    heat = resistivity * _tsh_pairing(current.exact, current.action)
    solve_defect =
        _tsh_pairing(current.defect, electric.exact) - _tsh_pairing(current.exact, electric.defect)
    energy >= 0 && heat >= 0 && power + heat == rotation + pressure + solve_defect ||
        throw(ArgumentError("solid Hall discrete Ampère/Ohm work does not close"))
    return _TSHState(
        b,
        current.values,
        electric.values,
        energy,
        current.residual,
        electric.residual,
        divergence,
        rate,
        power,
        heat,
        solve_defect,
        rotation,
        pressure,
    )
end

function _tsh_seed(::Type{T}, input, count, name) where {T}
    input === nothing && return zeros(_CompositeQ, count)
    input isa AbstractVector{<:Real} && length(input) == count ||
        throw(DimensionMismatch("solid Hall $name must match its canonical mesh dimension"))
    Base.require_one_based_indexing(input)
    return [_tsh_seed_value(T, x, name) for x in input]
end

function ToroidalSolidHall(
    mesh::ToroidalSolidGrid{T};
    poloidal_flux = nothing,
    toroidal_flux = nothing,
    electron_density = 1,
    elementary_charge = 1,
    permeability = 1,
    resistivity = 0,
    angular_velocity = nothing,
    electron_pressure = nothing,
    rtol = sqrt(eps(T)),
    ampere_atol = 0,
    ohm_atol = 0,
    maxiter::Integer = 0,
) where {T}
    _mixed_mode(T)
    owned = deepcopy(mesh)
    op = _tsh_operators(owned)
    n, elements = length(op.electric_mass), length(op.elements)
    psi = _tsh_seed(T, poloidal_flux, length(owned._meridian), "poloidal flux")
    all(iszero, view(psi, owned.free+1:length(psi))) ||
        throw(ArgumentError("solid Hall poloidal flux must be zero at the conducting wall"))
    flux = _tsh_seed(T, toroidal_flux, elements, "toroidal flux")
    b = vcat(psi[1:owned.free], flux)
    Q = _exact_rational
    density(x) = Q(_tah_initial_scalar("solid Hall electron density", x, T; positive = true))
    densities = if electron_density isa Real
        fill(density(electron_density), elements)
    else
        electron_density isa AbstractVector{<:Real} && length(electron_density) == elements ||
            throw(DimensionMismatch("solid Hall electron density must match the triangle count"))
        Base.require_one_based_indexing(electron_density)
        map(density, Vector(electron_density))
    end
    relative = Q(_tah_initial_scalar("solid Hall relative tolerance", rtol, T))
    ampere_absolute = Q(_tah_initial_scalar("solid Hall Ampère absolute tolerance", ampere_atol, T))
    ohm_absolute = Q(_tah_initial_scalar("solid Hall Ohm absolute tolerance", ohm_atol, T))
    eta = Q(_tah_initial_scalar("solid Hall resistivity", resistivity, T))
    0 <= relative < 1 &&
        min(ampere_absolute, ohm_absolute) >= 0 &&
        (relative > 0 || min(ampere_absolute, ohm_absolute) > 0) &&
        eta >= 0 || throw(
        ArgumentError(
            "solid Hall requires nonnegative resistivity and two positive residual tolerances",
        ),
    )
    limit =
        iszero(maxiter) ? Base.checked_mul(2, n) :
        _require_positive_intlike("solid Hall mass-solve iteration limit", maxiter)
    cfg = (
        geometry = deepcopy(_tse_geometry_record(owned)),
        electron_density = densities,
        elementary_charge = Q(
            _tah_initial_scalar(
                "solid Hall elementary charge",
                elementary_charge,
                T;
                positive = true,
            ),
        ),
        permeability = Q(
            _tah_initial_scalar("solid Hall permeability", permeability, T; positive = true),
        ),
        resistivity = eta,
        rtol = relative,
        ampere_atol = ampere_absolute,
        ohm_atol = ohm_absolute,
        maxiter = limit,
        boundary = :stationary_pec_zero_tangential_e_v1,
        operator = :axisymmetric_p1_flux_whitney_meridian_hall_rk4_v2,
    )
    configuration, drive = _tsh_drives(owned, op, cfg, angular_velocity, electron_pressure)
    mass = _TSHMassOperator{T}(op.electric_mass, op.mass_scale)
    solver = _ConjugateGradients(T, n)
    z, work = zero(_CompositeQ), _tsh_zero_work(drive)
    state = _TSHState(
        b,
        fill(zero(T), n),
        fill(zero(T), n),
        z,
        z,
        z,
        z,
        zeros(_CompositeQ, length(b)),
        z,
        z,
        z,
        z,
        z,
    )
    st = ToroidalSolidHall(
        owned,
        configuration,
        op,
        drive,
        mass,
        solver,
        state,
        zero(T),
        0,
        zero(T),
        zero(T),
        (zero(T), 0, zero(T), zero(T)),
        nothing,
        z,
        sum(flux),
        work,
        work,
        work,
        Threads.Atomic{Bool}(false),
    )
    return init!(st)
end

function _tsh_operation(f, st::ToroidalSolidHall{T}) where {T}
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("solid Hall state already has an active operation"))
    try
        _mixed_mode(T)
        isequal(_tse_geometry_record(st.mesh), st.configuration.geometry) ||
            throw(ArgumentError("solid Hall mesh geometry changed after operator assembly"))
        return f()
    finally
        Threads.atomic_xchg!(st._busy, false)
    end
end

function init!(st::ToroidalSolidHall{T}) where {T}
    return _tsh_operation(st) do
        state = _tsh_stage(st, copy(st.state.magnetic))
        flux, work = _tsh_flux(st, state.magnetic), _tsh_zero_work(st.drive)
        st.state = state
        st.time, st.step, st.last_dt, st.opening_time = zero(T), 0, zero(T), zero(T)
        st._accepted_clock = (zero(T), 0, zero(T), zero(T))
        st.opening = nothing
        st.initial_energy, st.initial_toroidal_flux = state.energy, flux
        st.prior_work, st.last_work, st.total_work = work, work, work
        st
    end
end

function _tsh_rk4(st, before, h)
    old = before.magnetic
    opening = before
    b = _tsh_stage(st, map((x, k) -> x + h * k / 2, old, opening.rate))
    c = _tsh_stage(st, map((x, k) -> x + h * k / 2, old, b.rate))
    d = _tsh_stage(st, map((x, k) -> x + h * k, old, c.rate))
    advance(k1, k2, k3, k4) = h * (k1 + 2k2 + 2k3 + k4) / 6
    magnetic =
        map((x, a, b, c, d) -> x + advance(a, b, c, d), old, opening.rate, b.rate, c.rate, d.rate)
    state = _tsh_stage(st, magnetic)
    weighted(key) = advance(
        getproperty(opening, key),
        getproperty(b, key),
        getproperty(c, key),
        getproperty(d, key),
    )
    change = state.energy - before.energy
    terms = (weighted(:heat), weighted(:solve_defect), change - weighted(:power))
    work = if st.drive === nothing
        _TSHWork(terms)
    else
        _TSHDrivenWork((terms..., weighted(:rotation_power), weighted(:pressure_power)))
    end
    _tsh_flux(st, old) == _tsh_flux(st, state.magnetic) &&
        work.ohmic_heat >= 0 &&
        _tsh_balanced(change, work) ||
        throw(ArgumentError("solid Hall step does not close its toroidal flux or energy ledger"))
    return state, work
end

function _tsh_boundary(st)
    state, total = st.state, st.total_work
    isequal((st.time, st.step, st.last_dt, st.opening_time), st._accepted_clock) ||
        throw(ArgumentError("solid toroidal clock changed since publication"))
    all(w -> _tsh_valid_work(st, w), (st.prior_work, st.last_work, total)) &&
        _tsh_add_work(st.prior_work, st.last_work) == total &&
        (st.step > 1 || st.prior_work == _tsh_zero_work(st.drive)) &&
        (st.step > 0 || st.last_work == _tsh_zero_work(st.drive)) ||
        throw(ArgumentError("solid Hall invalid work receipt"))
    _tsh_flux(st, state.magnetic) == st.initial_toroidal_flux &&
        _tsh_balanced(state.energy - st.initial_energy, total) ||
        throw(ArgumentError("solid Hall accepted flux or energy differs from its history"))
    return nothing
end

function step!(st::ToroidalSolidHall{T}, dt::Real) where {T}
    return _tsh_operation(st) do
        _tsh_boundary(st)
        dt >= 0 || throw(ArgumentError("solid Hall timestep must be nonnegative"))
        h = _tah_initial_scalar("solid Hall timestep", dt, T)
        iszero(h) && return st
        time, step = _validated_step_clock(st.time, st.step, h)
        old = st.state
        state, work = _tsh_rk4(st, old, _exact_rational(h))
        prior = st.total_work
        total = _tsh_add_work(prior, work)
        _tsh_balanced(state.energy - st.initial_energy, total) ||
            throw(ArgumentError("solid Hall cumulative energy does not close"))
        st.opening, st.opening_time = old.magnetic, st.time
        st.state, st.time, st.step, st.last_dt = state, time, step, h
        st._accepted_clock = (time, step, h, st.opening_time)
        st.prior_work, st.last_work, st.total_work = prior, work, total
        st
    end
end

function toroidal_solid_hall_fields(st::ToroidalSolidHall)
    return _tsh_operation(st) do
        _tsh_boundary(st)
        state, free = st.state, st.mesh.free
        b, j, e = state.magnetic,
        map(_exact_rational, state.current),
        map(_exact_rational, state.electric)
        psi = vcat(b[1:free], zeros(_CompositeQ, st.mesh.poloidal_cells))
        tau = _exact_rational(eltype(state.electric)(2pi))
        samples = map(eachindex(st.op.elements)) do k
            cell = st.op.elements[k]
            slots = (cell.nodes..., cell.edges...)
            map(cell.points) do p
                (
                    chart = p.chart,
                    volume = p.volume,
                    B = _tsh_sample_b(cell, p, b, b[free+k]),
                    J = _tsh_evaluate(p.electric, j, slots),
                    E = _tsh_evaluate(p.electric, e, slots),
                )
            end
        end
        return (
            poloidal_flux = psi,
            toroidal_flux = b[free+1:end],
            toroidal_flux_weights = [inv(cell.toroidal_normalization) for cell in st.op.elements],
            edges = copy(st.op.edges),
            poloidal_edge_flux = [tau * (psi[a] - psi[b]) for (a, b) in st.op.edges],
            electric = copy(state.electric),
            current = copy(state.current),
            samples = samples,
        )
    end
end

function toroidal_solid_diagnostics(st::ToroidalSolidHall)
    return _tsh_operation(st) do
        _tsh_boundary(st)
        state, total = st.state, st.total_work
        return (
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            magnetic_energy = state.energy,
            toroidal_flux = st.initial_toroidal_flux,
            ampere_residual = state.ampere_residual,
            ohm_residual = state.ohm_residual,
            weak_current_divergence = state.current_divergence,
            rotation_power = state.rotation_power,
            pressure_power = state.pressure_power,
            last_work = st.last_work,
            cumulative_work = total,
        )
    end
end
