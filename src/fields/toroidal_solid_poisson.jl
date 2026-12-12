function _tsm_stiffness!(out, mesh, values)
    z = zero(_CompositeQ)
    fill!(out, z)
    for element in mesh._elements
        local_values = map(i -> i <= length(values) ? values[i] : z, element.nodes)
        gradient = ntuple(Val(2)) do d
            sum(i -> local_values[i] * element.gradient[i][d], 1:3)
        end
        for i = 1:3
            node = element.nodes[i]
            if node <= length(out)
                out[node] += element.volume * _tsm_dot(element.gradient[i], gradient)
            end
        end
    end
    return out
end

struct _TSMPoissonOperator{T}
    mesh::ToroidalSolidGrid{T}
    values::Vector{_CompositeQ}
    action::Vector{_CompositeQ}
end

Base.eltype(::_TSMPoissonOperator{T}) where {T} = T
Base.size(A::_TSMPoissonOperator) = (A.mesh.free, A.mesh.free)
Base.size(A::_TSMPoissonOperator, dim::Integer) = dim <= 2 ? A.mesh.free : 1

function LinearAlgebra.mul!(out::Vector{T}, A::_TSMPoissonOperator{T}, x::Vector{T}) where {T}
    for i in eachindex(x)
        A.values[i] = _exact_rational(x[i])
    end
    _tsm_stiffness!(A.action, A.mesh, A.values)
    scale = A.mesh._operator_scale
    for i in eachindex(out)
        out[i] = _tah_round(T, A.action[i] / scale, "solid toroidal scaled stiffness action")
    end
    return out
end

function _tsm_poisson_trial(
    mesh::ToroidalSolidGrid{T},
    charge,
    epsilon,
    wall,
    tolerance,
    maxiter,
) where {T}
    Q = _exact_rational
    n = mesh.free
    trial = fill(wall, length(charge))
    charge_norm = maximum(abs, view(charge, 1:n))
    charge_norm <= tolerance && return trial

    operator_scale = epsilon * mesh._operator_scale
    magnitude = charge_norm / operator_scale
    power = ndigits(numerator(magnitude); base = 2) - ndigits(denominator(magnitude); base = 2)
    potential_scale = _exact_binary_scale(one(_CompositeQ), power)
    rhs_scale = operator_scale * potential_scale
    rhs = [_tah_round(T, charge[i] / rhs_scale, "solid toroidal scaled charge") for i = 1:n]
    goal = min(tolerance, 8Q(eps(T)) * charge_norm) / (4rhs_scale)
    atol = _tah_round(T, goal, "solid toroidal scaled residual target")
    Q(atol) > goal && (atol = prevfloat(atol))
    operator = _TSMPoissonOperator(mesh, zeros(_CompositeQ, n), zeros(_CompositeQ, n))
    solver = Krylov.CgWorkspace(n, n, Vector{T})
    Krylov.cg!(solver, operator, rhs; rtol = zero(T), atol, itmax = maxiter, history = false)
    !solver.stats.inconsistent && !solver.stats.indefinite ||
        throw(ArgumentError("solid toroidal Poisson solve failed: $(solver.stats.status)"))
    relative = Krylov.solution(solver)
    all(isfinite, relative) || throw(ArgumentError("solid toroidal Poisson candidate is nonfinite"))
    offset = Q(wall)
    for i = 1:n
        trial[i] =
            _tah_round(T, offset + potential_scale * Q(relative[i]), "solid toroidal potential")
    end
    return trial
end

"""
    toroidal_solid_poisson!(potential, mesh, integrated_charge;
        permittivity=1, wall_potential=0, rtol=sqrt(eps(T)), atol=0, maxiter=0)

Solve the axisymmetric P1 electrostatic problem with an equipotential
polygonal wall. The source is integrated nodal charge in the solid torus,
including any load on constrained wall nodes. Return exact represented
free residual, signed wall reaction, electrostatic energy, and charge and
energy pairing defects. Publish the potential only after validating the
original free rows and boundary values at the destination precision.
"""
function toroidal_solid_poisson!(
    potential::Vector{T},
    mesh::ToroidalSolidGrid{T},
    integrated_charge::AbstractVector{<:Real};
    permittivity = 1,
    wall_potential = 0,
    rtol = sqrt(eps(T)),
    atol = 0,
    maxiter::Integer = 0,
) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(integrated_charge)
    length(potential) == length(integrated_charge) == length(mesh._meridian) ||
        throw(DimensionMismatch("solid toroidal Poisson fields must match the vertex count"))
    _particle_arrays_mightalias(potential, integrated_charge) &&
        throw(ArgumentError("solid toroidal charge and potential storage must be independent"))
    all(isfinite, integrated_charge) ||
        throw(ArgumentError("solid toroidal integrated charge must be finite"))
    Q = _exact_rational
    charge = _CompositeQ[Q(q) for q in integrated_charge]
    epsilon =
        Q(_tah_initial_scalar("solid toroidal permittivity", permittivity, T; positive = true))
    wall = _tah_initial_scalar("solid toroidal wall potential", wall_potential, T)
    relative = Q(_tah_initial_scalar("solid toroidal relative tolerance", rtol, T))
    absolute = Q(_tah_initial_scalar("solid toroidal absolute tolerance", atol, T))
    0 <= relative < 1 && absolute >= 0 && (relative > 0 || absolute > 0) ||
        throw(ArgumentError("solid toroidal Poisson requires a positive residual tolerance"))
    iterations =
        iszero(maxiter) ? Base.checked_mul(2, mesh.free) :
        _require_positive_intlike("solid toroidal iterations", maxiter)
    tolerance = absolute + relative * maximum(abs, view(charge, 1:mesh.free))
    trial = _tsm_poisson_trial(mesh, charge, epsilon, wall, tolerance, iterations)
    result = _tsm_poisson_receipt(mesh, trial, charge, epsilon, wall, tolerance)
    copyto!(potential, trial)
    return result
end

function _tsm_poisson_receipt(mesh, trial, charge, epsilon, wall, tolerance)
    Q = _exact_rational
    free, boundary = 1:mesh.free, (mesh.free+1):length(trial)
    all(i -> isequal(trial[i], wall), boundary) ||
        throw(ArgumentError("solid toroidal Poisson wall potential changed"))

    offset = Q(wall)
    values = _CompositeQ[Q(value) - offset for value in trial]
    action = _tsm_stiffness!(zeros(_CompositeQ, length(trial)), mesh, values)
    residual = maximum(i -> abs(charge[i] - epsilon * action[i]), free)
    residual <= tolerance ||
        throw(ArgumentError("solid toroidal Poisson failed the original free-row residual gate"))
    wall_reaction = _CompositeQ[epsilon * action[i] - charge[i] for i in boundary]
    total_charge = sum(charge)
    energy = epsilon * sum(i -> values[i] * action[i], free) / 2
    pairing = sum(i -> values[i] * charge[i], free) / 2
    return (
        residual = residual,
        tolerance = tolerance,
        wall_reaction = wall_reaction,
        total_charge = total_charge,
        charge_balance_defect = total_charge + sum(wall_reaction),
        energy = energy,
        source_pairing_defect = energy - pairing,
    )
end
