# A grounded, axisymmetric Vlasov equilibrium has f_s proportional to
# exp(-(H_s - Ω_s L_z)/T_s). The centrifugal term survives after the
# translation of the toroidal component of the Maxwellian.
function _tsr_species(::Type{T}, row) where {T}
    names = (:q, :m, :temperature, :reference_density, :angular_velocity)
    row isa NamedTuple && length(row) == length(names) && all(k -> haskey(row, k), names) || throw(
        ArgumentError(
            "solid equilibrium requires q, m, temperature, reference_density and angular_velocity",
        ),
    )
    q = _tah_initial_scalar("solid equilibrium charge", row.q, T)
    m = _tah_initial_scalar("solid equilibrium mass", row.m, T; positive = true)
    temp = _tah_initial_scalar("solid equilibrium temperature", row.temperature, T; positive = true)
    density = _tah_initial_scalar(
        "solid equilibrium reference density",
        row.reference_density,
        T;
        positive = true,
    )
    omega = _tah_initial_scalar("solid equilibrium angular velocity", row.angular_velocity, T)
    Q = _exact_rational
    speed = _sqrt_from_exact(T, 3 * Q(temp) / Q(m))
    isfinite(speed) && speed > 0 ||
        throw(ArgumentError("solid equilibrium thermal speed is outside the represented range"))
    return (;
        q,
        m,
        temp,
        density = Q(density),
        omega = Q(omega),
        speed = Q(speed),
        centrifugal = Q(m) * Q(omega)^2 / (2 * Q(temp)),
        response = Q(q) / Q(temp),
    )
end

function _tsr_points(mesh::ToroidalSolidGrid{T}) where {T}
    Q = _exact_rational
    return map(mesh._elements) do e
        # The centroid for 2πR dR dZ integrates the linear P1 shape
        # functions exactly before materializing its two coordinates.
        point = ntuple(Val(2)) do d
            moment = sum(i -> e.lump[i] * mesh._meridian[e.nodes[i]][d], 1:3)
            _tah_round(T, moment / e.volume, "solid equilibrium quadrature point")
        end
        shape = _tsm_barycentric(mesh, e, map(Q, point))
        all(>(0), shape) ||
            throw(ArgumentError("solid equilibrium quadrature point left its element"))
        radius = Q(mesh.R0) + Q(point[1])
        (; point, shape, radius, nodes = e.nodes, volume = e.volume)
    end
end

# At each spatial point, the 27 tensor Gauss–Hermite weights have just
# four distinct numerators, 4^k for k zero speed offsets. Sum their actual
# materialized values so the residual also applies to the returned markers.
function _tsr_weights(::Type{T}, site, law, radius0, potential, turns) where {T}
    exponent = law.centrifugal * (site.radius^2 - radius0^2) - law.response * potential
    abs(exponent) <= _TAH_FAST_EXPONENT_LIMIT || return nothing
    unit = law.density * site.volume * _tah_load_exponential(exponent) / (216 * BigInt(turns))
    weights = ntuple(k -> _from_exact(T, unit * 4^(k - 1)), 4)
    all(x -> isfinite(x) && x > 0, weights) || return nothing
    return weights
end

function _tsr_evaluate(mesh::ToroidalSolidGrid{T}, sites, laws, turns, epsilon, potential) where {T}
    Q = _exact_rational
    values = map(Q, potential)
    charge = zeros(_CompositeQ, length(values))
    reaction = zeros(_CompositeQ, length(sites))
    weights = Matrix{NTuple{4,T}}(undef, length(sites), length(laws))
    R0 = Q(mesh.R0)
    for (j, site) in enumerate(sites)
        phi = sum(i -> site.shape[i] * values[site.nodes[i]], 1:3)
        load = zero(_CompositeQ)
        for (s, law) in enumerate(laws)
            w = _tsr_weights(T, site, law, R0, phi, turns)
            w === nothing && return nothing
            weights[j, s] = w
            # Multiplicities are the coefficients of (2+x)^3.
            number = turns * (8Q(w[1]) + 12Q(w[2]) + 6Q(w[3]) + Q(w[4]))
            amount = Q(law.q) * number
            load += amount
            reaction[j] += law.response * amount
        end
        for i = 1:3
            charge[site.nodes[i]] += load * site.shape[i]
        end
    end
    action = _tsm_stiffness!(zeros(_CompositeQ, mesh.free), mesh, values)
    residual = [charge[i] - epsilon * action[i] for i = 1:mesh.free]
    return (; potential, charge, weights, reaction, residual, merit = sum(abs2, residual))
end

# The smooth Jacobian is εK + Σ_j χ_j S_j S_jᵀ, positive definite on
# free nodes. Re-evaluate the rounded load for every line search trial.
struct _TSRJacobian{T,S}
    mesh::ToroidalSolidGrid{T}
    sites::S
    reaction::Vector{_CompositeQ}
    epsilon::_CompositeQ
    scale::_CompositeQ
    values::Vector{_CompositeQ}
    action::Vector{_CompositeQ}
end

Base.eltype(::_TSRJacobian{T}) where {T} = T
Base.size(A::_TSRJacobian) = (A.mesh.free, A.mesh.free)
Base.size(A::_TSRJacobian, dim::Integer) = dim <= 2 ? A.mesh.free : 1

function LinearAlgebra.mul!(out::Vector{T}, A::_TSRJacobian{T}, x::Vector{T}) where {T}
    for i in eachindex(x)
        A.values[i] = _exact_rational(x[i])
    end
    _tsm_stiffness!(A.action, A.mesh, A.values)
    for i in eachindex(A.action)
        A.action[i] *= A.epsilon
    end
    for (site, response) in zip(A.sites, A.reaction)
        value = response * sum(i -> site.shape[i] * A.values[site.nodes[i]], 1:3)
        for i = 1:3
            node = site.nodes[i]
            node <= A.mesh.free && (A.action[node] += site.shape[i] * value)
        end
    end
    for i in eachindex(out)
        out[i] = _tah_round(T, A.action[i] / A.scale, "solid equilibrium Jacobian action")
    end
    return out
end

function _tsr_direction(mesh::ToroidalSolidGrid{T}, sites, state, epsilon) where {T}
    n = mesh.free
    row = zeros(_CompositeQ, n)
    for (site, reaction) in zip(sites, state.reaction), i = 1:3
        node = site.nodes[i]
        node <= n && (row[node] += reaction * site.shape[i])
    end
    scale = epsilon * mesh._operator_scale + maximum(row)
    norm = maximum(abs, state.residual)
    rhs = [_tah_round(T, v / norm, "solid equilibrium scaled load") for v in state.residual]
    A = _TSRJacobian(
        mesh,
        sites,
        state.reaction,
        epsilon,
        scale,
        zeros(_CompositeQ, length(mesh._meridian)),
        row,
    )
    solver = Krylov.CgWorkspace(n, n, Vector{T})
    Krylov.cg!(
        solver,
        A,
        rhs;
        rtol = sqrt(eps(T)),
        atol = zero(T),
        itmax = Base.checked_mul(2, n),
        history = false,
    )
    solver.stats.solved && !solver.stats.indefinite && !solver.stats.inconsistent ||
        throw(ArgumentError("solid equilibrium Newton correction failed: $(solver.stats.status)"))
    return [_exact_rational(v) * norm / scale for v in Krylov.solution(solver)]
end

function _tsr_newton(
    mesh::ToroidalSolidGrid{T},
    sites,
    laws,
    turns,
    epsilon,
    relative,
    absolute,
    limit,
) where {T}
    potential = zeros(T, length(mesh._meridian))
    state = _tsr_evaluate(mesh, sites, laws, turns, epsilon, potential)
    state === nothing &&
        throw(ArgumentError("solid equilibrium opening weights are outside the represented range"))
    for iteration = 0:limit
        tolerance = absolute + relative * maximum(abs, view(state.charge, 1:mesh.free))
        maximum(abs, state.residual) <= tolerance && return state, iteration, tolerance
        iteration < limit || break
        direction = _tsr_direction(mesh, sites, state, epsilon)
        origin = map(_exact_rational, state.potential)
        damping = one(_CompositeQ)
        trial = similar(potential)
        fill!(trial, zero(T))
        while true
            for i = 1:mesh.free
                trial[i] = _from_exact(T, origin[i] + damping * direction[i])
            end
            trial == state.potential && throw(
                ArgumentError("solid equilibrium stalled at the represented potential precision"),
            )
            if all(isfinite, trial)
                candidate = _tsr_evaluate(mesh, sites, laws, turns, epsilon, trial)
                if candidate !== nothing && candidate.merit < state.merit
                    state = candidate
                    break
                end
            end
            damping /= 2
        end
    end
    throw(ArgumentError("solid equilibrium did not satisfy the free Poisson rows within maxiter"))
end

function _tsr_load(mesh::ToroidalSolidGrid{T}, sites, laws, turns, weights) where {T}
    markers = _particle_length(big(27) * length(sites) * turns)
    Q = _exact_rational
    populations = [ParticleSet{3,T}(markers; q = a.q, m = a.m) for a in laws]
    for k = 1:turns
        midpoint = (2BigInt(k) - 1) // (2BigInt(turns))
        turn = _tah_round(T, midpoint, "solid equilibrium toroidal turn")
        BigInt(k - 1) // turns < Q(turn) < BigInt(k) // turns ||
            throw(ArgumentError("solid equilibrium toroidal sample left its sector"))
        sine, cosine = _exact_unit_circle(_tah_trig(turn)...)
        for (s, law) in enumerate(laws), (j, site) in enumerate(sites)
            ps = populations[s]
            offset = 27 * ((k - 1) * length(sites) + j - 1)
            drift = law.omega * site.radius
            for b = 1:3, a = 1:3
                radial = (a - 2) * law.speed
                azimuthal = drift + (b - 2) * law.speed
                plane = (radial * cosine - azimuthal * sine, radial * sine + azimuthal * cosine)
                stored = map(plane) do u
                    _tah_round(T, u, "solid equilibrium Cartesian velocity"; preserve_nonzero = true)
                end
                # Keep disjoint rounding balls around adjacent Hermite nodes.
                4 * sum(d -> (Q(stored[d]) - plane[d])^2, 1:2) < law.speed^2 || throw(
                    ArgumentError(
                        "solid equilibrium thermal offsets are unresolved in the rotating frame",
                    ),
                )
                for c = 1:3
                    row = offset + a + 3 * (b - 1) + 9 * (c - 1)
                    ps.x[1][row], ps.x[2][row] = site.point
                    ps.x[3][row] = turn
                    ps.weight[row] = weights[j, s][1+count(==(2), (a, b, c))]
                    ps.v[1][row], ps.v[2][row] = stored
                    ps.v[3][row] = (c - 2) * T(law.speed)
                end
            end
        end
    end
    return populations
end

"""
    toroidal_solid_rotating_equilibrium(mesh, laws; toroidal_samples=1,
        permittivity=1, rtol=sqrt(eps(T)), atol=0, maxiter=32)

Construct a finite-temperature electrostatic equilibrium on a grounded
solid torus. Each law supplies `q`, `m`, `temperature` (energy units),
`reference_density` at (R0, zero potential), and `angular_velocity`.
The latter can differ per population. The nonrelativistic distribution
depends on the energy and axial angular momentum in the static field.

A damped Newton solve couples the P1 potential to the centrifugal and
electrostatic Boltzmann factors. Each triangle and toroidal sector supplies
27 Gauss–Hermite velocity markers per population. Return fresh `species`,
`potential`, `charge`, the original Poisson `field` receipt and `iterations`.
The residual is checked against the deposited, rounded marker inventory.
Use stationary specular walls for the corresponding dynamic problem.
"""
function toroidal_solid_rotating_equilibrium(
    mesh::ToroidalSolidGrid{T},
    laws;
    toroidal_samples = 1,
    permittivity = 1,
    rtol = sqrt(eps(T)),
    atol = 0,
    maxiter = 32,
) where {T}
    _mixed_mode(T)
    laws isa Union{Tuple,AbstractVector} && !isempty(laws) ||
        throw(ArgumentError("solid equilibrium requires ordered population laws"))
    inputs = [_tsr_species(T, law) for law in laws]
    turns = _require_positive_intlike("solid equilibrium toroidal samples", toroidal_samples)
    _particle_length(big(27) * length(mesh._elements) * turns)
    limit = _require_positive_intlike("solid equilibrium Newton iterations", maxiter)
    Q = _exact_rational
    epsilon =
        Q(_tah_initial_scalar("solid equilibrium permittivity", permittivity, T; positive = true))
    relative = Q(_tah_initial_scalar("solid equilibrium rtol", rtol, T))
    absolute = Q(_tah_initial_scalar("solid equilibrium atol", atol, T))
    0 <= relative < 1 && absolute >= 0 && (relative > 0 || absolute > 0) ||
        throw(ArgumentError("solid equilibrium requires a positive residual tolerance"))
    sites = _tsr_points(mesh)
    state, iterations, tolerance =
        _tsr_newton(mesh, sites, inputs, turns, epsilon, relative, absolute, limit)
    species = _tsr_load(mesh, sites, inputs, turns, state.weights)
    charge = toroidal_solid_charge(mesh, species)
    charge == state.charge ||
        throw(ArgumentError("solid equilibrium load differs from its actual particle deposition"))
    field = _tsm_poisson_receipt(mesh, state.potential, charge, epsilon, zero(T), tolerance)
    return (; species, potential = state.potential, charge, field, iterations)
end
