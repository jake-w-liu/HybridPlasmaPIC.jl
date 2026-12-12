const _SlabEMQ = Rational{BigInt}

struct _SlabEMRingRow
    nodes::Vector{Int}
    weights::Vector{_SlabEMQ}
    gradients::Vector{NTuple{3,_SlabEMQ}}

    function _SlabEMRingRow(
        nodes::Vector{Int},
        weights::Vector{_SlabEMQ},
        gradients::Vector{NTuple{3,_SlabEMQ}},
    )
        return new(nodes, weights, gradients)
    end
end

const _SlabEMReport = @NamedTuple{
    residual::_SlabEMQ,
    tolerance::_SlabEMQ,
    gauge::_SlabEMQ,
    gauge_tolerance::_SlabEMQ,
    excluded_current::_SlabEMQ,
    magnetic_energy::_SlabEMQ,
    current_pairing_defect::_SlabEMQ,
}

const _SlabEMEnergy = @NamedTuple{initial::_SlabEMQ, before::_SlabEMQ, after::_SlabEMQ}

struct _SlabGyroEM{T}
    permeability::T
    atol::T
    zero_larmor::Bool
    dx::NTuple{3,_SlabEMQ}
    stiffness::NTuple{2,_SlabEMQ}
    operator_scale::_SlabEMQ
    minimum_eigenvalue::_SlabEMQ
    cell_volume::_SlabEMQ
    apar::Array{T,3}
    trial_apar::Array{T,3}
    canonical::Vector{Vector{T}}
    mechanical::Vector{Vector{T}}
    mechanical_exact::Vector{Vector{_SlabEMQ}}
    rows::Vector{Vector{_SlabEMRingRow}}
    accumulator::Dict{Int,NTuple{4,_SlabEMQ}}
    projected::Array{_SlabEMQ,3}
    action::Array{_SlabEMQ,3}
    current::Array{_SlabEMQ,3}
    rhs::Vector{T}
    solver::Krylov.CgWorkspace{T,T,Vector{T}}
    report::Base.RefValue{Union{Nothing,_SlabEMReport}}
    energy::Base.RefValue{Union{Nothing,_SlabEMEnergy}}
    free::Union{Nothing,_SlabFreeEnergy{T}}

    function _SlabGyroEM(
        permeability::T,
        atol::T,
        zero_larmor::Bool,
        dx::NTuple{3,_SlabEMQ},
        stiffness::NTuple{2,_SlabEMQ},
        operator_scale::_SlabEMQ,
        minimum_eigenvalue::_SlabEMQ,
        cell_volume::_SlabEMQ,
        apar::Array{T,3},
        trial_apar::Array{T,3},
        canonical::Vector{Vector{T}},
        mechanical::Vector{Vector{T}},
        mechanical_exact::Vector{Vector{_SlabEMQ}},
        rows::Vector{Vector{_SlabEMRingRow}},
        accumulator::Dict{Int,NTuple{4,_SlabEMQ}},
        projected::Array{_SlabEMQ,3},
        action::Array{_SlabEMQ,3},
        current::Array{_SlabEMQ,3},
        rhs::Vector{T},
        solver::Krylov.CgWorkspace{T,T,Vector{T}},
        report::Base.RefValue{Union{Nothing,_SlabEMReport}},
        energy::Base.RefValue{Union{Nothing,_SlabEMEnergy}},
        free::Union{Nothing,_SlabFreeEnergy{T}},
    ) where {T}
        return new{T}(
            permeability,
            atol,
            zero_larmor,
            dx,
            stiffness,
            operator_scale,
            minimum_eigenvalue,
            cell_volume,
            apar,
            trial_apar,
            canonical,
            mechanical,
            mechanical_exact,
            rows,
            accumulator,
            projected,
            action,
            current,
            rhs,
            solver,
            report,
            energy,
            free,
        )
    end
end

function _sg_em_setup(
    g::FourierGrid{3,T},
    owners::Vector{GyrocentreSet{T}},
    permeability::Union{Nothing,Real},
    atol::Real,
    rtol::T,
    zero_larmor::Bool,
    free::Union{Nothing,_SlabFreeEnergy{T}},
) where {T<:Union{Float32,Float64}}
    isfinite(atol) && _stored_nonnegative(atol) ||
        throw(ArgumentError("Ampère absolute tolerance must be finite and nonnegative"))
    if permeability === nothing
        _particle_stored_zero(atol) ||
            throw(ArgumentError("Ampère absolute tolerance requires the electromagnetic slab"))
        return nothing
    end
    isfinite(permeability) && _stored_positive(permeability) ||
        throw(ArgumentError("electromagnetic slab permeability must be finite and positive"))
    mu = _require_finite_positive_real("slab permeability", permeability, T)::T
    tolerance = _require_finite_nonnegative_real("slab Ampère absolute tolerance", atol, T)::T
    (_particle_stored_zero(atol) || _stored_positive(tolerance)) &&
        (!iszero(rtol) || !iszero(tolerance)) || throw(
        ArgumentError("electromagnetic slab requires a positive represented Ampère tolerance"),
    )
    Q = _exact_rational
    dx = map((length, count) -> Q(length) / count, g.L, g.n)
    stiffness = ntuple(d -> inv(Q(mu) * dx[d]^2), 2)
    volume = prod(dx)
    skin_upper = sum(
        p -> Q(p.q)^2 * _exact_float_sum(p.weight) / Q(p.m) / volume,
        owners;
        init = zero(_SlabEMQ),
    )
    # Each nonnegative ring row has unit 1-norm, hence its squared
    # 2-norm is at most one. This bounds the sum of skin outer products.
    scale = 4 * sum(stiffness) + skin_upper
    # The first nonzero compatible edge mode in either perpendicular
    # direction has 4 sin(π/n)^2 ≥ 16/n².
    lower = 16 * minimum(d -> stiffness[d] / g.n[d]^2, 1:2)
    count = length(g.cbuf)
    solver = Krylov.CgWorkspace(count, count, Vector{T})::Krylov.CgWorkspace{T,T,Vector{T}}
    return _SlabGyroEM(
        mu,
        tolerance,
        zero_larmor,
        dx,
        stiffness,
        scale,
        lower,
        volume,
        zeros(T, g.n),
        zeros(T, g.n),
        Vector{T}[zeros(T, nparticles(p)) for p in owners],
        Vector{T}[zeros(T, nparticles(p)) for p in owners],
        Vector{_SlabEMQ}[zeros(_SlabEMQ, nparticles(p)) for p in owners],
        Vector{_SlabEMRingRow}[
            [_SlabEMRingRow(Int[], _SlabEMQ[], NTuple{3,_SlabEMQ}[]) for _ in p.weight] for
            p in owners
        ],
        Dict{Int,NTuple{4,_SlabEMQ}}(),
        zeros(_SlabEMQ, g.n),
        zeros(_SlabEMQ, g.n),
        zeros(_SlabEMQ, g.n),
        zeros(T, count),
        solver,
        Ref{Union{Nothing,_SlabEMReport}}(nothing),
        Ref{Union{Nothing,_SlabEMEnergy}}(nothing),
        free,
    )
end

_sg_em_arrays(::Nothing) = ()
function _sg_em_arrays(em::_SlabGyroEM)
    solver = em.solver
    arrays = Any[
        em.apar,
        em.trial_apar,
        em.projected,
        em.action,
        em.current,
        em.rhs,
        em.canonical,
        em.mechanical,
        em.mechanical_exact,
        em.rows,
        em.canonical...,
        em.mechanical...,
        em.mechanical_exact...,
        em.rows...,
        solver.Δx,
        solver.x,
        solver.r,
        solver.npc_dir,
        solver.p,
        solver.Ap,
        solver.z,
        solver.stats.residuals,
        solver.stats.Aresiduals,
        solver.stats.qvals,
        solver.stats.Acond,
    ]
    if em.free !== nothing
        free = em.free
        push!(
            arrays,
            free.parallel_cuts,
            free.moment_cuts,
            free.parallel_probability,
            free.moment_probability,
        )
        history = free.history[]
        if history !== nothing && history.opening !== nothing
            opening = history.opening
            push!(arrays, opening.X, opening.canonical, opening.mu, opening.phi, opening.apar)
            append!(arrays, opening.canonical)
            append!(arrays, opening.mu)
            for position in opening.X
                append!(arrays, position)
            end
        end
    end
    return arrays
end

function _sg_em_geometry(em, st)
    pair = st.pair
    if pair !== nothing
        valid = em.zero_larmor ? pair.opening isa _SlabEMPairInputs : _sg_parallel_em_pairs(pair)
        valid || throw(ArgumentError("electromagnetic pair workspace and ring policy differ"))
    end
    n = length(st.phi)
    solver = em.solver
    all(a -> size(a) == st.g.n, (em.apar, em.trial_apar, em.projected, em.action, em.current)) &&
        solver.m == solver.n == n &&
        all(a -> length(a) == n, (em.rhs, solver.x, solver.r, solver.p, solver.Ap)) &&
        all(isempty, (solver.Δx, solver.npc_dir, solver.z)) &&
        !solver.warm_start ||
        throw(DimensionMismatch("gyrokinetic electromagnetic field/work geometry changed"))
    all(
        c -> length(c) == length(st._counts),
        (em.canonical, em.mechanical, em.mechanical_exact, em.rows),
    ) && all(
        k ->
            length(em.canonical[k]) ==
            length(em.mechanical[k]) ==
            length(em.mechanical_exact[k]) ==
            length(em.rows[k]) ==
            st._counts[k],
        eachindex(st._counts),
    ) || throw(DimensionMismatch("gyrokinetic electromagnetic marker workspace changed"))
    return nothing
end

function _sg_em_boundary(em)
    all(isfinite, em.apar) &&
        all(values -> all(isfinite, values), em.canonical) &&
        em.report[] isa _SlabEMReport &&
        em.energy[] isa _SlabEMEnergy || throw(
        ArgumentError(
            "gyrokinetic electromagnetic boundary requires finite fields and canonical phase",
        ),
    )
    em.free === nothing ||
        em.free.history[] !== nothing ||
        throw(ArgumentError("gyrokinetic electromagnetic free-energy boundary lacks its history"))
    return nothing
end

function _sg_em_axis(x, L, dx, n)
    coordinate = mod(_exact_rational(x), _exact_rational(L)) / dx
    start, values = _stencil1d(TSC(), coordinate)
    pair = _tsc_derivative_pair(coordinate, start)
    derivative = (pair.left / dx, -(pair.left + pair.right) / dx, pair.right / dx)
    return (nodes = ntuple(i -> _wrapped_cell(start + i - 1, n), 3), values, derivative)
end

function _sg_em_ring_row!(row, accumulation, st, ring)
    g, em = st.g, st.electromagnetic
    empty!(accumulation)
    empty!(row.nodes)
    linear = LinearIndices(g.n)
    zero_terms = ntuple(_ -> zero(_SlabEMQ), 4)
    # Every phase contributes the same point and derivatives for zero radius.
    phases = iszero(ring[2]) ? (first(st._phases),) : st._phases
    for phase in phases
        point = _sg_ring_point(ring, phase)
        x, y, z = map(_sg_em_axis, point, g.L, em.dx, g.n)
        for k = 1:3, j = 1:3, i = 1:3
            xi, yj, zk = x.values[i], y.values[j], z.values[k]
            value = xi * yj * zk
            iszero(value) && continue
            node = linear[x.nodes[i], y.nodes[j], z.nodes[k]]
            if !haskey(accumulation, node)
                push!(row.nodes, node)
            end
            contribution = (
                value,
                x.derivative[i] * yj * zk,
                xi * y.derivative[j] * zk,
                xi * yj * z.derivative[k],
            )
            accumulation[node] = map(+, get(accumulation, node, zero_terms), contribution)
        end
    end
    resize!(row.weights, length(row.nodes))
    resize!(row.gradients, length(row.nodes))
    count = length(phases)
    for (i, node) in enumerate(row.nodes)
        weight, gx, gy, gz = accumulation[node]
        row.weights[i] = weight / count
        row.gradients[i] = (gx / count, gy / count, gz / count)
    end
    return row
end

function _sg_em_deposit_charge!(st, stage, radii)
    em = st.electromagnetic
    exact, rho = st.work.rho_exact, st.work.rho
    Q = _exact_rational
    fill!(exact, zero(_SlabEMQ))
    for (k, population) in enumerate(st.owners)
        charge_density = Q(population.q) / em.cell_volume
        for p in eachindex(population.weight)
            ring = _sg_ring(st, stage, k, p, radii)
            row = _sg_em_ring_row!(em.rows[k][p], em.accumulator, st, ring)
            charge = charge_density * Q(population.weight[p])
            for (i, node) in enumerate(row.nodes)
                exact[node] += charge * row.weights[i]
            end
        end
    end
    T = eltype(rho)
    for i in eachindex(exact, rho)
        rho[i] = _from_exact(T, exact[i])
        isfinite(rho[i]) || throw(ArgumentError("gyroaveraged charge density is not representable"))
    end
    return rho
end

function _sg_em_ring_value(row, field)
    value = zero(_SlabEMQ)
    for (i, node) in enumerate(row.nodes)
        value += row.weights[i] * _exact_rational(field[node])
    end
    return value
end

function _sg_em_ring_gradient(row, field)
    gradient = ntuple(_ -> zero(_SlabEMQ), 3)
    for (i, node) in enumerate(row.nodes)
        value = _exact_rational(field[node])
        gradient = map((a, b) -> a + value * b, gradient, row.gradients[i])
    end
    return gradient
end

function _sg_em_project!(out, input)
    nx, ny, nz = size(out)
    Q = _exact_rational
    maximum_mean = zero(_SlabEMQ)
    for k = 1:nz
        mean = sum(Q(input[i, j, k]) for j = 1:ny, i = 1:nx) / (nx * ny)
        maximum_mean = max(maximum_mean, abs(mean))
        for j = 1:ny, i = 1:nx
            out[i, j, k] = Q(input[i, j, k]) - mean
        end
    end
    return maximum_mean
end

function _sg_em_current!(em, st, velocity)
    Q = _exact_rational
    fill!(em.current, zero(_SlabEMQ))
    for (k, population) in enumerate(st.owners)
        charge_density = Q(population.q) / em.cell_volume
        for p in eachindex(population.weight)
            row = em.rows[k][p]
            current = charge_density * Q(population.weight[p]) * Q(velocity[k][p])
            for (i, node) in enumerate(row.nodes)
                em.current[node] += row.weights[i] * current
            end
        end
    end
    return _sg_em_project!(em.current, em.current)
end

@inline function _sg_em_perpendicular_at(a, wx, wy, i, j, k, nx, ny)
    center = 2a[i, j, k]
    return wx * (center - a[mod1(i - 1, nx), j, k] - a[mod1(i + 1, nx), j, k]) +
           wy * (center - a[i, mod1(j - 1, ny), k] - a[i, mod1(j + 1, ny), k])
end

function _sg_em_ampere!(em, st, skin)
    nx, ny, nz = st.g.n
    a, out = em.projected, em.action
    wx, wy = em.stiffness
    for k = 1:nz, j = 1:ny, i = 1:nx
        out[i, j, k] = _sg_em_perpendicular_at(a, wx, wy, i, j, k, nx, ny)
    end
    if skin
        Q = _exact_rational
        for (k, population) in enumerate(st.owners)
            skin_density = Q(population.q)^2 / (Q(population.m) * em.cell_volume)
            for p in eachindex(population.weight)
                row = em.rows[k][p]
                response = skin_density * Q(population.weight[p]) * _sg_em_ring_value(row, a)
                for (i, node) in enumerate(row.nodes)
                    out[node] += response * row.weights[i]
                end
            end
        end
        _sg_em_project!(out, out)
    end
    return out
end

struct _SlabEMAmpereOperator{S}
    state::S
    skin::Bool
end

_sg_em_scale(em, skin) = skin ? em.operator_scale : 4 * sum(em.stiffness)

Base.eltype(A::_SlabEMAmpereOperator) = eltype(A.state.phi)
Base.size(A::_SlabEMAmpereOperator) = (length(A.state.phi), length(A.state.phi))
Base.size(A::_SlabEMAmpereOperator, d::Integer) = d <= 2 ? length(A.state.phi) : 1

function LinearAlgebra.mul!(out::Vector{T}, A::_SlabEMAmpereOperator, x::Vector{T}) where {T}
    st, Q = A.state, _exact_rational
    em = st.electromagnetic
    _sg_em_project!(em.projected, reshape(x, st.g.n))
    _sg_em_ampere!(em, st, A.skin)
    scale = _sg_em_scale(em, A.skin)
    for i in eachindex(out, x)
        out[i] = _from_exact(T, em.action[i] / scale + Q(x[i]) - em.projected[i])
        isfinite(out[i]) ||
            throw(ArgumentError("gyrokinetic Ampère candidate action is not finite"))
    end
    return out
end

function _sg_em_solve!(
    em::_SlabGyroEM{T},
    st,
    velocity;
    skin::Bool,
) where {T<:Union{Float32,Float64}}
    _sg_em_current!(em, st, velocity)
    return _sg_em_solve_current!(em, st, skin)
end

function _sg_em_solve_current!(em::_SlabGyroEM{T}, st, skin) where {T<:Union{Float32,Float64}}
    source_norm = maximum(abs, em.current)
    if iszero(source_norm)
        fill!(em.trial_apar, zero(T))
        return nothing
    end
    operator_scale = _sg_em_scale(em, skin)
    magnitude = source_norm / operator_scale
    power = ndigits(numerator(magnitude); base = 2) - ndigits(denominator(magnitude); base = 2)
    potential_scale = _em_power_of_two(power)
    rhs_scale = potential_scale * operator_scale
    for i in eachindex(em.rhs, em.current)
        em.rhs[i] = _from_exact(T, em.current[i] / rhs_scale)
    end
    Q = _exact_rational
    # Solve more tightly than the physical gate because the canonical
    # source can be larger than the resulting mechanical current.
    target = (Q(em.atol) + min(Q(st.field_rtol), 8Q(eps(T))) * source_norm) / (4rhs_scale)
    atol = _from_exact(T, target)
    !isfinite(atol) && (atol = floatmax(T))
    Q(atol) > target && (atol = prevfloat(atol))
    solver = em.solver
    Krylov.cg!(
        solver,
        _SlabEMAmpereOperator(st, skin),
        em.rhs;
        rtol = zero(T),
        atol,
        itmax = Base.checked_mul(2, length(em.rhs)),
        history = false,
    )
    solver.stats.solved && !solver.stats.inconsistent && !solver.stats.indefinite ||
        throw(ArgumentError("gyrokinetic Ampère solve failed: $(solver.stats.status)"))
    _sg_em_project!(em.projected, reshape(Krylov.solution(solver), st.g.n))
    for i in eachindex(em.trial_apar)
        em.trial_apar[i] = _from_exact(T, em.projected[i] * potential_scale)
        isfinite(em.trial_apar[i]) ||
            throw(ArgumentError("gyrokinetic parallel vector potential is not finite"))
    end
    return nothing
end

function _sg_em_parallel_pair_opening!(em::_SlabGyroEM, st, stage)
    _sg_em_solve!(em, st, map(pop -> pop.vpar, stage); skin = true)
    _sg_em_project!(em.projected, em.trial_apar)
    return nothing
end

function _sg_em_mechanical!(st, stage)
    em, T = st.electromagnetic, eltype(st.phi)
    Q = _exact_rational
    for (k, population) in enumerate(st.owners), p in eachindex(population.weight)
        ratio = Q(population.q) / Q(population.m)
        v = Q(stage[k].vpar[p]) - ratio * _sg_em_ring_value(em.rows[k][p], em.projected)
        em.mechanical_exact[k][p] = v
        em.mechanical[k][p] = _from_exact(T, v)
        isfinite(em.mechanical[k][p]) ||
            throw(ArgumentError("gyrokinetic mechanical parallel velocity is not finite"))
    end
    return nothing
end

function _sg_em_check_current!(st, velocity)
    em, Q = st.electromagnetic, _exact_rational
    excluded = _sg_em_current!(em, st, velocity)
    residual = maximum(i -> abs(em.action[i] - em.current[i]), eachindex(em.action))
    tolerance = Q(em.atol) + Q(st.field_rtol) * maximum(abs, em.current)
    residual <= tolerance || throw(
        ArgumentError(
            "gyrokinetic parallel vector potential failed its original kinetic Ampère row",
        ),
    )
    return residual, tolerance, excluded
end

function _sg_em_gauge!(em, st)
    Q = _exact_rational
    gauge = _sg_em_project!(em.projected, em.trial_apar)
    gauge_tolerance =
        Q(em.atol) / em.minimum_eigenvalue + Q(st.field_rtol) * maximum(abs, em.projected)
    gauge <= gauge_tolerance || throw(
        ArgumentError("gyrokinetic parallel vector potential failed its plane-mean gauge gate"),
    )
    return gauge, gauge_tolerance
end

function _sg_em_receipt!(st, stage; report = true)
    em, Q = st.electromagnetic, _exact_rational
    gauge, gauge_tolerance = _sg_em_gauge!(em, st)
    _sg_em_mechanical!(st, stage)
    _sg_em_ampere!(em, st, false)
    _sg_em_check_current!(st, em.mechanical_exact)
    report || return nothing
    residual, tolerance, excluded = _sg_em_check_current!(st, em.mechanical)
    energy = pairing = zero(_SlabEMQ)
    for i in eachindex(em.action, em.projected, em.current)
        energy += em.projected[i] * em.action[i]
        pairing += em.projected[i] * em.current[i]
    end
    factor = em.cell_volume / 2
    return (
        residual = residual,
        tolerance = tolerance,
        gauge = gauge,
        gauge_tolerance = gauge_tolerance,
        excluded_current = excluded,
        magnetic_energy = factor * energy,
        current_pairing_defect = factor * (energy - pairing),
    )
end

function _sg_em_init!(em::_SlabGyroEM{T}, st, stage) where {T}
    Q = _exact_rational
    for (k, pop) in enumerate(stage)
        copyto!(em.mechanical[k], pop.vpar)
    end
    _sg_em_solve!(em, st, em.mechanical; skin = false)
    _sg_em_project!(em.projected, em.trial_apar)
    for (k, population) in enumerate(st.owners), p in eachindex(population.weight)
        ratio = Q(population.q) / Q(population.m)
        canonical = Q(stage[k].vpar[p]) + ratio * _sg_em_ring_value(em.rows[k][p], em.projected)
        stage[k].vpar[p] = _from_exact(T, canonical)
        isfinite(stage[k].vpar[p]) ||
            throw(ArgumentError("gyrokinetic initial canonical parallel velocity is not finite"))
    end
    receipt = _sg_em_receipt!(st, stage)
    norm = maximum((abs(Q(v)) for p in st.owners for v in p.vpar); init = zero(_SlabEMQ))
    tolerance = max(Q(st.field_rtol), 8Q(eps(T))) * norm
    for (k, population) in enumerate(st.owners), p in eachindex(population.weight)
        abs(Q(em.mechanical[k][p]) - Q(population.vpar[p])) <= tolerance ||
            throw(ArgumentError("gyrokinetic initialization lost the supplied mechanical velocity"))
    end
    return receipt
end

function _sg_em_endpoint_energy(st, receipt, moments)
    em, Q = st.electromagnetic, _exact_rational
    marker_energy = zero(_SlabEMQ)
    for (k, population) in enumerate(st.owners), p in eachindex(population.weight)
        v, mu = Q(em.mechanical[k][p]), Q(moments[k][p])
        marker_energy += Q(population.weight[p]) * (Q(population.m) * v^2 / 2 + mu * Q(st.B0))
    end
    electrostatic = sum(_sg_field_energy(st, one(st.B0)))
    return marker_energy + electrostatic + receipt.magnetic_energy
end

function _sg_em_energy_history(st, receipt, initial, moments)
    em = st.electromagnetic
    total = _sg_em_endpoint_energy(st, receipt, moments)
    if initial
        return (initial = total, before = total, after = total)
    end
    previous = em.energy[]::_SlabEMEnergy
    return (initial = previous.initial, before = previous.after, after = total)
end

function _sg_em_characteristic(st, k, p)
    em, Q = st.electromagnetic, _exact_rational
    row = em.rows[k][p]
    v = em.mechanical_exact[k][p]
    q, m = map(Q, st._qm[k])
    gradient_phi = _sg_em_ring_gradient(row, st.work.phi)
    gradient_a = _sg_em_ring_gradient(row, em.projected)
    fx, fy, fz = map((phi, a) -> phi - v * a, gradient_phi, gradient_a)
    T = eltype(st.phi)
    return map(value -> _from_exact(T, value), (-fy / Q(st.B0), fx / Q(st.B0), v, -q * fz / m))
end

# Rebuild physical velocities from the bound canonical phase and validate
# the already stored parallel potential. The caller controls publication.
function _sg_em_replay!(st, populations, apar, canonical; redeposit = true)
    em, stage = st.electromagnetic, st.work.endpoint
    if redeposit
        _sg_copy!(stage, populations)
        _sg_em_deposit_charge!(st, stage, st._radius)
    end
    for k in eachindex(stage)
        copyto!(stage[k].vpar, canonical[k])
    end
    copyto!(em.trial_apar, apar)
    receipt = _sg_em_receipt!(st, stage)
    all(k -> isequal(em.mechanical[k], populations[k].vpar), eachindex(populations)) ||
        throw(ArgumentError("gyrokinetic canonical and stored mechanical velocities differ"))
    return receipt
end
