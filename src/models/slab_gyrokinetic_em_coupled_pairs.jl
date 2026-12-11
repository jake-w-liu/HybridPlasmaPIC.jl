# At fixed positions and moments, C maps canonical marker velocity to the
# projected nodal current and M is the perpendicular Laplacian plus skin.
# Products of nodal fields use the native cell-volume pairing.
function _sg_em_coupled_direction!(st, row_a, row_b, charge, bare_curvature)
    em, Q = st.electromagnetic, _exact_rational
    fill!(em.current, zero(_SlabEMQ))
    density = charge / em.cell_volume
    for (row, scale) in ((row_a, density), (row_b, -density))
        for (i, node) in enumerate(row.nodes)
            em.current[node] += scale * row.weights[i]
        end
    end
    _sg_em_project!(em.current, em.current)
    _sg_em_solve_current!(em, st, true)
    _sg_em_gauge!(em, st)
    _sg_em_ampere!(em, st, true)

    # For M*D=S the original linearized kinetic current is L*D + S-M*D.
    # Apply the same absolute and relative residual gate as the native model.
    nx, ny, nz = st.g.n
    wx, wy = em.stiffness
    response = source_l1 = residual_l1 = residual_max = current_max = zero(_SlabEMQ)
    for k = 1:nz, j = 1:ny, i = 1:nx
        s, d = em.current[i, j, k], em.projected[i, j, k]
        residual = s - em.action[i, j, k]
        kinetic = _sg_em_perpendicular_at(em.projected, wx, wy, i, j, k, nx, ny) + residual
        response += s * d
        source_l1 += abs(s)
        residual_l1 += abs(residual)
        residual_max = max(residual_max, abs(residual))
        current_max = max(current_max, abs(kinetic))
    end
    residual_max <= Q(em.atol) + Q(st.field_rtol) * current_max || return nothing
    # On the plane-mean-free subspace M ≥ lambda_min. L1 bounds L2,
    # so |<S,M^-1 r>| ≤ volume*||S||₁*||r||₁/lambda_min.
    residual_scale = em.cell_volume * source_l1 / em.minimum_eigenvalue
    curvature_error = residual_scale * residual_l1
    curvature = bare_curvature - em.cell_volume * response
    curvature > curvature_error || return nothing
    return (; curvature, curvature_error, residual_scale)
end

function _sg_em_coupled_state!(st, stage)
    em, Q = st.electromagnetic, _exact_rational
    _sg_em_solve!(em, st, map(pop -> pop.vpar, stage); skin = true)
    receipt = _sg_em_receipt!(st, stage)
    _sg_em_current!(em, st, em.mechanical_exact)
    residual_l1 = residual_squared = zero(_SlabEMQ)
    for i in eachindex(em.current, em.action)
        r = em.current[i] - em.action[i]
        residual_l1 += abs(r)
        residual_squared += r^2
    end
    kinetic = exact_kinetic = momentum = zero(_SlabEMQ)
    for (k, population) in enumerate(st.owners), p in eachindex(population.weight)
        m = Q(population.m) * Q(population.weight[p])
        v, exact = Q(em.mechanical[k][p]), em.mechanical_exact[k][p]
        kinetic += m * v^2 / 2
        exact_kinetic += m * exact^2 / 2
        momentum += m * v
    end
    # K(U-A)+magnetic(A) exceeds the exact reduced H(U) by
    # <r,M^-1 r>/2 for r=C*U-M*A. The mechanical storage error is separate.
    storage_error = abs(kinetic - exact_kinetic)
    solve_error = em.cell_volume * residual_squared / (2 * em.minimum_eigenvalue)
    return (;
        kinetic, magnetic = receipt.magnetic_energy, momentum,
        residual_l1, storage_error, solve_error,
    )
end

function _sg_em_coupled_slope(em, row_a, row_b, va, vb, mass, charge)
    shift = _sg_em_ring_value(row_a, em.projected) - _sg_em_ring_value(row_b, em.projected)
    return mass * (_exact_rational(va) - _exact_rational(vb)) - charge * shift
end

_sg_em_near_round(x, nearest) =
    isequal(x, nearest) || isequal(x, prevfloat(nearest)) || isequal(x, nextfloat(nearest))

function _sg_em_coupled_target(::Type{T}, va, vb, weights, d, shift) where {T}
    Q = _exact_rational
    wa, wb = weights
    ua, ub = Q(va), Q(vb)
    momentum = wa * ua + wb * ub
    ta, tb = ua + shift * d[1], ub + shift * d[2]
    a, b = _from_exact(T, ta), _from_exact(T, tb)
    isfinite(a) && isfinite(b) || return nothing
    # Round one component and solve exactly for the other. Permit one
    # neighboring float from independent rounding, with a fixed index-order
    # tie break. The reverse call must make the same discrete decision.
    targets = (
        (Q(a), (momentum - wa * Q(a)) / wb),
        ((momentum - wb * Q(b)) / wa, Q(b)),
    )
    best, best_error = nothing, nothing
    for (qa, qb) in targets
        ra, rb = _from_exact(T, qa), _from_exact(T, qb)
        all(isfinite, (ra, rb)) && Q(ra) == qa && Q(rb) == qb &&
            _sg_em_near_round(ra, a) && _sg_em_near_round(rb, b) || continue
        error = wa * (qa - ta)^2 + wb * (qb - tb)^2
        if best_error === nothing || error < best_error
            best, best_error = (ra, rb), error
        end
    end
    return best
end

function _sg_em_coupled_work_bound(opening, ending, direction, slope_a, slope_b, shift)
    c = direction.curvature
    function line(slope, residual, displacement)
        solve = abs(displacement) * direction.residual_scale * residual +
                displacement^2 * direction.curvature_error / 2
        return solve + abs(displacement * (slope + c * displacement / 2))
    end
    endpoint =
        opening.storage_error + ending.storage_error + opening.solve_error + ending.solve_error
    # A represented root may land beside its exact target. The quadratic
    # remainder accounts for that rounding; both time directions must pass.
    return endpoint + min(
        line(slope_a, opening.residual_l1, shift),
        line(slope_b, ending.residual_l1, -shift),
    )
end

function _sg_em_coupled_proposal!(st, stage, opening, k, a, b)
    em, Q = st.electromagnetic, _exact_rational
    population, velocity = st.owners[k], stage[k].vpar
    T = eltype(velocity)
    va, vb = velocity[a], velocity[b]
    wa, wb = Q(population.weight[a]), Q(population.weight[b])
    # Swapping two equal markers at the same phase position only relabels them.
    wa == wb && st._mu[k][a] == st._mu[k][b] && all(x -> x[a] == x[b], stage[k].X) &&
        return nothing
    d = (wb / (wa + wb), -wa / (wa + wb))
    charge, mass = Q(population.q) * wa * d[1], Q(population.m) * wa * d[1]
    row_a, row_b = em.rows[k][a], em.rows[k][b]
    slope_a = _sg_em_coupled_slope(em, row_a, row_b, va, vb, mass, charge)
    accepted = false
    try
        direction = _sg_em_coupled_direction!(st, row_a, row_b, charge, mass)
        direction === nothing && return nothing
        abs(slope_a) > direction.residual_scale * opening.residual_l1 || return nothing
        shift = -2slope_a / direction.curvature
        target = _sg_em_coupled_target(T, va, vb, (wa, wb), d, shift)
        target === nothing && return nothing
        isequal(target, (va, vb)) && return nothing
        qa, qb = map(Q, target)
        iszero(wa * (qa - Q(va)) + wb * (qb - Q(vb))) || return nothing
        velocity[a], velocity[b] = target

        ending = _sg_em_coupled_state!(st, stage)
        slope_b = _sg_em_coupled_slope(em, row_a, row_b, target..., mass, charge)
        abs(slope_b) > direction.residual_scale * ending.residual_l1 || return nothing
        reverse = _sg_em_coupled_target(
            T, target..., (wa, wb), d, -2slope_b / direction.curvature,
        )
        isequal(reverse, (va, vb)) || return nothing
        actual_shift = (qa - Q(va)) / d[1]
        slope_a * actual_shift < 0 < slope_b * actual_shift || return nothing
        bound = _sg_em_coupled_work_bound(
            opening, ending, direction, slope_a, slope_b, actual_shift,
        )
        work = (ending.kinetic - opening.kinetic) + (ending.magnetic - opening.magnetic)
        abs(work) <= bound || return nothing
        accepted = true
        return ending, bound
    catch error
        # The native solver and original residual/range gates reject through
        # ArgumentError. The outer owner restores the accepted field scratch.
        error isa ArgumentError || rethrow()
        return nothing
    finally
        if !accepted
            velocity[a], velocity[b] = va, vb
        end
    end
end

function _sg_em_coupled_ring_pairs!(st, stage, work, probability)
    rng = work.trial_rng
    em = st.electromagnetic
    opening = _sg_em_coupled_state!(st, stage)
    current = opening
    accepted_apar = copy(em.trial_apar)
    pairs = NTuple{3,Int}[]
    for (k, population) in enumerate(st.owners)
        order = _sg_pair_cell!(
            work.cells, work.order, stage[k].X, population.weight, st.g.n,
            work.inverse_cell_length, st._mu[k],
        )
        lo = firstindex(order)
        while lo <= lastindex(order)
            hi = _sg_pair_cell_end(work.cells, order, lo, work.cells[order[lo]])
            hi > lo && Random.shuffle!(rng, view(order, lo:hi))
            for i = lo:2:(hi-1)
                a, b = minmax(order[i], order[i+1])
                push!(pairs, (k, a, b))
            end
            lo = hi + 1
        end
    end
    # Each proposal depends on preceding global field changes. A uniform
    # sweep order samples each order and its reverse with the same probability.
    Random.shuffle!(rng, pairs)
    accepted = sampled = rejected = 0
    bound = zero(_SlabEMQ)
    for (k, a, b) in pairs
        rand(rng, typeof(probability)) < probability || continue
        sampled = Base.checked_add(sampled, 1)
        proposed = _sg_em_coupled_proposal!(st, stage, current, k, a, b)
        if proposed === nothing
            rejected = Base.checked_add(rejected, 1)
            copyto!(em.trial_apar, accepted_apar)
            _sg_em_project!(em.projected, em.trial_apar)
        else
            accepted = Base.checked_add(accepted, 1)
            current, work_bound = proposed
            bound += work_bound
            copyto!(accepted_apar, em.trial_apar)
        end
    end
    return _SlabCoupledRingParallelPairReport(
        (0, accepted), current.kinetic - opening.kinetic, current.magnetic - opening.magnetic,
        current.momentum - opening.momentum, bound, sampled, rejected,
    )
end
