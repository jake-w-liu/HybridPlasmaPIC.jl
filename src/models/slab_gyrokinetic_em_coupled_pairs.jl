# At fixed positions and moments, C maps canonical marker velocity to the
# projected nodal current and M is the perpendicular Laplacian plus skin.
# Products of nodal fields use the native cell-volume pairing.
function _sg_em_coupled_direction!(st, row_a, row_b, charges, bare_curvature)
    em, Q = st.electromagnetic, _exact_rational
    fill!(em.current, zero(_SlabEMQ))
    for (row, charge) in zip((row_a, row_b), charges)
        scale = charge / em.cell_volume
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

function _sg_em_coupled_state!(st, stage; initial = nothing)
    em, Q = st.electromagnetic, _exact_rational
    receipt = if initial === nothing
        _sg_em_solve!(em, st, map(pop -> pop.vpar, stage); skin = true)
        _sg_em_receipt!(st, stage)
    else
        initial
    end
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
        kinetic,
        magnetic = receipt.magnetic_energy,
        momentum,
        residual_l1,
        storage_error,
        solve_error,
    )
end

function _sg_em_coupled_slope(em, row_a, row_b, va, vb, reduced_mass, charges)
    shift_a = _sg_em_ring_value(row_a, em.projected)
    shift_b = _sg_em_ring_value(row_b, em.projected)
    return reduced_mass * (_exact_rational(va) - _exact_rational(vb)) -
           (charges[1] * shift_a + charges[2] * shift_b)
end

_sg_em_near_round(x, nearest) =
    isequal(x, nearest) || isequal(x, prevfloat(nearest)) || isequal(x, nextfloat(nearest))

function _sg_em_coupled_target(::Type{T}, va, vb, masses, d, shift) where {T}
    Q = _exact_rational
    ma, mb = masses
    ua, ub = Q(va), Q(vb)
    momentum = ma * ua + mb * ub
    ta, tb = ua + shift * d[1], ub + shift * d[2]
    a, b = _from_exact(T, ta), _from_exact(T, tb)
    isfinite(a) && isfinite(b) || return nothing
    # Round one component and solve exactly for the other. Permit one
    # neighboring float from independent rounding, with a fixed index-order
    # tie break. The reverse call must make the same discrete decision.
    targets = ((Q(a), (momentum - ma * Q(a)) / mb), ((momentum - mb * Q(b)) / ma, Q(b)))
    best, best_error = nothing, nothing
    for (qa, qb) in targets
        ra, rb = _from_exact(T, qa), _from_exact(T, qb)
        all(isfinite, (ra, rb)) &&
            Q(ra) == qa &&
            Q(rb) == qb &&
            _sg_em_near_round(ra, a) &&
            _sg_em_near_round(rb, b) || continue
        error = ma * (qa - ta)^2 + mb * (qb - tb)^2
        if best_error === nothing || error < best_error
            best, best_error = (ra, rb), error
        end
    end
    return best
end

function _sg_em_coupled_work_bound(opening, ending, direction, slope_a, slope_b, shift)
    c = direction.curvature
    function line(slope, residual, displacement)
        solve =
            abs(displacement) * direction.residual_scale * residual +
            displacement^2 * direction.curvature_error / 2
        return solve + abs(displacement * (slope + c * displacement / 2))
    end
    endpoint =
        opening.storage_error + ending.storage_error + opening.solve_error + ending.solve_error
    # A represented root may land beside its exact target. The quadratic
    # remainder accounts for that rounding; both time directions must pass.
    return endpoint +
           min(line(slope_a, opening.residual_l1, shift), line(slope_b, ending.residual_l1, -shift))
end

function _sg_em_coupled_proposal!(st, stage, opening, ka, a, kb, b)
    em, Q = st.electromagnetic, _exact_rational
    pa, pb = st.owners[ka], st.owners[kb]
    velocity_a, velocity_b = stage[ka].vpar, stage[kb].vpar
    T = eltype(velocity_a)
    va, vb = velocity_a[a], velocity_b[b]
    wa, wb = Q(pa.weight[a]), Q(pb.weight[b])
    # Swapping two equal markers at the same phase position only relabels them.
    ka == kb &&
        wa == wb &&
        st._mu[ka][a] == st._mu[kb][b] &&
        all(x -> x[a] == x[b], stage[ka].X) &&
        return nothing
    ma, mb = Q(pa.m) * wa, Q(pb.m) * wb
    d = (mb / (ma + mb), -ma / (ma + mb))
    reduced_mass = ma * d[1]
    charges = (Q(pa.q) * wa * d[1], Q(pb.q) * wb * d[2])
    row_a, row_b = em.rows[ka][a], em.rows[kb][b]
    slope_a = _sg_em_coupled_slope(em, row_a, row_b, va, vb, reduced_mass, charges)
    accepted = false
    try
        direction = _sg_em_coupled_direction!(st, row_a, row_b, charges, reduced_mass)
        direction === nothing && return nothing
        abs(slope_a) > direction.residual_scale * opening.residual_l1 || return nothing
        shift = -2slope_a / direction.curvature
        target = _sg_em_coupled_target(T, va, vb, (ma, mb), d, shift)
        target === nothing && return nothing
        isequal(target, (va, vb)) && return nothing
        qa, qb = map(Q, target)
        iszero(ma * (qa - Q(va)) + mb * (qb - Q(vb))) || return nothing
        velocity_a[a], velocity_b[b] = target

        ending = _sg_em_coupled_state!(st, stage)
        slope_b = _sg_em_coupled_slope(em, row_a, row_b, target..., reduced_mass, charges)
        abs(slope_b) > direction.residual_scale * ending.residual_l1 || return nothing
        reverse = _sg_em_coupled_target(T, target..., (ma, mb), d, -2slope_b / direction.curvature)
        isequal(reverse, (va, vb)) || return nothing
        actual_shift = (qa - Q(va)) / d[1]
        slope_a * actual_shift < 0 < slope_b * actual_shift || return nothing
        bound =
            _sg_em_coupled_work_bound(opening, ending, direction, slope_a, slope_b, actual_shift)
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
            velocity_a[a], velocity_b[b] = va, vb
        end
    end
end

function _sg_em_coupled_intrapopulation_pairs(st, stage, work)
    rng = work.trial_rng
    pairs = NTuple{3,Int}[]
    for (k, population) in enumerate(st.owners)
        _sg_ring_listed(work.channels, k) && continue
        order = _sg_pair_cell!(
            work.cells,
            work.order,
            stage[k].X,
            population.weight,
            st.g.n,
            work.inverse_cell_length,
            st._mu[k],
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
    return pairs
end

function _sg_em_coupled_cross_pairs(st, stage, work, populations)
    ka, kb = populations
    pairs = NTuple{4,Int}[]
    separate = length(st.owners[ka].weight)
    ranges = (1:separate, (separate+1):(separate+length(st.owners[kb].weight)))
    cells_a, cells_b = map(range -> view(work.cells, range), ranges)
    order_a, order_b = map(populations, ranges) do k, range
        _sg_pair_cell!(
            view(work.cells, range),
            view(work.order, range),
            stage[k].X,
            st.owners[k].weight,
            st.g.n,
            work.inverse_cell_length,
            st._mu[k],
        )
    end
    rng = work.trial_rng
    lo_a, lo_b = firstindex(order_a), firstindex(order_b)
    while lo_a <= lastindex(order_a) && lo_b <= lastindex(order_b)
        cell_a, cell_b = cells_a[order_a[lo_a]], cells_b[order_b[lo_b]]
        if cell_a < cell_b
            lo_a = _sg_pair_cell_end(cells_a, order_a, lo_a, cell_a) + 1
            continue
        elseif cell_b < cell_a
            lo_b = _sg_pair_cell_end(cells_b, order_b, lo_b, cell_b) + 1
            continue
        end
        hi_a = _sg_pair_cell_end(cells_a, order_a, lo_a, cell_a)
        hi_b = _sg_pair_cell_end(cells_b, order_b, lo_b, cell_b)
        group_a, group_b = view(order_a, lo_a:hi_a), view(order_b, lo_b:hi_b)
        hi_a > lo_a && Random.shuffle!(rng, group_a)
        hi_b > lo_b && Random.shuffle!(rng, group_b)
        for (a, b) in zip(group_a, group_b)
            push!(pairs, (ka, a, kb, b))
        end
        lo_a, lo_b = hi_a + 1, hi_b + 1
    end
    return pairs
end

_sg_em_coupled_indices(pair::NTuple{3,Int}) = (pair[1], pair[2], pair[1], pair[3])
_sg_em_coupled_indices(pair::NTuple{4,Int}) = pair

function _sg_em_coupled_draw!(st, stage, current, accepted_apar, indices)
    em = st.electromagnetic
    proposed = _sg_em_coupled_proposal!(st, stage, current, indices...)
    if proposed === nothing
        copyto!(em.trial_apar, accepted_apar)
        _sg_em_project!(em.projected, em.trial_apar)
        return current, nothing
    end
    copyto!(accepted_apar, em.trial_apar)
    return proposed
end

function _sg_em_coupled_ring_pairs!(st, stage, work, probability; initial)
    rng = work.trial_rng
    em = st.electromagnetic
    opening = _sg_em_coupled_state!(st, stage; initial)
    current = opening
    accepted_apar = copy(em.trial_apar)
    pairs = if work.populations === nothing
        _sg_em_coupled_intrapopulation_pairs(st, stage, work)
    else
        _sg_em_coupled_cross_pairs(st, stage, work, work.populations)
    end
    # Each proposal depends on preceding global field changes. A uniform
    # sweep order samples each order and its reverse with the same probability.
    Random.shuffle!(rng, pairs)
    accepted = sampled = rejected = 0
    bound = zero(_SlabEMQ)
    for pair in pairs
        rand(rng, typeof(probability)) < probability || continue
        sampled = Base.checked_add(sampled, 1)
        current, work_bound =
            _sg_em_coupled_draw!(st, stage, current, accepted_apar, _sg_em_coupled_indices(pair))
        if work_bound === nothing
            rejected = Base.checked_add(rejected, 1)
        else
            accepted = Base.checked_add(accepted, 1)
            bound += work_bound
        end
    end
    return _SlabCoupledRingParallelPairReport(
        (0, accepted),
        current.kinetic - opening.kinetic,
        current.magnetic - opening.magnetic,
        current.momentum - opening.momentum,
        bound,
        sampled,
        rejected,
    )
end

function _sg_ring_record_draw(ledger, opening, ending, bound)
    sampled = Base.checked_add(ledger.sampled, 1)
    if bound === nothing
        return merge(ledger, (; sampled, rejected = Base.checked_add(ledger.rejected, 1)))
    end
    return merge(
        ledger,
        (
            sampled = sampled,
            accepted = Base.checked_add(ledger.accepted, 1),
            kinetic_energy_change = ledger.kinetic_energy_change + ending.kinetic - opening.kinetic,
            field_energy_change = ledger.field_energy_change + ending.magnetic - opening.magnetic,
            mechanical_parallel_impulse = ledger.mechanical_parallel_impulse + ending.momentum -
                                          opening.momentum,
            energy_work_bound = ledger.energy_work_bound + bound,
        ),
    )
end

function _sg_em_coupled_channel_pairs!(
    st,
    stage,
    work::_SlabPairRelaxation{T},
    h;
    initial,
) where {T}
    rng = work.trial_rng
    opening = _sg_em_coupled_state!(st, stage; initial)
    current = opening
    accepted_apar = copy(st.electromagnetic.trial_apar)
    schedule = NTuple{5,Int}[]
    probabilities = T[zero(T)]
    if _stored_positive(work.rate)
        probabilities[1] = _sg_ring_probability(T, work.rate, h)
        for pair in _sg_em_coupled_intrapopulation_pairs(st, stage, work)
            push!(schedule, (_sg_em_coupled_indices(pair)..., 1))
        end
    end
    for (i, channel) in enumerate(work.channels)
        push!(probabilities, _sg_ring_probability(T, channel.rate, h))
        for pair in _sg_em_coupled_cross_pairs(st, stage, work, channel.populations)
            push!(schedule, (pair..., i + 1))
        end
    end
    # Eligibility depends only on the fixed phase positions and moments.
    # Across all channels the uniform permutation has the same probability
    # as its reverse, even though each pair shares the global Ampère field.
    Random.shuffle!(rng, schedule)
    scopes = fill(_sg_ring_zero_ledger(), length(probabilities))
    for (ka, a, kb, b, scope) in schedule
        rand(rng, T) < probabilities[scope] || continue
        before = current
        current, bound = _sg_em_coupled_draw!(st, stage, before, accepted_apar, (ka, a, kb, b))
        scopes[scope] = _sg_ring_record_draw(scopes[scope], before, current, bound)
    end
    report = _sg_ring_channel_report(work.channels, Tuple(scopes))
    total = report.total
    total.kinetic_energy_change == current.kinetic - opening.kinetic &&
        total.field_energy_change == current.magnetic - opening.magnetic &&
        total.mechanical_parallel_impulse == current.momentum - opening.momentum ||
        throw(ArgumentError("coupled gyrocentre channel receipts do not reconcile"))
    return report
end

function _sg_em_coupled_ring_step!(
    st,
    stage,
    work::_SlabPairRelaxation{T},
    h;
    initial = nothing,
) where {T}
    if isempty(work.channels)
        return _sg_em_coupled_ring_pairs!(st, stage, work, _sg_collision_law(T, work, h); initial)
    end
    return _sg_em_coupled_channel_pairs!(st, stage, work, h; initial)
end
