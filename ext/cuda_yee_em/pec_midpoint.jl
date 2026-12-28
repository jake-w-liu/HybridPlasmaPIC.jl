# Picard iteration for synchronized Maxwell and specular trajectories.
# Only the transverse electric field and the unfolded particle velocities
# are unknowns. Faraday and longitudinal Ampere are evaluated directly.
function _cyp_implicit_controls(x)
    x isa NamedTuple && length(x) == 3 && all(k -> haskey(x, k), (:atol, :rtol, :max_iterations)) ||
        throw(ArgumentError("$_CYP_CONTEXT implicit needs (atol, rtol, max_iterations)"))
    a, r, k = x.atol, x.rtol, x.max_iterations
    a isa Float64 &&
        r isa Float64 &&
        _ch_supported(a) &&
        _ch_supported(r) &&
        a > 0 &&
        0 <= r < 1 &&
        k isa Int &&
        k > 0 ||
        throw(ArgumentError("$_CYP_CONTEXT invalid nonlinear tolerances or iteration limit"))
    return (; atol = a, rtol = r, max_iterations = k)
end

@inline _cyp_mean(a, b) = CUDA.add_rn(CUDA.mul_rn(0.5, a), CUDA.mul_rn(0.5, b))

@inline function _cyp_mid_velocity(a, trial, p, mover)
    @inbounds b = (trial[1][p], trial[2][p], trial[3][p])
    if mover === nothing
        u = map(_cyp_mean, a, b)
        return u, a, b, all(_ch_supported, u) && all(_ch_supported, b), 1.0, 1.0
    end
    # The public PEC representation is physical velocity. Use proper
    # momentum for the force and its discrete energy gradient for drift.
    ga, oka = _cyp_lorentz(a, mover)
    gb, okb = _cyp_lorentz(b, mover)
    pa, valid_a = _cye_rel_scale(ga, a)
    pb, valid_b = _cye_rel_scale(gb, b)
    sum, valid_sum = _cye_rel_add(pa, pb)
    den = CUDA.add_rn(ga, gb)
    ux, okx = _cye_rel_div(sum[1], den)
    uy, oky = _cye_rel_div(sum[2], den)
    uz, okz = _cye_rel_div(sum[3], den)
    u = a == b ? a : (ux, uy, uz)
    _, _, admitted = _cye_rel_beta(u, mover.c)
    valid = oka && okb && valid_a && valid_b && valid_sum && okx && oky && okz && admitted
    return u, pa, pb, valid, ga, gb
end

@inline function _cyp_physical(p, mover)
    mover === nothing && return p, all(_ch_supported, p)
    a, ok1 = _cye_rel_div(p[1], mover.c)
    b, ok2 = _cye_rel_div(p[2], mover.c)
    d, ok3 = _cye_rel_div(p[3], mover.c)
    gamma = sqrt(CUDA.add_rn(1.0, _cye_rel_norm2((a, b, d))))
    x, okx = _cye_rel_div(p[1], gamma)
    y, oky = _cye_rel_div(p[2], gamma)
    z, okz = _cye_rel_div(p[3], gamma)
    _, _, admitted = _cye_rel_beta((x, y, z), mover.c)
    return (x, y, z), ok1 && ok2 && ok3 && okx && oky && okz && _ch_supported(gamma) && admitted
end

@inline function _cyp_limit(opening, trial, target, solve)
    scale = max(abs(opening), abs(trial), abs(target))
    return CUDA.fma_rn(solve.rtol, scale, solve.atol)
end

# Compare the outward defect bound with the lower rounded tolerance.
# A nearest-rounded product plus sum can admit a residual above the limit.
@inline function _cyp_bound_limit(opening, trial, target, solve)
    scale = max(abs(opening), abs(trial), abs(target))
    return CUDA.fma_rm(solve.rtol, scale, solve.atol)
end

# Preserve the original rounded receipt on a passing trial. Independently
# enclose each equation with the directed operations of the periodic Yee
# solver. A failed bound keeps the iteration open, even for a rounded
# fixed point. Only failing rows need to update the shared maximum.
@inline function _cyp_check_bound!(norms, opening, trial, target, solve, defect)
    limit = _cyp_bound_limit(opening, trial, target, solve)
    bound = _ciy_abs_bound(defect)
    if bound > limit
        ratio = CUDA.div_rp(bound, limit)
        CUDA.atomic_max!(pointer(norms, 6), reinterpret(Int64, ratio))
    end
    return nothing
end

# Positive finite Float64 values have the same order as their Int64
# representations. A component must pass its own absolute/relative bound.
@inline function _cyp_defect!(norms, slot, opening, trial, target, solve)
    err = abs(CUDA.sub_rn(trial, target))
    limit = _cyp_limit(opening, trial, target, solve)
    isfinite(err) && isfinite(limit) && limit > 0.0 || return false
    # A finite error divided by a small positive tolerance may overflow.
    # Positive infinity still orders above one and forces another trial.
    ratio = CUDA.div_rn(err, limit)
    CUDA.atomic_max!(pointer(norms, 3 + slot), reinterpret(Int64, err))
    CUDA.atomic_max!(pointer(norms, 6), reinterpret(Int64, ratio))
    return true
end

function _cyp_mid_ampere!(status, target, E0, E, B0, B, I, factor, half, solve, nodes)
    i = _ch_index()
    if i <= nodes
        @inbounds if i < nodes
            # Longitudinal Ampere and both Faraday rows are evaluated
            # directly. A small update can disappear into a large field.
            de = _ciy_difference(_ciy_exact(E[1][i]), _ciy_exact(E0[1][i]))
            axial = _ciy_compensated_add(de, _ciy_exact(I[1][i]))
            _cyp_check_bound!(status, E0[1][i], E[1][i], E[1][i], solve, axial)
            for d = 1:2
                j = 4 - d
                db = _ciy_difference(_ciy_exact(B[d][i]), _ciy_exact(B0[d][i]))
                curl = _ciy_curl_bound(E0[j], E[j], i + 1, i, d == 1 ? half : -half)
                defect = _ciy_difference(db, _ciy_scale(2.0, curl))
                _cyp_check_bound!(status, B0[d][i], B[d][i], B[d][i], solve, defect)
            end
        end
        @inbounds if i == 1 || i == nodes
            target[1][i], target[2][i] = E0[2][i], E0[3][i]
        else
            for d = 2:3
                j = 4 - d
                right = _cyp_mean(B0[j][i], B[j][i])
                left = _cyp_mean(B0[j][i-1], B[j][i-1])
                curl, ok = _cye_curl_increment(right, left, factor)
                field, oke = _cye_sum(E0[d][i], d == 2 ? -curl : curl)
                value, oki = _cye_sum(field, -I[d][i])
                ok && oke && oki && _cyp_defect!(status, 2, E0[d][i], E[d][i], value, solve) ||
                    _ch_flag!(status, 6, i, d)
                de = _ciy_difference(_ciy_exact(E[d][i]), _ciy_exact(E0[d][i]))
                ce = _ciy_curl_bound(B0[j], B[j], i, i - 1, d == 2 ? -factor : factor)
                defect = _ciy_compensated_add(_ciy_difference(de, ce), _ciy_exact(I[d][i]))
                _cyp_check_bound!(status, E0[d][i], E[d][i], value, solve, defect)
                target[d-1][i] = value
            end
        end
    end
    return nothing
end

@inline function _cyp_nodal_bound(old, new, i, f)
    @inbounds a = _ciy_mean(old[i], new[i])
    @inbounds b = _ciy_mean(old[i+1], new[i+1])
    return _ciy_compensated_add(a, _ciy_scale(f, _ciy_difference(b, a)))
end

@inline function _cyp_rotation_bound(a, b, field)
    a == b && return _ciy_scale(a, field)
    return _ciy_compensated_add(_ciy_scale(0.5a, field), _ciy_scale(0.5b, field))
end

@inline function _cyp_force_bound(E0, E, B0, B, velocities, i, f, parity)
    a, b = velocities
    @inbounds ex = _ciy_mean(E0[1][i], E[1][i])
    ey = _cyp_nodal_bound(E0[2], E[2], i, f)
    ez = _cyp_nodal_bound(E0[3], E[3], i, f)
    @inbounds by = _ciy_mean(B0[1][i], B[1][i])
    @inbounds bz = _ciy_mean(B0[2][i], B[2][i])
    xy = _cyp_rotation_bound(a[2], b[2], bz)
    xz = _cyp_rotation_bound(a[3], b[3], by)
    y = _cyp_rotation_bound(a[1], b[1], bz)
    z = _cyp_rotation_bound(a[1], b[1], by)
    return (
        _ciy_scale(parity, _ciy_compensated_add(ex, _ciy_difference(xy, xz))),
        _ciy_difference(ey, _ciy_scale(parity, y)),
        _ciy_compensated_add(ez, _ciy_scale(parity, z)),
    )
end

# Time integral of the chart force on one straight leg. Its CIC pieces
# use exactly the same endpoints, durations and first moments as the
# transverse current. Reflection reverses Ex, By and Bz in this chart.
@inline function _cyp_integral(E0, E, B0, B, u, velocities, x0, x1, i0, i1, h, parity, physical)
    sum = (0.0, 0.0, 0.0)
    bound = map(_ciy_exact, sum)
    iszero(h) && return sum, bound, true
    lo, hi = minmax(x0, x1)
    first, last = minmax(i0, i1)
    last - first <= 2 || return sum, bound, false
    @inbounds for i = first:last
        span, f, valid = _cyp_path_piece(lo, hi, i, h, first, last, physical)
        valid || return sum, bound, false
        iszero(span) && continue
        ey0, a = _cye_node_gather(E0[2], i, i + 1, f)
        ez0, b = _cye_node_gather(E0[3], i, i + 1, f)
        ey, c = _cye_node_gather(E[2], i, i + 1, f)
        ez, d = _cye_node_gather(E[3], i, i + 1, f)
        axial = parity * _cyp_mean(E0[1][i], E[1][i])
        by = parity * _cyp_mean(B0[1][i], B[1][i])
        bz = parity * _cyp_mean(B0[2][i], B[2][i])
        mag, okm = _cye_rel_cross(u, (0.0, by, bz))
        force, okf = _cye_rel_add((axial, _cyp_mean(ey0, ey), _cyp_mean(ez0, ez)), mag)
        scaled, oks = _cye_rel_scale(span, force)
        sum, okt = _cye_rel_add(sum, scaled)
        a && b && c && d && okm && okf && oks && okt || return sum, bound, false
        piece = _cyp_force_bound(E0, E, B0, B, velocities, i, f, parity)
        bound = map((x, y) -> _ciy_compensated_add(x, _ciy_scale(span, y)), bound, piece)
    end
    return sum, bound, true
end

@inline function _cyp_incident!(
    bins,
    layout,
    norms,
    at,
    y,
    L,
    side,
    p0,
    p1,
    first,
    mass,
    qm,
    start,
    leg,
    solve,
)
    immediate = (at == 0.0 && p0 < 0.0) || (at == L && p0 > 0.0)
    if side == 0
        immediate && CUDA.atomic_max!(pointer(norms, 7), Int64(1))
        return true
    end
    change, ok1 = _cye_product(qm, first)
    incoming, ok2 = _cye_sum(p0, change)
    # The two normal force integrals can cancel exactly on a symmetric
    # bounce. Check the incoming leg separately so that such cancellation
    # cannot mask a reversed impact or a lost plate impulse.
    impact = _ciy_compensated_add(start, _ciy_scale(qm, leg))
    error = _ciy_difference(_ciy_exact(incoming), impact)
    if _ciy_abs_bound(error) > _cyp_bound_limit(p0, incoming, incoming, solve)
        tail = CUDA.add_rn(CUDA.mul_rn(0.5, impact[2]), CUDA.mul_rn(0.5, impact[3]))
        incoming = CUDA.add_rn(impact[1], tail)
        _ch_supported(incoming) || return false
        error = _ciy_difference(_ciy_exact(incoming), impact)
        _cyp_check_bound!(norms, p0, incoming, incoming, solve, error)
    end
    outward =
        side == 1 ? CUDA.add_rp(impact[1], impact[3]) < 0.0 :
        CUDA.add_rm(impact[1], impact[2]) > 0.0
    normal = side == 1 ? -1.0 : 1.0
    wall = side == 1 ? 0.0 : L
    if !outward || normal * incoming <= 0.0 || (y == wall && normal * p1 <= 0.0)
        CUDA.atomic_max!(pointer(norms, 7), Int64(1))
    end
    momentum, ok3 = _cye_product(mass, incoming)
    impulse, ok4 = _cye_product(2.0, momentum)
    ok1 && ok2 && ok3 && ok4 || return false
    _cyp_bin_add!(bins, layout.stride, layout.tally + 3 + side, impulse)
    _cyp_bin_add!(bins, layout.stride, layout.tally + 5 + side, 1.0)
    return true
end

function _cyp_mid_force!(
    status,
    bins,
    layout,
    trial,
    proposal,
    vout,
    x,
    v,
    w,
    m,
    qm,
    E0,
    E,
    B0,
    B,
    h,
    L,
    dx,
    mover,
    solve,
    count,
)
    p = _ch_index()
    if p <= count
        @inbounds begin
            at = x[p]
            a = (v[1][p], v[2][p], v[3][p])
            b = (trial[1][p], trial[2][p], trial[3][p])
            mass, valid = _cye_product(m, w[p])
        end
        u, pa, pb, oku, ga, gb = _cyp_mid_velocity(a, trial, p, mover)
        y, _, hit, first, last, side, ok = _cyp_flight(at, u[1], h, L, dx)
        start, i, _, oki = _cyp_coordinate(at, L, dx, layout.n)
        finish, j, _, okj = _cyp_coordinate(y, L, dx, layout.n)
        contact, k, _, okk = _cyp_coordinate(hit, L, dx, layout.n)
        if !(valid && oku && ok && oki && okj && okk)
            _ch_flag!(status, 6, p, 3)
            return nothing
        end
        # Keep the exact classical mean or the represented relativistic
        # discrete gradient on the same pieces that generated the current.
        velocities = mover === nothing ? (a, b) : (u, u)
        incoming, before, ok1 = _cyp_integral(
            E0,
            E,
            B0,
            B,
            u,
            velocities,
            start,
            contact,
            i,
            k,
            first,
            1.0,
            (at, hit, dx),
        )
        outgoing, after, ok2 = _cyp_integral(
            E0,
            E,
            B0,
            B,
            u,
            velocities,
            contact,
            finish,
            k,
            j,
            last,
            -1.0,
            (hit, y, dx),
        )
        integrated, ok3 = _cye_rel_add(incoming, outgoing)
        impulse, ok4 = _cye_rel_scale(qm, integrated)
        target, ok5 = _cye_rel_add(pa, impulse)
        velocity, ok6 = target == pa ? (a, true) : _cyp_physical(target, mover)
        kinetic, ok7 = _cyp_kinetic(b, mass, mover)
        valid = ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7
        @inbounds for d = 1:3
            valid &= _cyp_defect!(status, 1, pa[d], pb[d], target[d], solve)
            p0 = _ciy_scale(ga, _ciy_exact(a[d]))
            p1 = _ciy_scale(gb, _ciy_exact(b[d]))
            rhs = _ciy_scale(qm, _ciy_compensated_add(before[d], after[d]))
            defect = _ciy_difference(_ciy_difference(p1, p0), rhs)
            _cyp_check_bound!(status, pa[d], pb[d], target[d], solve, defect)
            # The published velocity is the very trial whose trajectory
            # supplied the current. The new iterate stays private.
            vout[d][p] = d == 1 && side != 0 ? -b[d] : b[d]
            proposal[d][p] = velocity[d]
        end
        if !(
            valid && _cyp_incident!(
                bins,
                layout,
                status,
                at,
                y,
                L,
                side,
                pa[1],
                pb[1],
                incoming[1],
                mass,
                qm,
                _ciy_scale(ga, _ciy_exact(a[1])),
                before[1],
                solve,
            )
        )
            _ch_flag!(status, 6, p, 4)
            return nothing
        end
        _cyp_bin_add!(bins, layout.stride, layout.tally + 3, kinetic)
    end
    return nothing
end

function _cyp_implicit_fine!(st, species, input, old, next, impulse, motions, step, cfg)
    work = st.iteration::_CYPIteration
    layout = st.layout
    n, L, dx = layout.n, only(cfg.L), only(cfg.dx)
    h, solve = get(cfg, :fine_dt, cfg.dt), cfg.implicit
    E0, dest = Base.tail(old.E), Base.tail(next.E)
    # Use the opening fields and particles as the first iterate. Alternate
    # the transverse output between two private buffers. Only an odd final
    # iteration needs a copy into the usual publication slot.
    E, target = E0, dest
    for iter = 1:solve.max_iterations
        _cyp_sources!(st, species, input, old, next, impulse, motions, work, cfg, iter == 1)
        # Adding the two half curls evaluates the midpoint Faraday law.
        # Both use endpoint electric fields from this same iterate.
        _ch_enqueue!(
            work,
            "PEC midpoint opening curl",
            _cye_magnetic!,
            n,
            next.B,
            old.B,
            E0,
            cfg.magnetic_factor,
            n + 1,
        )
        _ch_enqueue!(
            work,
            "PEC midpoint closing curl",
            _cye_magnetic!,
            n,
            next.B,
            next.B,
            E,
            cfg.magnetic_factor,
            n + 1,
        )
        _ch_enqueue!(
            work,
            "PEC midpoint transverse Ampere",
            _cyp_mid_ampere!,
            n + 1,
            target,
            old.E,
            (next.E[1], E...),
            old.B,
            next.B,
            impulse,
            cfg.electric_factor,
            cfg.magnetic_factor,
            solve,
        )
        for (index, (ps, (_, v), (_, m, qm))) in enumerate(zip(species, motions, cfg.factors))
            x0, v0 = input === nothing ? (only(ps.x), ps.v) : input[index]
            _ch_enqueue!(
                work,
                "PEC midpoint Lorentz impulse",
                _cyp_mid_force!,
                length(ps.weight),
                st.bins,
                layout,
                iter == 1 ? v0 : work.velocity[index],
                work.velocity[index],
                v,
                x0,
                v0,
                ps.weight,
                m,
                qm,
                old.E,
                (next.E[1], E...),
                old.B,
                next.B,
                h,
                L,
                dx,
                _cyp_mover(cfg, index),
                solve,
            )
        end
        CUDA.synchronize(st.stream)
        report = Array(work.status)
        _ch_check_status(report, "PEC midpoint orbit and Maxwell iteration")
        a, b, c, rejected = report[4], report[5], report[6], report[7]
        scaled = reinterpret(Float64, c)
        if scaled <= 1
            iszero(rejected) ||
                throw(ArgumentError("$_CYP_CONTEXT inconsistent incident or reflected momentum"))
            nonlinear = _CYPSolve((iter, reinterpret(Float64, a), reinterpret(Float64, b), scaled))
            E === dest || foreach(copyto!, dest, E)
            ledger, absQ = _cyp_measure(st, old, next, impulse, step)
            return (; ledger..., nonlinear), absQ
        end
        E, target = target, isodd(iter) ? work.electric : dest
    end
    throw(ArgumentError("$_CYP_CONTEXT midpoint iteration did not converge"))
end
