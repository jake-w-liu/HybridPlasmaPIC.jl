@inline function particle_budget(x, y, z)
    return (x, y, z, 0.5 * (x * x + y * y + z * z))
end
function change_count!(s, target)
    4 <= target <= size(s.i, 2) || throw(ArgumentError("invalid target marker count"))
    n = s.n
    v = s.e
    rng = s.rng
    dq = ZERO_BUDGET
    sigma = sqrt(s.theta / 2)
    # Draw without replacement: swap the last active marker into a vacated
    # column. Labels carry no spatial/weight information in this local model.
    @inbounds while n > target
        j = rand(rng, 1:n)
        dq = dq .- particle_budget(v[1, j], v[2, j], v[3, j])
        for d = 1:3
            v[d, j] = v[d, n]
        end
        n -= 1
    end
    @inbounds while n < target
        n += 1
        x, y, z = sigma * randn(rng), sigma * randn(rng), sigma * randn(rng)
        v[1, n] = x
        v[2, n] = y
        v[3, n] = z
        dq = dq .+ particle_budget(x, y, z)
    end
    s.ledger.added += max(0, target - s.n)
    s.ledger.removed += max(0, s.n - target)
    s.n = n
    return dq ./ s.p.nref
end

# Additive conditional first and second velocity increments. Source work
# uses v·dv + |dv|²/2, not an expected-value heating rate.
function bath!(v, n, rng, h, az, dpar, dperp, weight)
    iszero(az) && iszero(dpar) && iszero(dperp) && return ZERO_BUDGET
    a, sp, st = h * az, sqrt(2h * dpar), sqrt(2h * dperp)
    px = py = pz = q = 0.0
    @inbounds for j = 1:n
        dx, dy, dz = st * randn(rng), st * randn(rng), a + sp * randn(rng)
        q += v[1, j] * dx + v[2, j] * dy + v[3, j] * dz + 0.5 * (dx * dx + dy * dy + dz * dz)
        px += dx
        py += dy
        pz += dz
        v[1, j] += dx
        v[2, j] += dy
        v[3, j] += dz
    end
    return weight .* (px, py, pz, q)
end

# A Maxwellian loses (1-exp(-a|z|))M(z) per step. The matching incoming
# distribution is sampled by rejection from |z|M(z), not by an isotropic draw.
function thermal_flux(rng, theta, a)
    sigma = sqrt(theta / 2)
    while true
        z = sqrt(theta * randexp(rng))
        x = a * z
        if x == 0 || rand(rng) * x <= -expm1(-x)
            return (sigma * randn(rng), sigma * randn(rng), rand(rng, Bool) ? z : -z)
        end
    end
end
function exchange!(s, h, theta)
    s.p.escape == 0 && return ZERO_BUDGET
    a = h / (3s.p.escape)
    v = s.e
    rng = s.rng
    dq = ZERO_BUDGET
    @inbounds for j = 1:s.n
        if rand(rng) < -expm1(-a * abs(v[3, j]))
            fresh = thermal_flux(rng, theta, a)
            dq = dq .+ (particle_budget(fresh...) .- particle_budget(v[1, j], v[2, j], v[3, j]))
            v[1, j], v[2, j], v[3, j] = fresh
            s.ledger.replaced += 1
        end
    end
    return dq ./ s.p.nref
end

function step!(s::Box, d::Driver, t::Float64, hk::HeatTable, perm::Vector{Int})
    h = t - s.t
    h > 0 || throw(ArgumentError("time must advance"))
    v = at(d, t)
    mid = at(d, s.t + h / 2)
    p = s.p
    l = s.ledger
    m = p.mass
    l.density = l.density .+ change_count!(s, round(Int, v.ne * p.nref))
    n = s.n
    ni = size(s.i, 2)
    de = n / p.nref
    di = ni / p.nref
    b0 = budget(moments(s.e, n, 1.0), moments(s.i, ni, m), de, di, m)
    collide!(s.e, s.i, n, p.nref, m, h, hk, s.rng, perm)
    b1 = budget(moments(s.e, n, 1.0), moments(s.i, ni, m), de, di, m)
    collision_error = maximum(abs, b1 .- b0)
    if p.bath
        l.bath_e = l.bath_e .+ bath!(s.e, n, s.rng, h, mid.az, mid.dpar, mid.dperp, 1 / p.nref)
        l.bath_i =
            l.bath_i .+
            bath!(s.i, ni, s.rng, h, mid.iaz, mid.dpar / m^2, mid.dperp / m^2, m / p.nref)
    end
    me = moments(s.e, n, 1.0)
    l.residence = l.residence .+ exchange!(s, h, me.theta)
    ue = moments(s.e, n, 1.0).u[3]
    ui = moments(s.i, ni, m).u[3]
    kick = (v.b + de * ue - di * ui) / (de + di / m)
    we = de * (-kick * ue + 0.5 * kick^2)
    wi = di * (kick * ui + 0.5 * kick^2 / m)
    l.field = l.field .+ (0.0, 0.0, (di - de) * kick, we + wi)
    @inbounds @simd for j = 1:n
        s.e[3, j] -= kick
    end
    @inbounds @simd for j = 1:ni
        s.i[3, j] += kick / m
    end
    me, mi = moments(s.e, n, 1.0), moments(s.i, ni, m)
    measured = budget(me, mi, de, di, m)
    err = measured .- (l.initial .+ l.density .+ l.residence .+ l.bath_e .+ l.bath_i .+ l.field)
    current = de * me.u[3] - di * mi.u[3] + v.b
    maximum(abs, err) < 1e-9 && abs(current) < 1e-11 && collision_error < 1e-10 ||
        error("budget failure at t=$t: source $err current $current collision $collision_error")
    s.t = t
    s.theta = me.theta
    return (;
        t,
        h,
        ne = de,
        ni = di,
        b = v.b,
        field = kick / h,
        theta_e = me.theta,
        theta_i = mi.theta,
        ue = me.u[3],
        ui = mi.u[3],
        current_error = current,
        energy_error = err[4],
        momentum_error = max(abs(err[1]), abs(err[2]), abs(err[3])),
        collision_error,
        energy = measured[4],
        added = l.added,
        removed = l.removed,
        replaced = l.replaced,
        work = l.field[4],
        inflow = l.density[4],
        residence = l.residence[4],
        bath_e = l.bath_e[4],
        bath_i = l.bath_i[4],
    )
end

# Regular step boundaries are anchored at the driver's origin even after a
# restart. A mandatory physical event takes precedence over a roundoff-close
# regular node. Observing other existing nodes never inserts a time step.
function time_grid(d::Driver, start, stop, dt; boundaries = Float64[])
    origin = d.knots[1, 1]
    origin <= start < stop <= d.knots[1, end] && isfinite(dt) && dt > 0 ||
        throw(ArgumentError("invalid integration window"))
    mandatory = sort!(
        unique!(
            [stop; [x for x in [boundaries; d.zero_times] if start + 1e-10 < x < stop - 1e-10]],
        ),
    )
    all(diff(mandatory) .> 1e-10) || throw(ArgumentError("ambiguous event times"))
    grid = copy(mandatory)
    for k = floor(Int, (start - origin) / dt)+1:ceil(Int, (stop - origin) / dt)
        t = origin + k * dt
        start + 1e-10 < t < stop - 1e-10 || continue
        j = searchsortedfirst(mandatory, t)
        if abs(mandatory[j] - t) > 1e-10 && (j == 1 || abs(mandatory[j-1] - t) > 1e-10)
            push!(grid, t)
        end
    end
    return sort!(grid)
end
