# Independent 1D NGP calculation. Cell assignments are lifted integer nodes.
# A chart stores x, vx, vy, the mean longitudinal field, Ey, and Bz.
# The range part of Ex follows directly from the signed nodal charge.
const angles = [2π * m * (i - j) / 8 for i = 1:8, j = 1:8, m = 1:3]
const D1 = [-sum(2π * m * sin(angles[i, j, m]) for m = 1:3) / 4 for i = 1:8, j = 1:8]
const G1 = [sum(sin(angles[i, j, m]) / (2π * m) for m = 1:3) / 4 for i = 1:8, j = 1:8]
const Ny = [(-1.0)^i for i = 1:8]
const P1 = I - Ny * Ny' / 8
const q = vcat(fill(-2.0, 8), fill(2.0, 8))
const qm = vcat(fill(-2.0, 8), fill(0.5, 8))
ngp_seed(opening) = (
    vec(copy(opening[1])),
    opening[2][:, 1],
    opening[2][:, 2],
    [mean(opening[3][:, 1])],
    opening[3][:, 2],
    opening[4][:, 3],
)
node(owners) = mod.(owners, 8) .+ 1
function physical(phase, owners)
    x, u, v, dc, y, b = phase
    ex = G1[:, node(owners)] * q .+ only(dc)
    (reshape(x, :, 1), [u v zero(u)], [ex y zero(y)], [zero(b) zero(b) b])
end
function tangent(phase, n)
    x, u, v, dc, y, b = phase
    ex = G1[:, n] * q .+ only(dc)
    return (
        u,
        qm .* (ex[n] .+ v .* b[n]),
        qm .* (y[n] .- u .* b[n]),
        [-dot(q, u) / 8],
        -D1 * b - P1[:, n] * (q .* v),
        -D1 * y,
    )
end
function heun(phase, owners, h)
    n = node(owners)
    a = tangent(phase, n)
    lo = phase .+ h .* a
    b = tangent(lo, n)
    hi = phase .+ (h / 2) .* (a .+ b)
    defect = maximum(maximum(abs, d) for d in (hi .- lo))
    return hi, defect
end
# Power-series solution of the fixed-owner nonlinear system. Products of
# velocity and B use Cauchy convolution. There is no FFT or RK4 in this solve.
function taylor(phase, owners, p)
    n = node(owners)
    coeff = map(z -> zeros(length(z), p + 1), phase)
    for (c, z) in zip(coeff, phase)
        c[:, 1] .= z
    end
    X, U, V, C, Y, B = coeff
    ex = (G1[:, n]*q)[n]
    @views for k = 1:p
        X[:, k+1] .= U[:, k] ./ k
        C[1, k+1] = -dot(q, U[:, k]) / (8k)
        Y[:, k+1] .= (-D1 * B[:, k] - P1[:, n] * (q .* V[:, k])) ./ k
        B[:, k+1] .= (-D1 * Y[:, k]) ./ k
        for i in eachindex(q)
            ux = C[1, k] + (k == 1 ? ex[i] : 0.0)
            vy = Y[n[i], k]
            for j = 1:k
                ux += V[i, j] * B[n[i], k+1-j]
                vy -= U[i, j] * B[n[i], k+1-j]
            end
            U[i, k+1] = qm[i] * ux / k
            V[i, k+1] = qm[i] * vy / k
        end
    end
    coeff
end
function value_at(A, t)
    z = copy(A[:, end])
    for k = size(A, 2)-1:-1:1
        @views z .= t .* z .+ A[:, k]
    end
    z
end
eval_at(coeff, t) = map(c -> value_at(c, t), coeff)
function reference_events(phase, owners, h, p)
    events = Tuple{Int,Int,Float64}[]
    time = 0.0
    owners = copy(owners)
    while time < 0.5
        C = taylor(phase, owners, p)
        X = first(C)
        dt = min(h, 0.5 - time)
        # Prove that each truncated position polynomial either cannot touch
        # a face or is monotone on this piece. Otherwise bisect the piece.
        function resolved(i, d)
            variation = sum(k * abs(X[i, k+1]) * d^(k - 1) for k = 2:p)
            abs(X[i, 2]) > variation && return true
            travel = sum(abs(X[i, k+1]) * d^k for k = 1:p)
            abs(X[i, 1] - owners[i] / 8) + travel < 1 / 16
        end
        while !all(i -> resolved(i, dt), eachindex(q))
            dt /= 2
            @assert dt > 1e-10
        end
        cutindex = dir = 0
        for i in eachindex(q)
            direction = Int(sign(X[i, 2]))
            direction == 0 && continue
            face = (owners[i] + direction / 2) / 8
            f(t) = direction * (evalpoly(t, view(X, i, :)) - face)
            f(dt) < 0 && continue
            @assert f(0.0) < 0
            l, r = 0.0, dt
            for _ = 1:58
                mid = (l + r) / 2
                if f(mid) >= 0
                    r = mid
                else
                    l = mid
                end
            end
            dt = r
            cutindex = i
            dir = direction
        end
        phase = eval_at(C, dt)
        time += dt
        if cutindex != 0
            phase[1][cutindex] = (owners[cutindex] + dir / 2) / 8
            owners[cutindex] += dir
            push!(events, (cutindex, dir, time))
        end
    end
    @assert length(events) == 13
    return physical(phase, owners), events
end
function ngp_budget(name, h, phase, owners, ref, events)
    (; endpoint, details) = snapshot(name, h)
    rows = details.rows
    @assert details.rejects == 0
    held = phase
    slow = phase
    trajectory = phase
    owners = copy(owners)
    dt = 0.0
    cutloss = regrowth = endloss = 0.0
    cutidx = 0
    max_time = max_hit = max_normal = max_horizon = 0.0
    proposal = h
    Q = Rational{BigInt}
    source = zero(Q)
    clock_dominant = 0
    for row in rows
        f, trial = row.dt, row.horizon
        allowable = min(h, 0.5 - dt)
        max_horizon = max(max_horizon, abs(trial - min(proposal, 0.5 - dt)))
        cutloss += f * (trial^2 - f^2)
        regrowth += f * (allowable^2 - trial^2)
        endloss += f * (h^2 - allowable^2)
        # Condition the smooth solution on the *recorded* jump times.
        # Do not pin x at those imposed jumps, since the continuous orbit
        # need not reach the cut at the same instant.
        held = eval_at(taylor(held, owners, 26), f)
        for _ = 1:2
            slow = eval_at(taylor(slow, owners, 20), f / 2)
        end
        trajectory, norm = heun(trajectory, owners, f)
        # The published norm includes represented clocks, which can dominate
        # the particle and field defects on very short event flights.
        gap = min(Q(proposal), Q(1) / 2 - source)
        delta_s = row.jumps > 0 ? Q(f) : gap
        source += delta_s
        a_clock = Q(dt + f) - Q(dt) - Q(f)
        d_clock = Q(f) - delta_s
        nc = Float64(max(abs(a_clock), abs(d_clock), abs(a_clock + d_clock)) / Q(1e-12))
        clock_dominant += nc > norm
        norm = max(norm, nc)
        max_normal = max(max_normal, abs(row.norm - norm))
        @assert norm < 0.25
        proposal = min(h, 2f)
        if startswith(name, "event") && row.jumps > 0 && trial > proposal && norm * trial^2 <= f^2
            proposal = trial
        end
        dt += f
        for (s, j, d) in row.cuts
            i = (s - 1) * 8 + j
            cutidx += 1
            a, b, c = events[cutidx]
            @assert (i, d) == (a, b)
            max_time = max(max_time, abs(dt - c))
            face = (owners[i] + d / 2) / 8
            max_hit = max(max_hit, abs(trajectory[1][i] - face))
            owners[i] += d
        end
    end
    @assert cutidx == 13 && abs(dt - 0.5) < 5e-15
    println((; name, h, max_normal, max_horizon, max_hit, source, clock_dominant))
    @assert source == 1 // 2
    @assert max(max_normal, max_horizon, max_hit) < 2e-12
    ongrid = physical(held, owners)
    consistency = nrm(delta(ongrid, physical(slow, owners), (1.0,)))
    heun_residual = nrm(delta(endpoint, physical(trajectory, owners), (1.0,)))
    @assert max(consistency, heun_residual) < 1e-12
    total = delta(endpoint, ref, (1.0,))
    smooth = delta(endpoint, ongrid, (1.0,))
    timing = delta(ongrid, ref, (1.0,))
    e = nrm(total)
    @assert abs(e - old[(name, h)]) < 1e-12
    share(z) = sum(dot(p, t) / length(t) for (p, t) in zip(z, total)) / e^2
    W = sum(r -> r.dt^3, rows) / dt
    cut, regrow, closing = (cutloss, regrowth, endloss) ./ (dt * h^2)
    @assert abs(W / h^2 + cut + regrow + closing - 1) < 1e-13
    return (;
        name,
        h,
        e,
        count = length(rows),
        clock_dominant,
        max_normal,
        max_horizon,
        max_hit,
        heun_residual,
        consistency,
        max_time,
        temporal_rms = nrm(timing),
        smooth_rms = nrm(smooth),
        temporal_fraction = share(timing),
        smooth_fraction = share(smooth),
        W,
        ratio = W / h^2,
        error_per_W = e / W,
        cut,
        regrow,
        closing,
    )
end
function run_ngp(name)
    opening = snapshot(name, first(hs)).opening
    g, rk4 = make_reference(name, opening)
    phase = ngp_seed(opening)
    owners = floor.(Int, 8 .* first(phase) .+ 0.5)
    @assert nrm(delta(opening, physical(phase, owners), (1.0,))) < 1e-14
    ref, events = reference_events(phase, owners, 1 / 64, 24)
    fine, check = reference_events(phase, owners, 1 / 128, 18)
    ref_delta = nrm(delta(ref, fine, (1.0,)))
    clock_delta = maximum(abs, r[3] - s[3] for (r, s) in zip(events, check))
    rk4_delta = nrm(delta(ref, rk4, (1.0,)))
    @assert max(ref_delta, clock_delta, rk4_delta) < 1e-11
    rows = [ngp_budget(name, h, phase, owners, ref, events) for h in hs]
    p = order(getproperty.(rows, :e))
    @assert (p < 1.75) == (name == "line_ngp")
    pW = order(getproperty.(rows, :W))
    residual = order(getproperty.(rows, :error_per_W))
    @assert abs(p - pW - residual) < 1e-13
    println((;
        name,
        p,
        ref_delta,
        clock_delta,
        rk4_delta,
        pW,
        residual,
        p_conditioned = order(getproperty.(rows, :smooth_rms)),
        p_timing = order(getproperty.(rows, :temporal_rms)),
        coarse_factor_for_lower = exp2((1.75 - p) / weights[1]),
    ))
    println(first(rows))
    flush(stdout)
    rows
end
