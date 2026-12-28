# Independent endpoint test. Production code advances the mover. This oracle
# uses the two-body centre of mass and direct spherical angles.
using Test, LinearAlgebra, HybridPlasmaPIC
import CUDA
const SEED103 = UInt64(0x43a7c0de13579bdf)
const SELF_SHUF = 0x4355444145534353
const SELF_ANGLE = 0x4355444145534341
const CROSS_SHUF = 0x4355444145535853
const CROSS_ANGLE = 0x4355444145535841
const REUSE_SHUF = 0x4355444152555348
const REUSE_ANGLE = 0x435544415255414e
const ACCEPT = 0x4345535700000000
const ACCEPT_REUSE = 0x4352555700000000
const RADIX = UInt64(1) << 32
function mix64(v)
    y = xor(v, v ÷ (UInt64(1) << 30)) * 0xbf58476d1ce4e5b9
    z = xor(y, y ÷ (UInt64(1) << 27)) * 0x94d049bb133111eb
    return xor(z, z ÷ (UInt64(1) << 31))
end
function key103(seed, family, epoch)
    k = mix64(xor(seed, 0x4850494350484c31))
    for field in (family, UInt64(epoch))
        k = mix64(xor(k + 0x9e3779b97f4a7c15, field))
    end
    return k
end
function block103(key, i, j, c, t)
    a, b, r, d = UInt64.((i, j, c, t))
    k1, k0 = divrem(key, RADIX)
    for _ = 1:10
        hi, lo = divrem(0xd2511f53 * a, RADIX)
        hj, lj = divrem(0xcd9e8d57 * r, RADIX)
        a, b, r, d = xor(hj, b, k0), lj, xor(hi, d, k1), lo
        k0 = mod(k0 + 0x9e3779b9, RADIX)
        k1 = mod(k1 + 0xbb67ae85, RADIX)
    end
    return a, b, r, d
end
pairword(a, b) = a * RADIX + b
function shuffle103(rows, key, channel, cell, step)
    out = copy(rows)
    ordinal = 0
    for size = length(out):-1:2
        cutoff = rem(UInt128(1) << 64, size)
        while true
            b = block103(key, ordinal ÷ 2, channel, cell, step)
            w = iseven(ordinal) ? pairword(b[1], b[2]) : pairword(b[3], b[4])
            ordinal += 1
            w < cutoff && continue
            p = Int(rem(w, size)) + 1
            out[size], out[p] = out[p], out[size]
            break
        end
    end
    return out
end
function retain103(wi, wj, key, event, cell, step)
    wi == wj && return true, true
    # The Bernoulli thresholds are unchanged for Float32 weights widened
    # to Float64. Both native and widened comparisons use common leading bits.
    small, large = minmax(Float64(wi), Float64(wj))
    x, a = frexp(small)
    y, b = frexp(large)
    extra = Int(x > y)
    nzeros = b - a - extra
    for attempt = 0:10000
        word, h, l, _ = block103(key, attempt, event, cell, step)
        k = min(32, nzeros)
        if word >= UInt64(1) << (32 - k)
            return wi < wj, wj < wi
        end
        nzeros -= k
        nzeros > 0 && continue
        draw = pairword(h, l) ÷ (UInt64(1) << (11 - extra))
        draw >= ldexp(y, 53 + extra) && continue
        accepted = draw < ldexp(x, 53)
        return wi < wj || accepted, wj < wi || accepted
    end
    error("Bernoulli reference exhausted")
end
open103(a, b) = ldexp(Float64(pairword(a, b) ÷ 4096) + 0.5, -52)
function rotation103(g, variance, key, channel, cell, step, event, fault)
    a, b, c, d = block103(key, 2event - 2, channel, cell, step)
    e, f, _, _ = block103(key, 2event - 1, channel, cell, step)
    u = open103(a, b)
    theta = if variance > 1
        acos(2u - 1)
    else
        z = sqrt(-2log(u)) * cos(2π * open103(c, d))
        2atan(sqrt(variance) * z)
    end
    phi = 2π * open103(e, f)
    axis = zeros(3)
    axis[argmin(abs.(g))] = 1.0
    e1 = normalize(cross(g, axis)) * norm(g)
    e2 = cross(g, e1) / norm(g)
    w = cos(theta) * g + sin(theta) * (cos(phi) * e1 + sin(phi) * e2)
    return fault === :sign ? g - w : w - g
end
function owners103(ps, n, dx, fault)
    cells = [Int[] for _ = 1:prod(n)]
    for p in eachindex(ps.weight)
        index = ntuple(length(n)) do d
            x, h = ps.x[d][p], dx[d]
            q = fault === :wide ? Float64(x) / Float64(h) : x / h
            k = min(floor(Int, q), n[d] - 1) + 1
            fault === :axis && d > 1 ? 1 : k
        end
        cell =
            fault === :transpose ? LinearIndices(reverse(n))[reverse(index)...] :
            LinearIndices(n)[index...]
        push!(cells[cell], p)
    end
    return cells
end
function ref103(s, law; fault = :none, opening = nothing)
    n, L, dt = s.configuration.n, s.configuration.L, Float64(s.configuration.dt)
    dx = map(/, L, n)
    src = s.coulomb_source
    epoch = src.phase.transfer.epoch
    step = s.step
    owners = fault === :opening ? opening.species : s.species
    bins = map(ps -> owners103(ps, n, dx, fault), owners)
    v = [map(x -> Float64.(x), something(b, r.v)) for (b, r) in zip(src.before, s.species)]
    T = typeof(s.time)
    angle = key103(law.seed, SELF_ANGLE, epoch)
    shuffle = key103(law.seed, SELF_SHUF, epoch)
    nself, ntrip, ncross = 0, 0, 0
    physical = haskey(law, :coulomb_log)
    reuse = physical || (haskey(law, :cross) && law.cross.pairing === :reuse)
    function kick!(a, b, i, j, cell, event, count, half, angle)
        channel = (a << 16) | b
        left, right = s.species[a], s.species[b]
        m1, m2 = Float64(left.m), Float64(right.m)
        u = [x[i] for x in v[a]]
        w = [x[j] for x in v[b]]
        g = u - w
        iszero(norm(g)) && return
        wi, wj = left.weight[i], right.weight[j]
        coeff = if physical
            mu = m1 * m2 / (m1 + m2)
            K =
                ((Float64(left.q) * right.q) / mu)^2 * law.coulomb_log[a, b] / (8π * law.epsilon0^2)
            volume = fault === :volume ? Float64(dx[1]) : prod(Float64, dx)
            K * law.weight_to_number * max(wi, wj) * count / volume
        elseif a == b
            law.gcoeff[a] * (fault === :weight ? max(wi, wj) : 1)
        else
            law.cross.gcoeff * (reuse ? count * max(wi, wj) : 1)
        end
        divisor = half && fault !== :full_triangle ? 2 : 1
        speed = max(norm(g), fault === :floor ? 0.0 : law.u_floor)
        variance = coeff * dt / (divisor * speed^3)
        delta = rotation103(g, variance, angle, channel, cell, step, event, fault)
        family = a != b && reuse ? ACCEPT_REUSE : ACCEPT
        weights = key103(law.seed, family | UInt64(channel), epoch)
        ka, kb = retain103(wi, wj, weights, event, cell, step)
        R = a == b ? T : Float64
        for d = 1:3
            (ka || fault === :accept) && (v[a][d][i] = R(u[d] + m2 / (m1 + m2) * delta[d]))
            (kb || fault === :accept) && (v[b][d][j] = R(w[d] - m1 / (m1 + m2) * delta[d]))
        end
    end
    for (a, ps) in pairs(s.species)
        active = physical ? !iszero(ps.q) && !iszero(law.coulomb_log[a, a]) : law.gcoeff[a] > 0
        active || continue
        for (cell, group) in pairs(bins[a])
            k = length(group)
            k < 2 && continue
            channel = (a << 16) | a
            row = shuffle103(group, shuffle, channel, cell, step)
            event = 0
            if isodd(k)
                ntrip += 1
                for (i, j) in ((1, 2), (2, 3), (3, 1))
                    event += 1
                    kick!(a, a, row[i], row[j], cell, event, k - 1, true, angle)
                end
            end
            for i = (isodd(k) ? 4 : 1):2:k
                event += 1
                kick!(a, a, row[i], row[i+1], cell, event, k - 1, false, angle)
            end
            nself += event
        end
    end
    if physical || haskey(law, :cross)
        a, b = 1, 3
        sh = key103(law.seed, reuse ? REUSE_SHUF : CROSS_SHUF, epoch)
        ang = key103(law.seed, reuse ? REUSE_ANGLE : CROSS_ANGLE, epoch)
        for cell in eachindex(bins[a])
            A = shuffle103(bins[a][cell], sh, (a << 16) | b, cell, step)
            B = shuffle103(bins[b][cell], sh, (b << 16) | a, cell, step)
            smaller, larger = minmax(length(A), length(B))
            smaller == 0 && continue
            # Global ordinal traversal preserves the order on each chain.
            for p = 1:(reuse ? larger : smaller)
                slot = mod1(p, smaller)
                visits = length(slot:smaller:larger)
                rate = fault === :visits ? smaller : larger / visits
                kick!(a, b, A[mod1(p, length(A))], B[mod1(p, length(B))], cell, p, rate, false, ang)
                ncross += 1
            end
        end
    end
    return (; v = [map(x -> T.(x), r) for r in v], nself, ntrip, ncross)
end
function defect103(s)
    Q(x) = Rational{BigInt}(x)
    work = Q(0)
    p = fill(work, 3)
    E = 0.0
    for (ps, before) in zip(s.species, s.coulomb_source.before)
        before === nothing && continue
        for i in eachindex(ps.weight), d = 1:3
            a, b = Q(before[d][i]), Q(ps.v[d][i])
            mw = Q(ps.weight[i]) * Q(ps.m)
            work += mw * (b - a) * (b + a) / 2
            p[d] += mw * (b - a)
            E += Float64(mw * (1 + a^2 + b^2))
        end
    end
    return (work, p...), E
end
function error103(s, ref)
    return maximum(eachindex(ref.v)) do a
        maximum(1:3) do d
            maximum(abs, s.species[a].v[d] - ref.v[a][d]; init = 0.0)
        end
    end
end
function check103(st, law; challenge = false, opening = nothing)
    s = cuda_electrostatic_host_snapshot(st)
    src = s.coulomb_source
    T = typeof(s.time)
    ref = ref103(s, law)
    tol = T === Float32 ? 8eps(T) : 256eps(T)
    err = error103(s, ref)
    @test err <= tol
    @test (ref.nself, ref.ntrip) == (src.phase.pair_events, src.phase.triplets)
    @test ref.ncross == (haskey(src.phase, :cross) ? src.phase.cross.pair_events : 0)
    diag = cuda_electrostatic_host_diagnostics(st).coulomb_source
    exact, scale = defect103(s)
    @test (diag.last_exact_work, diag.last_exact_momentum...) == exact
    budgets =
        haskey(src.phase, :cross) ? (src.phase.transfer, src.phase.cross.transfer...) :
        (src.phase.transfer,)
    receipt = map(+, ((x.last_work, x.last_momentum...) for x in budgets)...)
    @test maximum(abs, Float64.(exact) .- receipt) <= 32eps(Float64) * scale
    if law.weight_policy === :equal
        @test maximum(abs, Float64.(exact)) <= 16eps(T) * scale
    end
    if challenge
        faults = [:full_triangle, :sign, :floor, :opening]
        haskey(law, :gcoeff) && push!(faults, :weight)
        law.weight_policy === :stochastic && push!(faults, :accept)
        if length(s.configuration.n) > 1
            append!(faults, [:axis, :transpose])
            haskey(law, :coulomb_log) && push!(faults, :volume)
        end
        for fault in faults
            wrong = ref103(s, law; fault, opening)
            diff = error103(s, wrong)
            diff <= 1e-4 && @show fault diff
            @test diff > 1e-4
        end
    end
    return (; err, ref.nself, ref.ntrip, ref.ncross)
end
dev103(a) = CUDA.CuArray{eltype(a),1,CUDA.DeviceMemory}(a)
function dev103(ps::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(dev103, ps.x),
        map(dev103, ps.v),
        dev103(ps.weight),
        dev103(ps.id),
        dev103(ps.tag),
        ps.q,
        ps.m,
    )
end
function deck103(T, D, policy)
    n = (9, 4, 5)[1:D]
    L = T.((7, 3.5, 5.5)[1:D])
    dx = L ./ n
    groups =
        D == 1 ? [(2,), (5,), (3,), (8,), (9,)] :
        D == 2 ? [(2, 1), (2, 3), (6, 1), (6, 3), (9, 4)] :
        [(2, 1, 2), (2, 3, 2), (2, 1, 5), (2, 3, 5), (9, 4, 1)]
    rows = map(1:4) do a
        counts = ((7, 6, 3, 2, 1), (2, 0, 0, 0, 0), (3, 9, 2, 5, 0), (0, 0, 0, 0, 0))[a]
        q, m = ((-0.5, 1.0), (0.0, 2.0), (0.25, 2.5), (0.0, 1.0))[a]
        ps = ParticleSet{D,T}(sum(counts); q = T(q), m = T(m))
        p = 0
        for i = 1:maximum(counts), (j, cell) in pairs(groups)
            i > counts[j] && continue
            p += 1
            for d = 1:3
                d <= D && (ps.x[d][p] = (cell[d] - 1 / 2 + (i - 3) / 64) * dx[d])
                ps.v[d][p] = (mod((11, 17, 19)[d] * p + 7a + d, 37) - 18) / 24
            end
            ps.id[p] = UInt64(100a + p)
            ps.tag[p] = UInt32(a)
            ps.weight[p] =
                a == 2 ? 0 :
                policy === :equal ? 1.25 : (1, 1.5, 2, 0.25, 3.25, 5 / 8, 1.125)[mod1(p + 2a, 7)]
        end
        # A real flight crosses a cell face between the two electric kicks.
        if a == 1
            ps.x[D][1] = mod((groups[1][D] - 1) * dx[D] - T(1 / 128), L[D])
            ps.v[D][1] = T(0.75)
        end
        dev103(ps)
    end
    return n, L, rows
end
function law103(policy, channel)
    common = (seed = SEED103, u_floor = 7 / 8, weight_policy = policy)
    if channel === :physical
        logs = zeros(4, 4)
        logs[1, 1], logs[3, 3] = 0.5, 14.0
        logs[1, 3] = logs[3, 1] = 1.75
        return (; common..., coulomb_log = logs, epsilon0 = 0.1, weight_to_number = 0.35)
    end
    law = (; common..., gcoeff = (2.75, 0.0, 30.0, 1.25))
    channel === :self && return law
    return (; law..., cross = (species = (1, 3), gcoeff = 3.75, pairing = channel))
end
function trial103(T, D, shape, policy, channel; signed = false, deep = false)
    law = law103(policy, channel)
    function make(coulomb)
        n, L, ps = deck103(T, D, policy)
        init!(
            cuda_electrostatic_stepper(
                n,
                L,
                ps;
                dt = T(1 / 16),
                shape,
                coulomb,
                charge_sum = signed ? :signed_bins : nothing,
            ),
        )
    end
    st = make(law)
    opening = cuda_electrostatic_host_snapshot(st)
    @test iszero(opening.coulomb_source.phase.transfer.epoch)
    @test opening.coulomb_source.before[2] === nothing
    step!(st)
    s = cuda_electrostatic_host_snapshot(st)
    @test s.coulomb_source.before[2] === nothing
    @test any(!iszero, s.fields.rho)
    result = check103(st, law; challenge = channel === :self || channel === :physical, opening)
    println((; T, D, shape, policy, channel, signed, result...))
    flush(stdout)
    if deep
        twin = cuda_electrostatic_host_snapshot(step!(make(nothing)))
        for i in eachindex(s.species)
            a, b = s.species[i], twin.species[i]
            @test a.id == b.id && a.tag == b.tag && a.weight == b.weight
            @test all(map((x, y) -> isapprox(x, y; atol = 128eps(T)), a.x, b.x))
            @test all(
                map(
                    (x, y) -> isapprox(x, y; atol = 128eps(T)),
                    something(s.coulomb_source.before[i], a.v),
                    b.v,
                ),
            )
        end
        @test s.fields.rho ≈ twin.fields.rho atol = 128eps(T)
        signed && @test isequal(s.fields, twin.fields)
        step!(st)
        check103(st, law)
        init!(st)
        step!(st)
        @test cuda_electrostatic_host_snapshot(st).coulomb_source.phase.transfer.epoch == 1
        check103(st, law)
    end
end
function edge103(; dry = false)
    n = (5, 3, 4)
    L = (7.0f0, 7.0f0, 2.5f0)
    ps = ParticleSet{3,Float32}(4; q = 0.0f0, m = 1.0f0)
    ps.weight .= 1
    ps.x[1] .= (4.2f0, 4.5f0, 0.0f0, 0.25f0)
    ps.x[2] .= (prevfloat(7.0f0), 6.5f0, 1.0f0, 1.5f0)
    ps.x[3] .= 0.25f0
    ps.v[1][3] = -ldexp(1.0f0, -22)
    ps.v[3] .= (0.5f0, -0.5f0, 0.25f0, -0.25f0)
    law = (gcoeff = (0.5,), u_floor = 0.125, seed = SEED103, weight_policy = :equal)
    st = init!(
        cuda_electrostatic_stepper(
            n,
            L,
            [dev103(ps)];
            dt = 1.0f0 / 16,
            shape = PCS(),
            coulomb = dry ? nothing : law,
        ),
    )
    s = cuda_electrostatic_host_snapshot(step!(st))
    row = only(s.species)
    dx = s.configuration.dx
    @test row.x[1][1] / dx[1] == 3
    @test Float64(row.x[1][1]) / Float64(dx[1]) < 3
    @test row.x[2][1] / dx[2] == 3
    @test row.x[1][3] == 0 && s.offsets[1][1][3] == -ldexp(1.0, -26)
    @test filter(!isempty, owners103(row, n, dx, :none)) == [[3, 4], [1, 2]]
    @test filter(!isempty, owners103(row, n, dx, :wide)) == [[3, 4], [1], [2]]
    if !dry
        @test check103(st, law).nself == 2
        @test error103(s, ref103(s, law; fault = :wide)) > 1e-3
    end
end
