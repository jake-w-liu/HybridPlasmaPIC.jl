module EndpointChecks
using HybridPlasmaPIC, Test, Serialization
import CUDA
# Independent Philox keyed block calculation and fixed-address OU transform.
function key(seed, family, epoch)
    function mix(x)
        x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
        x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
        x ⊻ (x >> 31)
    end
    k = mix(UInt64(seed) ⊻ 0x4850494350484c31)
    for y in (family, UInt64(epoch))
        k = mix((k + 0x9e3779b97f4a7c15) ⊻ y)
    end
    return k
end
function philox(k, block, channel, cell, step)
    a, b, c, d = UInt64.((block, channel, cell, step))
    lo = UInt64(0xffffffff)
    x, y = k & lo, k >> 32
    for j = 1:10
        left = 0xd2511f53 * a
        right = 0xcd9e8d57 * c
        a, b, c, d = (right >> 32) ⊻ b ⊻ x, right & lo, (left >> 32) ⊻ d ⊻ y, left & lo
        x, y = (x + 0x9e3779b9) & lo, (y + 0xbb67ae85) & lo
    end
    return (a << 32) | b, (c << 32) | d
end
function normal(k, s, p, step, d)
    z, w = philox(k, d - 1, (s << 16) + s, p, step)
    u = Float64(z >> 11) * 2.0^-53
    u > 0 || error("need exceptional zero-uniform cases")
    v = Float64(w >> 11) * 2.0^-53
    sqrt(-2log(u)) * cospi(2v)
end
function pu_oracle(v, nu, h, temp, m, normal)
    coefficient = exp(-Float64(nu) * h)
    scale = sqrt(-expm1(-2Float64(nu) * h)) * sqrt(Float64(temp) / m)
    return coefficient * Float64(v) + scale * normal
end
function exact_delta(pops, v, w)
    Q = Rational{BigInt}
    r = zeros(Q, 4)
    for i in eachindex(pops)
        ps = pops[i]
        for d = 1:3, p in eachindex(ps.weight)
            mw = Q(ps.m) * Q(ps.weight[p])
            a = Q(v[i][d][p])
            b = Q(w[i][d][p])
            r[d+1] += mw * (b - a)
            r[1] += mw * (b^2 - a^2) / 2
        end
    end
    return Tuple(r)
end
function counts(s, dx, cells)
    bins = ntuple(i -> zeros(Int, cells), 2)
    for i = 1:2
        ps = s.species[i]
        for p in eachindex(ps.weight)
            c = ntuple(d -> min(cells[d], 1 + floor(Int, ps.x[d][p] / dx[d])), length(cells))
            bins[i][c...] += 1
        end
    end
    pairs = trips = visits = 0
    for (a, b) in zip(bins...)
        for n in (a, b)
            if isodd(n) && n >= 3
                trips += 1
                pairs += 3 + (n - 3) ÷ 2
            else
                pairs += n ÷ 2
            end
        end
        min(a, b) > 0 && (visits += max(a, b))
    end
    return pairs, trips, visits
end
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
snap(st) = cuda_electrostatic_host_snapshot(st)
const h = 1 / 64
const nx = (3, 4)
const f = (4.0, 0.0, 7.0, 0.0, 2.0)
const temp = 0.25
const reverse_order = :coulomb_then_bath
const forward_order = :bath_then_coulomb
function setup(T, order; empty = false)
    rows = map(1:5) do s
        n = empty ? 0 : (9, 11, 4, 3, 0)[s]
        ps = ParticleSet{2,T}(n; q = T((-1)^s), m = T(s))
        for j = 1:n
            ps.x[1][j] = T((j % 3) / 2 + (j % 2 == 1 ? 0.125 : 0.375))
            ps.x[2][j] = T((j % 5 == 0 ? 3 : 2) + j / 128)
            for d = 1:3
                ps.v[d][j] = T((2 * j - 10 + d - s) / 16)
            end
            ps.weight[j] = T(s == 3 && j == 1 ? 0 : j / 8)
            ps.id[j] = 100s + j
        end
        device(ps)
    end
    c = (;
        gcoeff = (0.25, 0.75, 0.0, 0.0, 0.4),
        cross = (; species = (1, 2), gcoeff = 0.125, pairing = :reuse),
        u_floor = 0.25,
        seed = 12,
        weight_policy = :stochastic,
    )
    b = (; frequency = f, temperature = temp, seed = 12)
    return cuda_electrostatic_stepper(
        nx,
        (T(1.5), T(4.0)),
        rows;
        dt = h,
        shape = NGP(),
        charge_sum = :signed_bins,
        velocity_bath = b,
        coulomb = c,
        source_order = order,
    )
end
function roles(st)
    a = UInt[]
    for (p, w) in zip(st.species, st.motion)
        for v in
            (p.x..., p.v..., w.x..., w.v..., w.bath.before..., w.bath.spare..., w.bath.transfer)
            isempty(v) || push!(a, UInt(pointer(v)))
        end
        w.coulomb === nothing && continue
        for v in (
            w.coulomb.before...,
            w.coulomb.after...,
            w.coulomb.transfer,
            w.coulomb.keys,
            w.coulomb.receipt,
            w.coulomb.offsets,
        )
            isempty(v) || push!(a, UInt(pointer(v)))
        end
    end
    @test length(a) == length(unique(a))
    sort!(a)
end
function verify_stage(st, T, order, last)
    s = snap(st)
    r = cuda_electrostatic_host_diagnostics(st)
    b = s.bath_source
    cp = s.coulomb_source.phase
    @test b.epoch ===
          cp.transfer.epoch ===
          cp.cross.transfer[1].epoch ===
          cp.cross.transfer[2].epoch
    @test b.previous_work === last.bath_source.total_work
    @test cp.transfer.previous_work === last.coulomb_source.phase.transfer.total_work
    @test b.previous_momentum === last.bath_source.total_momentum
    @test cp.transfer.previous_momentum === last.coulomb_source.phase.transfer.total_momentum
    @test (cp.pair_events, cp.triplets, cp.cross.pair_events) == counts(s, (T(0.5), T(1)), nx)
    v2 = map(p -> p.v, s.species)
    ba = s.bath_opening
    ca = s.coulomb_source.before
    v0 = map(eachindex(v2)) do i
        if order == reverse_order
            return something(ca[i], iszero(f[i]) ? v2[i] : ba[i])
        else
            return iszero(f[i]) ? something(ca[i], v2[i]) : ba[i]
        end
    end
    mid = map(eachindex(v2)) do i
        order == reverse_order ? (iszero(f[i]) ? v2[i] : ba[i]) : something(ca[i], v2[i])
    end
    old_b, new_b, old_c, new_c = order == reverse_order ? (mid, v2, v0, mid) : (v0, mid, mid, v2)
    k = key(UInt64(12), 0x4355444145534f55, b.epoch)
    for i = 1:5
        ps = s.species[i]
        @test length(ba[i][1]) == (f[i] > 0 ? length(ps.weight) : 0)
        @test (ca[i] !== nothing) == (i in (1, 2, 5))
        for d = 1:3, j in eachindex(ps.weight)
            # Verlet gathers the nearest node before and after the drift
            ia = ntuple(
                t ->
                    1 + mod(floor(Int, last.species[i].x[t][j] / T(t == 1 ? 0.5 : 1) + 0.5), nx[t]),
                2,
            )
            ib = ntuple(t -> 1 + mod(floor(Int, ps.x[t][j] / T(t == 1 ? 0.5 : 1) + 0.5), nx[t]), 2)
            kick = T(ps.q * h / (2ps.m))
            expected =
                last.species[i].v[d][j] +
                kick * last.fields.E[d][ia...] +
                kick * s.fields.E[d][ib...]
            @test v0[i][d][j] == expected
            if iszero(f[i]) || iszero(ps.weight[j])
                @test old_b[i][d][j] === new_b[i][d][j]
            else
                draw = normal(k, i, j, s.step, d)
                expected = T(pu_oracle(old_b[i][d][j], f[i], h, temp, Float64(ps.m), draw))
                @test isapprox(new_b[i][d][j], expected; atol = 32eps(T), rtol = 32eps(T))
            end
            if i in (3, 4)
                @test old_c[i][d][j] === new_c[i][d][j]
            end
        end
    end
    eb = exact_delta(s.species, old_b, new_b)
    ec = exact_delta(s.species, old_c, new_c)
    @test ec == (r.coulomb_source.last_exact_work, r.coulomb_source.last_exact_momentum...)
    @test map(+, eb, ec) == exact_delta(s.species, v0, v2)
    ledger(k) = (k.last_work, k.last_momentum...)
    @test all(abs.(Float64.(eb) .- ledger(b)) .<= 512eps(Float64))
    @test all(
        abs.(Float64.(ec) .- map(+, ledger(cp.transfer), map(ledger, cp.cross.transfer)...)) .<=
        512eps(Float64),
    )
    return s
end
function mixed(T, order)
    st = init!(setup(T, order))
    init!(st)
    s = snap(st)
    @test s.bath_source.epoch == 1
    @test s.schema == (order == reverse_order ? 13 : 11)
    @test cuda_electrostatic_host_diagnostics(st).coulomb_source.last_exact_work == 0
    ids = roles(st)
    for i = 1:7
        prev = s
        step!(st)
        s = verify_stage(st, T, order, prev)
        @test roles(st) == ids
    end
    cost = @timed for _ = 1:10
        step!(st)
    end
    println(
        "steady steps T=",
        T,
        " ",
        order,
        " t=",
        cost.time / 10,
        " allocations=",
        cost.bytes ÷ 10,
        " stable indexed leaves=",
        length(ids),
    )
    flush(stdout)
    @test roles(st) == ids
    s = snap(st)
    mktempdir() do dir
        raw = joinpath(dir, "test.raw")
        save_checkpoint(raw, st)
        branch = load_checkpoint!(setup(T, order; empty = true), raw)
        @test isequal(snap(branch), s)
        @test isequal(snap(step!(branch)), snap(step!(st)))
        old = snap(st)
        for mutation in (:epoch, :alias, :opening, :impulse)
            forged = deepcopy(s)
            if mutation === :epoch
                forged = (; forged..., bath_source = (; s.bath_source..., epoch = UInt64(2)))
            elseif mutation === :alias
                forged.bath_opening[1] = forged.coulomb_source.before[1]
            elseif mutation === :opening
                forged.bath_opening[3][3][2] += T(0.125)
            else
                u = s.bath_source
                last_work = u.last_work + 1
                forged = (;
                    forged...,
                    bath_source = (; u..., last_work, total_work = u.previous_work + last_work),
                )
            end
            serialize(raw, forged)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snap(st), old)
        end
        w = st.motion[1]
        st.motion[1] = (; w..., bath = (; w.bath..., spare = w.coulomb.after))
        try
            @test_throws ArgumentError step!(st)
        finally
            st.motion[1] = w
        end
        @test isequal(snap(st), old)
        st.busy[] = true
        try
            @test_throws ArgumentError step!(st)
        finally
            st.busy[] = false
        end
        @test isequal(snap(st), old)
        @test isequal(snap(step!(branch)), snap(step!(st)))
    end
end
@testset "Additional oracles" begin
    function independent_pair(T, order, physical)
        h = 1 / 64
        n = (2, 2, 2)
        L = (T(8), T(4), T(1))
        cphys = (
            coulomb_log = 0.9 * 2pi * 4 * 64,
            epsilon0 = 1.0,
            weight_to_number = 1.0,
            u_floor = 0.125,
            seed = 449,
        )
        cconst = (gcoeff = 0.9 * 64, u_floor = 0.125, seed = 449)
        c = physical ? cphys : cconst
        b = (; frequency = 32.0, temperature = 0.0, seed = 449)
        p = ParticleSet{3,T}(2; q = 1, m = 1)
        p.id .= (1, 2)
        p.weight .= 1
        p.x[1] .= (T(8 - 1 / 256), T(0.125))
        p.x[2] .= 3
        p.x[3] .= 0.75
        p.v[1] .= (0.5, -0.5)
        for d = 2:3
            fill!(p.v[d], zero(T))
        end
        st = init!(
            cuda_electrostatic_stepper(
                n,
                L,
                device(p);
                dt = h,
                shape = PCS(),
                coulomb = c,
                velocity_bath = b,
                source_order = order,
            ),
        )
        s = snap(step!(st))
        @test all(a -> all(iszero, a), s.fields.E)
        @test s.species[1].x[1][1] == T(1 / 256)
        @test s.coulomb_source.phase.pair_events == 1
        @test s.coulomb_source.phase.triplets == 0
        # Closing cell (0,1,1) in zero-based indexing, linear ordinal 7.
        left = first(philox(key(449, 0x4355444145534353, 0), 0, 65537, 7, 1))
        sign_left = isodd(left) ? 1 : -1
        scatter = key(449, 0x4355444145534341, 0)
        u, v = philox(scatter, 0, 65537, 7, 1)
        w = first(philox(scatter, 1, 65537, 7, 1))
        open(a) = (Float64(a >> 12) + 0.5) / 2.0^52
        az = 2pi * open(w)
        speed = order == reverse_order ? 1.0 : Float64(T(exp(-0.5)))
        variance = 0.9 / speed^3
        if variance > 1
            cval = 2open(u) - 1
            sval = sqrt(1 - cval^2)
        else
            t = sqrt(-2variance * log(open(u))) * cos(2pi * open(v))
            cval = cos(2atan(t))
            sval = sin(2atan(t))
        end
        rotated = (cval, -sign_left * sval * sin(az), sval * cos(az))
        for d = 1:3, j = 1:2
            scatter_endpoint = T((j == 1 ? 0.5 : -0.5) * speed * rotated[d])
            expected = order == reverse_order ? T(scatter_endpoint * exp(-0.5)) : scatter_endpoint
            @test isapprox(s.species[1].v[d][j], expected; atol = 16eps(T))
        end
    end
    @testset "Direct closing cell and independent collision laws" begin
        for T in (Float32, Float64),
            order in (reverse_order, forward_order),
            physical in (true, false)

            independent_pair(T, order, physical)
        end
    end
    function late_failure()
        p = ParticleSet{1,Float32}(2; q = 0, m = 1)
        p.x[1] .= 0.125f0
        p.v[1] .= (5.0f-33, -5.0f-33)
        b = (; frequency = 512.0, temperature = 0.0, seed = 1)
        c = (; gcoeff = 128.0, u_floor = 1.0, seed = 1)
        make() = cuda_electrostatic_stepper(
            (2,),
            (2.0f0,),
            device(p);
            dt = h,
            shape = NGP(),
            coulomb = c,
            velocity_bath = b,
            source_order = reverse_order,
        )
        st = init!(make())
        pristine = snap(st)
        before = snap(step!(st))
        ids = roles(st)
        @test before.coulomb_source.phase.pair_events == 1
        @test before.bath_source.last_work < 0
        mktempdir() do root
            file = joinpath(root, "accepted")
            save_checkpoint(file, st)
            for attempt = 1:3
                @test_throws "Cartesian electrostatic velocity bath" step!(st)
                @test isequal(snap(st), before)
                @test roles(st) == ids
                save_checkpoint(file, st)
                @test isequal(snap(load_checkpoint!(make(), file)), before)
            end
            k = typemax(UInt64)
            old = pristine.coulomb_source
            transfer = (; old.phase.transfer..., epoch = k)
            phase = (; old.phase..., transfer)
            forged = (;
                pristine...,
                coulomb_source = (; old..., phase),
                bath_source = (; pristine.bath_source..., epoch = k),
            )
            serialize(file, forged)
            @test isequal(snap(load_checkpoint!(st, file)), forged)
            @test_throws OverflowError init!(st)
            @test isequal(snap(st), forged)
        end
    end
    @testset "Overlapping late bath failure after an accepted witness" begin
        late_failure()
    end
    @testset "Independent mixed sources" begin
        for T in (Float32, Float64), order in (reverse_order, forward_order)
            mixed(T, order)
        end
    end
end


end
