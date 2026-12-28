# A separate UInt64 implementation. Keys and products are evaluated with
# explicit modular reduction in each round, independent of package routines.
function oracle(id, axis, tag)
    b = UInt64(2)^32
    u, v = divrem(UInt64(id), b)
    a, c, d, t = v, u, UInt64(axis), UInt64(tag)
    keyhi, keylo = divrem(seed, b)
    for round in UInt64.(0:9)
        h0, l0 = divrem(a * 0xd2511f53, b)
        h1, l1 = divrem(d * 0xcd9e8d57, b)
        lo = mod(keylo + round * 0x9e3779b9, b)
        hi = mod(keyhi + round * 0xbb67ae85, b)
        a, c, d, t = xor(h1, c, lo), l1, xor(h0, t, hi), l0
    end
    return a, c
end
function expected_x(id, axis, L::T) where {T}
    a, b = oracle(id, axis, 0x50414952)
    u = Float64(((a << 32) | b) >> 11) / 2.0^53
    x = T(Float64(L) * u)
    x == L ? zero(T) : x
end
function expected_depth(id)
    a, b = oracle(id, 0, 0x50484f54)
    -log((Float64(((a << 32) | b) >> 12) + 0.5) / 2.0^52)
end
function expected_v(id, speeds)
    attempt = 0
    while true
        a, b = oracle(id, attempt, 0x5245434f)
        axis = Int(mod(a, 4)) + 1
        if axis <= 3
            sign = isodd(b) ? -1 : 1
            return ntuple(i -> ntuple(d -> d == axis ? (3 - 2i) * sign * speeds[i] : 0.0, 3), 2)
        end
        attempt += 1
    end
end
function exact_energy(species)
    result = zero(Q)
    moment = fill(zero(Q), 3)
    for p in species, i in eachindex(p.id), d = 1:3
        z = Q(p.weight[i]) * Q(p.m) * Q(p.v[d][i])
        result += z * Q(p.v[d][i]) / 2
        moment[d] += z
    end
    result, Tuple(moment)
end
function check_draws(n, T, shape, kind, k)
    photo = kind == :photo
    dt = T(1 / 16)
    start = UInt64(2)^32 - 5
    settings =
        photo ? (; photoionization = (; photolaw..., capacity = k, birth_limit = k)) :
        (; pair_supply = (; pairlaw..., rate = k * 16, capacity = k, birth_limit = k))
    rows = seed_rows(n, T; counts = (1, 0), origin = start)
    fill!(rows[1].weight, zero(T))
    u = init!(setup(n, T, shape; rows, dt, settings...))
    ctx = (CUDA.context(), CUDA.stream())
    opening = snapshot(u)
    @test isequal(snapshot(step!(u; dt = 0)), opening)
    s = snapshot(step!(u))
    cfg = photo ? s.configuration.photoionization : s.configuration.pair_supply
    phase = photo ? s.photo_source.phase : s.pair_source
    @test phase.born == phase.last_born == k
    @test phase.initial_max_id == start + 1
    @test all(iszero, s.fields.rho)
    @test all(iszero, s.fields.E)
    @test s.schema == (photo ? 9 : 8)
    if photo
        @test all(r -> abs(r[1] - expected_depth(r[2])) <= 2eps(r[1]), s.photo_source.lifetimes)
        @test last.(s.photo_source.lifetimes) == sortperm([expected_depth(i) for i = 1:k])
    end
    slots = photo ? last.(s.photo_source.lifetimes) : collect(1:k)
    xs_ok = true
    vs_ok = true
    metadata_ok = true
    for (i, slot) in enumerate(slots)
        firstid = start + 2UInt64(slot)
        draw = photo ? slot : firstid
        expected = photo ? expected_v(slot, cfg.speeds) : (drift, drift)
        for z = 1:2
            p = s.species[z]
            j = i + (z == 1)
            metadata_ok &=
                p.id[j] == firstid + (z - 1) && p.tag[j] == cfg.tag && p.weight[j] == cfg.weight
            xs_ok &= all(d -> p.x[d][j] === expected_x(draw, d, s.configuration.L[d]), eachindex(n))
            vs_ok &= all(d -> p.v[d][j] === T(expected[z][d]), 1:3)
        end
    end
    @test metadata_ok
    @test xs_ok
    @test vs_ok
    K, P = exact_energy(s.species)
    r = diagnose(u)
    @test r.kinetic_energy == K
    if photo
        m = r.photoionization.total_transfer
        @test m.kinetic_energy == K && m.recoil_momentum_rounding == P
        @test m.recoil_energy_rounding >= 0
        @test m.binding_energy + K + m.recoil_energy_rounding == m.photon_energy_absorbed
    else
        m = r.pair_source.total_transfer
        @test m.kinetic_energy == K && m.momentum == P
    end
    step!(u)
    @test u.pair_supply.last_born == 0
    @test ctx == (CUDA.context(), CUDA.stream())
    return nothing
end
@testset "Independent Philox, namespace, lifetime, recoil and exact transfer $kind, $T" for kind in
                                                                                            (
        :pair,
        :photo,
    ),
    T in (Float32, Float64)

    for k in (0, 1, 255, 256, 257, 513)
        check_draws((4, 3, 2), T, PCS(), kind, k)
    end
end
flush(stdout)
