# Independent D1 solver for a three-node torus, unit cells, first-order cloud.
# Exact continuum k=±2π/3 spectral derivative gives the circulant Green matrix.
const H = 0.125
const K = 3
const BGS = 0.0625
const START = (UInt64(1) << 48) + 7
const DRIFT = (3 / 4, -1 / 2, 1 / 16)
const CHARGE = (-0.5, 0.5)
const MASS = (1.0, 4.0)
const RATE = (0.75, 2.5)
const PIN = 0x32a1947ace8512bc
const SYN = 0x139aded184512b56
const WT = 1 / 16
const PHCAP = 11
const PAIRCAP = 5
const PHOTO = (;
    photoionization = (;
        hazard = 5.0,
        capacity = PHCAP,
        weight = WT,
        photon_energy = 13 / 8,
        binding_energy = 1,
        seed = PIN,
        tag = 31,
    )
)
const PAIR = (;
    pair_supply = (;
        rate = 5.0,
        capacity = PAIRCAP,
        weight = WT,
        velocity = DRIFT,
        seed = PIN,
        tag = 31,
    )
)
const ORDERS = (:bath_then_birth, :birth_then_bath)

function initial_single(T, s, empty)
    x = s == 1 ? [1 / 64, 65 / 64] : [187 / 64]
    w = s == 1 ? [0.5, 0.0] : [0.75]
    v = s == 1 ? ([-1 / 4, 0.25], [0.2, 0.1], [0.5, -0.875]) : ([1 / 2], [-1 / 4], [-5 / 8])
    ids = s == 1 ? [START - 3, START - 1] : [START]
    rows = empty ? (1:0) : eachindex(x)
    return (;
        x = T.(x[rows]),
        w = T.(w[rows]),
        v = map(z -> T.(z[rows]), v),
        ids = ids[rows],
        tail = zeros(Float64, length(rows)),
        tags = zeros(UInt32, length(rows)),
    )
end
initial(T; empty = false) = ntuple(s -> initial_single(T, s, empty), 2)

pack(a, b) = (UInt64(a) << 32) | UInt64(b)
lo(z) = z % UInt32
hi(z) = (z >> 32) % UInt32
function randompair(seed, x, y, z, w)
    x, y, z, w = UInt32.((x, y, z, w))
    l, r = lo(seed), hi(seed)
    for _ = 1:10
        u = 0xd2511f53 * UInt64(x)
        v = 0xcd9e8d57 * UInt64(z)
        x, y, z, w = hi(v) ⊻ y ⊻ l, lo(v), hi(u) ⊻ w ⊻ r, lo(u)
        l += 0x9e3779b9
        r += 0xbb67ae85
    end
    pack(x, y), pack(z, w)
end
function mixed(z::UInt64)
    z = 0xbf58476d1ce4e5b9 * (z ⊻ z >> 30)
    z = 0x94d049bb133111eb * (z ⊻ z >> 27)
    z ⊻ z >> 31
end
const S1 = mixed(SYN ⊻ 0x4850494350484c31)
const S2 = mixed((S1 + 0x9e3779b97f4a7c15) ⊻ 0x4355444145534f55)
const KOU = mixed(S2 + 0x9e3779b97f4a7c15)
unit(u) = Float64(u >> 11) * 0x1p-53
function normal(i, k, j, d)
    a, b = randompair(KOU, d - 1, i * 65537, k, j)
    @assert unit(a) > 0
    sqrt(-2log(unit(a))) * cospi(2unit(b))
end
function stock(law)
    law === PAIR && return [(i / 5, i) for i = 1:PAIRCAP]
    return sort!([(let z = randompair(PIN, k, 0, 0, 0x50484f54)[1]
        -log((Float64(z >> 12) + 0.5) * 0x1p-52) / 5
    end, k) for k = 1:PHCAP])
end
function source(T, law, slot::Int, origin)
    id = origin + 2UInt64(slot) - UInt64(1)
    j = law === PHOTO ? UInt64(slot) : id
    x0 = T(K * unit(first(randompair(PIN, lo(j), hi(j), 1, 0x50414952))))
    x0 == K && (x0 = zero(T))
    if law === PAIR
        return (id, x0, (T.(DRIFT), T.(DRIFT)))
    end
    # Reduced mass 4/5 with excess 5/8 gives opposite unit momentum.
    for attempt = 0:99
        bits = first(randompair(PIN, lo(j), hi(j), attempt, 0x5245434f))
        axis = Int(hi(bits) % 4) + 1
        axis == 4 && continue
        sign = isodd(bits) ? -1 : 1
        v0 = ntuple(i -> ntuple(d -> T(d == axis ? (i == 1 ? sign : -sign / 4) : 0), 3), 2)
        return id, x0, v0
    end
    error("Unusually many axis draws")
end
function stencil(x)
    a = floor(Int, x)
    r = Float64(x) - a
    (mod(a, K) + 1, mod(a + 1, K) + 1, 1.0 - r, r)
end
function grid(r)
    rho = fill(BGS, K)
    for s = 1:2, (k, x) in enumerate(r[s].x)
        i, j, u, v = stencil(x)
        charge = CHARGE[s] * r[s].w[k]
        rho[i] += charge * u
        rho[j] += charge * v
    end
    E = sqrt(3) / (2pi) * (circshift(rho, +1) - circshift(rho, -1))
    (; rho, E)
end
function kick!(r, E, T, drift)
    for s = 1:2, k in eachindex(r[s].x)
        pop = r[s]
        x = pop.x[k]
        i, j, u, v = stencil(x)
        force = E[i] * u + E[j] * v
        pop.v[1][k] += T(H / 2 * CHARGE[s] / MASS[s]) * T(force)
        drift || continue
        adv = mod(Float64(x) + (pop.tail[k] + H * pop.v[1][k]), K)
        out = T(adv)
        pop.x[k] = out == K ? zero(T) : out
        pop.tail[k] = adv - Float64(out)
    end
end
function refstep!(r, T, law, order, j, temp, origin)
    kick!(r, grid(r).E, T, true)
    f = grid(r)
    kick!(r, f.E, T, false)
    births = [slot for (z, slot) in stock(law) if (j - 1) * H < z <= j * H]
    cutoff = length.(map(p -> p.w, r))
    for slot in births
        id, x, vel = source(T, law, slot, origin)
        for s = 1:2
            p = r[s]
            push!(p.x, x)
            push!(p.ids, id + UInt64(s - 1))
            push!(p.tags, 31)
            push!(p.w, T(WT))
            push!(p.tail, 0.0)
            for d = 1:3
                push!(p.v[d], vel[s][d])
            end
        end
    end
    raw = deepcopy(r)
    for s = 1:2
        p = r[s]
        size = order === :bath_then_birth ? cutoff[s] : length(p.w)
        damp = exp(-RATE[s] * H)
        sigma = sqrt((1 - damp^2) * temp / MASS[s])
        for k = 1:size, d = 1:3
            iszero(p.w[k]) && continue
            p.v[d][k] = T(damp * p.v[d][k] + sigma * normal(s, k, j, d))
        end
    end
    return (; f, raw, births, cutoff)
end
