# Fixed D1 experiment for the public MPI/CUDA integrator. This reference uses
# the package's integer Philox permutation and key derivation only. It has no
# decomposition, device kernels, prefix solve or checkpoint reader.
const CELLS = 32
const LENGTH = 16.0
const DX = LENGTH / CELLS
const DT = 1 / 32
const BACKGROUND = 1 / 64
const CHARGES = (-1.0, 1.0)
const MASSES = (1.0, 4.0)
const SEED = 0xbad12e346789abcd
const BATH = (frequency = (0.75, 0.375), temperature = 0.125, seed = SEED)
const PAIRS = (
    rate = 96.0,
    capacity = 11,
    weight = 1 / 256,
    velocity = (1.0, -0.125, 0.375),
    seed = SEED,
    tag = 0xf0010001,
)
const PHOTO = (
    hazard = 8.0,
    capacity = 31,
    weight = 1 / 256,
    photon_energy = 1.625,
    binding_energy = 1.0,
    seed = SEED,
    tag = 0xf0020002,
)

function experiment(schema)
    T = schema <= 20 ? Float64 : Float32
    family = T === Float64 ? schema : schema - 16
    shape = mod(schema - 1, 4) < 2 ? CIC() : TSC()
    migration = isodd(schema) ? :neighbor : :arbitrary
    source = (:bare, :velocity_bath, :pair_supply, :photoionization)[cld(family, 4)-1]
    options = (dt = DT, background_charge = BACKGROUND, shape = shape, migration = migration)
    source == :velocity_bath && (options = (; options..., velocity_bath = BATH))
    source == :pair_supply && (options = (; options..., pair_supply = PAIRS))
    source == :photoionization && (options = (; options..., photoionization = PHOTO))
    return (; schema, family, T, shape, migration, source, options)
end

struct Marker
    s::Int
    id::UInt64
    tag::UInt32
    x::Float64
    v::NTuple{3,Float64}
    w::Float64
end

cell(p) = 1 + floor(Int, p.x / DX)
uniform(ranks) = ntuple(i -> i * CELLS ÷ ranks, ranks)
owner(p, layout) = findfirst(>=(cell(p)), layout) - 1

function initial_rows(case)
    rows = Marker[]
    function add(s, x, vx; w = (1 + length(rows) % 3) / 1024)
        i = length(rows) + 1
        # Several IDs have identical low words. A row-index or truncated-ID
        # bath stream cannot reproduce the per-marker velocity oracle.
        id = 0x8000000000000000 | (UInt64(i) << 32) | UInt64(i % 7)
        v = (Float64(vx), (i % 5 - 2) / 8, (i % 3 - 1) / 16)
        push!(rows, Marker(s, id, typemax(UInt32) - UInt32(i), x, v, w))
    end
    for i = 0:15, j = 1:6
        add(1, DX * (i + j / 8), (j - 3) / 8)
    end
    for i = 0:3
        add(2, DX * (i + 0.5), -0.25)
    end
    # Cross every uniform cut in both directions, including the periodic seam.
    for i = 0:4:(CELLS-1)
        add(1, mod(DX * i - 1 / 16, LENGTH), 3.0)
        add(1, DX * i + 1 / 16, -3.0)
    end
    add(1, 0.125, -0.25; w = 0.0)
    if case.migration == :arbitrary
        add(1, 1.125, 704.0)
        add(1, 2.375, -1280.0)
    end
    return rows
end

function populations(T, rows, rank, ranks)
    return map(1:2) do s
        owned = filter(p -> p.s == s && owner(p, uniform(ranks)) == rank, rows)
        ps = ParticleSet{1,T}(length(owned); q = CHARGES[s], m = MASSES[s])
        for (i, p) in enumerate(owned)
            ps.x[1][i], ps.id[i], ps.tag[i], ps.weight[i] = p.x, p.id, p.tag, p.w
            for axis = 1:3
                ps.v[axis][i] = p.v[axis]
            end
        end
        ps
    end
end

# Periodic Green function with K[j] - K[j-1] = δ[j] - 1/N, sum K = 0.
function field(rows, shape)
    rho = fill(BACKGROUND, CELLS)
    for p in rows
        x = p.x / DX
        for j = 0:(CELLS-1)
            d = min(abs(x - j), CELLS - abs(x - j))
            w = if shape isa CIC
                max(0.0, 1 - d)
            elseif d <= 0.5
                0.75 - d^2
            else
                max(0.0, 1.5 - d)^2 / 2
            end
            rho[j+1] += w * p.w * CHARGES[p.s] / DX
        end
    end
    kernel(d) = (CELLS - 1 - 2 * mod(d, CELLS)) / (2 * CELLS)
    Ex = [DX * sum(kernel(i - j) * rho[j] for j in eachindex(rho)) for i = 1:CELLS]
    return (; rho, Ex)
end

function kick(p, Ex, shape)
    x = p.x / DX
    i = floor(Int, x)
    electric = if shape isa CIC
        Ex[i+1]
    else
        j = floor(Int, x - 0.5)
        f = x - j - 0.5
        (1 - f) * Ex[mod1(j + 1, CELLS)] + f * Ex[mod1(j + 2, CELLS)]
    end
    return p.v[1] + DT * CHARGES[p.s] / (2 * MASSES[p.s]) * electric
end

const KEY = (SEED % UInt32, UInt32(SEED >> 32))
word(a, b) = UInt64(a) << 32 | UInt64(b)
unit(a, b) = Float64(word(a, b) >> 11) * 0x1p-53
draw(id, attempt, channel) =
    HybridPlasmaPIC._philox4x32_10((id % UInt32, UInt32(id >> 32), UInt32(attempt), channel), KEY)

function optical_depth(slot)
    a, b, _, _ = draw(slot, 0, 0x50484f54)
    return -log((Float64(word(a, b) >> 12) + 0.5) * 0x1p-52)
end

# At dx = 1/256 the Float64 charge density overflows before weighting.
# Float32 evaluates in Float64 first. Even the smallest central TSC weight
# (1/2) must overflow the Float32 store for an unpaired marker.
neutral_weight(::Type{Float64}) = 0x1p1016
neutral_weight(::Type{Float32}) = Float32(0x1p121)

# At half a period the signed offset is exact for this 53-bit draw.
# Adding half a period before taking the residue can lose a coordinate bit.
function neutral_path(T = Float64)
    extent = T(1 / 8)
    a, b, _, _ = draw(UInt64(1), 1, 0x50414952)
    x = T(unit(a, b) * extent)
    half = extent / 2
    return extent, x, x >= half ? x - half : x + half
end

function photo_velocity(slot, s)
    # Photon excess 5/8 and reduced mass 4/5 give unit recoil momentum.
    for attempt = 0:typemax(UInt32)
        a, b, _, _ = draw(slot, attempt, 0x5245434f)
        axis = 1 + Int(a % 4)
        axis == 4 && continue
        v = (isodd(b) ? -1 : 1) * (s == 1 ? 1.0 : -0.25)
        return ntuple(i -> i == axis ? v : 0.0, 3)
    end
    error("Exhausted recoil samples")
end

function births(case, step, origin)
    photo = case.source == :photoionization
    cfg = photo ? PHOTO : PAIRS
    result = Marker[]
    for slot = 1:cfg.capacity
        due = photo ? optical_depth(slot) / PHOTO.hazard : slot / PAIRS.rate
        (step - 1) * DT < due <= step * DT || continue
        first = origin + UInt64(2 * slot - 1)
        a, b, _, _ = draw(photo ? UInt64(slot) : first, 1, 0x50414952)
        x = unit(a, b) * LENGTH
        for s = 1:2
            v = photo ? photo_velocity(slot, s) : PAIRS.velocity
            push!(result, Marker(s, first + UInt64(s - 1), cfg.tag, x, v, cfg.weight))
        end
    end
    return result
end

function bathe(p, step)
    iszero(p.w) && return p
    key = HybridPlasmaPIC._counter_cell_key(SEED, 0x44435045534f5531, 0)
    a = exp(-BATH.frequency[p.s] * DT)
    sigma = sqrt((1 - a^2) * BATH.temperature / MASSES[p.s])
    v = ntuple(3) do axis
        block = UInt32(p.s << 16 | (axis - 1))
        address = (block, p.id % UInt32, UInt32(p.id >> 32), UInt32(step))
        u, w, y, z = HybridPlasmaPIC._philox4x32_10(address, key)
        radius = unit(u, w)
        @assert radius > 0 # The fixed fixture does not need a redraw.
        a * p.v[axis] + sigma * sqrt(-2 * log(radius)) * cospi(2 * unit(y, z))
    end
    return Marker(p.s, p.id, p.tag, p.x, v, p.w)
end

function reference(case, steps)
    rows = initial_rows(case)
    origin = maximum(p -> p.id, rows)
    mesh = field(rows, case.shape)
    last_transfer = total = (0.0, 0.0, 0.0, 0.0)
    winding = (0.0, 0.0)
    born = latest = 0
    for step = 1:steps
        charge = current = 0.0
        moved = Marker[]
        for p in rows
            vx = kick(p, mesh.Ex, case.shape)
            x = p.x + DT * vx
            q = CHARGES[p.s] * p.w
            charge += q * floor(x / LENGTH)
            current += q * DT * vx / LENGTH
            v = (vx, p.v[2], p.v[3])
            push!(moved, Marker(p.s, p.id, p.tag, mod(x, LENGTH), v, p.w))
        end
        winding = (charge, current)
        mesh = field(moved, case.shape)
        rows = Marker[]
        last_transfer = (0.0, 0.0, 0.0, 0.0)
        for p in moved
            v = (kick(p, mesh.Ex, case.shape), p.v[2], p.v[3])
            closing = Marker(p.s, p.id, p.tag, p.x, v, p.w)
            if case.source == :velocity_bath
                closing = bathe(closing, step)
                dp = MASSES[p.s] * p.w .* (closing.v .- v)
                work = sum(dp .* (closing.v .+ v)) / 2
                last_transfer = last_transfer .+ (work, dp...)
            end
            push!(rows, closing)
        end
        total = total .+ last_transfer
        if case.source in (:pair_supply, :photoionization)
            added = births(case, step, origin)
            latest = length(added) ÷ 2
            born += latest
            append!(rows, added)
        end
    end
    return (; rows, mesh, origin, winding, last_transfer, total, born, latest)
end
