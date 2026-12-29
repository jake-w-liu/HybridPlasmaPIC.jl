# Exercise each rank-local kernel on physical device memory, independently
# of transport. The public stepper still requires distinct GPUs per node.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("This test needs an NVIDIA GPU")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function launch!(f, args...)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 64 blocks = 1 f(status, args...)
    return Array(status)
end

function slab_weight(shape, r)
    r = abs(r)
    shape isa CIC && return max(0.0, 1 - r)
    return r < 0.5 ? 0.75 - r^2 : max(0.0, 1.5 - r)^2 / 2
end

@testset "Two-cell CUDA slab with $shape in $T" for T in (Float64, Float32), shape in (CIC(), TSC())
    # Ties at both even and odd centers, a periodic exit and a right exit.
    positions = T[1/8, 1/2, 3/2, 15/8]
    weights = T[1/2, 1.0, 2.0, 4.0]
    x, w = dev(positions), dev(weights)
    geo = (T(8), one(T), 8, 1, 2, shape)
    counts = dev(zeros(Int64, 2))
    @test all(iszero, launch!(K._dcp_owned!, x, geo..., counts, 4))
    @test Array(counts) == [2, 2]
    @test launch!(K._dcp_owned!, dev(T[2.0]), geo..., counts, 1) == [1, 1, 1]
    @test Array(counts) == [2, 2]
    nodes = shape isa CIC ? (0:2) : (-1:3)
    reference =
        [-sum(slab_weight(shape, y - j) * a for (y, a) in zip(positions, weights)) for j in nodes]
    rho = dev(zeros(T, length(nodes)))
    @test all(iszero, launch!(K._dcp_charge!, rho, x, w, -one(T), geo..., 4))
    @test Array(rho) == reference
    @test sum(rho) == -sum(weights)
    owned = dev(zeros(T, 2))
    if shape isa CIC
        @test all(iszero, launch!(K._dcp_close_charge!, owned, rho, T(-1 / 8), T(1 / 4), 2))
        @test Array(owned) == reference[1:2] + [1 / 8, 1 / 4]
    else
        # Both incoming halos contribute to the last owned node.
        @test all(
            iszero,
            launch!(
                K._dcp_close_tsc_charge!,
                owned,
                rho,
                (T(-1 / 8), T(-1 / 2)),
                T(-1 / 16),
                T(1 / 4),
                2,
            ),
        )
        @test Array(owned) == reference[2:3] + [1 / 8, -5 / 16]
    end
    E = dev(T[1/2, 3/2])
    halo = (T(-1 / 2), T(5 / 2))
    v = dev(zeros(T, 4))
    @test all(iszero, launch!(K._dcp_finish!, v, x, E, T(-0.5), geo..., halo, 4))
    @test Array(v) == -0.5 .* (shape isa CIC ? [0.5, 0.5, 1.5, 1.5] : positions)
    vn = dev(T[-0.25, 0.0, 0.0, 0.25])
    xn = similar(x)
    masks = ntuple(_ -> dev(zeros(Int32, 4)), 3)
    @test all(
        iszero,
        launch!(K._dcp_drift!, xn, v, masks, x, vn, E, zero(T), one(T), geo..., halo, 4),
    )
    @test Array(xn) == [63 / 8, 1 / 2, 3 / 2, 17 / 8]
    @test Array(v) == Array(vn)
    @test map(Array, masks) == ([0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1])
    scan = map(cumsum, masks)
    send = ntuple(_ -> dev(zeros(UInt64, T === Float64 ? 7 : 4)), 2)
    id = dev(UInt64[2^53+1, 1, 2, typemax(UInt64)])
    tag = dev(UInt32[typemax(UInt32), 0, 3, 4])
    src = (xn, v, dev(T[-0.0, 1.0, -2.0, 3.0]), dev(T[1.0, -0.0, 2.0, -0.0]), w, id, tag)
    dest = map(similar, src)
    @test all(iszero, launch!(K._dcp_pack!, send, masks, scan, src..., 4))
    cfg = (transport = :cuda_stayers_packed_host_neighbor_migrants, dt = one(T))
    downloaded = sum(sizeof, map(Array, send))
    @test K._dcp_particle_staging(cfg, (2, 1)) ==
          (download = downloaded, exchange = downloaded, upload = sizeof(send[1]))
    @test K._dcp_particle_staging(cfg, (0, 0)) == (download = 0, exchange = 0, upload = 0)
    @test all(iszero, launch!(K._dcp_keep!, dest, masks, scan, src..., 4))
    for i = 1:2
        @test all(iszero, launch!(K._dcp_unpack!, dest, send[i], 1 + i, 1))
    end
    for c = 1:7
        @test isequal(Array(dest[c]), Array(src[c])[[2, 3, 1, 4]])
    end
    if T === Float64
        # Float32 uses all 32 tag bits without padding.
        corrupt = Array(send[1])
        corrupt[7] = UInt64(1) << 32
        @test launch!(K._dcp_unpack!, dest, dev(corrupt), 0, 1) == [1, 1, 7]
    end
    for c = 1:7
        @test isequal(Array(dest[c]), Array(src[c])[[2, 3, 1, 4]])
    end
    @test launch!(
        K._dcp_drift!,
        xn,
        v,
        masks,
        x,
        dev(T[0.5]),
        E,
        zero(T),
        one(T),
        geo...,
        halo,
        1,
    ) == [4, 1, 2]
end

@testset "A lost slab coordinate can carry charge and current" begin
    x, dx, weight = 0x1p-1000, 0x1p100, 0x1p970
    L, n = 8dx, 8
    Q = Rational{BigInt}
    @test iszero(x / dx)
    @test Float64(Q(weight) * Q(x) / Q(dx)^2) == 0x1p-230
    @test Float64(Q(weight) * Q(x) / Q(L)) == 0x1p-133
    cfg = (n = (n,), L = (L,), dx = (dx,))
    @test_throws "unsupported logical position" K._dcp_restart_cell(x, cfg)
    resolved = dx * floatmin()
    @test K._dcp_restart_cell(resolved, cfg) == K._dcp_restart_cell(-0.0, cfg) == 1
    rho, w = dev(zeros(5)), dev([weight])
    geo = (L, dx, n, 1, 4, CIC())
    @test launch!(K._dcp_charge!, rho, dev([x]), w, 1.0, geo..., 1) == [5, 1, 1]
    @test all(iszero, Array(rho))
    @test all(iszero, launch!(K._dcp_charge!, rho, dev([resolved]), w, 1.0, geo..., 1))
    @test Array(rho)[2] == 0x1p-152
    for shape in (CIC(), TSC())
        geom = (L, dx, n, 1, 4, shape)
        @test launch!(K._dcp_owned!, dev([x]), geom..., nothing, 1) == [1, 1, 1]
        @test all(iszero, launch!(K._dcp_owned!, dev([-0.0, resolved]), geom..., nothing, 2))
        field, halo = dev(zeros(4)), (0.0, 0.0)
        for (start, speed, code) in ((x, 0.0, 1), (0.0, x, 4))
            old, v = dev([start]), dev([speed])
            xn, vn = dev([-1.0]), dev([-1.0])
            masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
            args = (xn, vn, masks, old, v, field, 0.0, 1.0, geom..., halo, 1)
            @test launch!(K._dcp_drift!, args...) == [4, 1, code]
            owner, wind = dev(Int32[-1]), (dev([-1.0]), dev([-1.0]))
            args = (xn, vn, masks, owner, wind, old, v, w, field, 1.0, 0.0, 1.0, L, dx, n)
            tail = (dev([4, 8]), 0, 1, 4, shape, halo, 1)
            @test launch!(K._dcp_general_drift!, args..., tail...) == [4, 1, code]
            @test all(a -> only(Array(a)) == -1, (xn, vn, owner, wind...))
            @test all(a -> iszero(only(Array(a))), masks)
        end
    end
end

@testset "CIC exits through both faces into one remote cell" begin
    for (n, lo, hi) in ((2, 1, 1), (2, 2, 2), (3, 1, 2), (3, 2, 3))
        # Put the left departure first so that preserving source row order
        # across both directions would reverse the required arrival order.
        x = dev([lo - 7 / 8, hi - 1 / 8, lo - 1 / 2])
        v = dev([-0.25, 0.25, 0.0])
        xn, vn = similar(x), similar(v)
        masks = ntuple(_ -> dev(zeros(Int32, 3)), 3)
        mesh = (dev(zeros(hi - lo + 1)), 0.0, 1.0, Float64(n), 1.0, n, lo, hi, CIC(), (0.0, 0.0))
        @test all(iszero, launch!(K._dcp_drift!, xn, vn, masks, x, v, mesh..., 3))
        @test Array(xn) == mod.(Array(x) + Array(v), n)
        @test map(Array, masks) == ([0, 0, 1], [1, 0, 0], [0, 1, 0])
    end
end

@testset "Neighbor drift rounds once at the seam with $shape" for shape in (CIC(), TSC())
    Q = Rational{BigInt}
    for (lo, hi, x, v, lane) in (
        (1, 8, 3 * 0x1.0p-108, -nextfloat(0x1.0p-54), 2),
        (1, 8, 0.0, -0x1.0p-54, 1),
        (9, 16, prevfloat(1.0), 3 * 0x1.0p-54, 3),
    )
        # Rounding x + v before reducing the period puts the first
        # crossing back on cell one and loses the last one's low bits.
        exact = Float64(mod(Q(x) + Q(v), Q(1)))
        y = exact == 1.0 ? 0.0 : exact
        xn, vn = dev(zeros(1)), dev(zeros(1))
        masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
        mesh = (dev(zeros(8)), 0.0, 1.0, 1.0, 1 / 16, 16, lo, hi, shape, (0.0, 0.0))
        status = launch!(K._dcp_drift!, xn, vn, masks, dev([x]), dev([v]), mesh..., 1)
        @test all(iszero, status)
        @test only(Array(xn)) == y
        @test only(Array(vn)) == v
        @test map(a -> only(Array(a)), masks) == ntuple(i -> i == lane, 3)
    end
end

@testset "Slab drift checks the wrapped endpoint with $shape" for shape in (CIC(), TSC())
    Q = Rational{BigInt}
    # The unwrapped sum overflows or is negative and subnormal. All
    # displacements and wrapped coordinates are normal or zero.
    for (lo, hi, L, x, v, lane) in (
        (5, 8, floatmax(), prevfloat(floatmax()), 0x1.0p1019, 3),
        (1, 4, 1.0, floatmin(), -nextfloat(floatmin()), 1),
        (1, 4, 0x1.0p-1017, floatmin(), -0x1.8p-1022, 2),
    )
        exact = Float64(mod(Q(x) + Q(v), Q(L)))
        y = exact == L ? 0.0 : exact
        xn, vn = dev(zeros(1)), dev(zeros(1))
        masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
        mesh = (dev(zeros(4)), 0.0, 1.0, L, L / 8, 8, lo, hi, shape, (0.0, 0.0))
        @test abs(v) < L / 16
        status = launch!(K._dcp_drift!, xn, vn, masks, dev([x]), dev([v]), mesh..., 1)
        @test all(iszero, status)
        @test only(Array(xn)) == y
        @test only(Array(vn)) == v
        @test map(a -> only(Array(a)), masks) == ntuple(i -> i == lane, 3)
    end
    # A positive subnormal stays inside the interval and remains invalid.
    xn, vn = dev([-1.0]), dev([-1.0])
    masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
    mesh = (dev(zeros(4)), 0.0, 1.0, 1.0, 1 / 8, 8, 1, 4, shape, (0.0, 0.0))
    x, v = dev([nextfloat(floatmin())]), dev([-floatmin()])
    status = launch!(K._dcp_drift!, xn, vn, masks, x, v, mesh..., 1)
    @test status == [4, 1, 3]
    @test only(Array(xn)) == only(Array(vn)) == -1.0
    @test all(a -> all(iszero, Array(a)), masks)
end

@testset "Device prefix sum and periodic Gauss residual in $T" for T in (Float32, Float64)
    ρ = T[1.0, 2.0, -3.0, 0.0, 1.5, 3.0, -0.5, 4.0]
    field = T[]
    prefix = zero(T)
    dx = T(0.25)
    for slab in (1:3, 4:5, 6:8)
        q = dev(ρ[slab])
        buf = similar(q)
        @test all(iszero, launch!(K._dcp_scaled_sum_input!, buf, q, 8, length(q)))
        @test Array(buf) == ρ[slab] / 8
        @test all(iszero, launch!(K._dcp_gauss_increment!, buf, q, one(T), dx, length(q)))
        E = cumsum(buf)
        @test all(
            iszero,
            launch!(K._dcp_close_prefix!, E, first(slab), 8, prefix, zero(T), length(q)),
        )
        append!(field, Array(E))
        prefix += sum(buf)
    end
    @test field[end] == prefix == 0.0
    E = dev(field)
    @test all(iszero, launch!(K._dcp_field_mean!, E, sum(E) / 8, 8))
    @test iszero(sum(E))
    @test (Array(E) - circshift(Array(E), 1)) / dx == ρ .- 1.0
    # A nonzero tail correction must use global indices on the last slab.
    E = dev(T[1.0, 2.0, 3.0])
    @test all(iszero, launch!(K._dcp_close_prefix!, E, 6, 8, T(-2), one(T), 3))
    @test Array(E) == [-1.75, -0.875, 0.0]
end

function slab_residues!(status, output, cases)
    p = Int(CUDA.threadIdx().x)
    p <= length(cases) && (@inbounds output[p] = K._dcp_drift_residue(cases[p]...))
    return nothing
end

@testset "Arbitrary slab motion divides the original binary product" begin
    cases = [
        (0.25, -0.0, 1.0),
        (1.0, prevfloat(0x1p52), 1.0),
        (1.0, -0x1.0p52, 1.0),
        (nextfloat(1.0), prevfloat(1.0), 1.0),
        (nextfloat(1.0), 1.0 - eps(), 1.0),
        (floatmin(), 0.5, 1.0),
        (floatmin(), 1.0, 1.0),
        (0x1.4p520, -0x1.8p510, 0x1.6p1023),
        (floatmax(), floatmax(), 8.0),
    ]
    for exponent = -2:52
        push!(cases, (1.3, -ldexp(1.7, exponent), 2.1))
    end
    @test length(cases) == 64
    out = dev(fill((0.0, Int64(-1), false), length(cases)))
    @test all(iszero, launch!(slab_residues!, out, dev(cases)))
    Q = Rational{BigInt}
    for ((h, v, L), (r, turns, ok)) in zip(cases, Array(out))
        periods, rest = fldmod(Q(h) * abs(Q(v)), Q(L))
        admissible = periods < 2^52 && (iszero(rest) || rest >= Q(floatmin()))
        @test ok == admissible
        admissible || continue
        rounded = Float64(rest)
        @test (r, turns) == (rounded == L ? 0.0 : rounded, periods + (rounded == L))
    end
end

@testset "Arbitrary binary32 residue reaches the signed winding bound" begin
    T = Float32
    tiny = floatmin(T)
    # The third case is exactly halfway between tiny and prevfloat(tiny).
    cases = [
        (T(0.25), -zero(T), one(T)),
        (tiny, T(0.5), one(T)),
        (tiny, prevfloat(one(T)), one(T)),
        (tiny, one(T), one(T)),
        (one(T), T(2^52), one(T)),
        (one(T), prevfloat(T(2^52)), one(T)),
        (nextfloat(one(T)), one(T) - eps(T), one(T)),
        (T(0x1.4p70), T(-0x1.8p62), T(0x1.6p127)),
        (floatmax(T), floatmax(T), T(8)),
    ]
    for exponent = -2:52
        push!(cases, (1.3f0, -ldexp(1.7f0, exponent), 2.1f0))
    end
    @test length(cases) == 64
    out = dev(fill((0.0f0, Int64(-1), false), length(cases)))
    @test all(iszero, launch!(slab_residues!, out, dev(cases)))
    Q = Rational{BigInt}
    for ((h, v, L), (r, turns, ok)) in zip(cases, Array(out))
        periods, rest = fldmod(Q(h) * abs(Q(v)), Q(L))
        admissible = periods < 2^52 && (iszero(rest) || rest >= Q(tiny))
        @test ok == admissible
        admissible || continue
        rounded = Float32(rest)
        @test (r, turns) == (rounded == L ? 0.0f0 : rounded, periods + (rounded == L))
    end
end

module SlabReference
using HybridPlasmaPIC
include("../../benchmark/cuda_mpi_electrostatic/reference.jl")
end

@testset "Unpaired slab migration control overflows in $T" for T in (Float64, Float32)
    extent, _, endpoint = SlabReference.neutral_path(T)
    n = SlabReference.CELLS
    geo = (extent, extent / n, n, 1, n, TSC())
    x = dev(T[endpoint])
    weight = dev(T[SlabReference.neutral_weight(T)])
    key = dev(UInt64[0x0000000100000001]) # slot 1, row 1
    for s = 1:2
        rho = dev(zeros(T, n + 3))
        q = s == 1 ? -one(T) : one(T)
        pair = (rho, x, weight, dev(UInt64[s]), copy(x), key, zero(UInt64), 1, s, q)
        @test all(iszero, launch!(K._dcp_pair_charge!, pair..., geo..., 1))
        @test all(iszero, Array(rho))
        @test launch!(K._dcp_charge!, rho, x, weight, q, geo..., 1) == [5, 1, 1]
    end
end

@testset "Arbitrary motion at a seam or slab cut with $shape" for shape in (CIC(), TSC())
    # Unit period and timestep make the displacement exactly the input
    # velocity. Round the wrapped coordinate only after exact division.
    Q = Rational{BigInt}
    cuts = [2, 6, 12, 16]
    extent, start, endpoint = SlabReference.neutral_path()
    @test endpoint == Float64(mod(Q(start) + Q(extent) / 2, Q(extent)))
    @test endpoint != mod(start + extent / 2, extent)
    for (x, v) in (
        (start / extent, 0.5),
        (0.0, -0x1.0p-54),
        (3 * 0x1.0p-108, -nextfloat(0x1.0p-54)),
        (prevfloat(0.25), 0.875),
        (0x1.0p-54, -prevfloat(1.0)),
    )
        origin = searchsortedfirst(cuts, 1 + floor(Int, 16x))
        lower, upper = origin == 1 ? 1 : cuts[origin-1] + 1, cuts[origin]
        position, vx = dev(zeros(1)), dev(zeros(1))
        masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
        owner = dev(Int32[-1])
        winding = (dev(zeros(1)), dev(zeros(1)))
        status = launch!(
            K._dcp_general_drift!,
            position,
            vx,
            masks,
            owner,
            winding,
            dev([x]),
            dev([v]),
            dev([1.0]),
            dev(zeros(upper - lower + 1)),
            1.0,
            0.5,
            1.0,
            1.0,
            1 / 16,
            16,
            dev(cuts),
            origin - 1,
            lower,
            upper,
            shape,
            (0.0, 0.0),
            1,
        )
        @test all(iszero, status)
        turns, residue = fldmod(Q(x) + Q(v), Q(1))
        y = Float64(residue)
        if y == 1.0
            y, turns = 0.0, turns + 1
        end
        target = searchsortedfirst(cuts, 1 + floor(Int, 16y))
        @test only(Array(position)) == y
        @test only(Array(owner)) == target - 1
        @test only(Array(masks[2])) == (origin != target)
        @test only(Array(winding[1])) == turns
        @test only(Array(winding[2])) == Float64(turns + Q(y) - Q(x))
    end
end

@testset "Signed winding and direct migrant records with $shape in $T" for T in (Float32, Float64),
    shape in (CIC(), TSC())
    # Rank one owns cells 3:6. Cross both adjacent cuts, skip a rank, and
    # return to the starting owner after two whole periods.
    cuts = [2, 6, 12, 16]
    x = T[2.125, 2.25, 3.5, 4.625, 5.75, 5.875, 4.5]
    travel = T[-34.0, 31.0, 10.0, -13.0, 1.0, -4.0, 32.0]
    w = T[1.0, 2.0, 0.0, 0.125, 1.5, 0.75, 2.0]
    h, q, L = T(0.25), -one(T), T(16)
    E = dev(T[2.5, 3.5, 4.5, 5.5])
    electric = shape isa CIC ? floor.(x) .+ T(0.5) : x
    half = travel / h
    before = half .- (q * h / 2) .* electric
    n = length(x)
    position, vx = dev(zeros(T, n)), dev(zeros(T, n))
    masks = ntuple(_ -> dev(zeros(Int32, n)), 3)
    owner = dev(fill(Int32(-1), n))
    winding = (dev(zeros(n)), dev(zeros(n)))
    status = launch!(
        K._dcp_general_drift!,
        position,
        vx,
        masks,
        owner,
        winding,
        dev(x),
        dev(before),
        dev(w),
        E,
        q,
        q * h / 2,
        h,
        L,
        one(T),
        16,
        dev(cuts),
        1,
        3,
        6,
        shape,
        (T(1.5), T(6.5)),
        n,
    )
    @test all(iszero, status)
    wrapped = mod.(x .+ travel, L)
    targets = [searchsortedfirst(cuts, 1 + floor(Int, y)) - 1 for y in wrapped]
    @test Array(position) == wrapped
    @test Array(vx) == half
    @test Array(owner) == targets
    @test Array(masks[1]) == (targets .== 1)
    @test Array(masks[2]) == (targets .!= 1)
    @test Array(winding[1]) == q .* w .* floor.((x .+ travel) ./ L)
    @test Array(winding[2]) == q .* w .* travel ./ L
    ids = [typemax(UInt64) - UInt64(i) for i = 1:n]
    tags = [typemax(UInt32) - UInt32(i) for i = 1:n]
    migrants = findall(!=(1), targets)
    stride = T === Float64 ? 8 : 5
    packet = dev(zeros(UInt64, stride * length(migrants)))
    status = launch!(
        K._dcp_pack_routed!,
        packet,
        masks[2],
        cumsum(masks[2]),
        owner,
        position,
        vx,
        dev(fill(-zero(T), n)),
        dev(x),
        dev(w),
        dev(ids),
        dev(tags),
        n,
    )
    @test all(iszero, status)
    for (i, record) in zip(migrants, eachcol(reshape(Array(packet), stride, :)))
        expected = T[wrapped[i], half[i], -0.0, x[i], w[i]]
        if T === Float64
            @test isequal(reinterpret(Float64, record[1:5]), expected)
            @test record[6:8] == UInt64[ids[i], tags[i], targets[i]]
        else
            @test isequal(reinterpret(Float32, record[1:3])[1:5], expected)
            @test record[3] >> 32 == tags[i]
            @test record[4:5] == UInt64[ids[i], targets[i]]
        end
    end
    packed = (sent = length(migrants), packets = Array(packet))
    _, _, words = K._dcp_routed_send(packed, (size = length(cuts), rank = 1), T)
    cfg = (transport = :cuda_stayers_packed_host_rank_routed_migrants, dt = h)
    download, exchange = sizeof(packed.packets), sizeof(words)
    @test K._dcp_particle_staging(cfg, (packed.sent, 0)) == (; download, exchange, upload = 0)
    @test K._dcp_particle_staging(cfg, (0, packed.sent)) ==
          (download = 0, exchange = 0, upload = sizeof(dev(words)))
    @test download - exchange == sizeof(UInt64) * packed.sent
end

# One writer per slot isolates the addition from the choice of atomic order.
function add_to_slots!(status, rho, terms, shared, count)
    i = K._ch_index()
    if i <= count
        @inbounds value = Float64(terms[i])
        K._dcp_accumulate!(rho, shared ? 1 : i, value) || K._ch_flag!(status, 5, i, 1)
    end
    return nothing
end

@testset "Float32 slab accumulation through gradual underflow" begin
    tiny = floatmin(Float32)
    terms = Float32[]
    previous = Float32[]
    for e = -126:127, s in (-1, 1)
        a = ldexp(1.0f0, e)
        for z in (a, nextfloat(a), 1.5f0 * a, prevfloat(2.0f0 * a))
            t = s * z
            for x in (
                0.0f0,
                tiny,
                -tiny,
                prevfloat(tiny),
                -prevfloat(tiny),
                nextfloat(0.0f0),
                -nextfloat(0.0f0),
                t,
                -t,
                -prevfloat(t),
                -nextfloat(t),
            )
                isfinite(x) || continue
                push!(terms, t)
                push!(previous, x)
            end
        end
    end
    # At 2^-102 a negative subnormal can still change the rounded result.
    edge = Float32(0x1p-102)
    @test Float32(Float64(edge) - prevfloat(tiny)) == prevfloat(edge)
    state = (status = K._CHStatus(undef, 3), stream = CUDA.stream())
    function add!(rho, increments, shared)
        K._ch_launch!(
            state,
            "slab atomic additions",
            add_to_slots!,
            length(increments),
            rho,
            dev(increments),
            shared,
        )
        return Array(rho)
    end
    reference = Float32.(Float64.(previous) .+ Float64.(terms))
    @test isequal(add!(dev(previous), terms, false), reference)

    # One ordinary add and many small compare-and-swap updates contend for
    # the same word. Every partial sum is exact under every serialization.
    for s in (-1, 1), sign_tail in (-1, 1)
        increments = fill(sign_tail * Float32(0x1p-123), 4096)
        increments[2049] = s * Float32(0x1p-101)
        expected = Float32(sum(Float64, increments))
        @test only(add!(dev(zeros(Float32, 1)), increments, true)) == expected
    end
end

@testset "Float32 slab chart, atomic cancellation and endpoint range" begin
    for shape in (CIC(), TSC())
        geom = (1.0f0, 1.0f0 / 6, 6, 1, 3, shape)
        counts = dev(zeros(Int64, 3))
        @test all(iszero, launch!(K._dcp_owned!, dev(Float32[0.5]), geom..., counts, 1))
        @test Array(counts) == [0, 0, 1]
        @test launch!(K._dcp_owned!, dev([nextfloat(0.5f0)]), geom..., counts, 1) == [1, 1, 1]
    end
    geom = (4.0f0, 1.0f0, 4, 1, 2, CIC())
    rho = dev(zeros(Float32, 3))
    tiny = floatmin(Float32)
    function deposit(x, q)
        launch!(K._dcp_charge!, rho, dev(Float32[x]), dev(Float32[1]), q, geom..., 1)
    end
    @test all(iszero, deposit(0, nextfloat(tiny)))
    @test all(iszero, deposit(0, -tiny))
    @test reinterpret(UInt32, first(Array(rho))) == 1
    @test launch!(K._ch_vector_values!, (rho,), 3) == [2, 1, 1]
    @test deposit(0.5, tiny) == [5, 1, 1]
    @test launch!(
        K._dcp_finish!,
        dev(Float32[0]),
        dev(Float32[0]),
        dev(Float32[floatmax(Float32), 0]),
        2.0f0,
        geom...,
        (0.0f0, 0.0f0),
        1,
    ) == [4, 1, 2]
end
