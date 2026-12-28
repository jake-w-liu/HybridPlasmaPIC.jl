using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() || error("physical CUDA unavailable")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println(
    "Julia ",
    VERSION,
    ", CUDA ",
    pkgversion(CUDA),
    ", ",
    CUDA.name(CUDA.device()),
    " via ",
    pathof(HybridPlasmaPIC),
)
flush(stdout)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function launch!(f, args...; n = 1)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 128 blocks = cld(n, 128) f(status, args...)
    return Tuple(Array(status))
end
function physical(shape, L, x, v, lo, hi)
    n = 8
    h = 1.0
    ps = ParticleSet{1,Float64}(1; q = 0.0, m = 1.0)
    ps.x[1][1] = x
    ps.v[1][1] = v
    cfg = K._dcp_seed_config((n,), (L,), [ps], h, 0, 2, :neighbor, shape, nothing)
    dx = only(cfg.dx)
    @assert abs(v) < dx / 2
    Q = Rational{BigInt}
    turns, rem = fldmod(Q(x) + Q(v), Q(L))
    y = Float64(rem)
    if y == L
        y = 0.0
        turns += 1
    end
    xn, vn = dev([-1.0]), dev([-1.0])
    masks = ntuple(_ -> dev(zeros(Int32, 1)), 3)
    electric = dev(zeros(hi - lo + 1))
    halo = (0.0, 0.0)
    old_valid = launch!(K._dcp_owned!, dev([x]), L, dx, n, lo, hi, shape, nothing, 1)
    ng = launch!(
        K._dcp_drift!,
        xn,
        vn,
        masks,
        dev([x]),
        dev([v]),
        electric,
        0.0,
        h,
        L,
        dx,
        n,
        lo,
        hi,
        shape,
        halo,
        1,
    )
    ng_x = only(Array(xn))
    ng_m = map(a -> only(Array(a)), masks)
    xa = dev([-1.0])
    owner = dev(Int32[-1])
    winding = (dev([0.0]), dev([0.0]))
    ag = launch!(
        K._dcp_general_drift!,
        xa,
        vn,
        masks,
        owner,
        winding,
        dev([x]),
        dev([v]),
        dev([0.0]),
        electric,
        0.0,
        0.0,
        h,
        L,
        dx,
        n,
        dev([4, 8]),
        Int(lo > 1),
        lo,
        hi,
        shape,
        halo,
        1,
    )
    println((;
        shape,
        L,
        x,
        v,
        dx,
        raw = x + v,
        y,
        old_valid,
        ng,
        ng_x,
        ng_m,
        ag,
        ag_x = only(Array(xa)),
        ag_owner = only(Array(owner)),
    ))
    flush(stdout)
    @test old_valid == ng == ag == (0, 0, 0)
    @test ng_x == only(Array(xa)) == y
    @test only(Array(owner)) == (y < L / 2 ? 0 : 1)
    return nothing
end
function probe_wrap!(status, out, cases, n)
    p = K._ch_index()
    if p <= n
        x, v, L = cases[p]
        out[p] = K._dcp_wrap_residue(x, abs(v), Int64(0), v < 0, L)
    end
    return nothing
end
function random_probe()
    rng = MersenneTwister(158)
    Q = Rational{BigInt}
    cases = NTuple{3,Float64}[]
    for i = 1:18000
        L = ldexp(1 + rand(rng), rand(rng, -850:1019))
        x =
            i % 7 == 0 ? prevfloat(L) :
            i % 3 == 0 ? ldexp(L * rand(rng), -rand(rng, 50:108)) : L * rand(rng)
        v =
            i % 7 == 1 ? -nextfloat(x) :
            i % 7 == 2 ? -ldexp(L, -54) : i % 7 == 3 ? -prevfloat(L / 2) : (rand(rng) * 2 - 1) * L
        abs(v) < L && x < L && push!(cases, (x, v, L))
    end
    out = dev(fill((0.0, Int64(0), false), length(cases)))
    @assert launch!(probe_wrap!, out, dev(cases), length(cases); n = length(cases)) == (0, 0, 0)
    bad = 0
    for ((x, v, L), (y, k, ok)) in zip(cases, Array(out))
        turns, rem = fldmod(Q(x) + Q(v), Q(L))
        expect = Float64(rem)
        if expect == L
            expect = 0.0
            turns += 1
        end
        if !(ok && expect == y && turns == k)
            bad += 1
            bad <= 5 && println("Mismatch ", (; x, v, L, y, k, expect, turns))
        end
    end
    @test length(cases) == 18000
    @test bad == 0
    println("Random wrap $(length(cases)) cases: $bad mismatches")
    flush(stdout)
end
@testset "Periodic range checks for CUDA slabs" begin
    for shape in (CIC(), TSC())
        physical(shape, floatmax(), prevfloat(floatmax()), 0x1.0p1019, 5, 8)
        physical(shape, 1.0, floatmin(), -nextfloat(floatmin()), 1, 4)
        physical(shape, 0x1.0p-1017, floatmin(), -0x1.8p-1022, 1, 4)
    end
    random_probe()
end
