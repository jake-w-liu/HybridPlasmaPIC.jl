using Random
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function wraps!(status, out, cases, n)
    i = K._ch_index()
    if i <= n
        @inbounds out[i] = K._dcp_general_wrap(cases[i]...)
    end
    return nothing
end
function endpoints(st)
    rng = Xoshiro(193771)
    n = 8193
    cases = map(1:n) do i
        lpower = rand(rng, -380:380)
        hpower = rand(rng, -300:300)
        L = ldexp(1 + rand(rng), lpower)
        x =
            mod(i, 4) == 0 ? ldexp(rand(rng), lpower - rand(rng, 45:108)) :
            mod(i, 4) == 1 ? prevfloat(L) : mod(i, 4) == 2 ? 0.0 : L * rand(rng)
        h = ldexp(1 + rand(rng), hpower)
        v = (isodd(i) ? 1 : -1) * ldexp(1 + rand(rng), lpower - hpower + rand(rng, -117:54))
        (x, h, v, L)
    end
    out = dev(fill((0.0, Int64(0), false), n))
    K._ch_launch!(st, "direct endpoint", wraps!, n, out, dev(cases))
    Q = Rational{BigInt}
    rejected = 0
    for ((x, h, v, L), (y, q, valid)) in zip(cases, Array(out))
        p, r = fldmod(Q(h) * abs(Q(v)), Q(L))
        if p >= 2^52
            @test !valid
            rejected += 1
            continue
        end
        @test valid
        k, rest = fldmod(Q(x) + signbit(v) * (-Q(Float64(r))) + (!signbit(v)) * Q(Float64(r)), Q(L))
        exact = Float64(rest)
        expected_q = k + (v < 0 ? -p : p) + (exact == L)
        @test y == (exact == L ? 0.0 : exact) && q == expected_q
    end
    println((; wraps = n, rejected))
end
function profile(f, label)
    f()
    GPU = CUDA.@allocated f()
    samples = [@timed f() for _ = 1:15]
    med = sort(map(a -> a.time, samples))[8]
    host = sort(map(a -> a.bytes, samples))[8]
    println((; label, median = med, host, GPU))
    flush(stdout)
end
function slab(st, shape, N)
    geo = (128.0, 1.0, 128, 1, 64, shape)
    halo = (-0.5, 64.5)
    X = [mod(7i, 64) + (mod(i, 2) == 0 ? 0.125 : 0.875) for i = 1:N]
    W = [mod(i, 4) / 8 for i = 1:N]
    V = [iseven(i) ? -0.25 : 0.25 for i = 1:N]
    x, v, w = map(dev, (X, V, W))
    ids = dev([UInt64(i) << 32 | 0x00000017 for i = 1:N])
    tags = dev(fill(typemax(UInt32), N))
    field = dev([i - 0.5 for i = 1:64])
    nx, nv = similar(x), similar(v)
    masks = ntuple(_ -> dev(zeros(Int32, N)), 3)
    nrho = shape isa CIC ? 65 : 67
    rho = dev(zeros(nrho))
    function charge!()
        fill!(rho, 0.0)
        K._ch_launch!(st, "charge", K._dcp_charge!, N, rho, x, w, -1.0, geo...)
    end
    charge!()
    expected = zeros(nrho)
    for p = 1:N
        i = floor(Int, X[p])
        for j = i-1:i+2
            r = abs(X[p] - j)
            a =
                shape isa CIC ? max(1 - r, 0.0) :
                (r <= 0.5 ? 0.75 - r * r : max(1.5 - r, 0.0)^2 / 2)
            a == 0.0 && continue
            expected[j+(shape isa CIC ? 1 : 2)] -= W[p] * a
        end
    end
    @test Array(rho) == expected
    @test sum(expected) == -sum(W)
    K._ch_launch!(st, "gather", K._dcp_finish!, N, fill!(nv, 0.0), x, field, 1.0, geo..., halo)
    @test Array(nv) == (shape isa CIC ? floor.(X) .+ 0.5 : X)
    p = dev(zeros(Int32, N))
    wind = (dev(zeros(N)), dev(zeros(N)))
    bounds = dev([64, 128])
    function motion!()
        K._ch_launch!(
            st,
            "drift",
            K._dcp_general_drift!,
            N,
            nx,
            nv,
            masks,
            p,
            wind,
            x,
            v,
            w,
            field,
            -1.0,
            0.0,
            1.0,
            128.0,
            1.0,
            128,
            bounds,
            0,
            1,
            64,
            shape,
            halo,
        )
    end
    motion!()
    @test Array(nx) == mod.(X .+ V, 128)
    @test Array(nv) == V
    @test Array(wind[2]) == -W .* V ./ 128
    @test Array(wind[1]) == -W .* floor.((X .+ V) ./ 128)
    remote = Array(nx) .>= 64.0
    @test Array(p) == remote && Array(masks[2]) == remote
    scan = cumsum(masks[2])
    number = count(remote)
    packed = dev(zeros(UInt64, 8number))
    function send!()
        K._ch_launch!(
            st,
            "pack",
            K._dcp_pack_routed!,
            N,
            packed,
            masks[2],
            scan,
            p,
            nx,
            nv,
            v,
            v,
            w,
            ids,
            tags,
        )
        Array(packed)
    end
    packets = send!()
    _, _, wire = K._dcp_routed_send((; sent = number, packets), (; size = 2, rank = 0))
    bytes = K._dcp_particle_staging(
        (; transport = :cuda_stayers_packed_host_rank_routed_migrants),
        (number, 0),
    )
    @test bytes == (; download = sizeof(packets), exchange = sizeof(wire), upload = 0)
    @test vec(reshape(wire, 7, :)[6, :]) == Array(ids)[remote]
    println((; shape, N, number, bytes))
    profile(charge!, (:scatter, shape, N))
    profile(motion!, (:drift, shape, N))
    profile(send!, (:pack_download, shape, N))
    if shape isa TSC
        velocities = (copy(v), copy(v), copy(v))
        key = HybridPlasmaPIC._counter_cell_key(UInt64(7), K._DCP_BATH_FAMILY, UInt64(0))
        work = dev(fill(ntuple(_ -> 0.0, 4), N))
        receipt = Vector{NTuple{4,Float64}}(undef, 1)
        function bath!()
            foreach(a -> copyto!(a, v), velocities)
            K._ch_launch!(
                st,
                "damping",
                K._dcp_bath_kick!,
                N,
                velocities,
                ids,
                w,
                2.0,
                0.5,
                0.0,
                key,
                UInt32(1) << 16,
                UInt32(1),
                work,
            )
            K._ces_bath_sum!(st, work, receipt)
        end
        got = bath!()
        @test all(a -> Array(a) == ifelse.(iszero.(W), V, V ./ 2), velocities)
        @test got == (-9 / 4 * sum(W .* V .^ 2), ntuple(_ -> -sum(W .* V), 3)...)
        profile(bath!, (:damping_and_reduction, N))
    end
end
function gauss(st)
    n = 8192
    R = [(iseven(j) ? 0.5 : -0.5) + 0.125 for j = 1:n]
    rho = dev(R)
    f = similar(rho)
    tmp = similar(rho)
    K._ch_launch!(st, "increments", K._dcp_gauss_increment!, n, tmp, rho, 0.125, 0.25)
    accumulate!(+, f, tmp)
    K._ch_launch!(st, "prefix", K._dcp_close_prefix!, n, f, 1, n, 0.0, 0.0)
    K._ch_launch!(st, "gauge", K._dcp_field_mean!, n, f, sum(f) / n)
    E = Array(f)
    @test (E .- circshift(E, 1)) ./ 0.25 == R .- 0.125
    @test sum(E) == 0.0 && sum(abs2, E) == n / 256
end
@testset "One-device independent endpoint and transfer checks" begin
    root_context, root_stream = CUDA.context(), CUDA.stream()
    st = (; status = dev(zeros(Int64, 3)), stream = CUDA.CuStream())
    K._ch_scope(root_context, st.stream) do
        endpoints(st)
        gauss(st)
        for shape in (CIC(), TSC()), n in (257, 65537)
            slab(st, shape, n)
        end
    end
    @test CUDA.context() == root_context && CUDA.stream() === root_stream
    @test_throws ArgumentError K._ch_scope(root_context, st.stream) do
        K._ch_launch!(
            st,
            "bad position",
            K._dcp_owned!,
            1,
            dev([0x1p-1000]),
            0x1p103,
            0x1p100,
            8,
            1,
            4,
            CIC(),
            nothing,
        )
    end
    @test CUDA.context() == root_context && CUDA.stream() === root_stream
    for file in ("run.jl", "checks.jl")
        tree = Meta.parseall(read(joinpath("benchmark", "cuda_mpi_electrostatic", file), String))
        invalid(e) = e isa Expr && (e.head in (:error, :incomplete) || any(invalid, e.args))
        @test !invalid(tree)
    end
end
