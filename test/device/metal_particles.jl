# Particles on an Apple GPU: storage, exchange with the grid and motion.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/metal.jl")

# All values have few binary digits, so that most results are exact.
function cloud(::Val{D}, count; q = 3, m = 3 / 2) where {D}
    ps = ParticleSet{D,Float32}(count; q = Float32(q), m = Float32(m))
    for p = 1:count
        foreach(d -> ps.x[d][p] = mod(p * d, 11) / 8, 1:D)
        foreach(c -> ps.v[c][p] = (mod(p + 3c, 7) - 3) / 8, 1:3)
        ps.weight[p] = mod(p, 3) + 1
        ps.tag[p] = mod(p, 2)
    end
    return ps
end
arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
host(values) = map(Array, values)

@testset "Particles keep their content on the device" begin
    ps = cloud(Val(2), 5)
    device = copy_particles_to_backend(Val(:metal), ps)
    @test particle_storage_backend(device) == :metal
    @test all(a -> a isa Metal.MtlArray, arrays(device))
    @test all(a -> particle_array_backend(a) == :metal, arrays(device))
    back = copy_particles_to_host(device)
    @test arrays(back) == arrays(ps)
    @test (back.q, back.m) == (ps.q, ps.m)
    @test_throws "Scalar indexing" device.weight[1]
    double = ParticleSet{1,Float64}(1)
    @test_throws "requires Float32; got Float64" copy_particles_to_backend(Val(:metal), double)
    status = backend_memory_status(device)
    @test (status.backend, status.device_available) == (:metal, true)
    @test memory_pressure(status) === nothing
    @test !reclaim_backend_memory!(Val(:metal))
end

# The host computes the same dyadic sums without rounding.
@testset "Gather and deposit in $D dimensions with $shape" for D = 1:3,
    shape in (NGP(), CIC(), TSC())

    n, dx = (3, 4, 5)[1:D], (1.0f0, 0.5f0, 2.0f0)[1:D]
    g = FourierGrid(n, n .* dx)
    ps = cloud(Val(D), 60)
    # Every quarter of a cell occurs along each axis, also the middle between two nodes.
    for d = 1:D, p = 1:60
        ps.x[d][p] = mod(p * (1, 3, 7)[d], 4n[d]) * dx[d] / 4
    end
    device = resident(ps)
    fields = ntuple(c -> Float32.(reshape(mod.((1:prod(n)) .* (2c + 1), 31), n)), 3)
    expected, out = ntuple(_ -> zeros(Float32, 60), 3), ntuple(_ -> private(zeros(Float32, 60)), 3)
    gather_vector!(expected, fields, ps, g, shape)
    gather_vector!(out, map(private, fields), device, g, shape)
    @test host(out) == expected
    values = Float32.(mod.(1:60, 7) .- 3)
    sums, deposited = zeros(Float32, n), private(ones(Float32, n))
    deposit_scalar!(sums, ps, values, g, shape)
    deposit_scalar!(deposited, device, private(values), g, shape)
    @test Array(deposited) == sums
    D == 1 || continue
    empty = resident(cloud(Val(1), 0))
    deposit_scalar!(deposited, empty, private(Float32[]), g, shape)
    @test iszero(Array(deposited))
    few = private(zeros(Float32, 2))
    check_inputs(
        "out length must match" => () -> gather_scalar!(few, deposited, device, g, shape),
        "field size must match" => () -> gather_scalar!(out[1], few, device, g, shape),
        "vals length must match" => () -> deposit_scalar!(deposited, device, few, g, shape),
        "out size must match" => () -> deposit_scalar!(few, device, out[1], g, shape),
    )
end

@testset "The nearest node changes in the middle of a cell" begin
    g, field = FourierGrid((4,), (4.0f0,)), private(Float32[1, 2, 3, 4])
    ps = cloud(Val(1), 4)
    ps.x[1] .= (prevfloat(0.5f0), 0.5f0, prevfloat(3.5f0), 3.5f0)
    out = private(zeros(Float32, 4))
    @test Array(gather_scalar!(out, field, resident(ps), g, NGP())) == [1, 2, 4, 1]
end

# With q/m*B*dt/2 = 1 the Boris rotation turns the velocity by a right angle about the field.
const DT = 1 / 4
const FIELD = 4 # The charge over the mass is two.
"Position and velocity after a step in a magnetic field along or against one axis."
function pushed(x, v, E, axis, sign)
    kick = E ./ 4
    u = v .+ kick
    j, k = mod1(axis + 1, 3), mod1(axis + 2, 3)
    turned = ntuple(c -> c == j ? sign * u[k] : c == k ? -sign * u[j] : u[c], 3)
    next = turned .+ kick
    return x .+ DT .* next[1:length(x)], next
end
row(a, p) = map(v -> Float64(v[p]), a)
# The kernels divide the particles into groups of at most 256.
const CLOUDS = ((1, 257), (2, 1), (2, 0), (3, 300))

@testset "A uniform push of $count particles in $D dimensions" for (D, count) in CLOUDS
    E = (1 / 2, -1 / 4, 3 / 4)
    for axis = 1:3, sign in (1, -1)
        ps = cloud(Val(D), count)
        device = resident(ps)
        B = ntuple(c -> c == axis ? sign * FIELD : 0, 3)
        @test push_uniform!(device, E, B, DT) === device
        rows = [pushed(row(ps.x, p), row(ps.v, p), E, axis, sign) for p = 1:count]
        x, v = host(device.x), host(device.v)
        @test all(p -> all(isapprox.(row(x, p), rows[p][1]; atol = 4eps(Float32))), 1:count)
        @test all(p -> all(isapprox.(row(v, p), rows[p][2]; atol = 4eps(Float32))), 1:count)
        @test host(arrays(device)[end-2:end]) == arrays(ps)[end-2:end]
    end
end

# 600 particles need several groups. Particles whose arrays overlap take another path.
@testset "A gathered push of $count particles, overlap = $overlap" for (D, count, overlap) in (
    (1, 257, false),
    (2, 600, false),
    (3, 100, false),
    (2, 300, true),
    (1, 0, false),
)
    ps = cloud(Val(D), count)
    device = resident(ps)
    overlap && (device.weight = device.v[3])
    E = ntuple(c -> Float32.(mod.((1:count) .* c, 5) ./ 4), 3)
    axis(p) = mod1(p, 3)
    B = ntuple(c -> Float32[c == axis(p) ? (-1)^p * FIELD : 0 for p = 1:count], 3)
    middle = ntuple(_ -> private(zeros(Float32, count)), D)
    @test push_gathered!(device, map(private, E), map(private, B), DT; xmid = middle) === device
    rows = [pushed(row(ps.x, p), row(ps.v, p), row(E, p), axis(p), (-1)^p) for p = 1:count]
    x, v, half = host(device.x), host(device.v), host(middle)
    @test all(p -> all(isapprox.(row(x, p), rows[p][1]; atol = 4eps(Float32))), 1:count)
    @test all(p -> all(isapprox.(row(v, p), rows[p][2]; atol = 4eps(Float32))), 1:count)
    # The middle lies between the old and the new position.
    @test all(1:count) do p
        all(isapprox.(row(half, p), (row(ps.x, p) .+ rows[p][1]) ./ 2; atol = 4eps(Float32)))
    end
    @test Array(device.id) == ps.id
end

@testset "A refused push changes nothing" begin
    vector(value = 0, count = 3) = private(fill(Float32(value), count))
    triple(value = 0) = ntuple(_ -> vector(value), 3)
    zero3 = (0, 0, 0)
    ps, middle = resident(cloud(Val(2), 3)), (vector(9), vector(9))
    before = host((arrays(ps)..., middle...))
    gathered(E, B = triple(); dt = DT, xmid = middle) = () -> push_gathered!(ps, E, B, dt; xmid)
    late = vector()
    copyto!(late, Float32[0, 0, Inf])
    uniform(; E = zero3, B = zero3, dt = DT) = () -> push_uniform!(ps, E, B, dt)
    for (message, operation) in (
        "must contain only finite values" => gathered((vector(), late, vector())),
        "must contain only finite values" => gathered(triple(), (vector(NaN), vector(), vector())),
        "E component length must match" => gathered((vector(), vector(), vector(0, 2))),
        "E[1] must not alias" => gathered((ps.v[2], vector(), vector())),
        "B[3] must not alias" => gathered(triple(), (vector(), vector(), ps.x[1])),
        "requires Metal fields" => gathered((zeros(Float32, 3), vector(), vector())),
        "requires Metal xmid storage" => gathered(triple(); xmid = (vector(), zeros(Float32, 3))),
        "must not alias particle storage" => gathered(triple(); xmid = (vector(), ps.weight)),
        "must not alias xmid[1]" => gathered(triple(); xmid = (middle[1], middle[1])),
        "requires dt = 0 or" => gathered(triple(); dt = floatmin(Float32)),
        "requires dt = 0 or" => uniform(dt = floatmin(Float32)),
        "dt must be finite" => uniform(dt = NaN),
        "E[2] must be finite" => uniform(E = (0.0, Inf, 0.0)),
        "finite q/m*dt*E/2" => uniform(E = (3e38, 0.0, 0.0), dt = 4),
        "well inside the Float32 range" => uniform(B = (0.0, 0.0, 1e25)),
    )
        @testset "$message" begin
            @test_throws message operation()
            @test isequal(host((arrays(ps)..., middle...)), before)
        end
    end
    for (q, m) in ((Inf, 1), (1, 0), (nextfloat(0.0f0), 1))
        broken = resident(cloud(Val(1), 2; q, m))
        start = host(arrays(broken))
        @test_throws ArgumentError push_uniform!(broken, zero3, zero3, DT)
        fields = ntuple(_ -> vector(0, 2), 3)
        @test_throws ArgumentError push_gathered!(broken, fields, fields, DT)
        @test host(arrays(broken)) == start
    end
end
