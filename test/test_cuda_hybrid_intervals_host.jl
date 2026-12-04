# Pure host admission for variable resident CUDA hybrid leapfrog intervals.
# Included by test_cuda_hybrid_host.jl. No context, device, stream, plan,
# CuArray or functional() call is made here.
module CUDAHybridIntervalHostTests
using Test
using HybridPlasmaPIC
import CUDA

const N, LENGTH, H, NB = 4, 4.0, 1 / 128, 2
const MODEL = HybridModel(IsothermalElectrons(1 / 16); nfloor = 1e-8)
const SCALARS = [(1.0, 1.0)]

metadata() = HybridPlasmaPIC.SpectralOperators._fourier_metadata((N,), (LENGTH,))

# Duck-typed destination: exactly the state properties `_ch_host_state` reads.
function destination(ext, shape)
    m = metadata()
    g = (n = (N,), L = (LENGTH,), dx = m.dx, gain = maximum(abs, m.kvec[1]), metadata = m)
    return (
        shape = shape,
        configuration = ext._ch_configuration(g, MODEL, H, NB, SCALARS, shape),
        g = g,
        dt = H,
        species = [nothing],
        scalars = SCALARS,
        model = MODEL,
    )
end

# Hand-built admissible payload; every array is freshly allocated so the
# payload passes the independence checks.
function payload(
    ext,
    st;
    schema,
    last,
    time,
    step = 2,
    offset = step == 0 ? 0.0 : -last / 2,
    legacy = false,
    interval_policy = :variable_leapfrog_average_kick,
)
    zero3() = (zeros(N), zeros(N), zeros(N))
    record = (
        x = ([0.5, 1.5, 2.5, 3.5],),
        v = (fill(1 / 64, 4), zeros(4), zeros(4)),
        weight = ones(4),
        id = UInt64[1, 2, 3, 4],
        tag = zeros(UInt32, 4),
        q = 1.0,
        m = 1.0,
    )
    fields = (
        n = ones(N),
        ui = zero3(),
        B = (fill(0.5, N), zeros(N), zeros(N)),
        E = zero3(),
        J = zero3(),
        pe = fill(1 / 16, N),
        gradp = (zeros(N),),
        ninv = ones(N),
    )
    runtime = (
        julia = "host",
        cuda = "host",
        cufft = "host",
        spectraloperators = "host",
        device_name = "host stand-in",
        device_capability = "none",
    )
    head = (
        integrator = :cuda_hybrid_d1,
        schema = schema,
        policy = ext._CH_POLICY,
        configuration = deepcopy(st.configuration),
        metadata = metadata(),
        initialized = true,
        primed = step > 0,
        time = time,
        step = step,
        last_dt = last,
    )
    interval = legacy ? NamedTuple() : (interval_policy = interval_policy,)
    tail = (
        velocity_phase = step == 0 ? :loaded_integer : :integer_fields_half_velocity,
        velocity_offset = offset,
        species = [record],
        fields = fields,
        floor_count = 0,
        runtime = runtime,
    )
    return merge(head, interval, tail)
end

@testset "Resident CUDA hybrid variable leapfrog interval admission" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    @test ext !== nothing
    Q = Rational{BigInt}

    # Serial HybridStepper kick: first step h, then last_dt/2 + h/2.
    for (a, b) in ((H, H / 2), (H / 2, 3H / 4), (3H / 4, H), (H, H))
        kick = ext._ch_kick_interval(true, a, b)
        @test kick === a / 2 + b / 2
        # Dyadic intervals make the average exact; independent rational oracle.
        @test Q(kick) == (Q(a) + Q(b)) / 2
        @test ext._ch_kick_interval(false, a, b) === b
    end

    # Any admitted interval is accepted without the old fixed-dt requirement;
    # the fixed form remains for the other CUDA families.
    @test ext._ch_duration(H / 2) === H / 2
    @test_throws ArgumentError ext._ch_duration(H / 2, H)
    @test ext._ch_fixed_step(3H / 4, NB) == (3H / 4, NB)
    # floatmin is normal, but its half-step is subnormal.
    @test_throws ArgumentError ext._ch_fixed_step(floatmin(Float64), NB)

    # Phase history follows the serial rule 0 < last_dt <= time.
    @test ext._ch_phase(true, true, 1.5H, 2, H / 2) === nothing
    @test ext._ch_phase(true, true, H, 3, H) === nothing
    @test_throws ArgumentError ext._ch_phase(true, true, H / 4, 2, H / 2)
    @test_throws ArgumentError ext._ch_phase(true, true, H, 2, nextfloat(0.0))
    @test_throws ArgumentError ext._ch_phase(true, true, H, 2, floatmin(Float64))
    @test_throws ArgumentError ext._ch_phase(true, true, H, 2, 0.0)
    @test_throws ArgumentError ext._ch_phase(true, false, H, 1, H)
    @test_throws ArgumentError ext._ch_phase(false, true, H, 1, H; ready = false)
    @test_throws ArgumentError ext._ch_phase(true, true, H, 1, Inf)

    cic = destination(ext, CIC())
    tsc = destination(ext, TSC())
    @test (ext._ch_schema(CIC()), ext._ch_schema(TSC())) == (3, 4)
    @test (ext._ch_legacy_schema(CIC()), ext._ch_legacy_schema(TSC())) == (1, 2)
    @test ext._ch_host_state(payload(ext, cic; schema = 3, last = H / 2, time = 1.5H), cic) ===
          nothing
    @test isequal(payload(ext, cic; schema = 3, last = H / 2, time = 1.5H).velocity_offset, -H / 4)
    @test ext._ch_host_state(
        payload(ext, cic; schema = 3, last = 0.0, time = 0.0, step = 0),
        cic,
    ) === nothing
    @test ext._ch_host_state(payload(ext, tsc; schema = 4, last = 3H / 4, time = 2H), tsc) ===
          nothing

    # Legacy fixed-interval payloads keep their old key set and semantics.
    legacy = payload(ext, cic; schema = 1, last = H, time = 2H, legacy = true)
    @test keys(legacy) == ext._CH_LEGACY_SNAPSHOT_KEYS
    @test ext._ch_host_state(legacy, cic) === nothing
    @test ext._ch_host_state(
        payload(ext, tsc; schema = 2, last = H, time = 2H, legacy = true),
        tsc,
    ) === nothing
    @test ext._ch_host_state(
        payload(ext, cic; schema = 1, last = 0.0, time = 0.0, step = 0, legacy = true),
        cic,
    ) === nothing
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 1, last = H / 2, time = 2H, legacy = true),
        cic,
    )

    # Velocity offset must be -last_dt/2, not -dt/2.
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 3, last = H / 2, time = 1.5H, offset = -H / 2),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 3, last = H, time = H / 2),
        cic,
    )

    # Each key layout admits only its own shape schema.
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 2, last = H, time = 2H, legacy = true),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 4, last = H, time = 2H),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 1, last = H, time = 2H),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 3, last = H, time = 2H, legacy = true),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, cic; schema = 3, last = H, time = 2H, interval_policy = :fixed),
        cic,
    )
    @test_throws ArgumentError ext._ch_host_state(
        payload(ext, tsc; schema = 3, last = H, time = 2H),
        tsc,
    )
    @test_throws ArgumentError ext._ch_host_state(Dict(:schema => 3), cic)
end
end
