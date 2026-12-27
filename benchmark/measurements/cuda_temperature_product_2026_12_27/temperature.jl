# Use the old implementation to write and the candidate to read.
# Keep both processes on one physical NVIDIA device.
length(ARGS) in (2, 3) &&
    ARGS[1] in ("read", "write") &&
    (length(ARGS) == 2 || ARGS[1] == "read" && ARGS[3] == "sweep") ||
    error("usage: temperature.jl write|read DIR [sweep]")
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
using Serialization
const Q = Rational{BigInt}
function run(label, operator)
    if label == :rounding
        scale = 0x1.0p-500
        p = [scale, nextfloat(scale)]
        n = [nextfloat(scale), nextfloat(scale, 2)]
        dt = scale / 32
    else
        scale = label == :normal ? 1.0 : 0x1.0p-511
        x = 1.25 * 0x1.0p-28
        p = scale .* [1.0, 1 + 3x]
        n = scale .* [1 - x, 1 + 2x]
        dt = scale * (operator === :paired_faces ? 5 : 2)
    end
    delta = Float64(Q(p[2]) / Q(n[2]) - Q(p[1]) / Q(n[1]))
    expected = delta * (operator === :paired_faces ? 1 / 4 : pi^2 / 16)
    ps = ParticleSet{1,Float64}(2; m = 1024.0)
    ps.x[1] .= [0.0, 1.0]
    ps.weight .= n
    model = HybridModel(ConductingElectrons(2.0; κ = 0.125); nfloor = scale / 2)
    make() = init!(
        cuda_hybrid_stepper(
            (2,),
            (2.0,),
            model,
            resident(ps);
            dt,
            shape = NGP(),
            pe = resident(p),
            heat_operator = operator,
        ),
    )
    st = make()
    s = cuda_hybrid_host_snapshot(st)
    @test s.fields.n == n
    @test s.fields.pe == p
    rate = cu._ch_scope(st) do
        result = st.work.adiabatic.rates[1]
        @assert cu._cx_heat!(st, result, st.fields.pe, st.fields.n, st.fields.B)
        Array(result)
    end
    step!(st)
    k1 = Array(st.work.adiabatic.rates[1])
    advanced = cuda_hybrid_host_snapshot(st)
    stem = joinpath(ARGS[2], string(label) * "-" * string(operator))
    println(
        "case=",
        label,
        " op=",
        operator,
        " policy=",
        advanced.policy,
        " expected=",
        expected,
        " rate=",
        rate,
        " k1=",
        k1,
        " first_pressure=",
        advanced.fields.pe[1] / scale,
    )
    flush(stdout)
    if first(ARGS) == "write"
        save_checkpoint(stem * ".raw", st)
        archive_run(stem * ".archive", st; rng_seed = 0)
    else
        old = deserialize(stem * ".raw")
        @test old.policy === 1
        @test advanced.policy === 2
        for (read!, extension) in ((load_checkpoint!, ".raw"), (load_archive!, ".archive"))
            fresh = make()
            read!(fresh, stem * extension)
            restored = cuda_hybrid_host_snapshot(fresh)
            @test isequal(restored, (; old..., runtime = restored.runtime))
            @test step!(fresh; dt = 0.0) === fresh
            @test_throws "strict RK4 diffusion bound" step!(fresh; dt = max(10dt, 10scale))
            @test isequal(restored, cuda_hybrid_host_snapshot(fresh))
            save_checkpoint(stem * ".repeat", fresh)
            again = make()
            load_checkpoint!(again, stem * ".repeat")
            @test isequal(restored, cuda_hybrid_host_snapshot(again))
            step!(again)
            continued = cuda_hybrid_host_snapshot(again)
            @test continued.policy === 2
            @test continued.time == 2dt && continued.step == 2
            label === :endpoint && @test continued.fields.pe == advanced.fields.pe
            if label === :rounding
                @test step!(fresh; dt = 10dt) === fresh
                @test cuda_hybrid_host_snapshot(fresh).step == 2
            end
        end
        if label == :endpoint
            for (rec, pol) in ((old, 2), (advanced, 1), (advanced, 3))
                serialize(stem * ".bad", (; rec..., policy = pol))
                @test_throws ArgumentError load_checkpoint!(st, stem * ".bad")
                @test isequal(advanced, cuda_hybrid_host_snapshot(st))
            end
        end
    end
    @test isapprox(rate, [expected, -expected]; rtol = 8eps(Float64), atol = 0)
    @test isapprox(k1, [expected, -expected]; rtol = 8eps(Float64), atol = 0)
    @test advanced.fields.pe == (label == :rounding ? p : [prevfloat(scale), p[2]])
end
println(
    "Julia ",
    VERSION,
    " CUDA.jl ",
    pkgversion(CUDA),
    " ",
    CUDA.name(CUDA.device()),
    " threads ",
    Threads.nthreads(),
)
mkpath(ARGS[2])
@testset "Temperature product range" begin
    for op in (:paired_faces, :spectral), label in (:normal, :rounding, :endpoint)
        @testset "$op $label" begin
            run(label, op)
        end
    end
end


function temperature_range_kernel!(out, accepted, inputs, count)
    i = cu._ch_index()
    if i <= count
        @inbounds begin
            a, b, c, d = inputs[i]
            value, ok = cu._cx_deviation(a, b, c, d, false)
            out[i], accepted[i] = value, ok
        end
    end
    return nothing
end

function temperature_range()
    rows = NTuple{4,Float64}[]
    for k = 910:1022, e in (64, 128, 384, 500, 511)
        p, n = ldexp(1.0, e - k), ldexp(1.0, -e)
        push!(rows, (p, n, 2p, 2n))
        for x in (eps(), 1.25 * 0x1.0p-28, 0x1.0p-20, 0x1.0p-10)
            a, b, c, d = p * (1 + x), n * (1 + 2x), p, n * (1 + x)
            push!(rows, (a, b, c, d), (c, d, a, b))
        end
    end
    expected = [Float64(Q(a) / Q(b) - Q(c) / Q(d)) for (a, b, c, d) in rows]
    out = resident(zeros(length(rows)))
    accepted = resident(fill(false, length(rows)))
    data = resident(rows)
    CUDA.@cuda fastmath = false threads = 256 blocks = cld(length(rows), 256) temperature_range_kernel!(
        out,
        accepted,
        data,
        length(rows),
    )
    CUDA.synchronize()
    actual = Array(out)
    @test all(Array(accepted))
    @test all(isapprox.(actual, expected; rtol = 8eps(Float64), atol = 0))
    defects = [abs(a - b) / abs(b) for (a, b) in zip(actual, expected) if !iszero(b)]
    println("Exponent sweep rows=", length(rows), " maximum relative error=", maximum(defects))
end

if length(ARGS) == 3
    @testset "Exponent sweep" begin
        temperature_range()
    end
end
