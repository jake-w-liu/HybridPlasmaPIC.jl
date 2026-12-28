# Use "probe" on either revision to display both independent failures.
# Use "write <directory>" at the baseline and "read <directory>" on
# the candidate to compare ordinary restarts across device versions.
using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
include("../../support/cuda_calls.jl")
@show VERSION Threads.nthreads() pkgversion(CUDA) CUDA.name(CUDA.device()) CUDA.driver_version() CUDA.runtime_version()

function constantprobe(n::NTuple{D}, T, shape = NGP()) where {D}
    L = T.(n)
    p = ParticleSet{D,T}(1; q = one(T), m = one(T))
    p.x[1][1] = 1
    p.weight[1] = 0
    st = cuda_electrostatic_stepper(
        n,
        L,
        device(p);
        dt = T(0.01),
        background_charge = inv(eps(T)),
        shape = shape,
    )
    init!(st)
    s = cuda_electrostatic_host_snapshot(st)
    f = haskey(s.fields, :Ex) ? s.fields.Ex : s.fields.E[1]
    peak = maximum(abs, f)
    step!(st)
    s = cuda_electrostatic_host_snapshot(st)
    println("constant n=", n, " ", T, " shape=", shape, " maxE=", peak, " v=", s.species[1].v[1][1])
    flush(stdout)
end
function seamprobe(T)
    ps = ParticleSet{1,T}(4)
    ps.x[1] .= T[prevfloat(T(-0.5)), T(-0.5), nextfloat(T(-0.5)), -eps(T)/8]
    g = FourierGrid((4,), (T(4),))
    field = device(T[0, 0, 0, 1])
    out = device(zeros(T, 4))
    for shape in (NGP(), CIC())
        gather_scalar!(out, field, device(ps), g, shape)
        println(
            "seam ",
            T,
            " ",
            shape,
            " result=",
            Array(out),
            " expected=",
            shape isa NGP ? T[1, 0, 0, 0] : -ps.x[1],
        )
    end
    flush(stdout)
end


snapshot(st) = cuda_electrostatic_host_snapshot(st)
function ordinary(n::NTuple{D}, T, shape, proper, write, dir) where {D}
    native = D == 1 && T === Float64 && shape isa CIC
    name = joinpath(dir, "saved-$(D)-$(T)-$(nameof(typeof(shape)))-$proper")
    m = write || (proper && native) ? 3 : 1
    ps = ParticleSet{D,T}(m; q = -one(T), m = one(T))
    for p = 1:m
        ps.weight[p] = T(p / 8)
        for i = 1:D
            ps.x[i][p] = T((p - 1) * n[i] / 3 + 0.125)
            ps.v[i][p] = T((p - 1) / 16)
        end
    end
    st = cuda_electrostatic_stepper(
        n,
        T.(n),
        device(ps);
        shape,
        dt = T(1 / 32),
        background_charge = T(1 / 16),
        charge_sum = proper && !native ? :signed_bins : nothing,
        relativistic_c = proper ? T(4) : nothing,
    )
    if write
        isfile(name * ".raw") && error("use a fresh directory")
        step!(init!(st))
        save_checkpoint(name * ".raw", st)
        archive_run(name * ".arc", st; rng_seed = 195)
        serialize(name * ".expected", (snapshot(st), snapshot(step!(st))))
    else
        a, b = deserialize(name * ".expected")
        for (restore!, suffix) in ((load_archive!, ".arc"), (load_checkpoint!, ".raw"))
            restore!(st, name * suffix)
            start = snapshot(st)
            after = snapshot(step!(st))
            @test isequal(merge(start, (; a.runtime)), a)
            @test isequal(merge(after, (; b.runtime)), b)
        end
    end
    println((; n, T, shape, proper, write, m))
    flush(stdout)
end
function histories(write, dir)
    mkpath(dir)
    @testset "Pre-projection CUDA histories" begin
        for T in (Float32, Float64),
            (n, shape) in (((7,), CIC()), ((7, 4), TSC()), ((7, 4, 3), PCS())),
            proper in (false, true)

            ordinary(n, T, shape, proper, write, dir)
        end
    end
end

if ARGS == ["probe"]
    for T in (Float32, Float64)
        seamprobe(T)
        for n in (5, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37, 43, 53, 71, 103)
            constantprobe((n,), T)
        end
        constantprobe((31, 4), T)
        constantprobe((31, 3, 3), T)
    end
    for n in (11, 17, 23, 31, 71)
        constantprobe((n,), Float64, CIC())
    end

elseif length(ARGS) == 2 && first(ARGS) in ("read", "write")
    histories(first(ARGS) == "write", last(ARGS))
else
    error("use probe, write DIRECTORY, or read DIRECTORY")
end
