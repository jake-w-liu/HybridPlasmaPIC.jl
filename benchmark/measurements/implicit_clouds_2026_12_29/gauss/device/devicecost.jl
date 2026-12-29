module Narrow
using HybridPlasmaPIC, LinearAlgebra, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical CUDA")
CUDA.allowscalar(false)
@assert length(ARGS) == 2 && first(ARGS) in ("before", "after")
const baseline = first(ARGS) == "before"
const out = last(ARGS)
println((;
    baseline,
    VERSION,
    path = pathof(HybridPlasmaPIC),
    device = CUDA.name(CUDA.device()),
    cuda = pkgversion(CUDA),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(p) = ParticleSet{3,Float64}(
    map(dev, p.x),
    map(dev, p.v),
    dev(p.weight),
    dev(p.id),
    dev(p.tag),
    p.q,
    p.m,
)
function measure(f)
    r = @timed begin
        f()
        CUDA.synchronize()
    end
    return (r.time * 1000, r.bytes)
end
function one(control)
    n = (7, 11, 3)
    osc = control == :oscillator
    h = osc ? 1 / 8 : 1 / 4
    rows = ParticleSet{3,Float64}(osc ? prod(n) : 0; q = -1, m = 1)
    if osc
        for (i, I) in enumerate(CartesianIndices(n))
            for d = 1:3
                rows.x[d][i] = I[d] - 1
            end
            rows.weight[i] = 1
            rows.id[i] = i
            rows.v[2][i] = -1 / 8
        end
    end
    function build()
        return cuda_implicit_empic(
            n,
            Float64.(n),
            resident(rows);
            dt = h,
            c = 2,
            background_charge = osc ? 1.0 : 0.0,
            nonlinear_atol = osc ? 64eps() : 1e-10,
            constraint_atol = osc ? 256eps() : 1e-10,
        )
    end
    st = build()
    fresh = build()
    p = only(st.species)
    wave =
        [2eps(192.0) * cospi(2 * ((I[1] - 1) / 7 + (I[2] - 1) / 11)) for I in CartesianIndices(n)]
    function seed()
        for a in (st.fields.E..., st.fields.B...)
            fill!(a, 0.0)
        end
        if osc
            foreach(copyto!, p.x, rows.x)
            foreach(copyto!, p.v, rows.v)
        else
            fill!(st.fields.E[2], 192.0)
            copyto!(st.fields.B[3], wave)
        end
        CUDA.synchronize()
    end
    raw = joinpath(out, "cost-" * string(control) * (baseline ? "-before.raw" : "-after.raw"))
    prior = joinpath(out, "cost-" * string(control) * "-before.raw")
    hist = Any[]
    for k = 1:12
        seed()
        a = measure(() -> init!(st))
        b = measure(() -> step!(st))
        d = measure(() -> cuda_implicit_em_host_diagnostics(st))
        s = measure(() -> save_checkpoint(raw, st))
        l = measure(() -> load_checkpoint!(fresh, raw))
        if k > 3
            push!(hist, (a, b, d, s, l))
        end
        if k == 12
            snap = cuda_implicit_em_host_snapshot(st)
            @test isequal(snap, cuda_implicit_em_host_snapshot(fresh))
            if osc
                @test maximum(abs, snap.fields.E[2] .+ sin(2atan(h / 2)) / 8) <= 256eps()
            else
                @test snap.latest.gauss <= 1e-10
            end
            if !baseline
                load_checkpoint!(fresh, prior)
                @test isequal(snap, cuda_implicit_em_host_snapshot(fresh))
            end
            println((;
                control,
                n,
                step = snap.step,
                iterations = snap.latest.iterations,
                gauss = snap.latest.gauss,
                ampere = snap.latest.ampere,
                faraday = snap.latest.faraday,
            ))
        end
    end
    for (j, stage) in enumerate((:initialization, :advance, :diagnostics, :save, :restore))
        times = [r[j][1] for r in hist]
        bytes = [r[j][2] for r in hist]
        println((;
            control,
            stage,
            median_ms = sort(times)[5],
            median_bytes = sort(bytes)[5],
            times,
            bytes,
        ))
    end
    flush(stdout)
end
@testset "Matched device lifecycle" begin
    one(:oscillator)
    one(:oblique)
end
println((; peak = Sys.maxrss()))
end
