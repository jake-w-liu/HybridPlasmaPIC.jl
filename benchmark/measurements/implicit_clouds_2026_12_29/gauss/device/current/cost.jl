include("head.jl")
module Independent
using Test, HybridPlasmaPIC
import CUDA
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{1,Float64}) = ParticleSet{1,Float64}(
    map(dev, p.x),
    map(dev, p.v),
    dev(p.weight),
    dev(p.id),
    dev(p.tag),
    p.q,
    p.m,
)
function makebeams(q, speed, W; n = 8, repeat = 1, m = 1.0, dir = 1)
    p = ParticleSet{1,Float64}(n * repeat; q, m)
    p.x[1] .= mod.((0:n*repeat-1), n)
    p.weight .= W
    p.v[dir] .= speed
    return resident(p)
end
function signed_current(sign)
    beams = [
        makebeams(sign, 1 / 8, 0.5; m = 0x1p79),
        makebeams(-sign, -1 / 8, 0.5; m = 0x1p79),
        makebeams(sign, 1 / 8, 0x1p65; m = 0x1p79),
        makebeams(-sign, 1 / 8, 0x1p65; m = 0x1p79),
    ]
    st = init!(cuda_implicit_electrostatic_stepper(8, 8.0, beams; dt = 1, mean_electric = 1))
    s = cuda_implicit_electrostatic_host_snapshot(step!(st))
    d = cuda_implicit_electrostatic_host_diagnostics(st)
    @show sign s.impulse s.fields d.latest
    flush(stdout)
end
function build(kind, n)
    p = makebeams(-1, 1 / 8, 1 / 4; n, repeat = 4, dir = kind == :ES ? 1 : 2)
    if kind == :ES
        return init!(
            cuda_implicit_electrostatic_stepper(
                n,
                Float64(n),
                [p];
                dt = 1 / 8,
                background_charge = 1.0,
            ),
        )
    end
    init!(cuda_implicit_empic((n,), (Float64(n),), p; dt = 1 / 8, background_charge = 1.0, c = 2))
end
function trace(st)
    run = CUDA.@profile external = false step!(st)
    d = run.device
    events = Dict{String,Tuple{Int,Int}}()
    for i in eachindex(d.name)
        name = strip(d.name[i])
        startswith(name, "[copy ") || continue
        before = get(events, name, (0, 0))
        events[name] = (before[1] + 1, before[2] + Int(d.size[i]))
    end
    @assert !isempty(events)
    println("events ", events)
end
function sample(f)
    t = CUDA.@timed f()
    return (t.time, t.cpu_bytes, t.gpu_bytes), t.value
end
function measure(kind, n)
    snap = kind == :ES ? cuda_implicit_electrostatic_host_snapshot : cuda_implicit_em_host_snapshot
    diagnostics =
        kind == :ES ? cuda_implicit_electrostatic_host_diagnostics :
        cuda_implicit_em_host_diagnostics
    med(r) = ntuple(d -> sort(map(x -> x[d], r))[(length(r)+1)÷2], 3)
    mktempdir() do dir
        path = joinpath(dir, "raw")
        st = build(kind, n)
        sample(() -> step!(st))
        sample(() -> diagnostics(st))
        sample(() -> save_checkpoint(path, st))
        sample(() -> load_checkpoint!(st, path))
        GC.gc(true)
        st = build(kind, n)
        for i = 1:4
            sample(() -> step!(st))
        end
        @show kind n
        trace(st)
        rows = [first(sample(() -> step!(st))) for i = 1:15]
        t = snap(st)
        @assert t.step == 20
        phase = 2t.step * atan(1 / 16)
        E = kind == :ES ? t.fields.Ex : t.fields.E[2]
        v = only(t.species).v[kind == :ES ? 1 : 2]
        errors = (
            maximum(abs, E .- sin(phase) / 8),
            maximum(abs, v .- cos(phase) / 8),
            maximum(abs, t.fields.rho),
        )
        @assert maximum(errors) < (kind == :ES ? 2e-10 : 1e-13)
        @show errors rows med(rows)
        for (name, f) in (
            (:setup, () -> build(kind, n)),
            (:diag, () -> diagnostics(st)),
            (:save, () -> save_checkpoint(path, st)),
            (:restore, () -> load_checkpoint!(st, path)),
        )
            sample(f)
            a = [first(sample(f)) for _ = 1:5]
            println("operation ", name, " median ", med(a), " raw ", a)
        end
        @assert isequal(snap(st), t)
        println("peak RSS ", Sys.maxrss())
        flush(stdout)
    end
end
if isempty(ARGS)
    for sign in (1, -1)
        signed_current(sign)
    end
    for kind in (:ES, :EM), n in (257, 1025)
        measure(kind, n)
    end
else
    include("paired.jl")
end
end
