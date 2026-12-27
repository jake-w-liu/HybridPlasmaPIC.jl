# julia +1.13.5 --startup-file=no --threads=1,0 --project=CURRENT costs.jl OLD_PROJECT
# OLD_PROJECT points to an unchanged source tree with a distinct temporary
# package UUID in its Project.toml and the test environment and manifest.
using TOML
import HybridPlasmaPIC
import CUDA
const After = HybridPlasmaPIC
const Before = let old = abspath(only(ARGS))
    uuid = TOML.parsefile(joinpath(old, "Project.toml"))["deps"]["HybridPlasmaPIC"]
    pushfirst!(LOAD_PATH, old)
    try
        Base.require(Base.PkgId(Base.UUID(uuid), "HybridPlasmaPIC"))
    finally
        popfirst!(LOAD_PATH)
    end
end
@assert Before !== After
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
for pkg in (Before, After)
    ext = Base.get_extension(pkg, :HybridPlasmaPICCUDAExt)
    @assert ext !== nothing
    println((; source = pathof(pkg), extension = pathof(ext)))
end
flush(stdout)

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function cases(pkg, common, dir)
    T = Float32
    n = (64, 64)
    P = pkg.ParticleSet{2,T}
    function ion(q)
        p = P(2prod(n); q = T(q), m = T(q))
        for (i, I) in enumerate(CartesianIndices(n)), b = 1:2
            k = 2(i - 1) + b
            p.x[1][k] = I[1] - 1
            p.x[2][k] = I[2] - 1
            p.weight[k] = T(b / q)
            p.v[3][k] = T((common || q == 1) ? b : -b)
        end
        ps = pkg.ParticleSet{2,T}
        return ps(
            map(device, p.x),
            map(device, p.v),
            device(p.weight),
            device(p.id),
            device(p.tag),
            p.q,
            p.m,
        )
    end
    model = pkg.HybridModel(pkg.IsothermalElectrons(zero(T)); η = T(1 / 16))
    build() = pkg.cuda_hybrid_stepper(
        n,
        map(T, n),
        model,
        [ion(1), ion(2)];
        dt = T(1 / 32),
        species_drag = :charge_weighted,
    )
    st = pkg.init!(build())
    a, b = joinpath(dir, "initial"), joinpath(dir, "primed")
    pkg.save_checkpoint(a, st)
    pkg.step!(st)
    pkg.save_checkpoint(b, st)
    dest = build()
    return operations(st, dest, pkg.step!, pkg.load_checkpoint!, a, b)
end
function operations(st, dest, advance, restore, a, b)
    return (
        step = () -> advance(st),
        initial = () -> restore(dest, a),
        primed = () -> restore(dest, b),
    )
end
function sample(f)
    CUDA.synchronize()
    r = CUDA.@timed f()
    return (us = 1e6 * r.time, host = Int(r.cpu_bytes), device = Int(r.gpu_bytes))
end
function trace(f, common, op, version)
    CUDA.synchronize()
    t = (CUDA.@profile external = false f()).device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(t.name)
        name = strip(t.name[i])
        startswith(name, "[copy ") || continue
        key = (name, Int(t.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @assert !isempty(counts)
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; common, op, version, direction, bytes, calls))
    end
    flush(stdout)
end
function measure(f, g, common, op)
    for _ = 1:3
        sample(f)
        sample(g)
    end
    for block = 1:4
        GC.gc()
        for j = 1:11
            flip = isodd(j + block)
            if flip
                a, b = sample(f), sample(g)
            else
                b, a = sample(g), sample(f)
            end
            println(
                join(
                    (common, op, block, j, flip, a.us, b.us, a.host, b.host, a.device, b.device),
                    '|',
                ),
            )
        end
        flush(stdout)
    end
    trace(f, common, op, :before)
    trace(g, common, op, :after)
end
for common in (true, false)
    mktempdir() do dir
        a = cases(Before, common, mkdir(joinpath(dir, "before")))
        b = cases(After, common, mkdir(joinpath(dir, "after")))
        for op in keys(a)
            measure(a[op], b[op], common, op)
        end
    end
end
