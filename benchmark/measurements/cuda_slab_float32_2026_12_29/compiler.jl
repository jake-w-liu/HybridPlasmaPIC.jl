import CUDA
@assert VERSION >= v"1.13"
@assert CUDA.functional()
CUDA.allowscalar(false)
println((;
    julia = VERSION,
    cuda = pkgversion(CUDA),
    name = CUDA.name(CUDA.device()),
    mods = Base.JLOptions().use_compiled_modules,
    opt = Base.JLOptions().opt_level,
    check = Base.JLOptions().check_bounds,
))
println([
    (nameof(m), pkgversion(m)) for m in Base.loaded_modules_array() if
    nameof(m) in (:CUDACore, :GPUCompiler, :LLVM, :CUDA, :HybridPlasmaPIC)
])
function floor_kernel!(dest, x)
    @inbounds dest[1] = floor(x[1])
    return nothing
end
function independent(dest, x)
    CUDA.@cuda fastmath = false threads = 1 blocks = 1 floor_kernel!(dest, x)
    @assert only(Array(dest)) === one(eltype(x))
end
function report(f, name, T)
    try
        f()
        println((; name, T, status = :pass))
        flush(stdout)
        true
    catch err
        println((; name, T, status = :fail, error = nameof(typeof(err))))
        println(join(Iterators.take(eachline(IOBuffer(sprint(showerror, err))), 12), "\n"))
        flush(stdout)
        false
    end
end
passes = Bool[]
for T in (Float64, Float32)
    x = CUDA.CuArray(T[1.75])
    push!(passes, report("CUDA primitive floor", T) do
        independent(similar(x), x)
    end)
end
using HybridPlasmaPIC
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println((; project = basename(pkgdir(HybridPlasmaPIC))))
for T in (Float64, Float32)
    geom = (T(8), one(T), 8, 1, 2, CIC())
    x = CUDA.CuArray(T[1.75])
    counts = CUDA.CuArray(zeros(Int64, 2))
    status = CUDA.CuArray(zeros(Int64, 3))
    push!(
        passes,
        report("slab owner", T) do
            CUDA.@cuda fastmath = false threads = 1 blocks = 1 K._dcp_owned!(
                status,
                x,
                geom...,
                counts,
                1,
            )
            @assert Array(counts) == [0, 1] && all(iszero, Array(status))
        end,
    )
end
println((; passes))
@assert all(passes)
