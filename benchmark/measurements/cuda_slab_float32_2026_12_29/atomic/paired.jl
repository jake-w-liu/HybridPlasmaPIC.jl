# Measure two production deposit kernels on the same allocations in one process.
using HybridPlasmaPIC
import CUDA, MPI
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
@assert VERSION >= v"1.13" && CUDA.functional() && !MPI.Initialized()
CUDA.allowscalar(false)

module Original
import CUDA, HybridPlasmaPIC
const _CH = HybridPlasmaPIC
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
for f in (
    :_cye_charge_density,
    :_cye_grid_location,
    :_cye_product,
    :_cye_store,
    :_cye_tsc_node_weights,
    :_ch_flag!,
    :_ch_index,
    :_ch_zero,
)
    @eval const $f = K.$f
end
let root = get(ENV, "HPIC_REPOSITORY", pwd())
    spec = "930d6356c23bc637f5501b9c08fb062c3ddeb9b5:ext/cuda_mpi_electrostatic/kernels.jl"
    source = read(`git -C $root show $spec`, String)
    body, _ = split(source, "function _dcp_close_charge!")
    Base.include_string(@__MODULE__, body, spec)
end
end

# All terms are dyadic. For the clustered pattern there are 2048 markers
# at a node and 512 cells. Even the intermediate sums fit 24 bits.
function prepare(T, shape, mode)
    n = 512
    markers = mode === :short ? 16384 : 131072
    q = mode === :small ? -T(0x1p-96) : -one(T)
    x, w = zeros(T, markers), zeros(T, markers)
    expected = zeros(Float64, n + (shape isa CIC ? 1 : 3))
    for p = 0:markers-1
        c = mode === :cluster ? 8 * (p ÷ 2048) : p % n
        f = (2 * ((p ÷ 7) % 4) + 1) / 8
        x[p+1] = c + f
        w[p+1] = (1 + p % 4) / 1024
        for j in (shape isa CIC ? (c:c+1) : (round(Int, x[p+1])-1:round(Int, x[p+1])+1))
            d = abs((c + f) - j)
            coeff = shape isa CIC ? 1 - d : d <= 0.5 ? 0.75 - d * d : (1.5 - d)^2 / 2
            expected[j+(shape isa CIC ? 1 : 2)] += Float64(q) * w[p+1] * coeff
        end
    end
    @assert T.(expected) == expected
    rho = K._ch_device_vector(zeros(T, length(expected)))
    args = (rho, K._ch_device_vector(x), K._ch_device_vector(w), q, T(n), one(T), n, 1, n, shape)
    return markers, args, expected
end

function sample(st, f::F, markers, args, expected, batch) where {F}
    rho = first(args)
    fill!(st.status, Int64(0))
    seconds = CUDA.@elapsed begin
        for _ = 1:batch
            fill!(rho, zero(eltype(rho)))
            K._ch_enqueue!(st, "scatter", f, markers, args...)
        end
    end
    @assert all(iszero, Array(st.status)) && Array(rho) == expected
    wall = @timed begin
        fill!(rho, zero(eltype(rho)))
        K._ch_launch!(st, "scatter", f, markers, args...)
    end
    @assert Array(rho) == expected
    return (1.0e6 * seconds / batch, 1.0e6 * wall.time, wall.bytes)
end

function compare(T, shape, mode)
    st = (status = K._CHStatus(undef, 3), stream = CUDA.stream())
    markers, args, expected = prepare(T, shape, mode)
    batch = mode === :cluster ? 2 : 5
    before() = sample(st, Original._dcp_charge!, markers, args, expected, batch)
    after() = sample(st, K._dcp_charge!, markers, args, expected, batch)
    for _ = 1:3
        before()
        after()
    end
    GC.gc()
    for i = 1:31
        a, b = isodd(i) ? (before(), after()) : reverse((after(), before()))
        println(join((T, nameof(typeof(shape)), mode, markers, batch, i, a..., b...), ','))
    end
    flush(stdout)
end

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
println(
    "T,shape,mode,n,batch,pair,old_device_us,old_wall_us,old_bytes,new_device_us,new_wall_us,new_bytes",
)
for shape in (CIC(), TSC())
    for mode in (:short, :long, :cluster, :small)
        compare(Float32, shape, mode)
    end
    compare(Float64, shape, :long)
end
@assert !MPI.Initialized()
