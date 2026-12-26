# Serial CPU reproducer for the source at dbd33219 and the associated repair.
# Run in a separate Julia process. This does not load Metal or qualify a GPU.
module CPUReplay

using HybridPlasmaPIC, Serialization, Test

const root = dirname(dirname(pathof(HybridPlasmaPIC)))
const ext = joinpath(root, "ext")
const index = Ref(0)

# Use Julia arrays and run one kernel index at a time. The pointer operations
# implement the original serial order for the single marker in this probe.
function update!(combine, ptr, operand)
    old = unsafe_load(ptr)
    unsafe_store!(ptr, combine(old, operand))
    return old
end

Base.@kwdef struct SerialRuntime
    thread_position_in_grid::Function = () -> (x = index[],)
    device::Function = () -> "CPU serial replay"
    synchronize::Function = () -> nothing
    atomic_load_explicit::Function = unsafe_load
    atomic_fetch_add_explicit::Function = (ptr, x) -> update!(+, ptr, x)
    atomic_fetch_or_explicit::Function = (ptr, x) -> update!(|, ptr, x)
end

# Snapshot provenance identifies the surrogate runtime by version 0.0.0.
Base.pkgversion(::SerialRuntime) = v"0.0.0"
const Metal = SerialRuntime()
const _MES = HybridPlasmaPIC
const _MESF = Vector{Float32}
const _MESI = Vector{UInt64}
const _MEST = Vector{UInt32}
const _MESFlag = _MEST
const _MESSharedF = _MESF
_metal_functional() = true
_mes_upload(a::Vector) = copy(a)

function _mes_storage_leaf(a, n, device; owner = "")
    @assert device == Metal.device() && a isa Vector && length(a) == n
end

function _mes_independent(arrays; owner = "")
    for i in eachindex(arrays), j = 1:(i-1)
        @assert !Base.mightalias(arrays[i], arrays[j])
    end
end

function _mes_launch!(st, kernel, count, args...)
    GC.@preserve st args begin
        for i = 1:count
            index[] = i
            kernel(st.flag, count, args...)
        end
    end
end

# Select only the shared helpers the Yee implementation uses. The line
# ranges refer to the archived revision. All three Yee files load in full.
function sections(path, ranges...)
    file = joinpath(ext, path)
    lines = readlines(file)
    for rows in ranges
        Base.include_string(@__MODULE__, join(lines[rows], "\n"), file)
    end
end

sections("HybridPlasmaPICMetalExt.jl", 95:97)
include(joinpath(ext, "metal_electrostatic/kernels.jl"))
sections(
    "metal_electrostatic/evolution.jl",
    7:11,
    58:58,
    63:65,
    72:78,
    252:284,
    422:435,
    475:491,
    526:546,
)
sections("metal_electrostatic/checkpoint.jl", 19:19, 44:58, 288:297)
include(joinpath(ext, "metal_maxwell_vacuum/evolution.jl"))
sections("metal_maxwell_vacuum/checkpoint.jl", 4:8)
include(joinpath(ext, "metal_yee_em/kernels.jl"))
include(joinpath(ext, "metal_yee_em/evolution.jl"))
include(joinpath(ext, "metal_yee_em/checkpoint.jl"))
include(joinpath(@__DIR__, "../../../test/device/support/metal_yee_origin.jl"))

function observe(saved)
    dest = origin_state(identity, saved.schema, saved.configuration.mean_electric_x)
    return mktempdir() do dir
        path = joinpath(dir, "raw")
        serialize(path, saved)
        try
            load_checkpoint!(dest, path)
        catch err
            err isa ArgumentError && occursin("restored synchronized phase", err.msg) || rethrow()
            return :rejected
        end
        @assert isequal(metal_yee_em_host_snapshot(dest), saved)
        return :accepted
    end
end

function observe_schema(schema)
    source = origin_state(identity, schema, 0.25f0)
    initial = metal_yee_em_host_snapshot(source)
    first = metal_yee_em_host_snapshot(step!(source))
    cfg = (; initial.configuration..., mean_electric_x = 0.0f0)
    seed = observe((; initial..., configuration = cfg))
    opening = observe((; first..., configuration = cfg))
    damaged = deepcopy(first)
    damaged.fields.E[2][1] += 0.25f0
    closing = observe(damaged)
    println((; schema, seed, opening, closing))
end

println((; VERSION, threads = Threads.nthreads(), execution = Metal.device()))
foreach(observe_schema, 1:6)
if isempty(ARGS)
    @testset "Serial CPU replay of the Yee source" begin
        check_metal_yee_origin(identity)
    end
elseif ARGS != ["observe"]
    error("Run without arguments to test, or with observe to print only the replay decisions.")
end

end
