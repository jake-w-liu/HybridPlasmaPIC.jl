# Run from the checkout root in a separate Julia process. The optional
# argument supplies the directory of the four hybrid extension files.
# Device launches run in serial order on ordinary host arrays. Nothing
# here measures a device or qualifies a particular atomic ordering.
module CPUReplay

using HybridPlasmaPIC, Serialization, Test

const root = dirname(dirname(pathof(HybridPlasmaPIC)))
const ext = joinpath(root, "ext")
const index = Ref(0)

# Use Julia arrays and run one kernel index at a time. The pointer operations
# implement the original serial order for each marker.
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

# Select only the shared helpers the hybrid implementation uses. The line
# ranges refer to the archived revision. All four hybrid files load in full.
function sections(path, ranges...)
    file = joinpath(ext, path)
    lines = readlines(file)
    for rows in ranges
        Base.include_string(@__MODULE__, join(lines[rows], "\n"), file)
    end
end

sections("HybridPlasmaPICMetalExt.jl", 95:97)
include(joinpath(ext, "metal_electrostatic/kernels.jl"))
sections("metal_electrostatic/evolution.jl", 7:11, 58:58, 63:65, 72:109, 252:284)
sections("metal_electrostatic/checkpoint.jl", 19:19, 44:58, 288:297)
sections("metal_maxwell_vacuum/evolution.jl", 1:1, 67:67, 146:150)
sections("metal_maxwell_vacuum/checkpoint.jl", 4:8)
sections("metal_yee_em/kernels.jl", 3:5, 9:20)
source = isempty(ARGS) ? joinpath(ext, "metal_hybrid") : only(ARGS)
for name in ("kernels", "spectral", "evolution", "checkpoint")
    include(joinpath(source, name * ".jl"))
end

function beam(n, q, d, v)
    ps = ParticleSet{1,Float32}(n; q = Float32(q), m = Float32(q))
    ps.x[1] .= 0:(n-1)
    ps.v[3] .= v
    ps.weight .= d / q
    ps.id .= (1:n) .+ (q - 1) * n
    return ps
end

function fresh(n; drift = false)
    ps = [beam(n, 1, 1, 1), beam(n, 2, drift ? 1 : 40, drift ? nextfloat(1.0f0) : 1.0f0)]
    model = HybridModel(IsothermalElectrons(0.0f0); η = 1 / 16)
    return metal_hybrid_stepper((n,), (Float32(n),), model, ps; dt = 1 / 32)
end

function observe(drift)
    st = fresh(8; drift)
    s = metal_hybrid_host_snapshot(st)
    field = first(s.friction.field[3])
    slips = [first(r[3]) for r in s.friction.slips]
    forces = (field .- slips) ./ 16
    println((; drift, field, slips, forces))
    step!(st)
    s = metal_hybrid_host_snapshot(st)
    mktempdir() do dir
        for damage in (:slip, :share)
            bad = deepcopy(s)
            if damage === :slip
                fill!(bad.friction.slips[1][3], 1)
            else
                fill!(bad.friction.parts[1], 2)
            end
            path = joinpath(dir, "raw")
            serialize(path, bad)
            other = fresh(8; drift)
            result = try
                load_checkpoint!(other, path)
                :accepted
            catch err
                err isa ArgumentError && occursin("species friction", err.msg) || rethrow()
                @assert isequal(
                    metal_hybrid_host_snapshot(other),
                    metal_hybrid_host_snapshot(fresh(8; drift)),
                )
                :rejected
            end
            println((; drift, damage, result))
        end
    end
end

function costs(n)
    st = fresh(n)
    for step = 0:1
        step > 0 && step!(st)
        s = metal_hybrid_host_snapshot(st)
        _mhy_replay_moments(s, st.shape)
        trials = [@timed _mhy_replay_moments(s, st.shape) for _ = 1:7]
        times_ms = round.(getproperty.(trials, :time) .* 1e3; digits = 4)
        bytes = getproperty.(trials, :bytes)
        println((; n, step, times_ms, bytes))
    end
end

println((; VERSION, threads = Threads.nthreads(), execution = Metal.device()))
foreach(observe, (false, true))
if isdefined(@__MODULE__, :_mhy_replay_moments)
    foreach(costs, (128, 8192))
end
end
