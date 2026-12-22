# Temporary: find the part of a kernel that the compiler of a virtual Apple GPU refuses.
const PARTS = ["add", "energy", "momentum", "momenta", "particle", "mark", "transfer", "bath"]
isempty(ARGS) && (println(join(PARTS, " ")); exit())
import Metal
using HybridPlasmaPIC
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICMetalExt)
const PART = Val(Symbol(only(ARGS)))

# Each part returns a value together with its validity.
work(::Val{:add}, x, y) = E._mes_add(x, y)
work(::Val{:energy}, x, y) =
    E._mes_bath_energy((x, y, x), (y, x, 2x), y, unsafe_trunc(Int32, x))
work(::Val{:momentum}, x, y) = E._mes_bath_momentum(x, y, y, unsafe_trunc(Int32, x))
function work(::Val{:momenta}, x, y)
    parts = map(d -> E._mes_bath_momentum(x, d * y, y, unsafe_trunc(Int32, x)), (0.5f0, 1.5f0))
    return sum(first, parts), all(last, parts)
end
function work(::Val{:particle}, x, y)
    delta, valid = E._mes_coulomb_particle_transfer((x, y, x), (y, x, 2x), y, x)
    return sum(delta), valid
end
work(::Val{:mark}, x, y) = work(Val(:particle), x, y)

function kernel(part, out, x, y)
    i = Int(Metal.thread_position_in_grid().x)
    @inbounds value, valid = work(part, x[i], y[i])
    @inbounds out[i] = valid ? value : -1.0f0
    return nothing
end
function marking(part, flag, out, x, y)
    i = Int(Metal.thread_position_in_grid().x)
    @inbounds value, valid = work(part, x[i], y[i])
    valid ? (@inbounds out[i] = value) : E._mes_mark!(flag)
    return nothing
end

private(a) = Metal.MtlArray{eltype(a),1,Metal.PrivateStorage}(a)
x, y = private(Float32[1, 2, 3, 4]), private(Float32[2, 3, 1, 2])
out = private(zeros(Float32, 4))
flag = Metal.MtlArray(UInt32[0])
triple() = (copy(x), copy(y), copy(x))
quad() = (copy(x), copy(y), copy(x), copy(y))
function launch()
    if PART === Val(:bath)
        arguments = (triple(), quad(), x, (y, x), y, 2.0f0, 0.5f0, 0.5f0)
        key = (UInt32(5), UInt32(6))
        words = (0x00010001, 0x00000001)
        Metal.@metal threads = 4 E._mes_bath_kick!(flag, 4, arguments..., key, words...)
    elseif PART === Val(:transfer)
        arguments = (quad(), triple(), triple(), y, 2.0f0)
        Metal.@metal threads = 4 E._mes_coulomb_transfer!(flag, 4, arguments...)
    elseif PART === Val(:mark)
        Metal.@metal threads = 4 marking(PART, flag, out, x, y)
    else
        Metal.@metal threads = 4 kernel(PART, out, x, y)
    end
    return Array(out)
end
try
    println("PROBE ", only(ARGS), " works ", launch())
catch err
    println("PROBE ", only(ARGS), " fails ", first(sprint(showerror, err), 3000))
    PART === Val(:bath) && exit()
    try
        Metal.@device_code_air launch()
    catch # The code is printed before the compilation fails again.
    end
end
