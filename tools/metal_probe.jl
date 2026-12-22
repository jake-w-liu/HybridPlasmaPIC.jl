# Temporary: find the part of a kernel that the compiler of a virtual Apple GPU refuses.
const PARTS = [
    "ldexp",
    "product",
    "fraction",
    "momentum",
    "energy",
    "philox",
    "log",
    "cospi",
    "normal",
    "scale",
    "transfer",
    "bath",
    "energies",
    "momenta",
    "particle",
    "outputs",
]
isempty(ARGS) && (println(join(PARTS, " ")); exit())
import Metal
using HybridPlasmaPIC
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICMetalExt)
const PART = Val(Symbol(only(ARGS)))

work(::Val{:ldexp}, x, y) = ldexp(x, unsafe_trunc(Int32, y))
function work(::Val{:product}, x, y)
    return x * reinterpret(Float32, (unsafe_trunc(Int32, y) + Int32(127)) << 23)
end
work(::Val{:fraction}, x, y) = E._mes_bath_fraction(x)[1] * y
work(::Val{:momentum}, x, y) = E._mes_bath_momentum(x, y, 0.5f0, Int32(1))[1]
work(::Val{:energy}, x, y) = E._mes_bath_energy((x, y, x), (y, x, x), 0.5f0, Int32(1))[1]
work(::Val{:philox}, x, y) = E._mes_bath_uniform(words(x, y)[1])
words(x, y) = HybridPlasmaPIC._philox4x32_10(
    (reinterpret(UInt32, x), reinterpret(UInt32, y), UInt32(3), UInt32(4)),
    (UInt32(5), UInt32(6)),
)
work(::Val{:log}, x, y) = sqrt(-2.0f0 * log(x / 8))
work(::Val{:cospi}, x, y) = cospi(x) + sinpi(y)
work(::Val{:normal}, x, y) =
    sum(E._mes_bath_normal3((UInt32(5), UInt32(6)), UInt32(7), UInt32(1), UInt32(2)))

work(::Val{:scale}, x, y) = E._mes_bath_scale(x, unsafe_trunc(Int32, y))[1]
work(::Val{:energies}, x, y) =
    E._mes_bath_energy((x, y, x), (y, x, 2x), y, unsafe_trunc(Int32, x))[1]
work(::Val{:momenta}, x, y) =
    sum(d -> E._mes_bath_momentum(x, d * y, y, unsafe_trunc(Int32, x))[1], (0.5f0, 1.5f0, 3.0f0))
work(::Val{:particle}, x, y) =
    sum(E._mes_coulomb_particle_transfer((x, y, x), (y, x, 2x), y, x)[1])

function outputs(flag, transfer, before, after)
    i = Int(Metal.thread_position_in_grid().x)
    if !E._mes_failed(flag)
        @inbounds begin
            a = ntuple(d -> before[d][i], Val(3))
            b = ntuple(d -> after[d][i], Val(3))
            transfer[1][i], transfer[2][i], transfer[3][i], transfer[4][i] = (a..., sum(b))
        end
    end
    return nothing
end

function kernel(part, out, x, y)
    i = Int(Metal.thread_position_in_grid().x)
    @inbounds out[i] = work(part, x[i], y[i])
    return nothing
end

private(a) = Metal.MtlArray{eltype(a),1,Metal.PrivateStorage}(a)
x, y = private(Float32[1, 2, 3, 4]), private(Float32[2, 3, 1, 2])
out = private(zeros(Float32, 4))
flag = Metal.MtlArray(UInt32[0])
triple() = (copy(x), copy(y), copy(x))
quad() = (copy(x), copy(y), copy(x), copy(y))
try
    if PART === Val(:bath)
        arguments = (triple(), quad(), x, (y, x), y, 2.0f0, 0.5f0, 0.5f0)
        key = (UInt32(5), UInt32(6))
        Metal.@metal threads = 4 E._mes_bath_kick!(
            flag,
            4,
            arguments...,
            key,
            0x00010001,
            0x00000001,
        )
    elseif PART === Val(:transfer)
        Metal.@metal threads = 4 E._mes_coulomb_transfer!(
            flag,
            4,
            quad(),
            triple(),
            triple(),
            y,
            2.0f0,
        )
    elseif PART === Val(:outputs)
        Metal.@metal threads = 4 outputs(flag, quad(), triple(), triple())
    else
        Metal.@metal threads = 4 kernel(PART, out, x, y)
    end
    println("PROBE ", only(ARGS), " works ", Array(out))
catch err
    println("PROBE ", only(ARGS), " fails ", first(sprint(showerror, err), 3000))
end
