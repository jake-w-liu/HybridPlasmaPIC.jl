# counter_rng.jl (§5.3 particles/)
#
# Device-portable keyed Philox4x32-10 counter stream for per-cell, per-channel
# draws. The SHA-256 global collision stream (ext/pencil_collisional_pic.jl)
# hashes through heap buffers and cannot run in a GPU kernel. The stream here
# is isbits, allocation-free and exception-free in its kernel-callable core,
# and uses the same integer, uniform and Gaussian draw contract as that policy.
# It is not bitwise equal to the SHA policy. See docs/DEVICE_COUNTER_STREAM.md.

# Philox4x32 multipliers and Weyl key increments (Salmon et al., SC11;
# Random123 philox.h). These constants define the generator.
const _PHILOX4X32_M0 = 0xd2511f53
const _PHILOX4X32_M1 = 0xcd9e8d57
const _PHILOX4X32_W0 = 0x9e3779b9
const _PHILOX4X32_W1 = 0xbb67ae85

# ASCII "HPICPHL1": separates this key derivation from other seeded streams.
const _COUNTER_CELL_DOMAIN = 0x4850494350484c31
# Each species ordinal occupies 16 bits of the channel counter word: 2^16 - 1.
const _COUNTER_CELL_MAX_SPECIES = 65535

@inline function _philox_mulhilo(a::UInt32, b::UInt32)
    product = widemul(a, b)
    return (UInt32(product >> 32), product % UInt32)
end

@inline function _philox4x32_round(ctr::NTuple{4,UInt32}, k0::UInt32, k1::UInt32)
    hi0, lo0 = _philox_mulhilo(_PHILOX4X32_M0, ctr[1])
    hi1, lo1 = _philox_mulhilo(_PHILOX4X32_M1, ctr[3])
    return (hi1 ⊻ ctr[2] ⊻ k0, lo1, hi0 ⊻ ctr[4] ⊻ k1, lo0)
end

"""
    _philox4x32_10(ctr, key) -> NTuple{4,UInt32}

Philox4x32 with ten rounds. Round one uses `key`; each later round first adds
the Weyl increments to both key words with wrapping arithmetic. The function
allocates nothing and cannot throw, so kernels may call it directly. Word order
follows Random123: `ctr[i]` is `ctr.v[i-1]` and `key[i]` is `key.v[i-1]`.
"""
@inline function _philox4x32_10(ctr::NTuple{4,UInt32}, key::NTuple{2,UInt32})
    k0, k1 = key
    out = _philox4x32_round(ctr, k0, k1)
    for _ = 2:10
        k0 += _PHILOX4X32_W0
        k1 += _PHILOX4X32_W1
        out = _philox4x32_round(out, k0, k1)
    end
    return out
end

"""
    _CounterCellStream(key, channel, cell, step)

Immutable isbits stream for one (seed, family, epoch) key, one species channel,
one global cell and one source step. Block `n` of the stream is
`_philox4x32_10((n, channel, cell, step), key)`. Build it on the host with
`_counter_cell_stream`, which performs the admission checks; kernels
receive the constructed value.
"""
struct _CounterCellStream
    key::NTuple{2,UInt32}
    channel::UInt32
    cell::UInt32
    step::UInt32
    block_prefix::UInt32
    last_block::UInt32
    # Typed constructor only: `_counter_cell_stream` admits every word first.
    _CounterCellStream(key::NTuple{2,UInt32}, channel::UInt32, cell::UInt32, step::UInt32) =
        new(key, channel, cell, step, zero(UInt32), typemax(UInt32))
    # An admitted caller can reserve the high block bits for a domain whose
    # prefix and local block bits are disjoint.
    _CounterCellStream(
        key::NTuple{2,UInt32},
        channel::UInt32,
        cell::UInt32,
        step::UInt32,
        block_prefix::UInt32,
        last_block::UInt32,
    ) = new(key, channel, cell, step, block_prefix, last_block)
end

"""
    _CounterCursor(block, slot, output, exhausted)

Functional isbits position within a `_CounterCellStream`. `block` is the next
zero-based block to generate, `slot` counts the 64-bit words already taken from
the cached `output` block (2 means the cache is spent), and `exhausted` is a
sticky flag set when a draw needs a block beyond the stream's limit. A kernel never
throws on exhaustion; the host checks the flag after the kernel.
"""
struct _CounterCursor
    block::UInt64
    slot::UInt8
    output::NTuple{4,UInt32}
    exhausted::Bool
end

@inline _counter_cursor() = _CounterCursor(
    zero(UInt64),
    0x02,
    (zero(UInt32), zero(UInt32), zero(UInt32), zero(UInt32)),
    false,
)

"""
    _counter_cell_key(seed, family, epoch) -> NTuple{2,UInt32}

Host key derivation:
`k = _combine_seed(_combine_seed(_mix64(seed ⊻ DOMAIN), family), epoch)`, split
into `(low 32 bits, high 32 bits)`. Each step is a bijection of the field it
absorbs, so a change of any single field changes the key. Distinct triples can
still share a 64-bit key with probability about 2^-64 per pair.
"""
function _counter_cell_key(seed::Integer, family::Integer, epoch::Integer)
    s = _nonnegative_uint64("seed", seed)
    f = _nonnegative_uint64("family", family)
    e = _nonnegative_uint64("epoch", epoch)
    key = _combine_seed(_combine_seed(_mix64(s ⊻ _COUNTER_CELL_DOMAIN), f), e)
    return (key % UInt32, UInt32(key >> 32))
end

"""
    _counter_cell_stream(seed, family, epoch, step, global_cell, a, b)

Admit and build the counter stream for one cell and channel. `step` must lie
in `0:typemax(UInt32)`, `global_cell` in `1:typemax(UInt32)`, and the species
ordinals must satisfy `1 <= a <= b <= 0xffff`; violations raise
`ArgumentError`. Within one key the counter words `(block, a << 16 | b, cell,
step)` are therefore distinct for distinct inputs.
"""
function _counter_cell_stream(
    seed::Integer,
    family::Integer,
    epoch::Integer,
    step::Integer,
    global_cell::Integer,
    a::Integer,
    b::Integer,
)
    counter_step = _counter_cell_word("step", step, 0)
    key = _counter_cell_key(seed, family, epoch)
    return _counter_cell_stream(key, counter_step, global_cell, a, b)
end

function _counter_cell_stream(key::NTuple{2,UInt32}, counter_step::UInt32, global_cell, a, b)
    cell = _counter_cell_word("global cell", global_cell, 1)
    1 <= a <= b <= _COUNTER_CELL_MAX_SPECIES ||
        throw(ArgumentError("counter channel needs 1 <= a <= b <= 65535, got ($a, $b)"))
    channel = (UInt32(a) << 16) | UInt32(b)
    return _CounterCellStream(key, channel, cell, counter_step)
end

function _counter_cell_word(name::AbstractString, value::Integer, lower::Int)
    lower <= value <= typemax(UInt32) ||
        throw(ArgumentError("counter $name must lie in $lower:$(typemax(UInt32)), got $value"))
    return UInt32(value)
end

"""
    _counter_next(stream, cursor) -> (word::UInt64, cursor)

Return the next 64-bit word and the advanced cursor. Each block supplies
`output[1] << 32 | output[2]` and then `output[3] << 32 | output[4]`.
"""
@inline function _counter_next(stream::_CounterCellStream, cursor::_CounterCursor)
    cursor.exhausted && return zero(UInt64), cursor
    block = cursor.block
    slot = cursor.slot
    output = cursor.output
    if slot >= 0x02
        if block > stream.last_block
            return zero(UInt64), _CounterCursor(block, slot, output, true)
        end
        ctr = (stream.block_prefix | (block % UInt32), stream.channel, stream.cell, stream.step)
        output = _philox4x32_10(ctr, stream.key)
        block += one(UInt64)
        slot = 0x00
    end
    hi, lo = slot == 0x00 ? (output[1], output[2]) : (output[3], output[4])
    word = (UInt64(hi) << 32) | UInt64(lo)
    return word, _CounterCursor(block, slot + 0x01, output, false)
end

# Exact scalings of the high 53 or 24 bits, identical to the SHA policy's
# ldexp(Float64(w >> 11), -53) and ldexp(Float32(w >> 40), -24).
@inline _counter_float64(word::UInt64) = Float64(word >> 11) * 0x1p-53
@inline _counter_float32(word::UInt64) = Float32(word >> 40) * Float32(0x1p-24)

@inline _counter_unit(word::UInt64, ::Type{Float64}) = _counter_float64(word)
@inline _counter_unit(word::UInt64, ::Type{Float32}) = _counter_float32(word)

@inline function _counter_uniform(
    stream::_CounterCellStream,
    cursor::_CounterCursor,
    ::Type{T},
) where {T<:Union{Float32,Float64}}
    word, cursor = _counter_next(stream, cursor)
    return _counter_unit(word, T), cursor
end

"""
    _counter_index(stream, cursor, lower, span) -> (value::Int, cursor)

Uniform integer in `lower:(lower + span - 1)`. Words below `2^64 mod span` are
discarded, leaving a multiple of `span` equally likely words. Callers guarantee
`1 <= span <= typemax(Int)` and that the range fits in `Int`; the host adapter
checks this.
"""
@inline function _counter_index(
    stream::_CounterCellStream,
    cursor::_CounterCursor,
    lower::Int,
    span::UInt64,
)
    cutoff = mod(zero(UInt64) - span, span)
    word, cursor = _counter_next(stream, cursor)
    while word < cutoff && !cursor.exhausted
        word, cursor = _counter_next(stream, cursor)
    end
    return lower + (mod(word, span) % Int), cursor
end

"""
    _counter_normal(stream, cursor, T) -> (value::T, cursor)

Box–Muller cosine branch in Float64 with a nonzero first uniform, converted to
`T`. This draw needs Float64 arithmetic on the executing device.
"""
@inline function _counter_normal(
    stream::_CounterCellStream,
    cursor::_CounterCursor,
    ::Type{T},
) where {T<:Union{Float32,Float64}}
    u, cursor = _counter_uniform(stream, cursor, Float64)
    while iszero(u) && !cursor.exhausted
        u, cursor = _counter_uniform(stream, cursor, Float64)
    end
    cursor.exhausted && return zero(T), cursor
    phase, cursor = _counter_uniform(stream, cursor, Float64)
    cursor.exhausted && return zero(T), cursor
    return T(sqrt(-2 * log(u)) * cospi(2 * phase)), cursor
end

"""
    _CounterCellRNG(stream[, cursor])

Mutable host adapter over a `_CounterCellStream`. It implements
`rand(rng, ::UnitRange{Int})`, `rand(rng, Float32)`, `rand(rng, Float64)` and
`randn(rng, T)` for `T ∈ (Float32, Float64)`, the draw forms used by the
canonical collision operators. A draw that would exhaust the counter raises
`ArgumentError` and leaves the cursor unchanged.
"""
mutable struct _CounterCellRNG
    stream::_CounterCellStream
    cursor::_CounterCursor
end

_CounterCellRNG(stream::_CounterCellStream) = _CounterCellRNG(stream, _counter_cursor())

function _counter_commit!(rng::_CounterCellRNG, value, cursor::_CounterCursor)
    cursor.exhausted && throw(ArgumentError("counter stream exhausted its 2^32 blocks"))
    rng.cursor = cursor
    return value
end

function Random.rand(rng::_CounterCellRNG, indices::UnitRange{Int})
    isempty(indices) && throw(ArgumentError("counter cell stream cannot draw from an empty range"))
    span = UInt64(length(indices))
    value, cursor = _counter_index(rng.stream, rng.cursor, first(indices), span)
    return _counter_commit!(rng, value, cursor)
end

function Random.rand(rng::_CounterCellRNG, ::Type{T}) where {T<:Union{Float32,Float64}}
    value, cursor = _counter_uniform(rng.stream, rng.cursor, T)
    return _counter_commit!(rng, value, cursor)
end

function Random.randn(rng::_CounterCellRNG, ::Type{T}) where {T<:Union{Float32,Float64}}
    value, cursor = _counter_normal(rng.stream, rng.cursor, T)
    return _counter_commit!(rng, value, cursor)
end

# A weight decision owns its entire (block, event, cell, step) stream. The
# host packs the channel into the low half of a reserved device family word.
function _counter_weight_key(seed, domain::UInt64, epoch, channel::UInt32)
    iszero(domain % UInt32) || throw(ArgumentError("weight key domain overlaps its channel"))
    return _counter_cell_key(seed, domain | UInt64(channel), epoch)
end

# Both device owners admit only positive normal weights before scattering.
# Separate the exponent and the integer mantissa, including its hidden bit.
@inline function _counter_weight_parts(x::Float32)
    u = reinterpret(UInt32, x)
    return u >> 23, (u & 0x007fffff) | 0x00800000
end

@inline function _counter_weight_parts(x::Float64)
    u = reinterpret(UInt64, x)
    return (u >> 52) % UInt32, (u & 0x000fffffffffffff) | 0x0010000000000000
end

# Take 24 (53) bits, or one bit more for a doubled denominator. The first
# word is reserved for the exponent test. Metal needs only the UInt32 path.
@inline _counter_weight_draw(words, ::UInt32, extra) = words[2] >> (UInt32(8) - extra)
@inline function _counter_weight_draw(words, ::UInt64, extra)
    bits = (UInt64(words[2]) << 32) | UInt64(words[3])
    return bits >> (UInt32(11) - extra)
end

@inline _counter_weight_accepts(a, b, ::Nothing, cell, step, event) = (true, true, true)

@inline function _counter_weight_accepts(
    a::T,
    b::T,
    key::NTuple{2,UInt32},
    cell::UInt32,
    step::UInt32,
    event::UInt32,
) where {T<:Union{Float32,Float64}}
    a == b && return true, true, true
    left = a < b
    lo, hi = left ? (a, b) : (b, a)
    elo, mlo = _counter_weight_parts(lo)
    ehi, mhi = _counter_weight_parts(hi)
    # lo/hi = 2^(-gap) * mlo/den. A larger low mantissa implies at least
    # one exponent bit is available to put the integer ratio below one.
    extra = UInt32(mlo > mhi)
    gap = ehi - elo - extra
    den = mhi << extra
    block = zero(UInt32)
    while true
        words = _philox4x32_10((block, event, cell, step), key)
        take = min(gap, UInt32(32))
        if !iszero(take) && !iszero(words[1] >> (UInt32(32) - take))
            return left, !left, true
        end
        gap -= take
        if iszero(gap)
            draw = _counter_weight_draw(words, den, extra)
            if draw < den
                accept = draw < mlo
                return left || accept, !left || accept, true
            end
            # Retry only the integer draw. Repeating the exponent test
            # would bias unequal pairs with a nonzero exponent gap.
        end
        block == typemax(UInt32) && return false, false, false
        block += UInt32(1)
    end
end
