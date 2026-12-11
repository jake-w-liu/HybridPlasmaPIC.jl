# Device-portable Philox4x32-10 cell stream (src/particles/counter_rng.jl).
# Oracles: the Random123 known-answer vectors (tests/kat_vectors, philox4x32
# with R = 10), the exact 64-bit product for mulhilo, exact IEEE scalings for
# the uniform conversions, 2^64 mod span computed in UInt128 for integer
# rejection, and Philox bijectivity for distinct counters under one key.

using HybridPlasmaPIC, Test, Random

_crng_pack(hi::UInt32, lo::UInt32) = (UInt64(hi) << 32) | UInt64(lo)

function _crng_words(stream, n, cursor = HybridPlasmaPIC._counter_cursor())
    words = Vector{UInt64}(undef, n)
    for i = 1:n
        words[i], cursor = HybridPlasmaPIC._counter_next(stream, cursor)
    end
    return words, cursor
end

function _crng_fold(stream, n)
    cursor = HybridPlasmaPIC._counter_cursor()
    acc = zero(UInt64)
    for _ = 1:n
        word, cursor = HybridPlasmaPIC._counter_next(stream, cursor)
        acc = xor(acc, word)
    end
    return acc
end

function _crng_fold_bytes(stream, n)
    _crng_fold(stream, n)
    return @allocated _crng_fold(stream, n)
end

# Independent Box–Muller reference on raw words with the documented SHA-policy
# conversions (ldexp of the high 53 bits, nonzero first uniform).
function _crng_normal_reference(stream, cursor, ::Type{T}) where {T}
    u = 0.0
    while iszero(u)
        word, cursor = HybridPlasmaPIC._counter_next(stream, cursor)
        u = ldexp(Float64(word >> 11), -53)
    end
    word, cursor = HybridPlasmaPIC._counter_next(stream, cursor)
    phase = ldexp(Float64(word >> 11), -53)
    return T(sqrt(-2 * log(u)) * cospi(2 * phase)), cursor
end

const _CRNG_BASE = (20261204, 3, 2, 17, 1234, 1, 2)

@testset "Philox4x32-10 matches Random123 known-answer vectors" begin
    philox = HybridPlasmaPIC._philox4x32_10
    zero32 = zero(UInt32)
    ones32 = typemax(UInt32)
    expected = (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
    @test philox((zero32, zero32, zero32, zero32), (zero32, zero32)) === expected
    expected = (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)
    @test philox((ones32, ones32, ones32, ones32), (ones32, ones32)) === expected
    ctr = (0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344)
    key = (0xa4093822, 0x299f31d0)
    @test philox(ctr, key) === (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)
end

@testset "Philox mulhilo equals the exact 64-bit product" begin
    mulhilo = HybridPlasmaPIC._philox_mulhilo
    operands = (0x00000000, 0x00000001, 0x80000000, 0xd2511f53, 0xcd9e8d57, 0xffffffff)
    for a in operands, b in operands
        hi, lo = mulhilo(a, b)
        @test _crng_pack(hi, lo) == UInt64(a) * UInt64(b)
    end
    @test mulhilo(0xffffffff, 0xffffffff) === (0xfffffffe, 0x00000001)
end

@testset "Cell stream layout, keying and visit-order independence" begin
    admit = HybridPlasmaPIC._counter_cell_stream
    philox = HybridPlasmaPIC._philox4x32_10
    stream = admit(20261204, 3, 2, 17, 1234, 5, 9)
    @test stream === admit(20261204, 3, 2, 17, 1234, 5, 9)
    @test stream.channel === (UInt32(5) << 16) | UInt32(9)
    @test stream.cell === UInt32(1234)
    @test stream.step === UInt32(17)
    words, cursor = _crng_words(stream, 4)
    for n = 0:1
        block = philox((UInt32(n), stream.channel, stream.cell, stream.step), stream.key)
        @test words[2n+1] == _crng_pack(block[1], block[2])
        @test words[2n+2] == _crng_pack(block[3], block[4])
    end
    @test cursor.block == 2 && cursor.slot == 0x02 && !cursor.exhausted

    # One field changed at a time. Seed, family and epoch change the key
    # through bijective mixing; the others change the counter, so Philox
    # bijectivity guarantees a different first block.
    variants = [
        (20261205, 3, 2, 17, 1234, 1, 2),
        (20261204, 4, 2, 17, 1234, 1, 2),
        (20261204, 3, 3, 17, 1234, 1, 2),
        (20261204, 3, 2, 18, 1234, 1, 2),
        (20261204, 3, 2, 17, 1235, 1, 2),
        (20261204, 3, 2, 17, 1234, 2, 2),
        (20261204, 3, 2, 17, 1234, 1, 3),
    ]
    base = admit(_CRNG_BASE...)
    streams = [admit(args...) for args in variants]
    @test all(streams[k].key != base.key for k = 1:3)
    @test all(streams[k].key == base.key for k = 4:7)
    first_blocks = [Tuple(first(_crng_words(s, 2))) for s in vcat([base], streams)]
    @test allunique(first_blocks)
    @test allunique(first(block) for block in first_blocks)

    cells = (1, 2, 4096, Int(typemax(UInt32)))
    cell_streams = [admit(20261204, 1, 0, 1, c, 1, 1) for c in cells]
    forward = [first(_crng_words(s, 9)) for s in cell_streams]
    cursors = [HybridPlasmaPIC._counter_cursor() for _ in cell_streams]
    interleaved = [UInt64[] for _ in cell_streams]
    for _ = 1:9, k in reverse(eachindex(cell_streams))
        word, cursors[k] = HybridPlasmaPIC._counter_next(cell_streams[k], cursors[k])
        push!(interleaved[k], word)
    end
    @test interleaved == forward
end

@testset "Counter conversions share the SHA-policy semantics" begin
    f64 = HybridPlasmaPIC._counter_float64
    f32 = HybridPlasmaPIC._counter_float32
    @test f64(zero(UInt64)) === 0.0
    @test f64(typemax(UInt64)) === prevfloat(1.0)
    @test f32(zero(UInt64)) === 0.0f0
    @test f32(typemax(UInt64)) === prevfloat(1.0f0)
    @test f64(UInt64(1) << 11) === ldexp(1.0, -53)
    @test f32(UInt64(1) << 40) === ldexp(1.0f0, -24)
    for word in (UInt64(2047), 0x0123456789abcdef, 0x8000000000000000, ~UInt64(2047))
        @test f64(word) === ldexp(Float64(word >> 11), -53)
        @test f32(word) === ldexp(Float32(word >> 40), -24)
    end

    stream = HybridPlasmaPIC._counter_cell_stream(_CRNG_BASE...)
    words, after = _crng_words(stream, 4)
    rng = HybridPlasmaPIC._CounterCellRNG(stream)
    @test rand(rng, Float64) === ldexp(Float64(words[1] >> 11), -53)
    @test rand(rng, Float32) === ldexp(Float32(words[2] >> 40), -24)
    @test rand(rng, 1:1) == 1
    @test rand(rng, 5:5) == 5
    @test rng.cursor === after

    # Span 2^62 + 1 rejects words below 2^64 mod span = 2^62 - 3, about a
    # quarter of all words, so 256 draws exercise the rejection branch.
    lower = -3
    upper = lower + (1 << 62)
    indices = lower:upper
    span = UInt128(length(indices))
    cutoff = UInt64(UInt128(2)^64 % span)
    @test cutoff == (UInt64(1) << 62) - UInt64(3)
    rng = HybridPlasmaPIC._CounterCellRNG(stream)
    draws = [rand(rng, indices) for _ = 1:256]
    cursor = HybridPlasmaPIC._counter_cursor()
    expected = Int[]
    rejected = 0
    while length(expected) < 256
        word, cursor = HybridPlasmaPIC._counter_next(stream, cursor)
        if word < cutoff
            rejected += 1
        else
            push!(expected, lower + Int(UInt128(word) % span))
        end
    end
    @test draws == expected
    @test rejected > 0
    @test rng.cursor === cursor
    held = rng.cursor
    @test_throws ArgumentError rand(rng, 1:0)
    @test rng.cursor === held

    rng = HybridPlasmaPIC._CounterCellRNG(stream)
    cursor = HybridPlasmaPIC._counter_cursor()
    for _ = 1:4, T in (Float64, Float32)
        value = randn(rng, T)
        reference, cursor = _crng_normal_reference(stream, cursor, T)
        @test value isa T
        @test value === reference
        @test rng.cursor === cursor
    end
end

@testset "Cursor is isbits, allocation-free and flags exhaustion" begin
    @test isbitstype(HybridPlasmaPIC._CounterCellStream)
    @test isbitstype(HybridPlasmaPIC._CounterCursor)
    stream = HybridPlasmaPIC._counter_cell_stream(_CRNG_BASE...)
    @test _crng_fold_bytes(stream, 1000) == 0

    zero32 = zero(UInt32)
    spent = (zero32, zero32, zero32, zero32)
    last_block = HybridPlasmaPIC._CounterCursor(UInt64(typemax(UInt32)), 0x02, spent, false)
    (w1, w2), c2 = _crng_words(stream, 2, last_block)
    ctr = (typemax(UInt32), stream.channel, stream.cell, stream.step)
    block = HybridPlasmaPIC._philox4x32_10(ctr, stream.key)
    @test (w1, w2) == (_crng_pack(block[1], block[2]), _crng_pack(block[3], block[4]))
    @test !c2.exhausted
    w3, c3 = HybridPlasmaPIC._counter_next(stream, c2)
    @test c3.exhausted
    # Exhaustion never regenerates block zero or advances the cursor.
    @test iszero(w3)
    @test HybridPlasmaPIC._counter_next(stream, c3) === (zero(UInt64), c3)
    @test HybridPlasmaPIC._counter_index(stream, c2, 4, UInt64(3)) === (4, c3)
    @test HybridPlasmaPIC._counter_normal(stream, c2, Float32) === (0.0f0, c3)

    rng = HybridPlasmaPIC._CounterCellRNG(stream, last_block)
    rand(rng, Float64)
    rand(rng, Float64)
    held = rng.cursor
    @test held === c2
    @test_throws ArgumentError rand(rng, Float64)
    @test_throws ArgumentError rand(rng, 1:3)
    @test_throws ArgumentError randn(rng, Float32)
    @test rng.cursor === held
end

@testset "Cell stream admission" begin
    admit = HybridPlasmaPIC._counter_cell_stream
    # Cell and step words: below their lower bound or above typemax(UInt32).
    @test_throws ArgumentError admit(1, 3, 0, 1, 0, 1, 1)
    @test_throws ArgumentError admit(1, 3, 0, -1, 1, 1, 1)
    @test_throws ArgumentError admit(1, 3, 0, 1, Int64(2)^32, 1, 1)
    # Channel ordinals: a > b and b above 0xffff.
    @test_throws ArgumentError admit(1, 3, 0, 1, 1, 2, 1)
    @test_throws ArgumentError admit(1, 3, 0, 1, 1, 1, 0x10000)
    # Key words (seed, family, epoch share one validator): negative or past UInt64.
    @test_throws ArgumentError admit(-1, 3, 0, 1, 1, 1, 1)
    @test_throws ArgumentError admit(big(2)^64, 3, 0, 1, 1, 1, 1)
    edge = admit(typemax(UInt64), 3, 0, typemax(UInt32), typemax(UInt32), 0xffff, 0xffff)
    @test edge.cell === typemax(UInt32)
    @test edge.step === typemax(UInt32)
    @test edge.channel === typemax(UInt32)
    @test admit(0, 0, 0, 0, 1, 1, 1).step === zero(UInt32)
end
