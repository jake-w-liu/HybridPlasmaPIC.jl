# Random numbers that depend only on the seed, the species, the cell and the step.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const SOURCE = (20261204, 3, 2, 17, 1234, 5, 9)
const START = H._counter_cursor()
word(high, low) = UInt64(high) << 32 | low
# The 64-bit words of a stream, taken from the block function itself.
function words(stream, count)
    blocks = map(0:cld(count, 2)-1) do n
        H._philox4x32_10((UInt32(n), stream.channel, stream.cell, stream.step), stream.key)
    end
    return collect(Iterators.flatten((word(b[1], b[2]), word(b[3], b[4])) for b in blocks))[1:count]
end

# The published test vectors of the Random123 library.
@testset "The block function is Philox4x32-10" begin
    all_of(x, n) = ntuple(_ -> x, n)
    zero32, one32 = 0x00000000, 0xffffffff
    for (counter, key, block) in (
        (all_of(zero32, 4), all_of(zero32, 2), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
        (all_of(one32, 4), all_of(one32, 2), (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
        (
            (0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344),
            (0xa4093822, 0x299f31d0),
            (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1),
        ),
    )
        @test H._philox4x32_10(counter, key) === block
    end
end

@testset "Every part of the source changes the stream" begin
    stream = H._counter_cell_stream(SOURCE...)
    @test (stream.channel, stream.cell, stream.step) == (5 << 16 | 9, 1234, 17)
    others = [H._counter_cell_stream(ntuple(j -> SOURCE[j] + (i == j), 7)...) for i = 1:7]
    @test allunique(words(s, 1) for s in [stream; others])
    @test allunique(s.key for s in [stream; others[1:3]])
    @test all(s -> s.key == stream.key, others[4:7])
    top = typemax(UInt32)
    last = H._counter_cell_stream(typemax(UInt64), 3, 0, top, top, 0xffff, 0xffff)
    @test last.cell === last.step === last.channel === top
end

@testset "Numbers are the leading bits of the words" begin
    stream = H._counter_cell_stream(SOURCE...)
    w = words(stream, 3)
    rng = H._CounterCellRNG(stream)
    @test rand(rng, Float64) === ldexp(Float64(w[1] >> 11), -53)
    @test rand(rng, Float32) === ldexp(Float32(w[2] >> 40), -24)
    @test rand(rng, 5:9) == 5 + w[3] % 5
    for (T, bits) in ((Float32, 24), (Float64, 53))
        @test H._counter_unit(zero(UInt64), T) === zero(T)
        @test H._counter_unit(typemax(UInt64), T) === prevfloat(one(T))
        @test H._counter_unit(UInt64(1) << (64 - bits), T) === ldexp(one(T), -bits)
    end
end

@testset "Integers of a large range are equally likely" begin
    # A quarter of the words is below 2^64 mod (2^62 + 1) and must be discarded.
    stream, range = H._counter_cell_stream(SOURCE...), -3:(2^62-3)
    span = UInt128(length(range))
    kept = filter(>=(UInt128(2)^64 % span), words(stream, 90))
    @test 50 < length(kept) < 85
    rng = H._CounterCellRNG(stream)
    @test [rand(rng, range) for _ in kept] == [-3 + Int(w % span) for w in kept]
end

@testset "Normal numbers follow Box and Muller" begin
    stream = H._counter_cell_stream(SOURCE...)
    w, rng = (words(stream, 8) .>> 11) ./ big(2)^53, H._CounterCellRNG(stream)
    for (k, T) in enumerate((Float64, Float32, Float64, Float32))
        value = sqrt(-2 * log(w[2k-1])) * cospi(2 * w[2k])
        @test randn(rng, T)::T ≈ value rtol = 8eps(T)
    end
end

@testset "A stream ends after 2^32 blocks" begin
    stream = H._counter_cell_stream(SOURCE...)
    final = H._CounterCursor(typemax(UInt32), 0x02, ntuple(_ -> 0x00000000, 4), false)
    rng = H._CounterCellRNG(stream, final)
    counter = (typemax(UInt32), stream.channel, stream.cell, stream.step)
    block = H._philox4x32_10(counter, stream.key)
    @test rand(rng, Float64) === H._counter_unit(word(block[1], block[2]), Float64)
    @test rand(rng, Float64) === H._counter_unit(word(block[3], block[4]), Float64)
    spent = rng.cursor
    for draw in (() -> rand(rng, Float64), () -> rand(rng, 1:3), () -> randn(rng, Float32))
        @test_throws "exhausted its 2^32 blocks" draw()
        @test rng.cursor === spent
    end
    # A device cannot stop with an error and reports the end by a mark.
    value, ended = H._counter_next(stream, spent)
    @test (value, ended.exhausted) == (0, true)
    @test H._counter_next(stream, ended) === (zero(UInt64), ended)
    @test H._counter_index(stream, spent, 4, UInt64(3)) === (4, ended)
    @test H._counter_normal(stream, spent, Float32) === (0.0f0, ended)
end

# The lighter of two markers always collides and the heavier one with the ratio of the weights.
@testset "The heavier marker collides with the right probability, $T" for T in (Float32, Float64)
    count = 4000
    key = H._counter_weight_key(1, UInt64(7) << 32, 0, 0x00000001)
    decide(a, b, event) =
        H._counter_weight_accepts(T(a), T(b), key, 0x00000003, 0x00000004, UInt32(event))
    # The ratios differ in the mantissa, in the exponent, or in both.
    for (light, heavy) in ((1.25, 1.75), (1.5, 2), (1, 8), (1.75, 5), (1.25, 6))
        p = light / heavy
        results = [decide(light, heavy, k) for k = 1:count]
        @test all(r -> r[1] && r[3], results)
        @test abs(sum(r -> r[2], results) - count * p) <= 4sqrt(count * p * (1 - p))
        @test all(k -> decide(heavy, light, k) == results[k][[2, 1, 3]], 1:50)
    end
    @test !any(k -> decide(2.0^-100, 1, k)[2], 1:50)
    @test decide(1.5, 1.5, 1) == (true, true, true)
    @test H._counter_weight_accepts(1.0, 2.0, nothing, 1, 1, 1) == (true, true, true)
end

@testset "Invalid sources are refused" begin
    source(i, value) = () -> H._counter_cell_stream(Base.setindex(SOURCE, value, i)...)
    check_inputs(
        "seed must be nonnegative" => source(1, -1),
        "seed must fit in UInt64" => source(1, big(2)^64),
        "family must be nonnegative" => source(2, -1),
        "epoch must be nonnegative" => source(3, -1),
        "counter step must lie in" => source(4, -1),
        "counter global cell must lie in" => source(5, 0),
        "counter global cell must lie in" => source(5, 2^32),
        "counter channel needs" => source(6, 0),
        "counter channel needs" => source(6, 10),
        "counter channel needs" => source(7, 2^16),
        "cannot draw from an empty range" =>
            () -> rand(H._CounterCellRNG(H._counter_cell_stream(SOURCE...)), 1:0),
        "overlaps its channel" => () -> H._counter_weight_key(1, UInt64(1), 0, 0x00000001),
    )
end
