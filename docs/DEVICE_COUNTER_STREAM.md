# Device-portable cell counter stream

`src/particles/counter_rng.jl` provides a keyed Philox4x32-10 counter stream
addressed by seed, solver family, epoch, source step, global cell and species
channel. Native pencil hybrid PIC can select it for its host-side collision
draws through `collision_stream=:philox4x32_10_cell_channel_counter_v1`.
The default continues to use the SHA-256 version-1 stream.
[Global collision streams](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md)

The stream state is two immutable isbits values. The core functions allocate
nothing and never throw, so CUDA or Metal kernels can call them. Host code
performs admission and builds the stream before launch.

## Generator

`_philox4x32_10(ctr, key)` is Philox4x32 with ten rounds (Salmon et al.,
SC11; Random123). Multipliers are `0xD2511F53` and `0xCD9E8D57`. The Weyl key
increments are `0x9E3779B9` and `0xBB67AE85`. One round maps
`(c0, c1, c2, c3)` to `(hi1 ⊻ c1 ⊻ k0, lo1, hi0 ⊻ c3 ⊻ k1, lo0)`, where
`(hi0, lo0)` and `(hi1, lo1)` are the high and low words of `M0·c0` and
`M1·c2`. Rounds 2 to 10 first add the increments to the key with wrapping
arithmetic. The regression test checks the three R = 10 vectors from
Random123 `tests/kat_vectors`.

## Key and counter layout

| Part | Words | Content |
| --- | --- | --- |
| Key | `k0`, `k1` | Low and high halves of `_combine_seed(_combine_seed(_mix64(seed ⊻ 0x4850494350484c31), family), epoch)` |
| Counter 0 | `block` | Zero-based draw block within the cell and channel |
| Counter 1 | `channel` | `a << 16 \| b` for species ordinals `a ≤ b` |
| Counter 2 | `cell` | One-based global cell |
| Counter 3 | `step` | Source step |

Each block yields two 64-bit words, `o0 << 32 | o1` then `o2 << 32 | o3`.
`_counter_next(stream, cursor)` returns the word and an advanced cursor.
The cursor holds the next block, the slot and the cached block output. Draw
order is fixed by the cell and channel, not by visit order or rank.

## Admission and limits

`_counter_cell_stream(seed, family, epoch, step, global_cell, a, b)` raises
`ArgumentError` unless:

- `seed`, `family` and `epoch` fit in `UInt64` and are nonnegative;
- `0 ≤ step ≤ 2^32 - 1` and `1 ≤ global_cell ≤ 2^32 - 1`;
- `1 ≤ a ≤ b ≤ 65535`.

Under one key, distinct admitted inputs therefore map to distinct counters.
More than about 4.29e9 cells or steps cannot be addressed. The key is a
64-bit hash of (seed, family, epoch). A change of any single field changes
the key, because each mixing step is a bijection in the field it absorbs.
Two arbitrary distinct triples share a key with probability about 2^-64.

A cell and channel stream has 2^32 blocks. A draw that needs a further block
sets the cursor's sticky `exhausted` flag without generating another block.
Integer and Gaussian rejection loops stop at that flag. Kernel callers return
the flag to the host, which rejects the step. The host adapter
`_CounterCellRNG` raises `ArgumentError` and leaves its cursor unchanged.

## Draw contract

The conversions match the SHA policy's table:

| Draw | Rule |
| --- | --- |
| Float64 uniform | high 53 bits times 2^-53, in `[0, 1)` |
| Float32 uniform | high 24 bits times 2^-24, in `[0, 1)` |
| Integer in `lower:lower+span-1` | reject words below `2^64 mod span`, then `lower + word mod span` |
| Normal | Float64 Box–Muller cosine branch with nonzero first uniform, converted to `T` |

`_CounterCellRNG` exposes these through `rand(rng, ::UnitRange{Int})`,
`rand(rng, Float32)`, `rand(rng, Float64)` and `randn(rng, T)`. Those are the
forms used by the collision operators. The normal draw needs Float64
arithmetic on the executing device, which Metal does not provide.

Native ES, EM and hybrid bind the selected algorithm and seed in their
checkpoints. A Philox restart uses the saved epoch and source count. Actual-rank
statistics, checkpoint continuation and device execution remain to qualify.
[ES/EM checkpoint schemas](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md#checkpoint) ·
[Hybrid checkpoint schema](DISTRIBUTED_COLLISIONAL_HYBRID.md#restart)

## Marker weight decisions

Resident stochastic Coulomb scattering reserves a separate family with
the device domain in its high word (`CESW` on CUDA and `MESW` on Metal for self and matched pairs,
`CRUW` and `MRUW` for cyclic reuse) and the ordered
species channel in its low word. The four counter words are the block,
one-based pair event within the cell, cell and accepted step. Rejections
cannot consume another event's angle or shuffle. For cyclic reuse the event
is the one-based ordinal in the larger shuffled list. The shuffle and angle
keys use separate domains from matched pairing on each device.

For positive normal weights, split each IEEE value into its integer
mantissa and exponent. Write the smaller-to-larger ratio as
`2^(-gap) * m_lo / den`. If the lower weight has the larger mantissa,
double the denominator and reduce the exponent gap by one. Test the
required zero bits in groups of at most 32 using the first Philox word.
Then use fresh bits from the second word (and third for Float64) for
an integer uniform draw below `den`. Reject out-of-range integers and
repeat just the integer draw. The heavier update is accepted when the
integer is below `m_lo`. This avoids rounding a tiny probability to zero.
Exhaustion rejects the candidate before the counter would wrap.
