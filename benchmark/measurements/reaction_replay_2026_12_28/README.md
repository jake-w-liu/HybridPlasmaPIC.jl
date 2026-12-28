# Ionization checkpoint controls

For one birth, the net recoil identifies the change of velocity.
A matching primary must reproduce the velocity and kinetic loss at an
allowed energy and cross section. Several simultaneous legacy events
still have only aggregate recoil. In every policy the reader can
omit the newborn tail and redeposit the surviving particles to check
the latest change of field energy.

In Julia 1.13.5 the [original solver](re80originalcontrols.txt)
accepted 62 altered files and four in-memory mutations. Five neutral
laws, two precisions and both formats each had three edits to the
latest receipt. Two additional field cases exercised nonzero charge.
The in-memory cases put an event exactly at threshold or at a zero
cross section. The [repair](re80fixedcontrols.txt) rejected all of
them and passed 395 checks, including rollback, paired velocity
conversion and intact continuations. The [neighboring suite](check80.txt)
passed 4,856 checks and all [18 historical cases](replay80.txt) repeated
their next steps from raw files and archives. In the separate
[NO_SIMD](oldfft2.txt) to [default FFT](newfft.txt) trial both
precisions restored the saved bits and agreed on the following step.

## Cost

The grid has 256 cells and 4,096 particles of each sign. Times are
medians of nine warm samples on the shared Intel Core Ultra 7 265K.
Bytes are the minimum reported by Julia. The extra deposition and
field solve occur when the last interval had births.

| Births | Operation | [Original ms](re80originalcost.txt) | [Repaired ms](re80fixedcost.txt) | Original bytes | Repaired bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Save | 17.19 | 15.34 | 424,812 | 623,394 |
| 1 | Load | 2.61 | 3.15 | 1,296,664 | 1,495,278 |
| 4,096 | Save | 14.67 | 15.60 | 444,726 | 452,159 |
| 4,096 | Load | 3.43 | 3.32 | 2,165,986 | 2,173,547 |

## Reproduction

Run by absolute path from each repository root with FFTW and test
dependencies installed. Use `mode=original` at `26fcd4cc` to demonstrate
the old behavior and `mode=fixed` with both repairs. Set `d` to the
directory containing these scripts.

```sh
julia --startup-file=no --threads=1 --check-bounds=yes --project=. "$d/controls.jl" "$mode"
julia --startup-file=no --threads=1 --project=. "$d/cost.jl" "$mode"
```

The two FFT trials use `save_prior` and `load_prior` from
[the earlier study](../reaction_history_2026_12_27/verify.jl), one
process per revision. The [benchmark](../../ionizing_electrostatic.jl)
supplies the 18 stored cases.
