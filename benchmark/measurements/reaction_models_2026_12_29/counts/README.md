# Recombination events and retired markers

A recombination consumes the same physical weight from each partner.
With unequal weights one partner can survive at a lower weight. The
previous benchmark printed the number of electron markers removed
and described it as a pair count. That column is now labelled as an
electron count. The report also gives the number of retired ion
markers and the number of recombinations. The extra accounting runs
outside the timed step and diagnostic calls.

The [check](counts.jl) recreates the marker IDs just before the sixth
step, restores the saved sixth step and compares the ID sets. It
checks births against new IDs of each sign, retirements against lost
IDs, and event counts against distinct partner IDs from the final
recombination history. All gas parameters, seeds, populations, steps
and sample counts come from the [benchmark](../../../ionizing_electrostatic.jl).

| Sixth step | Electron markers retired | Ion markers retired | Recombination events |
| --- | ---: | ---: | ---: |
| Equal pairs | 540 | 540 | 540 |
| Unequal pairs | 285 | 440 | 722 |
| Atoms | 285 | 440 | 722 |
| Mixed atoms | 548 | 548 | 548 |
| Atoms in cells | 547 | 547 | 547 |
| Atoms on paths | 541 | 541 | 541 |

Together these six models account for all 2,746 electron retirements
in the [18-model comparison](../README.md). The same six cases have
3,056 retired ion markers and 3,620 events. The remaining two controls
in this run had zero recombinations. The [counts](r634counts.txt)
passed 51 assertions on Julia 1.13.6. The [separate process](r634replay.txt)
checked the saved state, diagnostics and one subsequent step from
both formats for all eight models.

Run in an environment pointing to the checkout, with one BLAS thread
and an empty output directory. The measurement used the benchmark
change on `a90d1314`.

```sh
script=benchmark/measurements/reaction_models_2026_12_29/counts/counts.jl
julia +1.13.6 --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1450M "$script" measure "$OUT"
julia +1.13.6 --project="$PROJECT" --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1450M "$script" replay "$OUT"
```
