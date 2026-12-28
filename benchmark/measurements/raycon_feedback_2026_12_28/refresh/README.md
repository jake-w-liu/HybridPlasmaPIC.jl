# Rebuilding the endpoint once during a save

Both annulus writers used to recompute the endpoint twice. The live
check now verifies storage, accepted values, phase, energy and clock
while holding the operation lock. The detached snapshot must still
pass the full endpoint reconstruction and receipt comparison before
publication. Diagnostics and both evolution paths reuse the opening
reservoirs already computed by the live check. No value is cached
across calls. File schema 86017 is unchanged.

[All 930 focused checks](r323test.txt) passed, including 25 assertions
on rejected endpoint edits and preservation of saved files. Each
writer below passed 134 checks. Both fresh readers passed 120 each
([first](r323read1.txt), [second](r323read2.txt)) including equality
and two further intervals. With the amplitude span correction included,
the [broader regression](r327broad.txt) passed 10,527 assertions and
the [independent solver comparison](r327coupled.txt) passed 847.

## Paired measurements

Use the [plan](plan.md) and [scale.jl](../scale.jl) on the two trees
in A1 B1 B2 A2 order. [cost.py](cost.py) extracts every sample from
the four logs and reports [both pairs and the pooled values](cost.txt).
The table shows percentage changes in the six-sample medians.

| Receiver and radial cells | Raw bytes | Archive bytes | Raw time | Archive time |
| --- | ---: | ---: | ---: | ---: |
| Electron 8 | −37.0 | −36.7 | −72.5 | +33.7 |
| Electron 16 | −39.9 | −39.5 | −28.8 | −60.0 |
| Ion 8 | −1.6 | −1.6 | +9.6 | −7.5 |
| Ion 16 | −3.5 | −3.4 | +6.9 | −15.9 |

All 68 pooled comparisons passed the 1.5 screen. The first pair
flagged the eight-cell electron archive (2.076). The reverse pair
flagged the sixteen-cell electron raw read (1.530) and ion archive
read (1.749). The optimization missed its 20% allocation target
for ions. Median save times rose in three of eight cases. The
[operation breakdown](r332cost.txt) on the integrated source
measured 69.8 and 136.1 MB in ion endpoint replay alone. That work
checks momentum, stored energy and exact pending balances.

The scripts use a shared workstation. No exclusive timing or
accelerator result is implied.
