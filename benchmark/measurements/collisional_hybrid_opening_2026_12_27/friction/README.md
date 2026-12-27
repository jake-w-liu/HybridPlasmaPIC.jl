# Friction and force snapshots in collisional hybrid runs

The inner hybrid saves the moments and friction **after** the opening
scatter. The outer rollback must recover the earlier force and the
recoil of every species. A repeated component or shared live array in
a damaged transaction can overwrite that earlier value during the
copy itself. Ordinary construction allocates independent storage.

## Two ways to fail

The [reinitialization probe](friction.jl) uses two ion species with PCS
on 4 × 3 cells. After the first accepted step it remaps one private
backup, sets all weights to zero, and calls `init!` again. Without the
guard the density check refused the start, but one or more components
of recoil, B, the carried force, density or resistivity could change.
[Before](friction-before.txt) and [after](friction-after.txt) give the
exception and all changed components. Both controls without remapping
still reach the density check. With Coulomb resistivity the inner
`field` is temporary scratch and can change on that path. With constant
resistivity it stores part of the carried field and must be restored.
One remapping of that unused scratch had no public effect in the
Coulomb case. All fourteen remappings now stop before a copy.

The [midpoint probe](force.jl) uses six markers and six grid nodes.
The lengths of the grid and marker arrays therefore agree. A large
velocity leaves one midpoint node below the density floor. Sharing
the force snapshot with the opening phase scratch previously changed
the carried force. Sharing recoil with the particle backup or force
also changed state. Compare [before](force-before.txt) and
[after](force-after.txt). Only the unmodified control now reaches
the midpoint rejection. The four remappings and that control leave
all measured state unchanged.

The [regression tests](../../../../test/integrators/collisional_hybrid.jl)
restore a first interval over a second one, try a new start, a step
and another restore with shared storage, repair the backup, and retry
against a clean independent run. The separate
[particle and field checks](../rollback/README.md) remain in place.
The [bounds-checked run](serial.txt) passed 1,359 assertions across
the collisional hybrid and electron–ion thermal exchange suites.

## Cost

[friction-cost.jl](friction-cost.jl) advances 144 markers in two
species over 4 × 3 cells. Each batch starts from the same first step
and takes eight more steps with two field subcycles. The script checks
the complete serialized checkpoint digest on every repetition. It
reports the median per step of the last nine batches. The first
[candidate measurement](cost-prototype.txt) preceded the midpoint
force-alias repair and is retained for comparison.

The original [baseline](cost-before.txt) and [corrected](cost-after.txt)
timings are followed by a second [baseline](cost-replay-before.txt)
and [corrected](cost-replay-after.txt) run that also saved the output.
The baseline collisional owner is from `867464c0`. The measurements
used the same one-threaded host with other activity present.

| Transport and closure | First pair, µs | Second pair, µs | Allocated bytes per step |
| --- | ---: | ---: | ---: |
| Constant resistivity | 452.06 → 456.49 | 449.43 → 462.76 | 250325 → 250405 |
| Coulomb resistivity | 440.95 → 463.76 | 475.68 → 452.31 | 254876 → 254892 |
| Isothermal with Coulomb resistivity | 453.86 → 394.70 | 512.60 → 401.04 | 126620 → 126636 |

The largest time ratio was 1.052. The short samples support no speedup
claim. Digests repeated inside each process. Across processes the
serialized Float32 run record includes alignment padding between the
step size and its Int64 count. The [comparison](compare.jl) checks
that every changed byte falls within that padding and compares every
checkpoint field separately. All [401 entries](compare.txt) matched.
Exactly two padding bytes differed in each pair of files.

Run from the checkout root using the [opening environment](../README.md#reproduction).
The two failure probes used `-O0`. The batch timings used Julia's
default optimization level.

```powershell
julia @flags -O0 "$d/friction/friction.jl"
julia @flags -O0 "$d/friction/force.jl"
julia @flags "$d/friction/friction-cost.jl" $output
julia @flags -O0 "$d/friction/compare.jl" $before $after
julia @flags -O0 --check-bounds=yes test/runtests.jl integrators/collisional_hybrid electrons/thermal_exchange
```

Set `$before` and `$after` to separate writable directories. Run the cost
script with `$output` set to the matching directory for each revision,
then run the comparison once.
