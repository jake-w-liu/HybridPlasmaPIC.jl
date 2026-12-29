# Which resistive face accounts for the fine-grid mismatch?

With 1,536 cells, matching the wall alone brought all eleven differences
between the Hall ensemble and the separate three-point reference inside
the published limits. Matching just the inlet left the same three misses
as the original comparison. The distinction persists under refinement
from [768 cells](../README.md#which-resistive-boundary-changes-the-profile).

## Controlled comparison

We changed one endpoint of the reference at a time from zero diffusive
rate to zero exterior resistive flux. The other endpoint retained its
original rate. Each new ensemble used four seeds, 200 initial markers
per cell, 200 births per injection unit, 400 steps per inverse
gyrofrequency, two field substeps and four stages per substep, to time
20. The [driver](../wall.jl) uses the original reference trajectories
and changes the selected endpoint formula at each field stage. The
Hall result, the original reference and the reference with both fluxes
zero come from [run 51974675496](../../../../validation/41_open_hall_shock/run_51974675496/README.md).

| Faces with zero exterior flux | Speed gap | Density and pressure RMS | Magnetic RMS | Above limit |
| --- | ---: | ---: | ---: | ---: |
| Neither | 3.841% | 7.753% | 6.670% | 3 of 11 |
| Wall only | 0.922% | 2.152% | 1.662% | 0 of 11 |
| Inlet only | 3.809% | 7.870% | 6.683% | 3 of 11 |
| Both | 0.930% | 1.957% | 1.711% | 0 of 11 |

Each comparison uses that reference's normalization. The limits are
5% for the scalars and profiles except 10% for the three ion pressure
components. The isothermal electron pressure is half the density here,
so their normalized gaps agree. Omitting each of the four new wall
seeds in turn left density RMS at 1.942–2.411% and magnetic RMS at
1.342–2.026%. The inlet-only ranges were 7.414–8.276% and
6.359–7.001%. These ranges measure sensitivity to the new seeds
with the archived Hall ensemble fixed.

On a fixed scale, matching the wall removed 92.483% of the total
squared density difference and 94.239% of the magnetic difference.
Of these reductions, 98.37% and 96.58% occurred at least three inertial
lengths behind the front. The wall-only reference changed by 1.480%
in density and 0.818% in field on joint refinement. With the inlet
matched, the integrated resistive contribution at the wall was
−6.3115 ± 0.1447, versus −0.00231 ± 0.00090 at the inlet when the
wall was matched. Errors here are standard errors of the seed means.
Flux terms exclude advection and the inflow penalty.

The four treatments isolate the dominant source of disagreement in
this setup. The original three failures remain. These controls do
not decide which boundary best represents a particular experiment.

## Evidence and reproduction

* The [wall runs](r575wall.txt) produced [profiles](wall_profiles.tsv)
  and [flux histories](wall_ledger.tsv).
* The [inlet runs](r575inlet.txt) produced [profiles](inlet_profiles.tsv)
  and [flux histories](inlet_ledger.tsv).
* [verify.py](verify.py) recomputes the [results](summary.txt) including
  all 22 archived differences, limits and pass flags. Across the 512,000
  new stages the largest field and energy balance errors were
  7.22 × 10⁻¹⁴ and 2.24 × 10⁻¹³. The accumulated flux imbalance stayed
  below 1.24 × 10⁻¹².
* [controls.py](controls.py) ran the unaltered reduction first and
  [rejected 20 edits](controls.txt) in private copies.

Use the Julia 1.13.5 settings in the [parent study](../README.md#reproduction)
and its driver from `644f3e6d`. The new runs used the package at
`c4ccdbaa`. Set STUDY to this directory and write to a fresh folder.

```powershell
julia @options "$case/wall.jl" "$work/wall" 4 wall
julia @options "$case/wall.jl" "$work/inlet" 4 inlet
python -B "$STUDY/verify.py"
python -B "$STUDY/controls.py"
```

The Python commands use the retained files. To reduce regenerated
files, import `verify` from this directory and call `analyze` with
a pathlib.Path pointing to the new output folder.
