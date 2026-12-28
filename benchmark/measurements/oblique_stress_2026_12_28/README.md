# Magnetic stress and transverse width in Cases 42 and 46

The magnetic profile still fails the original 5% limit. A packet
experiment found a short-wavelength error in the centered spatial
operator. Removing the upper modes from recorded snapshots left
a 9.34% error. A narrower box reproduced the field near one trough
but missed the peak and the full profile. Neither observation
identifies a unique cause. The calculation keeps both original
pressure laws, all comparison times and the existing acceptance limits.

The published samples come from the archived [Case 42 profiles](../oblique_pressure_2026_12_28/README.md)
and the [length and seed study](../oblique_history_2026_12_28/README.md).
They use the Preisser et al. (2020) [data](https://doi.org/10.5281/zenodo.3697360)
under CC BY 4.0. These controls use the same conversion and alignment.
They do not determine the original transverse geometry, loading,
alpha temperature or normalization of resistivity.

## A direct force measurement

In the interior, average the normal component of the magnetic force
over the periodic transverse direction. By skew symmetry of its
derivative and the divergence constraint, the centered axial
derivative gives the face stress

    C(j+1/2) = ⟨By(j) By(j+1) + Bz(j) Bz(j+1) − Bx(j) Bx(j+1)⟩ / 2.

The force is the negative difference of these face values divided
by the spacing. The continuum expression sampled on the nodes
would instead use squares at each node. For a carrier with a slow
envelope, phase averaging the neighboring product introduces a
factor cos(k Δx). The carrier therefore contributes the opposite
sign above half of the axial Nyquist frequency.

[Four phases](packet.jl) isolate the pressure of a modulated Bz
on an initially uniform plasma. They use two species, eight
symmetric beams per cell per species and the production stepper.
At a fixed wave number 3π/2 and step 0.0025 the continuum integral
is 0.046875. The measured kick rate is the ion momentum change
over the same interval divided by its duration and the box width.

| Spacing | k Δx | Initial discrete force | Ion kick rate |
| ---: | ---: | ---: | ---: |
| 0.5 | 3π/4 | −0.032957 | −0.032923 |
| 0.25 | 3π/8 | 0.017913 | 0.017923 |
| 0.125 | 3π/16 | 0.038961 | 0.039009 |

The [1,018 assertions](packet.txt) include the pressure laws and
a second refinement in time. An [independent sum](independent.py)
of the sampled force agreed within 8.42e−17 in all 36 fixed-ratio
observations. Reducing the step at fixed mesh brought the kick
toward the discrete force, including its negative sign. The sign
change follows the specified operator. Replacing it would require
a new stability, boundary and work analysis.

## A narrower transverse box

The [short runs](short.txt) repeat the four reflecting, zero-resistivity
histories at seeds 1 and 7 and spacings 0.5 and 0.25. The original
binary records match their pinned digests. The [long run](long.txt)
uses the production setup with enthalpy gradient, 1% helium, seed 1,
spacing 0.5 and 64 proton and 16 helium markers per cell. Only the
width changes from 16 to 4. A new random draw sequence and a
different set of allowed transverse wavelengths both result.
The comparison cannot separate those effects.

| Quantity | Published | Width 4 | Width 16 | Width 32 |
| --- | ---: | ---: | ---: | ---: |
| Front speed | 1.58824 | 1.66562 | 1.55547 | 1.56638 |
| Peak | 3.72373 | 4.13028 | 4.04192 | 3.96597 |
| Field six lengths behind | 2.11420 | 2.12954 | 2.80477 | 2.77297 |
| Mean field three to five lengths ahead | 1.00060 | 1.00561 | 1.07964 | 1.05507 |

The [narrow profile](narrow.tsv) has 9.43% magnetic RMS error,
10.92% peak error and 13.67% proton RMS error. The [saved fields](frozen.tsv)
allow three additional measurements at the same fronts. Removing
the upper axial modes gives a magnetic RMS error of 9.34%. Taking
the magnitude after transverse averaging gives 9.02%. Combining
both gives 9.14%. These measurements cannot predict the evolution
of a filtered solver.

Independent [deposition of moments](moments.jl) at 161 times checks
the charge and three components of flow. The [binary reader](verify_late.py)
recovers the nine front positions and the aligned profile. Its
largest absolute discrepancy is 1.65e−14 or less. Summing the
species kinetic, magnetic and electron energies reproduces the
[energy residual](late.py) within 1.27e−12. Integrated agreement
does not establish local correctness. The long run allocated
72.37 GB cumulatively over steps 2 to 4,000. The model and ions
occupied 35,049,945 bytes at closing.

## Can mixtures or centered smoothing recover the profile?

The earlier set contains 13 distinct aligned profiles at 1% helium
and two at 10%. Allow any convex combination of profiles and
translations in the interval [−2, 2] with zero mean translation.
This allows the displacement to depend on the selected history.
On the central 33 samples the sum of the signed field differences
is piecewise linear in displacement, with knots at half units.
An admissible mixture decomposes into unshifted rows and opposing
pairs of shifts −a and b weighted by b/(a+b) and a/(a+b).

[Exact arithmetic](bounds.py) bounds that sum from below.
Dividing by √(33 × 41) and the original rise gives a bound on
the 41-point RMS by Cauchy–Schwarz. [Decimal enumeration](independent.py)
checks all 2,704 and 64 opposing pairs. The lower bounds are
**6.4942%** at 1% helium and **5.1468%** at 10%. They apply to
that earlier set under linear interpolation with zero mean shift.

Adding the width-4 run invalidates that first bound. A separate
[interval calculation](compare_width.py) tests unshifted mixtures.
Divide the weight of width 4 into 100 equal intervals. For each
sample enclose all possible mixtures in the range obtained from
both weight endpoints and the historical minimum and maximum
at that point. The distance to the interval bounds the error.
Every bin gives an RMS above **6.6821%** for the 14 unshifted
profiles. [A second calculation](verify_hulls.py) uses the independent
profile, the original tables with duplicates and 80-digit decimals.
This bound leaves shifted mixtures with the new run open.

## Reproduction

The original [long history](long.txt) and [four short histories](short.txt)
used the serial solver at `4a2ca6dc`. An independent run used the
scripts in this directory on the `af80e151` sources with concurrent
edits confined to the separate implicit electromagnetic solver.
The [long repeat](ob248long.txt) passed 1,769 checks. The
[short repeat](ob248short.txt) adds the per-species moment checks
and passed 1,096. All 16 files common to the two runs were byte
identical. The additional short-run moment files have no earlier
counterpart. Sharing the setup between the two drivers left all six
seed-1 upstream digests unchanged. The [original upstream driver](ob248upstream.txt)
passed 1,049 checks. See [stress](stress.txt), [the long history analysis](late.txt),
[profile replay](verify_late.txt), [width comparison](compare_width.txt),
[the rational bounds](bounds.txt), [independent sums](independent.txt)
and [the interval check](verify_hulls.txt). The [stress terms](split.tsv)
use the same front and common distances.

Use Julia 1.13.5 with this package, FFTW and one OpenBLAS thread.
Use Python 3.12 with NumPy. For the first two commands below, save
the standard output as `packet.txt` and `long.txt` in a working copy
of the measurement directory. The Python scripts write the derived
tables there. Use two empty scratch directories for the binary data.
Run from the project root, with a local environment containing this
checkout. The following example uses PowerShell.

```powershell
$d = "benchmark/measurements/oblique_stress_2026_12_28"
$env:OPENBLAS_NUM_THREADS = "1"
$flags = @("--startup-file=no", "--threads=1,0", "-O1", "--check-bounds=yes", "--project=.")
julia @flags "$d/packet.jl" > "$d/packet.txt"
julia @flags "$d/histories.jl" LATE long > "$d/long.txt"
julia @flags "$d/histories.jl" SHORT 1,1,1 2,1,1 1,7,1 2,7,1
python -B "$d/bounds.py"
python -B "$d/independent.py"
python -B "$d/stress.py" SHORT
python -B "$d/late.py" LATE
python -B "$d/verify_late.py" LATE
python -B "$d/compare_width.py"
python -B "$d/verify_hulls.py"
```

SHA-256 for the recovered width-4 history on this machine

| Suffix | Digest |
| --- | --- |
| bin | `952390028c987fe9b3e18a66cc51ffcaeb3634e427bfd58985ac68f0a9f581cf` |
| fields | `26a261e21e3cd04c23c2aaeff31dca40f97616849a3b6b7b58e3ec62009ce13a` |
| mom | `f9b1167f3ebb0b122306aaaeee159c439207f0732f129becf501cd5b134f545b` |
