# Proton pressure across the late 65° shock

The Figure 8 threshold arrays recover two scalar proton pressures along the
published cut at `y = 200 d_i`. The effective proton speed spread in the
100 cells nearest the inflow is close to the 0.5 used in
[Case 42](../../../validation/42_preisser2020_oblique_shock/README.md).

| He++ by number | Time in Ωₚ⁻¹ | Front from wall in dᵢ | Mean nₚ on cut | Mean T⊥ | Mean T∥ | Effective spread |
| --- | --- | --- | --- | --- | --- | --- |
| 1% | 157.5 | 249.832015 | 0.999863 | 0.242976 | 0.249643 | 0.495175 |
| 10% | 160 | 250.648021 | 0.900233 | 0.247858 | 0.244849 | 0.496845 |

Here `T` denotes thermal energy per proton. The last column is
`sqrt((2 mean(T⊥) + mean(T∥))/3)` in simulation Alfvén speeds. Each
mean uses the upstream end of **one row**. The [full-width density
averages](../../../validation/42_preisser2020_oblique_shock/README.md#setup)
are still the reference for the inflow composition.

## Source and reuse

Luis Preisser, Xochitl Blanco-Cano, David Burgess, Domenico Trotta and
Primoz Kajdic (2020), [*Influence of He++ and shock geometry on interplanetary
shocks in the solar wind: 2D Hybrid simulations*](https://doi.org/10.5281/zenodo.3697360),
Zenodo, 5 March 2020. The data and these transformed profiles are available
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformations
are the inversion, row selection, axis reversal, normalization and interpolation
described below. [sources.csv](sources.csv) gives the exact eight files,
download URLs, [Zenodo record](https://zenodo.org/api/records/3697360)
revision 3 MD5 values and independently computed SHA-256 digests. The raw
HDF5 files are external.

The [paper](https://doi.org/10.1029/2019JA027442) specifies units in
[section 2, page 3](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=44)
and gives the formulas in the
[Figure 8 caption, page 12](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=53).
The linked PDF examined here has SHA-256
`2c63f105474c7b2ffe7d4faaddd1aef46e9d86b5855f04604ba61189485fa22b`.

## Derivation and checks

1. Use `MagneticField/Bmag` from Figure 8 to select the unique identical
   row of the Figure 6 field magnitude. All 1,000 cells match row 400
   (one-based) in each mixture. The mean of each entire Figure 6 map
   over y matches the appropriate Figure 1 profile at zero-based time
   index 63 or 64, with 2.5 inverse gyrofrequencies between outputs.
2. Invert the published parameters `Instability_analysis/M` and
   `Instability_analysis/IC`. The caption gives `M = 1 + 1/β⊥` and
   `IC = 1 + sqrt(β∥)`. Therefore `β⊥ = 1/(M − 1)` and
   `β∥ = (IC − 1)²`. Their ratio agrees with the archived proton
   temperature anisotropy `Instability_analysis/Tanis_p` at all cells.
3. Adopt the local proton beta convention `p = β |B|² / 2` with `B` in
   upstream field units and `p` in `Bᵤ²/μ₀`. Divide by the matching
   Figure 7 proton density in the simulation's reference number-density
   units to obtain `T` in `mₚ V_A²`. The pressure units follow from this
   convention. The anisotropy check alone cannot establish the absolute
   pressure scale.
4. Reverse x for [profiles.csv](profiles.csv). The original file row and
   column are one-based. `x_wall_di` is the cell-center distance from
   the reflecting wall. [window.csv](window.csv) uses the **full-width**
   Figure 1 front at the same age and the existing 41-point
   [Case 42 interpolation](../../../validation/42_preisser2020_oblique_shock/shock.jl).
   Negative offsets are downstream. Each column is interpolated separately.

The two late cuts do not determine full-width pressure, the full pressure
tensor, any bulk velocity, helium thermodynamics or the electron closure.
They supply no pressure history at the comparison times of 20 through 40
and do not resolve the HYPSI resistivity convention. No solver, validation
input, comparison data or acceptance criterion changes here.

## Replay

From the repository root, use the instantiated validation environment and a
fresh output directory. Append `--offline` to the Julia command to require
the verified files in `CACHE`.

```text
julia --startup-file=no --threads=1 --project=validation benchmark/measurements/preisser_pressure_2026_12_27/cuts.jl CACHE OUTPUT
python benchmark/measurements/preisser_pressure_2026_12_27/verify.py CACHE OUTPUT
python benchmark/measurements/preisser_pressure_2026_12_27/verify.py CACHE
```

The replay used Julia 1.13.5 and Python 3.12.10 with h5py 3.16.0 and
NumPy 2.5.2. The Python check computes `|B|²` from all three components,
recovers `p∥` from `p⊥/Tanis_p` and tests the unused `IC` array.
It locates the front before reversing x and checks all 2,000 cell rows
and 82 interpolated rows. Omitting `OUTPUT` checks the committed tables.
In scratch copies the check rejected changes to the source row, pressure
scale, thermal energy, time, offset and an input digest.
