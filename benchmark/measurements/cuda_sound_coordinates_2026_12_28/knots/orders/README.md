# When the two accuracy checks cannot both pass

Let a and b be the maximum errors of the prescribed discrete
solution against the continuum on two successive grids. Suppose the
measured solution differs from the discrete one by at most δ₀ and
δ₁ in the same norm. The triangle inequality puts its coarse error
at or below a + δ₀ and its fine error at or above b − δ₁. For
b > δ₁ its observed order can therefore be at most

```math
p \le \log_2\!\left(\frac{a+\delta_0}{b-\delta_1}\right).
```

This also applies to successive halvings of the time interval.
The bounds use the original numerical references and tolerances.
They depend on those references and the stated discrete operators,
loading, meshes and intervals. The original failed tests stay open.

| Design | Fixed comparison | Largest allowed order, rounded up | Required minimum |
| --- | --- | ---: | ---: |
| Proper TSC, Float64, seven misses | 8 → 16 cells | 1.694104 | 1.7 |
| Classical CIC, Float64, D1–3 | 16 → 32 cells | 1.640599 | 1.7 |
| Classical D1 TSC, Float64 position | 128 → 256 cells | 1.525679 | 1.7 |
| Classical D1 TSC, Float64 velocity | 128 → 256 cells | 1.029544 | 1.7 |
| Mixed-sign face heat, Float32 D2 | 8 → 16 cells | 1.155040 | 1.8 |
| Mixed-sign face heat, Float32 D3 | 8 → 16 cells | 1.763515 | 1.8 |
| Oblique RK4 pressure, Float32 | 1 → 2 intervals | 3.650363 | 3.7 |

The particle limits use 10⁻⁹ in Float64 and 6 × 10⁻⁵ in Float32
after amplitude normalization. For the D1 Float32 proper position
the ceiling is 1.724782, so that particular bound does not rule
out 1.7. The heat and pressure comparisons use respectively
4D eps(T)/dx² and 32 eps(T). The [paired face](../../../../cuda_paired_conduction.jl)
and [oblique wave](../../../cuda_principal_pressure_2026_12_28/wave.jl)
drivers define the norms and symbols. The [proper](../../../cuda_cartesian_proper_2026_12_27/planes.jl)
and [classical](../../../cuda_cic_crossings_2026_12_28/sheets/sheet.jl)
direct particle calculations supply the two errors. In D1, increasing
the step count from 128 to 512 and 2,048 lowers the TSC position
order from 1.5256 to 1.4136 and 1.4064. Velocity order remains near
one. Smaller time intervals alone did not fix this spatial error.

## Absolute positions in the D2 comparison

The archived sheet checks passed 518 assertions, including the
historical failure decisions. An additional comparison of derived
orders failed twice on the same D2 Float64 position observable, once
for each CUDA version. Accumulating displacements in a plane and
adding the origin only at the end gave 1.892460835832859. This
differed from the archived order by 1.1160 × 10⁻⁹, slightly above
the additional 10⁻⁹ limit.

The [second calculation](translation.jl) holds the independently
computed plane force fixed. It drifts each absolute translate at every
step, exactly as the physical markers carry position. The maximum
shift in normalized position was 1.409 × 10⁻¹³. Both archived orders
then matched exactly at 1.892460834716853, with every tolerance
unchanged. This resolves the small D2 discrepancy only.

## Reproduction

These are CPU calculations on archived data from the physical
[CUDA runs](../../../cuda_cic_crossings_2026_12_28/sheets/README.md).
Use Julia 1.13.5 with `--startup-file=no --threads=1,0 -O1
--check-bounds=yes --heap-size-hint=1200M` and one BLAS thread.
The archived references are those at `b89dbc31`. The staged
neutral reader changes do not enter these computations.

* [ceilings.jl](ceilings.jl) passed [15 checks](r407ceilings.txt).
* [orders.jl](orders.jl) [exited 1](r407orders.txt) on the two added
  D2 comparisons, after the 518 historical checks passed.
* [translation.jl](translation.jl) passed [all eight](r407translation.txt).
* `test/runtests.jl models/electrostatic_coordinates.jl` passed
  [63 neighboring assertions](r407cpu.txt).
