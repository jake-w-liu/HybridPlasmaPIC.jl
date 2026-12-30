# Continuing from earlier checkpoints

The [original compatibility review](DEEP_DEBUG_TRACKER.md#checkpoint-migration-follow-up)
identified six readers. The change to adaptive GMRES targets also affects
the implicit hybrid reader. Match the destination model, units, precision,
mesh, particle shapes, species order and physical policies to the saved run.
Use `load_checkpoint!` for a raw file or `load_archive!` for a checksummed
run archive. Rank-owned slabs use `load_mpi_checkpoint!` on a directory.
The schema numbers below belong to the model state inside the file.

| Reader | Earlier state | What changes on restore |
|---|---|---|
| [CPU electrostatic collections](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md#small-drifts-on-float32-grids) | CIC schema 1 or another shape in schema 2 | The default drift reads and writes the original format. Compensated Float32 drifts require schema 3 with the accepted coordinate remainders. |
| [EMPIC collections](EMPIC_SPECIES_IMPLEMENTATION.md) | Schema 1, generic or planar | A dividing schedule of the same kind writes schema 2. Each mobile species gets stride one and its saved fast interval after a step. Fixed species get zero stride and zero history. Persistent and error-controlled schedules require their own records. |
| [ToroidalGrid hybrid](TOROIDAL_GRID_HYBRID.md#rejection-and-restart) | Schemas 1 and 2 with linear weights and schema 3 with physical-volume weights and a rounded cylindrical radius | An accepted interval replays with its saved particle map and wall operator. A resave retains that schema until the next accepted step. New steps and unadvanced states use schema 4 with physical-volume weights and a more accurate radial offset near the axis. |
| [Sheared periodic hybrid](SHEARED_PERIODIC_HYBRID.md#checkpoint-and-archive) | Schema 2 with unshifted Fourier inputs | Restore verifies the earlier fields and divergence report, then recomputes both from the same particles and flux with the current derivative policy. Subsequent saves use schema 3. |
| [Periodic implicit Yee](IMPLICIT_YEE_EM.md) | Schema 1, 1D nonrelativistic short paths, or matching periodic records with the earlier linear target | Schema 1 continues in schema 2. Other schema numbers stay the same. Identity and vacuum Maxwell GMRES require their corresponding current preconditioner. |
| [Implicit hybrid](IMPLICIT_HYBRID.md) | Earlier linear target with identity or Boris-chain GMRES | Only the target changes. The preconditioner, subcycles and heat policy must match. The old solver tag is ambiguous for resistive multi-ion runs, which the reader refuses. |
| [Adaptive open Yee](ADAPTIVE_YEE_EMPIC.md) | Schemas 9 and 10 | Plain open and scalar full-face thermal inflow continue in 11 and 12. The old emission history must have no terminal capture on the first flight. |
| [CUDA spectral implicit EM](CUDA_IMPLICIT_EM.md#ownership-work-and-restart) | Fixed schemas 1, 2 and 4, variable schema 3, split schemas 5 and 6, vacuum schema 7 | Schema 1 continues the original numerical map with the new endpoint checks. Schema 2 verifies the inventory response and retains the rounded sum. [Schema 3](../benchmark/measurements/cuda_implicit_em_2026_12_28/intervals/README.md) replays the actual interval. It and fixed schema 4 divide the mean before rounding. Earlier files must pass the integrated current bound. Fixed and variable histories are distinct. Schemas 5 and 6 replay all substeps. [Earlier intervals](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/README.md#restart) use their original inverse. A new vacuum step can select the line curl policy and record it in schema 7. [Both directions across CUDA versions](../benchmark/measurements/cuda_implicit_em_2026_12_28/response/README.md#verification-and-compatibility) preserved accepted wave states and the next step. |
| [CUDA implicit Yee](CUDA_IMPLICIT_YEE_EM.md#variable-interval-verification) | Fixed schema 1 or variable schema 2 | Schema 2 binds the opening clock and replays the actual interval. Completed histories without a work tag retain the historical reduction and may require the original CUDA.jl release. New runs tag the [exact sum of represented work rows](CUDA_IMPLICIT_YEE_EM.md#work-and-restart). An older reader cannot load a tagged interval. |
| [CUDA hybrid](CUDA_HYBRID.md) | Fixed isothermal CIC and TSC, schemas 1 and 2 | The matching ideal solver writes 3 or 4. The saved clock must replay the fixed intervals. The next kick uses the saved and requested half intervals. |
| [Metal hybrid](METAL_HYBRID.md) | Ideal isothermal CIC and TSC, schemas 1 and 2 | Both resistivities must be zero. Fixed destinations write 3 or 4. Variable destinations write 5 or 6 and recover the previous opening time from the fixed clock. |
| [Cartesian CUDA electrostatics](CUDA_ELECTROSTATIC.md#cartesian-coulomb-scattering) | Classical 1–4 and proper velocity 5 | Existing formats retain their source and charge policies. The Coulomb writer adds independent schemas 6 and 7. Both replay the latest scatter before adopting any particle arrays. |
| [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md) | Schemas 1–4 with implicit uniform ownership | The reader reconstructs each saved cut as `floor((rank+1) * cells / ranks)`. Current writers store explicit cuts. Use `repartition=true` for a new rank count or to keep the target's different cuts. |

## Serial files from earlier writers

[The benchmark](../benchmark/checkpoint_migrations.jl) runs each writer
in its own Julia process. The reader loads both files into independent
destinations and checks each saved value after the transformations above.
It checks the next step against a separate calculation and compares both
continuations. The two EMPIC variants use an exact dyadic transverse
leapfrog recurrence. Implicit Yee uses the coupled midpoint solution for
two mobile species. The open-boundary cases check births, IDs, the first
flight and total charge including the walls. Two equal and opposite ion
beams in a uniform magnetic field give an independent rotation angle
for each hybrid substep.

The [four-writer run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51902238293/job/160468156509)
at `2f4e61bd` passed all 265 checks and retained the
[18 raw and archive files](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51902238293/artifacts/17893864525).
The processes shared Julia 1.13.5, FFTW 1.10.0 and SpectralOperators 0.1.10.
The first three writers used Krylov 0.10.14. The fourth used the package's GMRES.

| Writer commit | Case | Checks passed |
|---|---|---:|
| [`71c07163`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/71c071637c963ff17811a0ebecd8e2d68903715d) | Generic and planar EMPIC with mobile electrons and stationary ions | 56 |
| [`18989472`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/18989472281905db75c89cff037a417301407d8a/src/integrators/implicit_yee_em.jl#L120-L147) | Implicit Yee with the original short path and solver tag | 25 |
| [`ecf85641`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/ecf85641a14505dfd5d62bac220a77533fa1d239) | Prescribed births with and without a thermal source | 62 |
| [`3e855186`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/3e8551862378827d545094281a8f4eaeaaa50d0d) | Periodic Yee with identity and vacuum Maxwell GMRES, hybrid with identity and Boris-chain GMRES | 122 |

The original adaptive checkout [failed during compilation](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51898319845/job/160455603154)
at its unrelated gyrokinetic inventory declaration.
[Writer preparation](../benchmark/checkpoint_writer.jl) substitutes the
declaration from [`85d5694f`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/85d5694fe1e5e054c9701d20e0edebbfc2bff3d7)
in a temporary source copy and prints the file digests. The adaptive
solver and its checkpoint writer are unchanged. These results cover
migration on the same Julia runtime and platform.

The earlier implicit writer stored both a short-path tag and the original
identity solver tag. The previous fixture changed only the path. The
[reader](../src/io/implicit_yee_em_checkpoint.jl) now recognizes the
original pair. [Rejection tests](../test/models/implicit_yee_em.jl)
change the path, solver, tolerance or schema separately and check that a
refused load leaves the destination unchanged.

The [change in GMRES targets](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/3b4abd571d64411588b11ee837e75898e448075b)
also changed solver tags on records whose schema stayed the same.
[The shared policy check](../src/io/implicit_hybrid_checkpoint.jl) accepts a
matching pair of tags for a completed interval. The next solve uses the
adaptive linear target. This rule excludes the PEC path revisions,
spectral implicit EM's change of preconditioner and the revised Hall
preconditioners. The [multi-ion friction change](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/3a372d9b909ecf48469a420fa3f5005c3e18236d)
altered both the ion forces and the electron heating without changing the
old tag. Those files cannot identify which force law advanced the ions.

The [focused solver tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51902249068/job/160468190419)
at `2f4e61bd` passed 2,007 checks across the implicit hybrid solver and
the periodic and PEC Yee models. The tests include refusal of ambiguous
resistive records, a continued heat dose and an altered opening orbit.

## Reflecting faces with a sheath

At a face with zero absorption an incident ion returns, whether it
turns at the barrier or reaches the material and reflects. Only the
normal current transports electron enthalpy. Both serial and native
MPI Open Hall configurations bind `wall_enthalpy = :current_only_v1`
on these faces, including when a separate potential is active.

Before `bb7e91c4`, a sheathed zero-absorption face could include the
ion drift in the enthalpy flux. Files from that policy lack the required
configuration field. The reader rejects them. Adding a field by hand
would not recover the earlier pressure or energy evolution. Replaying
from the original initial conditions uses the corrected policy.

## Device records and rank changes

The [hybrid test](../test/device/support/hybrid_migrations.jl) reconstructs
the earlier fields of a record from a two-step device run. It checks the
whole state after raw and archive restore, then halves the interval and
compares with uninterrupted evolution. A checksummed archive whose fixed
clock differs by one floating-point increment must fail without changing
the state. These fixtures use the layouts at `93262d55` (CUDA) and
`9ecbe91f` (Metal).

The [CUDA continuation driver](../benchmark/cuda_hybrid_restart.jl)
wrote raw files and archives after a step on CUDA.jl 6.4.1. A fresh process
on 6.6.0 read them into empty populations on the same RTX PRO 4000. The
initial arrays matched bitwise. After halving the interval, both readers
had zero maximum differences in D1 Float64 CIC and D2 Float32 PCS. The D3
Float64 TSC maximum was 2.23 × 10⁻¹⁶ or less. This checks those three
transfers, with cuFFT 12.4 and 12.5. The reader still requires exact
replay of the carried constitutive fields. The [Cartesian](CUDA_CARTESIAN_HYBRID.md)
and [specialized D1](CUDA_HYBRID.md) checkpoint families are distinct.
The [compensated Float32 chart](CUDA_CARTESIAN_HYBRID.md#compensated-particle-coordinates)
uses schemas 20–38. Raw and archived D1 and D3 TSC free streams passed
[bidirectional continuation](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/README.md#transport-and-restart)
between CUDA.jl 6.4.1 and 6.6.0 with changed particle counts.

For dissipative prescribed pressure, both CUDA hybrid families now
store `configuration.recoil = :direct_ideal` and `Eforce`. The reader
replays the ideal field, including for charge-weighted mixtures. Older
records without these entries retain the historical ion subtraction
through further steps and saves. Successful reinitialization selects
the [direct force](CUDA_CARTESIAN_HYBRID.md#resistive-induction-and-ion-recoil).

[Cartesian electron transport](CUDA_CARTESIAN_HYBRID.md#ohmic-electron-heating)
uses schemas 39 and 40 for η = 0 and η > 0, or 41 and 42 with
compensated coordinates. All four require the Fourier arithmetic tag.
Resistive records carry the frozen magnetic scales, which the reader
checks against the opening field and moments before publication.

The [Metal hybrid run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51899558323/job/160459584274)
at `b9bbe2ac` passed 1,427 checks including the two legacy shapes. It used
Julia 1.13.5 and Metal.jl 1.13.0 on an Apple Paravirtual device.

[Three MPI readers](../test/device/support/cuda_slab_restart.jl) exercise
the host stage of the CUDA slab restart. Two saved ranks leave an idle
reader. Five require a partial second round. With three saved ranks only
the cuts change. The test compares every owned field value and every
particle column by ID, including IDs above 2⁵³ and signed zeros. It also
checks winding agreement, the bath ledger and global ID uniqueness.
Second-round checksum, ownership and winding failures must reach all ranks
before a retry. [Supply and photoionization cases](../test/device/support/cuda_slab_sources.jl)
cover the growth policies. The Float64 reader accepts schemas 1–20.
Float32 uses explicit layouts in 21–36, with the same ordering as 5–20.
Changing rank count or cuts preserves the original floating-point type.
The [two-precision reader rerun](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md)
also checks collective rejection of conflicting rank precisions.

At `239bb0ca`, all three readers passed 182 checks each with
[CUDA.jl 6.4.1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51901713709/job/160466475984)
and [CUDA.jl 6.6.0](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51901713709/job/160466475598).
Both host jobs used Julia 1.13.5 and MPI.jl 0.20.29. The parent test
process reported 2,238 checks in each job.

This host stage ends before publication to a CUDA device. Hardware
qualification still requires resident restore and evolution, including
changed GPU layouts. The [release gates](OPENCODE_IMPLEMENTATION_HANDOFF.md#p43)
also require a final revision with the full compatibility matrix and
backend results.

## Reproducing the checks

The [benchmark workflow](../.github/workflows/benchmarks.yml) retains the
raw files and archives in its results artifact. Inspect the script job
and its assertion counts because the workflow permits job failures.

```sh
gh workflow run benchmarks.yml --ref main \
  -f baselines='71c07163 18989472 ecf85641 3e855186' \
  -f scripts='["checkpoint_migrations.jl baseline baseline2 baseline3 baseline4"]' \
  -f options='-O0'
gh workflow run HybridPlasmaPIC-CI.yml --ref main -f checks=true \
  -f files='["models/implicit_yee_em models/implicit_hybrid_solver","models/empic_species models/adaptive_yee_empic_restart"]'
gh workflow run devices.yml --ref main -f metal=device/metal_hybrid -f cuda=false
```

The main workflow's two CUDA host jobs include the MPI test. The Metal
workflow uses a virtual Apple device. The CUDA device suite requires a
registered Linux x64 runner with an NVIDIA GPU and the `cuda` label.
