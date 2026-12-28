# Coupled electromagnetic boundary checks

[Acceptance criteria](contract.md) and [paired costs](before_after.tsv)
cover a private source copy at `1900be94` and the solver changes in this
revision. Julia 1.13.5 ran with one Julia and BLAS thread per process,
bounds checking and -O0 on the shared workstation. Logs retain their
original measurements, with scratch paths shortened.

## Physics and failure controls

| Control | Previous behavior | Correction |
| --- | --- | --- |
| Normalized defect of 2⁻¹⁵⁸ or 2⁻¹¹⁴⁰ at zero tolerance | [Serial](row-before.txt) and [pencils](row-mpi-before.txt) accepted the rows marked vanish | Recheck final ties using exact represented inputs |
| Boris endpoint one quarter spacing over tolerance | [Serial](energy-before.txt) and [pencils](mpi2-before.txt) published the tracer | Apply the tie check to the velocity row, retaining neighboring controls |
| Remove the transverse field gain while keeping the report | Live diagnosis and both checkpoint directions accepted a negative implied opening energy | Bound the opening energy by component count, field maxima, magnetic scale, wave speed and cell volume |
| Remove Bz = 3/4 with dx = 1/2, or remove the current after nonzero work | [Old history checks](hist-before.txt) allowed inconsistent boundaries | Retain the magnetic amplitude required by the divergence scale. Use Cauchy–Schwarz on the opening projection of the current |
| Edit a scheduled periodic or PEC Yee endpoint | [Old live checks](replay-before.txt) allowed further advancement | Reapply the conditioning of the final residual to the retained raw solution, compare E and B exactly, verify metric work |

The retained periodic current and closing fields give a necessary
condition on the opening field through 2W − h⟨E₁,J⟩. Raw and corrected
spectral currents are tested separately with allowance for rounding
the midpoint once. The [signed reductions and rounding envelope](algebra.txt)
passed 2,560 controls. Five scalar sums share an existing pencil reduction.
A bound cannot identify every edit orthogonal to the tested quantities.
Older snapshots without opening data cannot retrospectively establish
the exact residual at their original solve.

## Continuation and convergence

* [Serial](suite-final.txt) passed 2,702 package checks. Ten older
  states from five models across two precisions passed [40 fresh
  continuation checks](serial-combined.txt) through both file formats.
* [Two CPU ranks](mpi-combined.txt) passed 20 continuation and five
  checksummed damage checks per rank. A resplit and return had
  maximum component errors 1.206 × 10⁻¹⁶ in Float64 and 2.385 × 10⁻⁷
  in Float32. Same-layout continuations agreed exactly.
  The paired focused runs report [640](mpi90-0.txt) and [512](mpi90-1.txt)
  assertions. Each rank also passed 27 circular and 1,648 standing
  wave assertions. Across both directions standing wave orders were
  1.902–1.993 in time, 1.962–2.053 in space and 1.972–2.005 in
  deterministic marker quadrature. Maximum work and energy discrepancies
  over 164 records were 1.064 × 10⁻¹² and 5.151 × 10⁻¹¹.
* Separate [serial](fresh.txt) and two-rank trials used independent
  initial positions and velocities. The 144 coupled trajectories at
  h = 1/16 passed 724 checks on each path. The charge RMS exponents
  were 0.500139 at loading and 0.482117 at the endpoint. Only the
  initial variance uses the analytic CIC prediction. These random
  ensembles measure sampling noise separately from marker quadrature.
* Integrated tests started at `49cb72c4` with the changes here, the
  serial pressure fix in `9357d12a` and the dense deposition, scalar
  EMPIC and collision changes. All 3,351 [serial assertions](ledger90tests.txt)
  and the implicit pencil selection on [two](mpi2.txt), [four](mpi4.txt)
  and [eight](mpi8.txt) ranks passed. Per-rank counts differ because the
  cases use different pencil layouts. All ranks ran on the same host.

## Cost

The 3³ two-rank cold mode measured 9.834 to 8.875 ms for continuation,
with 7,263,129 to 7,312,801 allocated bytes. The peak per rank including
compilation increased from 1.235 to 1.288 GB. The initial three-cell
serial spectral diagnostic time increased by 1.528×, exceeding the
1.5× screen. Retain that flag. With a fixed state and process order
[A](diag-0-source.txt), [B](diag-1-candidate.txt),
[B](diag-2-candidate.txt), [A](diag-3-source.txt), 22 block medians
per tree gave 0.5802 and 0.6302 ms, a ratio of 1.086.
Allocations increased by 17,736 bytes per diagnosis in both trials.
[Summary](metrics.txt) and raw logs cover these small shared-host cases.

## Reproduction

Set D to an absolute path to a writable copy of this directory. From
each checkout select a project referring to that checkout, with FFTW
1.10.0, MPI.jl 0.20.29, PencilArrays 0.19.13, PencilFFTs 0.15.4 and
SpectralOperators 0.1.10. Local processes used Microsoft MPI 10.1.
Set Julia and BLAS threads to one. The following commands use Bash
variable syntax. The same commands run in PowerShell with D set there.

```sh
# Old checkout
julia --startup-file=no -O0 --check-bounds=yes "$D/energy.jl" serial before
julia --startup-file=no -O0 --check-bounds=yes "$D/hist.jl" write
julia --startup-file=no -O0 "$D/mpi.jl" 2 "$D/mpi-hist.jl" write
# Corrected checkout
julia --startup-file=no -O0 --check-bounds=yes "$D/fresh.jl" serial final
julia --startup-file=no -O0 --check-bounds=yes "$D/serial-combined.jl" check final
julia --startup-file=no -O0 "$D/mpi.jl" 2 "$D/mpi-combined.jl" check
julia --startup-file=no -O0 --check-bounds=yes "$D/algebra.jl"
julia --startup-file=no -O0 --check-bounds=yes test/runtests.jl integrators/implicit_clock models/implicit_em models/implicit_yee_em electrons/ohms_law integrators/collisional_hybrid
julia --startup-file=no -O0 "$D/mpi.jl" 8 "$D/suite.jl" mpi8 mpi/pencil_implicit_empic
```

Use 2 and 4 in place of 8 for the smaller rank counts and change
the output label. Rank logs go to the project directory. Use the
same writable evidence copy for old writers and fresh readers.
The original diagnostic trial ran diag.jl in four fresh processes.
