# Preserving the duration supplied to a public update

A nonzero input can round to zero in the field or particle type.
Another input just below the lower limit for a resolved half step
can round up to the first admissible value. In both cases checking
only the converted duration gives a different answer.

The [probe](witness.jl) uses a quarter of the smallest positive
subnormal and the predecessor of twice the smallest normal, both in
BigFloat. Its seven sources are the antenna, pressure, radiation,
relaxation, neutral collisions, ionization and reservoir injection.
Both electromagnetic collections also see a tiny negative value.
[The previous build](dtpast.txt) accepted all 26 nonzero inputs. Each
positive duration just below the half-step limit advanced the collection
by one step. [This build](dtfixed.txt) rejected all 26 before updating.
Negative zero remained a valid no-op in both builds.

## Checks

Julia 1.13.5 ran on the Windows workstation with one Julia thread,
one BLAS thread and an RTX PRO 4000 Blackwell. Projects pointed to
`6ff77d1d` and the corresponding interval changes. The public source
and model run used bounds checks. The shared hybrid nonzero boundary
guard was added after the first run and has a separate regression.
Other integrators can have stricter duration rules.

- [9,124 checks](dt2checks.txt) covered the sources, Hall MHD,
  electrostatics, electromagnetic restart and Boris motion.
- [1,836 checks](dt3step.txt) covered leapfrog subcycles, the antenna
  hybrid and implicit electromagnetic stepping.
- Public motion, coupling, Boris and extension tests passed 55,334
  checks on each of [CUDA.jl 6.4.1](dt2cuda641.txt) and
  [6.6.0](dt2cuda6.txt). The [Boris probe](dt2measure.txt)
  repeated all 432 checks after sharing the duration guard. It
  measured 240 calls. The guard runs before device launch.

## Reproduction

Set `JULIA_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Use projects
containing the indicated HybridPlasmaPIC source, MPI and CUDA.jl.
Run the device command in both CUDA environments outside MPI.

```sh
d=benchmark/measurements/interval_conversion_2026_12_27
julia --startup-file=no --project="$old" -O0 "$d/witness.jl" baseline
julia --startup-file=no --project="$new" -O0 "$d/witness.jl" fixed
julia --startup-file=no --project="$new" --check-bounds=yes test/runtests.jl boundaries/particle_reservoir fields/antenna particles/radiation_reaction particles/collisions electrons/energy_equation models/hall_mhd models/electrostatic models/empic_restart particles/boris
julia --startup-file=no --project="$new" test/runtests.jl integrators/extrapolated_leapfrog models/antenna_hybrid models/implicit_em
julia --startup-file=no --project="$new" test/runtests.jl particles/boris device/cuda_motion device/cuda_coupling device/cuda_host.jl
julia --startup-file=no --project="$new" benchmark/measurements/boris_narrowing_2026_12_27/probe.jl
```
