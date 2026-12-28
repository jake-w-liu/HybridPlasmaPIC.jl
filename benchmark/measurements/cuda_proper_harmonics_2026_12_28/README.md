# Proper-velocity harmonics and fresh-process CUDA restarts

The original TSC test still fails 14 of 192 checks on each runtime.
The [6.4.1 run](logs/companion641.txt) and [6.6.0 run](logs/waves6.txt)
at `81962ad2` each exited 1. Both used Julia 1.13.5 and an RTX PRO 4000
Blackwell outside MPI. The 144 printed orders agree across releases.
All 72 CIC time orders are between 1.9673 and 2.0110. The 36 TSC
orders over 8 → 16 cells span 1.5932–1.8547, compared with
1.7912–2.0566 over 16 → 32. The original interval is strictly
(1.7, 2.2). On 6.4.1 the separate 16 → 32 → 64 and stratified
tests passed 114 checks each and the device suite passed 7,613.

## Why the coarse orders differ

The [study design](PREDECLARED.md) and [derivation](DERIVATION.md)
describe the wave, Fourier calculation, linear response, continuum
quadrature and separate sampling diagnostic. The [physical comparison](logs/study6.txt)
passed 1,334 checks on CUDA.jl 6.6.0, including 218 reference checks.
The largest normalized differences between the direct harmonic
solution and the physical trajectories were 1.055 × 10⁻⁵ in Float32
and 1.20 × 10⁻¹³ in Float64. Incorrect force sign, relativistic mass
or gather gave errors of at least 0.00593 in the tangent comparison,
against at most 1.48 × 10⁻⁶ for the model used here.

The seven missed values occur in both precisions. Reducing the time
step by four changes these orders by at most 0.001225 and leaves all
seven below 1.7 in the independent calculation. For the parallel D1
position error, the fundamental gives 1.75529, including the second
harmonic gives 1.69188, and the complete sampled error gives 1.69321.
For all six D3 misses the sampled linear response is already below 1.7.
Together these observations support finite mesh resolution, loading
phase and nonlinear harmonics as explanations in this experiment.
They leave the original coarse decisions unchanged.

At fixed D3 mesh, replacing the sheet with 1, 4 and 16 random
in-cell samples per cell gives final scatter exponents of
0.4981 ± 0.0493 and 0.5105 ± 0.0507 in disjoint seed blocks.
Uncertainties are jackknife standard errors. [verify.py](verify.py)
[recomputes](logs/rechecked.txt) both fits, the longitudinal field
relation, the order tables and the harmonic decomposition from
the archived data. See the [resource samples](logs/summary.txt)
for synchronized timings and allocation counts. For 32³ the
raw signed bins occupied 14,680,064 and 23,592,960 bytes for
Float32 and Float64 respectively.

## Persistence in new processes

At `342f977d`, six D1–3 cases with both precisions advanced three
steps, saved a raw checkpoint and an archive, and continued a
fourth step. New processes constructed different particle counts
and restored each file. No test permits numerical differences.

| Writer | Full snapshot in the same release | Full snapshot in the other release | Other release with expected provenance |
| --- | --- | --- | --- |
| [6.4.1](logs/proper121write641.txt) | [72 passed](logs/proper122same641.txt) | [48 passed, 24 failed](logs/proper121read6.txt) | [96 passed](logs/proper122to6.txt) |
| [6.6.0](logs/proper121write6.txt) | [72 passed](logs/proper122same6.txt) | [48 passed, 24 failed](logs/proper121read641.txt) | [96 passed](logs/proper122to641.txt) |

The first cross-release comparison required the complete reader
snapshot to equal the writer snapshot. The two version strings in
`runtime.cuda` and `runtime.cufft` identify the loaded Julia packages.
All 24 literal comparisons failed per direction. The failure logs
retain the expressions and totals and omit array dumps and traces.
A separate [cross-release test](cross.jl) checks both expected version
strings on each side and requires every other member of the snapshot
to remain bitwise identical after restoration and continuation.
These results cover one physical device and two package versions.

## Reproduction

Use a clean scratch working directory for the output files. Set
Julia and BLAS to one thread and use Julia 1.13.5 with
`--startup-file=no --check-bounds=yes -O1` and a project with this
checkout and the specified CUDA.jl version. Pass absolute script
paths. The scripts check the loaded path and disable scalar indexing.

1. With 6.6.0 run [study.jl](study.jl) and then the original
   [waves.jl](../cuda_cartesian_proper_2026_12_27/waves.jl)
   without arguments. The latter exits 1 on the coarse study.
2. With 6.4.1 run [companion.jl](companion.jl). It ends by repeating
   that coarse study, preserving the failure exit.
3. In each release run `fresh.jl write DIR` with a distinct unused
   directory. In a new process with the same release run
   `fresh.jl read DIR`. Repeating that read in the other release
   reproduces the provenance mismatch.
4. With 6.6.0 run `cross.jl DIR641 6.4.1 6.6.0`. With 6.4.1 run
   `cross.jl DIR660 6.6.0 6.4.1`. Each run needs its own process.
5. Run `python verify.py` against the retained tables. The two
   orders CSVs contain the last 72 order records in each log.
   The original study scripts were run in the root of an isolated
   tree. Includes and disposable output directories were adjusted
   when moving the scripts here.
