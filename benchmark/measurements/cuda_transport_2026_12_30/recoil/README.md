# Direct ion recoil and signed pressure rates

The rounded total electric field may contain no trace of a weak ideal
force. Use its ideal part directly in the two ion stages. For a
charge-weighted mixture, retain each signed current and drift term
through the cancellation, including the residual of the current share
times J. See the [force law](../../../../docs/CUDA_CARTESIAN_HYBRID.md#resistive-induction-and-ion-recoil).
These measurements used an RTX PRO 4000 Blackwell, driver 596.36,
Julia 1.13.5, CUDA.jl 6.4.1 (suffix 641) and 6.6.0 (suffix 6)
outside MPI. A failed run below describes the earlier implementation.

## Matched controls

Each entry gives the checks **per CUDA release**. The sequence
separates the initial force change from the later cancellation fixes.

| Operation | Previous | Corrected |
| --- | --- | --- |
| Weak species force and specialized D1 | [r774 failures](../runs/) | [116](r797weak641.txt) and [116](r797weak6.txt) |
| Pressure below canceling drag and bulk velocity | [Float32](r808pressure641.txt) and [Float64](r809old641.txt) each lost a kick | [16](r809fixed641.txt) and [16](r809fixed6.txt) |
| Oblique pressure advection | [4 failures](r812old641.txt) | [18](r812new641.txt) and [18](r812new6.txt) |
| Common ion charge with different velocities | [9 failures](r816equal641.txt) | [72](r817equal641.txt) and [72](r817equal6.txt) |
| Common charge with an empty high-charge species | [12 failures](r820prior641.txt) | [108](r820final641.txt) and [108](r820final6.txt) including the 72 above |

The small velocity components are −5.7145239 × 10⁻¹² and
−5.32206497 × 10⁻²¹. A separate pressure balance with three
directions leaves remainders of −9.14324 × 10⁻¹¹ and
−8.51530 × 10⁻²⁰. Summing only the RK4 stages accurately cannot
recover an input rate already rounded to zero. In the occupied
equal-charge case, the induction term G vanishes and the current
shares are one even with a higher charge on an empty row. The former
share error generated a speed of about 0.02454. These controls do
not establish accuracy for every unequal-charge cancellation.

The initial direct force change passed the registered Cartesian
transport and specialized hybrid files ([1,606](r797transport641.txt)
and [1,606](r797transport6.txt)) and Cartesian and host files
([11,173](r797cart641.txt) and [11,173](r797cart6.txt)). After both
pressure changes, the transport file passed [938](r812transport641.txt)
and [938](r812transport6.txt) assertions.

## Replay and reproduction

Run the [registered tests](../../../../test/device/cuda_cartesian_transport.jl)
with `julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes test/runtests.jl device/cuda_cartesian_transport.jl`
in the corresponding developed CUDA project. Run
[probe_regression.jl](../probe_regression.jl) directly for the weak
force control. Use [migration.jl](../migration.jl) with
`write legacy <directory>` on the pre-recoil source and
`read legacy <directory>` in a fresh process on the other release.
For direct recoil use `write direct` and `read direct` on the new
source. Repeat in reverse in fresh directories.

On the first direct build, ten unprimed and primed cases cover the
line, a line mixture, a plane, compensated offsets and a volume.
Each raw and archive reader changes its particle allocation, compares
the complete physical snapshot, performs a zero step, saves and loads
again, and continues at a changed interval. A fresh initialization
selects the direct force. The legacy readers passed
[220](r798readlegacy641.txt) and [220](r798readlegacy6.txt). The direct
readers passed [280](r798readdirect641.txt) and [280](r798readdirect6.txt).
The writer logs record all source runtimes and schemas.

Run the four `verify_*.py` scripts and `helical291.py` with
`python -B`. They exercise [cancellation](r836verify_mixture.txt),
[directional pressure](r836verify_pressure.txt), [equal charges](r836verify_equal.txt),
[shares](r836verify_share.txt) and the [translated lattice](r836helical291.txt).
The share study includes negative controls where shifting the charge
origin worsens a rounded result. The helical study preserves the
coarse-mesh misses.

## Final direct recoil reader

After the equal-charge and pressure corrections the two registered
device files, legacy recovery and new cross-version files were
tested again. Each read used a file from the other CUDA.jl release.

| CUDA.jl | Transport and hybrid | Legacy read | Direct write | Direct read |
| --- | ---: | ---: | ---: | ---: |
| 6.4.1 | [1,800](r837registered641.txt) | [220](r837readlegacy641.txt) | [120](r837writedirect641.txt) | [280](r837readdirect641.txt) |
| 6.6.0 | [1,800](r837registered6.txt) | [220](r837readlegacy6.txt) | [120](r837writedirect6.txt) | [280](r837readdirect6.txt) |

These files predate the separate arithmetic tag for centered
charge contrast. Their direct recoil choice must survive migration.
