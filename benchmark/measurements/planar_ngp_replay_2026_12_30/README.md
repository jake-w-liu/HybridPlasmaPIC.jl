# Planar NGP boundary validation and transform cost

A stationary tracer with zero weight leaves the same charge on both
sides of a nearest-node tie. Alternating transverse fields exert opposite
accelerations there. A changed owner can therefore reverse the next
force. The stepper now follows the recorded crossings from the previous
owners, including directed transfers at the periodic seam. It reconstructs
pending deadlines from the accepted decisions before starting a new macro.

The operation budget covers a **whole** raw write, archive write, raw
restore or archive restore. A counted Fourier plan observed **86 calls
under a limit of 60** on each of those operations after one and two
macros. Two redundant constraint projections used 13 transforms each.
A replay with the same limit now uses 60, a 30.23% reduction in transform
count for this fixture. This measures calls only. A standalone seed
still needs 13. The replay checks the opening charge and constraint, then
binds the closing charge and owners to the replayed state. Controls alter
both charge copies together and permute a field while preserving its energy.

## Reproduction

Run `julia --startup-file=no --check-bounds=yes -O1 test/runtests.jl models/empic_ngp`
in the prepared CPU test environment with one thread and one BLAS thread.
Julia 1.13.6 ran the same three registered files on the December 30
workstation. The [original implementation at 23e75691](r766old.txt)
with the added tests passed 792 and failed 54. The [combined candidate](r766new.txt)
passed 846. Commits `35039487` and `88c96f23` contain the changes, with
line wrapping applied after the run.

## Independent reductions

From the repository root run `python benchmark/measurements/planar_ngp_replay_2026_12_30/case50.py`
and `python benchmark/measurements/planar_ngp_replay_2026_12_30/controls.py`. These scripts read archived
measurements, not new particle trajectories. The [120 decisions](decisions.tsv)
include 104 reconstructed from component tables and 16 using aggregate
reference ratios. The [original step-order failures](case50_summary.json)
persist at the original limits of 1.75 through 2.25.

| Configuration | Measured order |
| --- | ---: |
| Line NGP | 1.670162 |
| Plane CIC | 2.360323 |
| Plane TSC | 2.327996 |
| Plane PCS | 2.277763 |

The [controls](controls.json) independently integrate three spline
knot crossings, evaluate eight signed work examples and enumerate the
tick schedules for the carried cost choices. The [input hashes](case50_sha256.json)
identify the source tables. Full-run resource qualification and
stochastic portability remain open.
