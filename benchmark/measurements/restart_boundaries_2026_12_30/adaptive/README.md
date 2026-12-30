# Adaptive composite and multirate state checks

The [earlier run](r815prior.txt) combined three independent new
testsets. It passed three assertions and failed fourteen. Several
failures reflect the same accepted damaged state and the subsequent
comparison of the destination with its opening value. The [revised
run](r815revised.txt) passed all seventeen.

* The composite Poisson iteration starts at zero. A report with zero
  iterations cannot describe a nonzero free potential.
* After the first physical step, the field, kick, trajectory and total
  defects must equal their corresponding entries in that step's
  report. The check follows the retained report through a regrid.
  Raising one defect and lowering another had preserved the sum.
* On the first regrid the signed cumulative mesh work must equal the
  change in stored field energy for that regrid. The test offsets
  the opening energy and the recorded work by opposite amounts.
* A multirate Yee particle diagnostic must own the material profiles
  it returns. Editing scalar and diagonal permittivity and the magnetic
  permeability previously altered later diagnostics.

The initial extraction of these tests resolved an include from the
wrong directory and stopped before any assertions. The focused runs
above included their support files from the test tree. The [registered
files](r814models.txt) passed 918 assertions on Julia 1.13.6. The
trial used `675a877f` with these adaptive edits. The prior run used
the same revision with a separate annular source fix only. Repeat
from the package root using the test environment and one BLAS thread.

```
julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes test/runtests.jl models/adaptive_composite_adaptation.jl models/adaptive_composite_electrostatic.jl models/adaptive_yee_empic.jl models/adaptive_yee_empic_restart.jl
```
