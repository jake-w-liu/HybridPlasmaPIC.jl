# Conversion inputs and heating histories

The [probe](investigate.jl) at 2fc827a7 reproduced two problems
([output](investigate.txt)). Rounding the ratio of the two reference
masses before multiplying by 3 gave a recovered ion mass of
2.9999999999999996 for two proton mass choices. The receiver correctly
refused the mismatch. A conversion with BigFloat incident data reached
an unsupported mixture of vector types.

The constructor now rounds the complete conversion once. This fixes
those two receivers and preserves strict equality. Rounding the resulting
SI mass number can still prevent an exact return to an arbitrary input.
The [restoration test](restore.jl) recreates the older conversion,
reads its recorded SI problem and continues after both raw and archive
loads. All [12 checks](rs145restore.txt) passed. Substituting a newly
rounded problem was rejected. The conversion analysis uses finite
Float64 inputs before multiplication.

The heating paths also validate the representation throughout each
amplitude history. A positive step can switch between position and
wave-vector space. A continuation starts in position space at the
same ray parameter, adding no switch. A mismatch can otherwise credit
electron or ion heating from an impossible trace.

## Evidence

[The repeated run](rs146main.txt) passed 1,473 package assertions,
559 independent checks and 29 Case 33 comparisons. Twelve trajectories
with conversion crossed both cold models and both deposition rules.
The largest independently computed transmitted dispersion residual
was 5.48 × 10⁻¹². Warm traces allocated 71,135,323 and 103,850,923 bytes
for the 2 × 2 and 3 × 3 models respectively. These are serial CPU
measurements on Julia 1.13.5 with one BLAS thread. The [first harness
attempt](rs145main.txt) referenced a private support module. The repeat
uses the package's own TestSupport.jl.

From the package root use a project containing the package and its test
dependencies, Julia 1.13.5 and `--startup-file=no --threads=1,0 -O1
--heap-size-hint=1G --check-bounds=yes`. Use the drivers here in separate
processes. The validation output goes into a case33 directory beside
the drivers. The repeat used the changes over 9a3f622f.

```text
finalcheck.jl raycon/annulus_heating raycon/raycon electrons/annulus_rf_heating models/toroidal_annulus_ion_rf raycon/annulus_feedback
restore.jl
```
