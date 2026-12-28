# Can a continuous potential repair the pressure loop?

The [CIC audit](../README.md) found nonzero work around fixed-time
loops even when the grid curl vanished. We tested differentiating one
continuous bicubic potential in a separate checkout of `18f291de`.
Nodal enthalpy, both nodal slopes and one common mixed derivative
determine its coefficients. The analytic gradient is continuous through
cell boundaries and the periodic seam. [The experimental patch](experiment.patch)
includes the derivation, schema, range checks, tests and a piecewise
bilinear potential control. Production runs retain the existing CIC gather.

## Results

These are four-seed opening measurements on the two campaign loads.
Loop work is the mean of the interior RMS circulations of the pressure
field. Net force is the RMS of the total transverse pressure force per
box area. The last column measures the RMS difference per unit volume
between particle work rates and the grid work rates computed with CIC
moments.

| Cell size | Protons + helium per cell | Force | Loop work | Net force | Work rate difference |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0.5 | 64 + 16 | CIC of −Dh | 0.02349 | 1.89e−6 | 8.07e−18 |
| 0.5 | 64 + 16 | Hermite | 7.09e−16 | 4.68e−5 | 4.62e−4 |
| 0.25 | 20 + 5 | CIC of −Dh | 0.04211 | 4.50e−6 | 8.87e−18 |
| 0.25 | 20 + 5 | Hermite | 2.38e−15 | 1.54e−4 | 8.14e−4 |

The Hermite force closed the loops, including on the [36 saved wall
outputs](wall.tsv). It increased the RMS net force by factors of 24.78
and 34.20. The charge-weighted RMS axial field at the particles grew
by factors of 2.48 and 2.50. The transverse component grew by 1.46 on
both grids. A single-marker reflection test gave opposite self forces
of magnitude 0.14792914. The [other two combinations of mesh and load](independent.txt)
gave the same direction of change in the opening noise. Four seeds
and [two physical steps](steps.tsv) per campaign load cannot establish
a late shock effect or secular drift.

At fixed grid force, requiring equality of the particle and grid work
rates for every velocity determines the gather. One particle moving
along each coordinate axis in turn tests each component. Changing only
the gather to close the loops loses that identity. The finite-step
Boris work test still passed. The magnetic flux discrepancy also
remains open. This experiment gives no basis to change the production
force or the campaign criteria.

Five warmed two-species gathers on 409,600 markers gave median times
of 44.39 and 62.33 ms for CIC and Hermite, with 0 and 192 allocated
bytes respectively. A separate [repeat](repeat.txt) measured 34.95 and
48.43 ms. Hermite also needed about 0.21 ms of setup per species.
These shared-machine timings exclude the rest of the step.

## Reproduction

Use the one-thread Julia 1.13.5 environment and generate `exports` and
`wall` per the [parent instructions](../README.md). Save the absolute
path of this evidence directory in `h` before entering a separate
checkout of `18f291de`. Use absolute paths to the generated inputs.
The output directory must exist and be empty.

    git apply --check "$h/experiment.patch"
    git apply "$h/experiment.patch"
    mkdir candidate
    jl --check-bounds=yes "$h/steps.jl" "$wall" candidate
    python -B "$h/verify.py" candidate "$exports"

The [serial run](fresh3.txt) covered the new pressure gather, mixed
shock operators, open Hall checkpoint schema, enthalpy and hybrid
tests. Both campaign runs passed 664 load and wall checks plus 34
step checks. The second checkout reproduced [opening.tsv](opening.tsv),
[samples.tsv](samples.tsv), [wall.tsv](wall.tsv) and [steps.tsv](steps.tsv)
byte for byte. [NumPy](verify.py) independently reconstructed the
potential, solved for the coefficients and differentiated the
interpolant at 2,080 sampled positions. The largest discrepancy was
3.11e−15. Wall and opening hashes depend on the environment.
