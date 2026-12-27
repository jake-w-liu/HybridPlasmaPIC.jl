# Parent moments for the adaptive Maxwell split

The parent is 9ea72da1 plus the standalone scalar metric in the
[slab experiment](../adaptive_metric_2026_12_27/README.md). Freeze
its source and Julia 1.13.5 dependencies separately. Use one Julia
and one BLAS thread on the same Windows host throughout. Keep the
[stationary failure](../adaptive_translation_2026_12_27/README.md)
and every [wave control](../adaptive_gauss_wave_2026_12_27/contract.md).

## Model and owner

Keep the existing displacement kick and Faraday drift, stage order,
admission limits, charge and work checks, rounding and publication.
Transfer the magnetic energy of each refined parent's constant H
mode to its slower level. Build the projection in the direct sum
of its descendant leaf metrics. A scalar medium gives the column
U = sum of the geometric magnetic consistency rows, with Gram
weight G = sum of relative permeability times volume. The transferred
matrix is U Uᵀ/G. A band adds its own transfers and subtracts its
immediate predecessor's transfers. Evaluate each on the actual face
fluxes. Each band must be positive semidefinite and the sum must
recover the full weak Ampère operator. Include the added positive
matrix in each level's squared-frequency bound.

Use an opt-in CPU split on fixed, locally numbered topology with
scalar coefficients. Keep a distinct integration policy in raw and
archive records, including the unfinished-stage cursor. Reject changed
policies and regrid before publication. Check the prescribed current
and partition paths. Keep the original split, CUDA, live particles
and earlier restart policy unchanged.

## Discriminators

1. Omitting the transfers must expose the original periodic uniform
   magnetic field error. The new split must preserve exactly represented
   constant fields exactly across two and three occupied levels.
2. Changing a transfer sign must fail the exact sum of the kicks,
   tested on nonconstant fields against the unsplit weak load.
3. Using geometric volume without permeability must fail the stationary
   tangential H field at a material jump. Using the wrong electric
   diagonal must fail a comparison with independent generalized
   eigenvalues or an exact lower bound.

Check the two-level kick and both signed work increments against
the earlier independent parent-average implementation. Run the
original wave and static series on the slab metric, including
counterpropagation, raw and compatible families, both directions,
and all earlier order thresholds. Check pending and synchronized
continuation and rejection, including fresh processes. Compare
original-policy checkpoints and diagnostics bit for bit with the
frozen source.

## Costs

Record setup, first and three warm complete steps, diagnostics, raw
and archive save and restore, allocation and peak process RSS.
Compare against the same input on the frozen parent and run with
the new split on each spatial metric. Screen the unchanged path for
1.5× changes in median warm step time or allocation. Check the same
allocation screen on the new split relative to its own spatial
metric. Keep first-call compilation separate. These small controls
do not certify speed at matched error or the production memory budget.
