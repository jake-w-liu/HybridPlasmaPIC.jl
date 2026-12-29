# Controls and scope

The base source is `c4ccdbaa`. The decision thresholds, windows and
reference quantities are those already used by Cases 25 and 41.
A failed scientific comparison remains in the record when a control
passes. Interventions are evaluated on common seeds.

## Case 41

Test the prediction from the earlier
[one-seed ledger](../shock_arrivals_2026_12_27/README.md#where-the-resistive-flux-leaves)
that matching only the wall accounts for most of the change in the
near-downstream profiles. Use the retained 768-cell Hall mean as fixed
input. In the three-point reference separately change the wall and inlet
from a zero endpoint rate to zero exterior resistive flux. Repeat all
four configurations on seeds 1 through 4. Keep all profile samples from
−12 through 12 at intervals of 0.5, averaged over integer times 12 through
20. Use the newly measured default reference for a common scale, and
also report each configuration on its own scale. Resolve signed
advection, magnetic penalty and resistive contributions with
the same stage weights as the solver. Verify the half-cell magnetic
energy identity and flux balance at each stage.

## Case 25

Use Table 1 and Mach 10 because the preceding measurements showed a
failed comparison in each. Use seeds 1 through 8 and every original
sample. Test fixed field and pressure with the remaining drift first.
The first intervention retains the number of arrivals in each step but
redistributes the crossing instants evenly within the step. The second
meters arrivals at the nominal upstream flux and may need extra
velocities if the original record ends early. Keep the outlet tape
fixed. Verify marker balance and compare the original three Table 1
observations and two Mach 10 observations.

A follow-up separates the effect of a nonuniform rate from the effect
of changing the mean flux. Hold the total number of inlet arrivals, all
arrival positions and velocities, and every outlet event fixed. Change
only the integer step at which each upstream event is admitted, keeping
the cumulative count within half a marker of a uniform cadence. Apply
this test to both historical and fixed-state cases. Verify all native
samples, compare the same five quantities and independently integrate
equation (7) using particle moments. The rate intervention knows the
future total and the active population can vary. These properties
exclude using it as a production shock boundary.
