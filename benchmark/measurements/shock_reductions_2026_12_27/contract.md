# Which endpoint condition changes the Table 1 overshoot?

P26, M046. Before running the two new conditions, use the published
Case 25 settings for Table 1 from `476d349ce28d0ce41d550a6f236d40eda27b916e`.
Mach 6 and η/4π = 1.2 × 10⁻⁴ give η = 0.936. Use the existing production
loader, 20,000 markers, cell size 0.15, step 0.005, 2 field substeps,
seed labels 1 to 8 and all 77 samples from 2 through 9.6. Each seed
receives all four conditions. Compare the complete histories of the
default and prescribed states to the two previously recorded runs.
Require exact replay before interpreting the new treatments.

For each seed, form time means of the original B peak divided by B₂,
potential and reflected fraction. With Y denoting one such mean,
report the following contrasts and their standard errors across the
eight paired seeds.

* Magnetic field alone gives Y(magnetic) − Y(none).
* Pressure alone gives Y(pressure) − Y(none).
* The interaction is Y(both) − Y(magnetic) − Y(pressure) + Y(none).
* Both prescribed values give Y(both) − Y(none).

Use the original Table 1 bands 1.26 ± 0.06, 0.76 ± 0.06 and
0.137 ± 0.040. Apply the same decomposition to the archived Mach 10
potential at all 83 original sample times and its original
0.657 ± 0.038 interval. Check every leave-one-seed-out mean to determine
whether one seed alone explains a failure. Report the six additional
samples' contribution to the change from the older 77-sample interval.
The interventions change both endpoint conditions of the specified
field. They do not isolate the inlet from the outlet.

Keep all failures, including those of the original comparisons.
These diagnostics neither replace Case 25 nor define a new physical
acceptance criterion.
