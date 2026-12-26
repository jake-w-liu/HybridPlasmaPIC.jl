# Leroy perpendicular shock comparisons

The [case driver](../../../validation/25_leroy1982_perp_shock/README.md#files)
uses the boundary options added in `4ba3de7c`. Directories `run-none` and
`run-both` hold the respective CSV outputs excluding machine-local
metadata. The two runs both returned status 1. The default boundary gives
a Mach 10 potential of 0.697464 against an upper limit of 0.695. Fixing
both boundary values yields an overshoot of 1.344999 against 1.32 in
Table 1. Each passes 23 out of 24 checks. Neither qualifies the full case.

The `boundaries` directory contains the separate field and pressure
interventions for Mach 6 and 10. The same seed labels identify paired
realizations. On Windows with Julia 1.13.5 and one thread the two complete
runs took 461.0 and 431.3 seconds, followed by 140.6 seconds for those
interventions. The respective cumulative allocations were 1.152, 0.530
and 0.572 GB. These timings include different compilation costs.

Run the following from this directory using Python 3 without extra packages.

```sh
python verify25.py
python report_b.py
```

The first script checks all 48 verdicts, the exact short-window prefixes,
seed identities, cadence, per-seed fluctuations and mean estimates from
14,360 recorded rows per boundary condition, including the prefixes.
The largest difference in the recomputed summaries was 2.23 × 10⁻¹⁶
rounded up. The second checks the decomposition of the independent Eq. 7
integral and reports the paired potential changes and standard errors.
Neither script fits parameters or changes the published limits.
