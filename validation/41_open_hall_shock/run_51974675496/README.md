# Fresh resistive shock comparison

[Validation run 51974675496](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51974675496/job/160702070863)
ran the complete axial comparison on `963b324ccf1b0d0c68779e2486e354dba2115b7a`
with Julia 1.13.5. The campaign took 8,398.63 seconds and reported a
4,679 MB peak. The job failed three unchanged limits. The new zero-flux
reference passed all eleven of its comparisons.

The [artifact](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51974675496/artifacts/17929328294)
has SHA-256 `a31102777c6c3f942725d77798442719fc7394f7c2a65865b436badf96c03a7f`.
The [metrics](metrics.tsv), [scalars](scalars.tsv) and [profiles](profiles.tsv)
are its three case CSV files with tabs as separators. [Seeds](seeds.txt)
retains the 28 result lines from `run.log`, starting at the group name.

Run `julia --startup-file=no check.jl` here. The [script](check.jl)
checks the scalar means and standard errors against the four individual
seeds, recomputes the averaged jump and energy residuals, compares the
mean profiles over all 49 distances and checks the limit and outcome of
every metric. Every one of the 1,372 profile and eight scalar rows
retained from [run 51873906351](../run_51873906351/README.md) recurred
exactly, including its standard error. The [output](checks.txt) records
593 consistency checks and the three reproduced scientific failures.

| Comparison to the fine Hall ensemble | Zero endpoint rate | Zero exterior flux |
| --- | ---: | ---: |
| Relative speed difference | 3.841% | 0.930% |
| Relative density and isothermal pressure RMS | 7.753% | 1.957% |
| Relative magnetic field RMS | 6.670% | 1.711% |

Each column uses the corresponding reference's normalization. For the
original reference, 97.06% of the squared density difference and 96.61%
of the squared magnetic difference occur three or more inertial lengths
behind the front. The largest differences are 7.5 and 9 lengths behind
the front, respectively. Matching the resistive flux removes most of
the discrepancy with the same interior reference stencil. This result
leaves the original comparison and its failed exit status in place.

## Checkout replay

The repository used to exclude both text files from this directory.
The [seed rows](seeds.txt) and [historical output](checks.txt) now
travel with the profiles. The registered [open shock tests](../../test/open_hall_shock.jl)
run [check.jl](check.jl) in an isolated module. The test reproduces
the archived decisions, including the three failures at the original
limits. It never substitutes the zero exterior flux reference for the
separate model. Julia 1.13.5 and 1.13.6 each passed 4,233 checks in
the complete file, including these 593 consistency checks. To replay
only the stored comparison, run the following from the repository root.

```text
julia --startup-file=no --threads=1,0 validation/41_open_hall_shock/run_51974675496/check.jl
```
