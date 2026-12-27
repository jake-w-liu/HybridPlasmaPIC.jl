# Gauss-compatible wave control

This control was specified after the [raw wave](followup-contract.md),
[instantaneous residual](spatial-contract.md) and [charge bound](charge-contract.md)
experiments. All earlier gates, including the four unsuccessful spatial
comparisons, remain in force for their original inputs. The new control
has independent initial and reference data. It must never replace the
raw series.

## Discrete data

Let G be the edge gradient, C the face curl and H the electric Hodge.
At each analytic sampling time, form the original represented cochains
(e,b) of the raw experiment. Define a second wave family by

    L = Gᵀ H G
    L φ = Gᵀ H e
    p = G φ
    e_c = e − p
    b_c = b.

Use one fixed potential for the gauge and solve in exact rational
arithmetic on orbits under translation by one root cell in y and z.
Test every original node, not only the orbit sums. Require

    Gᵀ H e_c = 0
    C e_c = C e
    e_cᵀ H p = 0
    div b_c = 0.

Apply this to the start, first-step reference and final reference. On
the uniform fine control require p = 0 exactly. Store the starting
cochains in Float64 once. Compare against the exact rational reference
in the Hodge norm. No projection of the numerical solution at any step
or at the endpoint. Measure the input and reference corrections, charge
from storage, drift, splitting work and rounding work separately.

The gradient offset at the start has zero curl. In exact arithmetic it
is an invariant difference between the paired evolutions, since both
magnetic updates and all kicks agree. At the end require the relative
Hodge norm of (e_raw − e_control − p_start, b_raw − b_control) to stay
below 128 n eps(Float64), normalized by the initial raw norm. The
single-rate uniform fine endpoints must agree bit for bit. Check the
charge lower bound against every raw adaptive endpoint using its exact
stored cochains. Never assume the projected family solves the spatial
Ampère equation.

## Unchanged accuracy screen

Use the same n = 4, 8, 16 meshes, two propagation directions, T = 1/16,
h = 1/n, time steps h/32, h/64 and h/128 as in the raw experiment. Keep
the time refinements at n = 4 separate from the spatial sweep. Run
both split policies, single-rate vacuum on the same half-refined mesh
at the macro step, and uniform fine vacuum with two half steps. Check
the signed modified-energy ledger for each single-rate run and both
work increments for both split policies. Keep the unmodified split
comparison against a public first step and the summed-kick equality
tests. The two control families use the same evolution for each policy.

For each direction, family and policy require both successive ratios
of the full relative Hodge errors to exceed 3.5. Require both successive
counterpropagating ratios to exceed 1.0. For each adaptive policy require
3.9 < R < 4.1 for the fixed-mesh temporal ratio of successive endpoint
differences in the Hodge norm. Record each failed comparison separately.
Finish the sweep before returning failure on any accuracy screen. Exact
identity or storage consistency violations stop the experiment.

Repeat the independent semidiscrete residual and static tests with
their original inputs. For the adaptive semidiscrete Ampère residual
at n = 4, 8, 16, measure the fraction of squared residual in gradients
and verify that the projected residual equals the curl-generated load
minus the projected analytic derivative. Do not infer a convergence
rate from an instantaneous residual.

## Execution

Use Julia 1.13.5, one Julia thread, one BLAS thread and one process at
a time on CPU. For small targeted runs the revised memory allowance
permits a free physical memory floor of 7,600,000 KiB. Use a reduced
heap hint for the paired runs and record peak process memory. Retain
any failed runs and each run's source digest. This benchmark is
independent of the package support matrix and production time policy.
