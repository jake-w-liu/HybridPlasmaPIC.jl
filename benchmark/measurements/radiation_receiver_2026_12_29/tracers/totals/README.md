# Impossible staggered receiver inventories

All earlier staggered kick losses and represented time intervals have
power-of-two denominators. The absorbed energy at each step is the
minimum of the incident fraction and available capacity. A cooling
release is the minimum of the opening balance and power times the
elapsed interval. Addition, subtraction and selection preserve the
property that the odd part of each denominator divides the least
common multiple of the capacity, fraction and power denominators.
This necessary condition allows arbitrary rational inputs. It does
not apply to the momentum share or to full-time stage quadrature.

[The four-step probe](amounts.jl) takes 1/12 of capacity from earlier
absorption, optionally also from cumulative release, and recomputes the
last update. Both edits preserve that replay. All three configuration
values are dyadic. The [prior code](r562before.txt) accepted every edit
through both public readers. Under a synchronous schedule the edited
heat alone assigned 1/3 of capacity to the latest deposit. With a
persistent calendar the same edit left 5/12 after another step.

The [updated reader](r562after.txt) refused the 16 edited records
without changing a live destination. Every valid reload and next step
agreed exactly. The [registered selection](r562tests.txt) includes
legitimate histories with nonbinary configuration denominators as well
as coupled steps. The histories may have other unobserved discrepancies.
This condition cannot reconstruct every earlier transfer.

Use Julia 1.13.5, one thread, `--startup-file=no --check-bounds=yes -O1`
and the test environment from the checkout root. With an absolute path
to `amounts.jl`, pass `baseline` with 4115f7bc's receiver and `fixed`
with this change. Run `test/runtests.jl models/radiating_empic particles/radiation_reaction`.
The [checker](verify.py) reproduces the [summary](summary.txt).
