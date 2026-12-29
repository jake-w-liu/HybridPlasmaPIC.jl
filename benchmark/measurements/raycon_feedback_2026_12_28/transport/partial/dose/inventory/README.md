# Can the opening profiles come from the reported plasma?

A ray launched outside the profile blend can give the same deposition
after large changes to the opening plasma. Editing both receivers
together also preserves their agreement. In [five plasmas](probe.jl)
the [earlier readers](r438old.txt) accepted 28 such edits. These
include an increase in density at constant pressure, an increase in
electron pressure at constant density and an increase in ion thermal
pressure with both electron observables fixed.

For each projection weight divide by the volume of its ring and take
the largest ratio. This bounds how much any one surface can receive
per unit of integrated charge, pressure or kinetic energy. The probe
computes these volumes from the geometry of an elongated torus.
The edited profiles exceed conservative upper bounds by factors
of 28.73 to 29.52. An electron-only source has no ion moment to test.

The [revised readers](r438new.txt) rejected all 28 edits and preserved
the destination in every case. The comparison includes Float32 and
Float64, mixed walls, simultaneous ion receivers, each receiver
alone, and both deposition policies. It passed 96 physical and 175
operation and continuation checks. The [two package suites](r438tests.txt)
passed 881 checks. The opening moments still do not determine the
original particles or nodal fields.

## Costs and reproduction

[Four warm pairs](paired.txt) on a shared workstation gave median
time and allocation ratios of 0.988 and 1.00043 across 35 operations.
File sizes agreed. Three timing comparisons for the single receiver
exceeded 1.5. Both ratios exceeded 2.4 for initialization. The other
two flags were for advancement and archive reading. No allocation
comparison exceeded 1.5. Peak RSS was 1.33 and 1.39 GB. These short
measurements leave timing repeatability open.

Use one Julia 1.13.5, BLAS and FFTW thread, startup disabled,
`--compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1250M`
and a project resolving to each checkout with FFTW. Launch the absolute
driver path from the package root with `before OUTPUT` on `2f34b620` and
`after OUTPUT` on that source plus the opening inventory changes.
Use the same new absolute output directory across both processes.
Capture the respective logs as r438old.txt and r438new.txt. The
[reducer](paired.py) compares the ratio of medians and the median
of paired ratios, discarding only the first call of each case.
The [original plan](plan.md) includes the separate split and impulse
studies.
