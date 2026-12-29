# Longitudinal fields on Cartesian grids

In the component parallel to direction d, a field that depends only
on coordinate d has zero curl. The same holds for any constant. When
all six rows have that property, the vacuum inverse on the field block
is exactly the identity. The check reads only the field suffix and
keeps the preceding particle rows intact. A transverse wave still
requires the Maxwell solve.

[The two- and three-dimensional probe](axes.jl) uses a nine-cell
propagation direction, four layers of cold markers per cell, and a
guide field at 2⁻¹⁰⁰ or 2⁻²⁰⁰. The controls rotate this geometry
through the five axis choices and swap the weak and strong inputs in
the inverse. [Previously](r597original.txt) all 20 direct applications
and all ten charged steps changed an axial input. The largest relative
guide error was 6.31e35. [The corrected run](r597corrected.txt) kept
every weak row and every guide exactly. The
[registered selection](r597registered.txt) passed 2,741 assertions.

Run on Julia 1.13.6 with one compute and one BLAS thread from an
instantiated checkout. Choose `original` on 02ce2e28, or `corrected`
with this revision. The measured snapshots had the same serial
Maxwell implementation as these two revisions.

```sh
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=. benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/axes.jl corrected
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=. test/runtests.jl models/implicit_em
```

This study covers serial all-longitudinal right-hand sides. A mixed
transverse wave and a discontinuity between pencils require further
checks.
