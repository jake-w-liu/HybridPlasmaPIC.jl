# Additional survivor calibration

The earlier four-call run included unequal pairs and atoms in cells.
It omitted mixed atoms, whose doubled one-call control missed.
Preserve every original result. Use the same 11 alternating pairs for
all six models at four calls against four, four against eight and four
against the revised implementation at four. Require both median ratios
to exceed 1.5 for doubled work and neither to exceed 1.5 for equal and
changed work. Retain GC, allocations and peak RSS. Repeat in fresh
processes for the integrated survivor revision (1b13163c) and the later
reader including the forced-assignment, stock and thermal fixes.
Use the original 281dabe9 input files and old functions. Verify equal
return values before timing each case. Run with Julia 1.13.5,
--startup-file=no, -O1, one thread and a 1 GiB heap hint as before.
This measures the removal and product validators within the respective
builds on the shared host. It cannot settle lifecycle or scaling costs.
