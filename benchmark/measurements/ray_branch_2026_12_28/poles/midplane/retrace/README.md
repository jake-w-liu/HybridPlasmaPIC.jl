# Retrace each complete RF map

A saved deposition is valid only if its density and its entire power
partition match one retraced history. Some earlier dispersion policies
can reach an unusable Hessian or produce incomplete amplitude traces.
Those failures rule out that trace. Other solver errors still propagate.
The Hessian check retains its original threshold and stops ordinary
tracing on failure. The change distinguishes that specific failure and
applies the same attempt logic to the last Stix replay.

The drivers use Julia 1.13.5 from the package root with one Julia and
one BLAS thread, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.
Copy a driver to scratch and run it with `write` against the earlier
0c1ac249 Raycon source. Run it again with `read` against the indicated
revision, keeping the same scratch directory. Each driver now has its
own file prefix. A preliminary combined run reused names for two
different launches. Its mismatched files were discarded and the check
was repeated with isolated names.

| Test | Earlier | With replay correction |
| --- | --- | --- |
| [Zero toroidal wave number](maps.jl) | [Write](mp167old.txt), [four incorrect diagnostics](mp167new.txt) | [New write](eq174old.txt), [56/56](eq174new.txt) |
| [Oblique 3 by 3 launch](tilted.jl) | [Write](mp168old.txt), [six Hessian exceptions](mp168new.txt) | [56/56](mp171tilt.txt) |
| [Changed conversion partition](actual.jl) | [Write](mp171old.txt) | [18/18](mp171new.txt) |

The first two probes use deliberately corrupted partitions. They check
the error returned when every history fails. At zero toroidal wave
number the electron deposition vanishes. In the third probe at 62 MHz
and unit toroidal wave number the midpoint electron fraction of the
launch budget changed. The mapped powers were 2.0290621909254736 × 10⁻¹¹⁷
and 2.0290660984744542 × 10⁻¹¹⁷. The exact map and partition from either
policy replay, while mixing them fails. The [package regression](mp171suite.txt)
passed 3,487 Raycon and annulus checks. The [combined check](../phase/README.md)
adds a cold-ion launch and raw and archive restart with a transmitted child.
