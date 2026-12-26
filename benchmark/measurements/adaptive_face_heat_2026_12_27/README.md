# Heat through a refined face

The [model guide](../../../docs/ADAPTIVE_YEE_HYBRID_PIC.md#limited-transverse-reconstruction)
defines the opt-in scalar and diagonal heat law. The [pre-edit checks](contract.md)
cover the flux, donor budget and restart. These measurements use one
Julia 1.13.5 thread on Windows 11 with an Intel Core Ultra 7 265K.
The project had MPI.jl 0.20.29, FFTW.jl 1.10.0 and SpectralOperators.jl
0.1.10. No GPU or MPI launcher was used.

## Reproduction

From this directory run the same scripts in separate processes.
`PARENT` develops commit `6db66502`, `PROJECT` develops the candidate and
`DIR` is a fresh scratch directory shared by the processes. Set
`OPENBLAS_NUM_THREADS=1`. The [parent](parent.txt), [write](write.txt)
and [read](read.txt) logs identify the Git revision and record SHA-256
over the production sources named in [run.jl](run.jl), with LF endings.
Other changes were active in the checkout during the runs.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PARENT run.jl parent DIR
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT run.jl write DIR
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT run.jl read DIR
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT profiles.jl
```

## Normal flux with a transverse gradient

The [profile script](profiles.jl) runs the actual diffusion pass on leaf
energies with κ = (1, 0, 0) and dt = h²/16. Refine x < 1/2 once on a
periodic mesh with coarse width h. For T = 1 + min(y, 1 − y), the maximum
one-step change in temperature with the two-point formula is h/24. In the [measurements](profiles.txt)
at h = 1/2, 1/4 and 1/8, the limited reconstruction leaves every leaf
unchanged, including at the seam. The original two-point law still gives
1/48, 1/96 and 1/192.

## Oblique gradient

Use the same x and y spans with two coarse cells along z. Near x = 1/2
the profile is `T = 2 + u + u² + 4 min(y,1−y)` with `u=x−1/2`.
The linear term in u turns at ±1/4 to make the profile periodic.
All turning points lie on coarse faces. The cell means include the
variance of u within each leaf.

The exact flux into the fine region is one at x = 1/2. The fine
temperatures differ from the transverse mean by ±h. The normal part
of the coarse mean exceeds the normal part of the fine mean by
3h/4 + h²/4. Dividing by the normal centre distance 3h/4 gives an
average numerical flux of 1 + h/3. Recover the flux from each fine
cell's energy increment by removing the known contribution −1 + h
from its other x face. This calculation uses no stencil indices.

| Coarse width | Absolute error of the face mean | Two-point flux range | Limited flux range |
| --- | ---: | ---: | ---: |
| 1/4 | 1/12 | −1/4 to 29/12 | 0 to 13/6 |
| 1/8 | 1/24 | −7/24 to 19/8 | 0 to 25/12 |
| 1/16 | 1/48 | −5/16 to 113/48 | 0 to 49/24 |

The numerical face mean converges at first order. The limiter prevents
the negative tile flux in this test. It preserves the total over each
opposite pair by moving the remaining flux through its other tile.
The largest absolute tile error approaches one. This rules out a
pointwise convergence claim for oblique gradients on these meshes.
The results concern a single diffusion pass with no flux cap.

## Persistent steps and restart

A separate public model run uses a unit cube, 36 leaves, zero magnetic
field, no live ions and unit background density. Use the transverse
profile with an extra 1/32 on the coarse side. Take one step before
timing the next four steps. After five steps the second sample for each
law coarsens to eight leaves before saving. A pending remesh retains its
physical origin. Saving and loading it repeat the transfer.

| Law | Four warm steps before fixed save (ms, MB) | Four warm steps before remesh (ms, MB) | Fixed raw, archive save (ms) | Pending raw, archive save (s) |
| --- | ---: | ---: | ---: | ---: |
| Parent two-point | 8.48, 8.26 | 312.94, 8.26 | 868, 397 | 3.17, 3.27 |
| Current two-point | 7.02, 8.26 | 10.98, 8.26 | 515, 503 | 2.79, 2.54 |
| Limited linear | 6.98, 8.41 | 8.38, 8.41 | 132, 72 | 3.06, 2.54 |

The second parent timing includes 194 ms of garbage collection. The
fixed saves include compilation. Each row retains a single sample
per layout under concurrent workstation load. The timings do not
establish a speedup. Allocations are decimal MB. The logs also give
setup, diagnostics, file sizes and process peak memory.

The current two-point and reconstructed operators allocated 4.96 and
6.36 MB for the oblique profile with 2,304 leaves. That diffusion pass
took 4.52 and 5.61 ms. For the transverse profile with as many leaves,
one reconstructed setup took 134 ms compared with 12.2 ms for the
two-point setup. The separate step timings were 4.67 and 5.83 ms.
The profile runs do not isolate compilation or garbage collection.

The new default-policy checkpoints, diagnostics and next-step states
matched the parent values exactly on both layouts. The fresh reader
ran twelve comparisons, in three groups of four. It read the parent
two-point records, then the current two-point records and finally the
limited records. Each group covers raw and archive loads on the
unchanged and remeshed layouts. All reproduced the saved state,
diagnostics and next-step record. The reconstructed loads took 149 ms
raw and 8.45 ms archived on the fixed mesh, and 3.14 s raw and 2.82 s
archived on the remeshed case. Raw loads included 145 and 253 ms of
compilation. The read process peaked at 1.89 GB.

The [bounds-checked tests](tests.txt) passed 525 assertions across the
three adaptive hybrid test files with `-O0 --check-bounds=yes` and
`test/runtests.jl models/adaptive_yee_hybrid`. They cover rectangular
cells at both precisions, both tangential directions, a cap, cold and
hot donors, failed regrids, incompatible laws, damaged records and
continuation. This evidence is limited to the serial model.
