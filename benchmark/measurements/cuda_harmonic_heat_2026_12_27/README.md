# Cartesian spectral heat on one NVIDIA device

The [model guide](../../../docs/CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux)
defines the grid, even-axis channels and the common cap. The runs used
the heat implementation in this revision atop `c9e444f4`, Julia 1.13.5
and one RTX PRO 4000 Blackwell. The extension disabled scalar indexing.
Only one device workload ran during the cost sample.

| Evidence | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Spectral, harmonic and contrast test sets, 1,784 each | [log](ltensor2-641.txt) | [log](ltensor2-6.txt) |
| Independent spatial and temporal references, 202 each | [log](lref4641.txt) | [log](lref46.txt) |
| 24 changed-count continuations | [write](limhist4-write.txt) | [read](limhist4-read.txt) |
| 12 earlier spectral records | previous writer | [read](heatcross3-read.txt) |

Run the [CUDA Cartesian test file](../../../test/device/cuda_cartesian.jl)
through `test/runtests.jl device/cuda_cartesian` for these test sets plus
the other Cartesian closures. Run the following in a Julia environment
with this checkout and the desired CUDA version from the repository root.

```sh
julia --startup-file=no benchmark/cuda_harmonic_conduction.jl
julia --startup-file=no --threads=1 benchmark/cuda_harmonic_conduction.jl --cost
julia --startup-file=no benchmark/cuda_hybrid_restart.jl write DIRECTORY limited
julia --startup-file=no benchmark/cuda_hybrid_restart.jl read DIRECTORY limited
```

The [synchronized samples](limcost3.txt) include 20 checks against the
serial evolution over ten intervals. The maximum absolute error was
below 1.53 × 10⁻¹⁶. Times are medians in milliseconds. Setup has five
samples, stepping nine and other services three after trial zero.
The measured process peak including compilation was 2.174 GB rounded up.

| Nodes | Mobility | Setup | Step | Diagnose | Save | Load | Archive | Resume | Host bytes/step | GPU bytes/step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Constant | 4.245 | 13.773 | 11.608 | 33.936 | 14.368 | 86.208 | 11.907 | 335,271 | 472 |
| 32 | Spitzer | 4.017 | 19.803 | 12.489 | 28.521 | 15.106 | 82.630 | 14.334 | 348,431 | 464 |
| 1,024 | Constant | 4.250 | 22.351 | 19.975 | 33.864 | 18.078 | 86.033 | 15.165 | 427,271 | 1,672 |
| 1,024 | Spitzer | 3.564 | 19.965 | 17.259 | 38.193 | 16.675 | 89.899 | 15.303 | 438,503 | 1,648 |

CUPTI saw 134 copies of 2,560 bytes in total from device to host for
constant mobility and 133 of 2,552 bytes for Spitzer mobility at either
size. Each step sent eight bytes in one host-to-device copy. Eight
device-local copies moved 2,048 and 65,536 bytes at 32 and 1,024 nodes.
The host traffic therefore stayed scalar-sized but the checks still
impose many synchronizations. These measurements do not establish
a speedup or a scaling limit.
