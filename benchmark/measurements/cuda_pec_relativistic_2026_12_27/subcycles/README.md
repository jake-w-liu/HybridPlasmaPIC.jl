# Synchronized PEC subcycles

Run the [driver](../../../cuda_pec_subcycles.jl) in a Julia 1.13.5
project containing this checkout and CUDA.jl. Use one thread, outside
MPI. The recorded runs used the workstation in the [parent study](../README.md)
at `0f8800cf` with the subcycle change. A first version of the shared
benchmark entry point had a parse error at the file guard. The corrected
driver uses an explicit conditional.

```sh
julia --startup-file=no test/runtests.jl device/cuda_yee_em
julia --startup-file=no benchmark/cuda_pec_subcycles.jl
julia --startup-file=no benchmark/cuda_pec_subcycles.jl write DIR
julia --startup-file=no benchmark/cuda_pec_subcycles.jl read DIR
julia --startup-file=no benchmark/cuda_pec_subcycles.jl --cost
```

Both [6.4.1](pec3-641.txt) and [6.6.0](pec3-6.txt) passed 580 checks.
These include odd and even counts, the two contacts of a 32-step
neutral orbit, rejection after one admissible fine drift, and a
tampered plate current. A single interval of length 1/4 with 2, 4, 8
and 16 subcycles converged at orders 2.0004–2.0068 for classical motion
and 1.9981–2.0000 for proper momentum against the capacitor ODE. Both
[6.4.1](p3ref2641.txt) and [6.6.0](p3ref26.txt) passed 84 checks.

The [6.4.1 writer](p3write2.txt) and [6.6.0 reader](p3read2.txt)
passed 96 raw and archive checks with four subcycles, two movers, steps
0 through 2, equal and changed counts, and another accepted step.
The [6.4.1](pec3hist-641.txt) and [6.6.0](pec3hist-6.txt) readers also
passed 96 checks each on the parent schema 1/2 files.

## Same four fine updates

The [6.4.1 service run](p3cost2.txt) compares four calls of length
1/512 with one call of length 1/128 containing four such fine steps.
All 324 checks passed. In each new process state the two paths gave
identical species, fields, time and final energies after 120 fine
updates. They must also match the independent capacitor reference
to 2 × 10⁻⁵. Each species had eight markers per cell. Exclude warmup
pair 0 and service sample 0. Reverse order in pair 1. Entries are
median ms for 54 four-update samples or six other service samples.

| Cells | Relativistic | Subcycles | Setup | Advance | Diagnose | Save | Load | Archive | Resume | CPU bytes for advance |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | no | 1 | 2.189 | 8.027 | .048 | 16.637 | 4.592 | 60.366 | 4.829 | 222,576 |
| 8 | no | 4 | 1.826 | 7.208 | .069 | 20.683 | 9.051 | 71.912 | 9.357 | 198,064 |
| 8 | yes | 1 | 1.965 | 7.255 | .048 | 16.469 | 4.254 | 63.641 | 5.660 | 225,392 |
| 8 | yes | 4 | 2.809 | 7.271 | .060 | 21.184 | 10.068 | 76.376 | 10.416 | 200,880 |
| 256 | no | 1 | 1.958 | 7.219 | .049 | 18.444 | 6.899 | 68.254 | 7.769 | 224,112 |
| 256 | no | 4 | 2.675 | 7.740 | .058 | 22.893 | 11.180 | 71.529 | 10.920 | 199,600 |
| 256 | yes | 1 | 1.534 | 9.619 | .044 | 19.442 | 6.244 | 63.920 | 5.817 | 227,040 |
| 256 | yes | 4 | 1.962 | 9.685 | .058 | 24.399 | 10.896 | 70.396 | 13.529 | 202,512 |

Subcycling reduced host allocation by about 11% per four updates.
Time ratios were 0.898–1.073. Device allocations increased from 96
to 120 bytes. CUPTI counted 104 versus 111 downloads, totaling 2,496
versus 2,616 bytes. Both had one 8-byte upload. The process high
water mark was 1,649,000,448 bytes. Replaying all four updates on
raw load cost 1.62–2.37 times the single-update replay. Archival
resume also exceeded 1.5 times baseline on three of four profiles.
These costs remain visible in the lifecycle screen.
