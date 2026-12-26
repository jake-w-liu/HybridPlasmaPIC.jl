# Conducting plates with proper momentum

The [driver](../../cuda_pec_relativistic.jl) and the
[device tests](../../../test/device/cuda_yee_em.jl) use an RTX PRO 4000
Blackwell, Windows driver 596.36, Julia 1.13.5 and CUDA device memory
with scalar indexing disabled. The initial experiment used the
`3086ee84` archive with this change to the PEC source and tests,
outside MPI. The [test suite on 6.4.1](pec1-641.txt) and
[that on 6.6.0](pec1-6.txt) each passed 211 checks. A charged turning
orbit checks transverse impulse against the two path integrals. Its
closing velocity is computed independently by solving a dense 3 × 3
system. Two neutral markers test instantaneous and terminal contacts.

## Uniform capacitor

Use two beams with unit masses and opposite unit charges. Counterflow
starts at velocities ±0.75. The uniform interior charge vanishes, but
the wall charge changes. Unit cell width, c = 1, equal unit number
density and E(0) = 1/4 give the reduced equations

```text
du/dt = E             v = u / sqrt(1 + u²)
dE/dt = −2v           dx/dt = v
```

No marker leaves its starting cell by t = 1/4. Compare to fixed RK4
with 2,048 steps. The 1,024-step control must differ by less than
2 × 10⁻¹⁴. An intentionally classical trajectory must miss the final
speed by more than 0.001. The [6.4.1](pecref1.txt) and
[6.6.0](pecref1-6.txt) references each passed 45 checks. The largest
of the position, speed and electric field errors fell from 5.519 × 10⁻⁴
to 8.637 × 10⁻⁶ over 2 to 16 steps, with orders 1.9982, 1.9995 and
1.9999. The finest energy error per cell was 8.14 × 10⁻⁷.

The [6.4.1 writer](pechist1-write.txt) produced both raw and archive
records at steps 0, 1 and 2 for both movers. The
[6.6.0 reader](pechist1-read.txt) passed 48 checks including all
numerical arrays, the opening record, the current, the ledger and
the next endpoint. Each runtime reports its own provenance.

### Changed-count replay

After adding opt-in resizing, repeat the same reader on those prior files.
Both [6.4.1](pec2hist-641.txt) and [6.6.0](pec2hist-6.txt) passed 96
checks each. The reader first rejects a threefold population mismatch
in strict mode, then restores with `resize=true` and reproduces the next
step. The [6.4.1](pec2-641.txt) and [6.6.0](pec2-6.txt) suites passed 271
checks each. They include growth from an empty species, shrinkage back to
zero, and a failed field replay with all committed data intact.

## Services and transfer cost

Use a single Julia thread and [CUDA.jl 6.4.1](pecost1.txt). Use
eight markers per species and cell with the same initial physical
velocities. Both methods must match their own equations to 2 × 10⁻⁵
at t = 15/64. For the classical equations v = u. The errors were
7.095 × 10⁻⁶ and 2.027 × 10⁻⁶ or smaller. All 156 checks passed.
Exclude pair 0 and service trial 0. Reverse order in pair 1 and
use forward order in pair 2. Each row gives median synchronized
times in ms over 54 steps after warmup or six other service samples.

| Cells | Boris | Setup | Step | Diagnose | Save | Load | Archive | Resume | CPU bytes per step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Classical | 2.011 | 2.511 | .057 | 16.38 | 5.126 | 66.24 | 5.398 | 55,440 |
| 8 | Relativistic | 1.918 | 2.770 | .065 | 16.92 | 5.269 | 66.45 | 5.216 | 56,144 |
| 256 | Classical | 2.418 | 2.710 | .057 | 18.07 | 5.138 | 65.98 | 6.105 | 55,824 |
| 256 | Relativistic | 2.097 | 3.037 | .060 | 19.37 | 5.725 | 64.64 | 6.622 | 56,544 |

Proper momentum increased step time by 10–12% on these two small
cases. Each step allocated 24 device bytes. The largest process RSS
was 1,600,737,280 bytes, including warmup. CUPTI recorded 26 device
to host copies totaling 624 bytes and one 8-byte host to device copy
in every traced step. No transfer scaled with population or grid
length in this comparison. This does not establish large-grid scaling.

Use separate Julia projects with this checkout and CUDA.jl 6.4.1 or
6.6.0. Run the first two commands on both versions. For the next two
switch projects between writing and reading. Use a new directory.

```sh
julia --startup-file=no test/runtests.jl device/cuda_yee_em
julia --startup-file=no benchmark/cuda_pec_relativistic.jl
julia --startup-file=no benchmark/cuda_pec_relativistic.jl write DIR
julia --startup-file=no benchmark/cuda_pec_relativistic.jl read DIR
julia --startup-file=no --threads=1 benchmark/cuda_pec_relativistic.jl --cost
```
