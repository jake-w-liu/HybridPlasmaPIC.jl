# Common ion velocities on CUDA

At each unit-volume node of a four-cell line or a 4 × 4 plane, use
two species with q = m = 1 and q = m = 2. For each species place two
markers at the node with weights 1/q and 2/q and transverse speeds 1
and 2. Use CIC, zero magnetic field and zero isothermal temperature.
Each species has charge density 3 and flux 5. The bulk velocity of
both species and the mixture is 5/3. With zero current the electric
field and both slips must vanish.

## Device comparison

The [original run](before-6.4.1.txt) at `d25a8177` used Julia 1.13.5,
one thread, CUDA.jl 6.4.1, an NVIDIA RTX PRO 4000 Blackwell and disabled
scalar indexing. Each pair of cases used η = 1/16 then a large η,
with h = min(1/32, 1/(128η)). The last three lines are from a separate
electrostatic replay probe in that process.

| Grid | Precision | Original G | Original E at η = 1/16 | Large η | Original E at large η |
|---|---|---:|---:|---:|---:|
| 4 | Float64 | 1.3323 × 10⁻¹⁵ | 8.3267 × 10⁻¹⁷ | 2⁴⁸ | 0.375 |
| 4 × 4 | Float32 | −7.1526 × 10⁻⁷ | −4.4703 × 10⁻⁸ | 2²⁰ | −0.75 |
| 4 × 4 | Float64 | 1.3323 × 10⁻¹⁵ | 8.3267 × 10⁻¹⁷ | 2⁴⁸ | 0.375 |

The [first corrected run](initial-6.4.1.txt) used the same inputs.
All six cases had zero slip and zero G and E. Each fresh raw restore
repeated the saved boundary and kept G and E zero after a step. The
reader also loaded the six old unprimed files in a new process and
reproduced their original friction arrays.

## Controls

The [Cartesian test file](../../../test/device/cuda_cartesian.jl)
also uses a common speed of 3/4 with charge densities 1 and
1/2 + 2ε. Each ratio is exact, but the separately rounded sums give
a different speed. A third case changes the fluxes of the two
populations by opposite single spacings at 5. The total flux is
unchanged, while the saved species slips must have opposite signs
and the magnitudes set by the shares 2/3 and 4/3.

The next case changes just one ion speed from 1 to 1 + ε at equal
densities of one. Here Γ rounds to 2. The [first correction](one-sided-6.4.1.txt)
used a determinant against this rounded total and got G = 4ε/3.
Centering the mean on the largest contributor instead gives the
expected G = ε/3 and slips −2ε/3 and 4ε/3 in either species order.

The first focused run covered 110 assertions. The final test also
attempts to zero a physical slip and the corresponding electric and
friction fields at one node. The load must fail without changing the
reader. To include the neighboring mixture, checkpoint and motion
tests, run `julia --startup-file=no -t1 --project=PROJECT test/runtests.jl device/cuda_hybrid device/cuda_cartesian`
in each CUDA project on NVIDIA hardware.

The final [6.4.1 run](after-6.4.1.txt) passed 144 assertions from the
mixture, sole carrier and co-motion tests. The six historical files
retained the complete fields and friction on restore and advanced to
zero electric field. The new files also round-tripped exactly and
advanced to zero field. The [scaled checks](scaled.jl) compare 216 rows
against exact rational arithmetic, five checks per row. They test both
signs, both precisions and power-of-two scales up to ±90 in Float32
and ±850 in Float64. The comparisons use a relative tolerance of four
machine epsilons and zero absolute tolerance.

Three species with charges (1, 2, 4) and charge densities (1, 1, d)
also exercise atomic replay. Use two equal-weight markers at each node.
The speeds for the first population are 1, those of the second are
1 − aε and 1 − aε + ε/2, and the third population has speed 1 + bε.
Take a and b from 1 through 4 and d from 1/128, 1/16, 1/8, 1/4, 1/2
and 1. The second flux lies halfway between grid values. A
[preliminary reader](midpoint-6.6.0.txt) rejected 23 of these 96 files.
Bounding the centered flux around the saved bulk velocity restored
all 96 in the final 6.4.1 run. The regression includes a rejected
alteration at a single node.

## Cost

The forward step reuses the inverse-density, trial-vector, pressure
gradient, electric and raw scatter buffers. Unprimed mixture replay
adds one signed scatter per nonempty species and a third Int64 policy
flag. The replay uses the frozen velocity buffer for the shifted mean.

The [driver](costs.jl) loaded the sources at `d1b7e931` and the corrected
tree into one Julia process with distinct temporary package identifiers.
It used CUDA.jl 6.4.1 with one thread. Both workloads used a 64 × 64
Float32 grid and 16,384 markers. The counterflow case negated the second
species' speeds. After three warm-up pairs the driver alternated execution
order over four blocks of eleven synchronized pairs per row. The
[records](costs-6.4.1.txt) give the common-motion flag, operation, block,
pair, whether the original went first, original and corrected times in
microseconds, then host and device allocation pairs in bytes.

| Flow | Operation | Original median ms | Corrected median ms | Median paired ratio | Paired 25th–75th percentiles |
|---|---|---:|---:|---:|---:|
| Common | Step | 12.38 | 12.63 | 0.995 | 0.935–1.083 |
| Common | Initial restore | 4.96 | 5.66 | 1.082 | 0.970–1.241 |
| Common | Primed restore | 4.27 | 4.13 | 0.977 | 0.814–1.038 |
| Counterflow | Step | 11.83 | 12.52 | 1.008 | 0.948–1.321 |
| Counterflow | Initial restore | 4.53 | 4.56 | 1.043 | 0.711–1.156 |
| Counterflow | Primed restore | 4.47 | 4.82 | 1.013 | 0.934–1.111 |

Other qualification jobs shared the GPU. The middle half of each ratio
distribution includes one, so the timings do not establish a speed change.
Step host allocation increased by 12–17 kB and unprimed restore by about
28 kB. Device allocation stayed at 1,408 bytes for a step and 1,900,608
bytes for a primed restore. Initial restore rose from 1,998,928 to
1,998,936 bytes.

Each traced step uploaded eight bytes once and made three device-local
copies of 16,384 bytes. Counterflow downloaded 2,232 bytes in 123 copies
before and after. Common motion went from 2,232 bytes in 123 copies to
2,184 in 121 copies. Restores on both versions uploaded 1,048,584 bytes
in 45 copies, downloading 1,296 bytes in 15 copies for an initial restore
and 1,272 bytes in 14 copies for a primed restore.
