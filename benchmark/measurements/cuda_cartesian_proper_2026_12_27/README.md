# Relativistic cold sheets on one NVIDIA GPU

Cartesian electrostatic PIC advanced proper velocity in D1–3 and both
precisions. All time orders were between 1.967 and 2.011. Fourteen
spatial order checks missed the original interval on 8 → 16 cells.
The separate 16 → 32 → 64 study passed all 114 checks per runtime.
The coarse misses remain in the record.

Runs used Julia 1.13.5 on Windows, one thread, outside MPI on the RTX
PRO 4000 Blackwell, driver 596.36, with scalar indexing disabled.
The first two variants used `4cd0d1ba` plus the new proper-velocity
path. The final variant uses `7bd98536` with the same equations and
a separate field kernel. All variants use the same signed scatter
and Fourier plan policy.

## Initial data

Use a periodic box of side 8 and one electron per cell with unit mass,
charge −1 and weight equal to cell volume. A uniform background of +1
balances the mean. In units with c = 1 the uniform proper velocity U
has magnitude 1/2. Take it either parallel to the diagonal through
the active spatial directions or perpendicular to it. In D1 and D2
the transverse choice points along the first inactive direction. In
D3 it points along (1,−1,0). Add q = A cos(π Σ x / 4) to each active
component of U at the cell centres, with A = 1/16. The public input
is physical velocity v = u/√(1 + |u|²). The electric force changes the
same scalar q in each active component. The transverse momentum stays
constant on each sheet, but its physical velocity can change.

## Independent reference

[planes.jl](planes.jl) uses the sum of the initial cell indices modulo
the number of cells per side to label planes. All translations that
preserve this label preserve the initial velocity. Only diagonal Fourier
modes survive, so each positive harmonic k contributes a real sine
kernel of amplitude 2/(m D k) for m planes. The derivative annihilates
the Nyquist mode. Gathering uses the transpose of the plane weights.

For the time study the mesh has eight cells per side. Each CIC cloud
has two nodal weights per dimension. Expanding their product in the
plane index gives the deposition matrix. The reference checks that
every particle stays in the original cell for every stage. At 256-bit
precision, RK4 with 256 and 512 steps determines the time-continuous
trajectory on this fixed grid. The [device study](waves.jl) uses
4, 8 and 16 synchronized intervals to reach time 1.

For the spatial study, let ξ be the mean of a sheet's displacement
over the active axes. Integrating the longitudinal Gauss equation
between cold sheets gives dq/dt = −ξ + ⟨ξ⟩, where the last average
is over all sheets. The constant subtracts the mean force, so a
common translation produces none. The calculation evolves this
equation with dx/dt = v. Doubling both the phase quadrature and the
RK4 step count changed the reference by less than 7 × 10⁻¹⁴. A
separate discrete calculation uses 128 Verlet steps with TSC on
the same meshes as the device. It convolves the three weights on
each axis and wraps contributions to diagonal planes. Its agreement
with the full particle and field solve isolates the spatial error
from an error in the device implementation.

## Results

Errors are maxima across particles and components, divided by A,
using minimum periodic differences for positions. Each test requires
both consecutive orders strictly between 1.7 and 2.2 for each of
position, physical velocity and proper velocity.

| Refinement | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 | Orders |
| --- | --- | --- | --- |
| CIC time, 4–16 steps | [all 36 pairs passed](relx2wave641.txt) | [all 36 pairs passed](relx2wave6.txt) | 1.9673–2.0110 |
| TSC mesh, 8–32 cells | [14 failed pairs](relx2wave641.txt) | [14 failed pairs](relx2wave6.txt) | 1.5932–2.0566 |
| TSC mesh, 16–64 cells | [114/114](relx2fine641.txt) | [114/114](relx2fine6.txt) | 1.7552–2.0662 |

The final kernels reproduced every recorded error and order from
the combined-kernel table on both runtimes. The new logs cover
the original study on [6.4.1](relx3wave641.txt) and [6.6.0](relx3wave6.txt)
and the finer grids on [6.4.1](relx3fine641.txt) and [6.6.0](relx3fine6.txt).

The 8–32 study and time study together returned 178 passes and
14 failures per runtime. The failures were all in the first spatial
pair. D3 missed all three quantities for each stream, and D1 missed
parallel position. Both precisions gave this pattern. Even in the
larger 64³ load, errors against discrete TSC remained below 1.97 ×
10⁻⁵ in Float32 and 1.40 × 10⁻¹³ in Float64. See the separate work on [nonrelativistic waves](../cuda_wave_controls_2026_12_27/README.md) for the corresponding CIC study.

## Restart, rollback and diagnostics

The complete Cartesian file passed 7,373 checks on [CUDA.jl 6.4.1](relx2dev641.txt)
and [6.6.0](relx2dev6.txt) with the fully combined kernels. The
[tests](../../../test/device/support/cuda_electrostatic_proper.jl)
compare a direct DFT on anisotropic grids including two-cell axes,
check inactive momentum, repeat synchronized steps, reject histories
and test a late kick failure. An [initial harness](relx1focus641.txt)
incorrectly expected a moving, unit-weight neutral to have zero
kinetic energy. The regression now checks its positive kinetic energy
and checks zero energy separately with zero weight.

A [6.4.1 writer](relx1wr.txt) stored initialized and advanced states
in both formats, with two transverse velocities and both precisions
on D1 TSC, D2 CIC and D3 PCS. A [6.6.0 reader](relx1rd.txt)
started with zero particles. All 48 restores matched the saved
state and the next step exactly apart from runtime metadata. The
[combined-kernel reader](relx2compat.txt) repeated those comparisons.
Readers using the final drift kernel also passed all 96 assertions
on [6.4.1](relx3read641.txt) and [6.6.0](relx3read6.txt).

## Kernel and memory tradeoffs

The first version launched a gather and kick, conversion to velocity,
and drift separately. Combining all three operations at the opening
and both at the close saved six launches for two populations, but
increased one D3 median from 936 to 3,778 μs. The final version
combines conversion and drift only. It saves a write and read of
the three velocity components per marker and one launch per
population. It leaves the wider stencil separate.

[fusion.jl](fusion.jl) compares proposed states at the same opening,
after three warmups and 32 timed evaluations per method in alternating
order. All accepted states remained unchanged. Proposed fields,
positions, low coordinate parts, proper velocities and public
velocities agreed bit for bit. The two actual samples of the full
combination are [6.4.1](relx2fuse641.txt) and [6.6.0](relx2fuse6.txt).
The table below compares separate operations to the selected drift
kernel. Each pair has the same copy trace and the same number of
device bytes allocated. Times are medians on a shared GPU.

| CUDA.jl | Precision | Grid | Separate μs | Combined drift μs | Host bytes saved |
| --- | --- | --- | ---: | ---: | ---: |
| [6.4.1](relx3fuse641.txt) | Float32 | 64² | 584.7 | 569.1 | 2,560 |
| 6.4.1 | Float32 | 16³ | 813.3 | 987.8 | 2,528 |
| 6.4.1 | Float64 | 64² | 935.5 | 963.7 | 2,624 |
| 6.4.1 | Float64 | 16³ | 657.0 | 648.4 | 2,568 |
| [6.6.0](relx3fuse6.txt) | Float32 | 64² | 611.7 | 607.1 | 768 |
| 6.6.0 | Float32 | 16³ | 743.6 | 712.8 | 768 |
| 6.6.0 | Float64 | 64² | 898.2 | 864.0 | 832 |
| 6.6.0 | Float64 | 16³ | 1,019.9 | 993.8 | 768 |

The proposed step used less host memory in every comparison and was
slower in two. The public step additionally validates state, prepares
publication and advances the clock. Full-step measurements against
classical motion are retained for [separate launches](relx1cost641.txt)
and the [first combined version](relx2cost641.txt), also on 6.6.0
([separate](relx1cost6.txt), [combined](relx2cost6.txt)). The two
velocity laws solve different physical equations.
On the final version the complete proper-velocity step took 762–1,273 μs
on [6.4.1](relx3cost641.txt) and 697–1,482 μs on [6.6.0](relx3cost6.txt).
All eight medians exceeded those of the corresponding classical runs.
The proper solver still used four downloads totalling 76 or 80 bytes
and one 8-byte upload per step. It holds two additional proper velocity
triples for the accepted and opening phases, a third for the proposed
phase, and the previous coordinates and their Float32 rounding tails.

## Reproduction

Use the active Julia project with the checkout and desired CUDA.jl
version. Run from this directory in a fresh process per command.

```text
julia --startup-file=no --threads=1 waves.jl
julia --startup-file=no --threads=1 waves.jl --fine
julia --startup-file=no --threads=1 fusion.jl --full
julia --startup-file=no --threads=1 fusion.jl
julia --startup-file=no --threads=1 coupled.jl cost
julia --startup-file=no --threads=1 coupled.jl write DIR
julia --startup-file=no --threads=1 coupled.jl read DIR
```

The first command includes the original failing coarse checks.
For cross-runtime continuation use a new DIR with the 6.4.1 writer
and pass it to the 6.6.0 reader. From the repository root, run
`julia --startup-file=no test/runtests.jl device/cuda_electrostatic_cartesian.jl`.
