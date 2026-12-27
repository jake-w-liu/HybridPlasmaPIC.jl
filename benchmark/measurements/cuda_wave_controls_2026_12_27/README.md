# Spatial error in three Cartesian plasma experiments

One TSC marker per cell passed the diagonal electrostatic wave test
in both precisions. The same load with CIC produces a second harmonic
absent from the continuum trajectory. In the ion sound wave, reducing
the step by eight resolved the quarter-period order failures in Float64.
Two Float32 density orders still failed. In the heat test, a five-point
CPU calculation reproduced the loss of order for mixed signs of the
guide field. The original three experiments and their limits remain
unchanged.

The production source was `7b3efdc9`. Runs used Julia 1.13.5 on Windows
with one thread outside MPI. The device was an RTX PRO 4000 Blackwell,
driver 596.36, with scalar indexing disabled. The host used one OpenBLAS
thread. The [CPU comparisons](cpu.txt) passed 252 checks. Applying the
[continuum requirements](continuum.txt) to the CPU results added 13
passes and 17 failures. Six failures were CIC position and velocity,
six were acoustic density and pressure at the original step, one was
acoustic density at a quarter of that step and four were heat orders.
The [separate perturbations](sensitivity.txt) had 185 passes and seven
failed orders. No solver, checkpoint policy or performance target
changed.

## One electron per cell

In the [CIC experiment](../cuda_cartesian_electrostatic_2026_12_27/README.md#a-diagonal-plasma-oscillation),
each active velocity starts at A cos θ with A = 1/16, θ = k Σ x and
k = π/4. At t = 1 the sheet displacement and velocity are A cos θ
times sin(1) and cos(1), respectively. The [CPU calculation](cpu.jl)
advances `ElectrostaticPIC` through 128 steps and completes the last
half kick for comparison with velocity Verlet. All 18 normalized
position and velocity error maxima at 8, 16 and 32 cells per side
agree with the [original Float64 device rows](../cuda_cartesian_electrostatic_2026_12_27/cewave1.txt)
within 2.23 × 10⁻¹⁶.

The [independent calculation](electrostatic.jl) evaluates the complex
response of each particle to a Fourier exponential. Translation within
a plane leaves only diagonal modes. The conjugate response deposits
charge. Mode r has electric multiplier −i/(D r k) in each active
direction. This comparison uses the discrete time map at the same
step as the full solver. All displacements remained below 0.212 cell
widths, small enough for the initial CIC cells to stay valid.

For cell width h = 8/m, set cᵣ = cos(πr/m) and bᵣ = 2 sin(πr/m)/h.
At displacement u the CIC gather factor relative to the cell centre
is (cᵣ + i bᵣ u)ᴰ. Write the displacement as
A X cos θ + A² Y sin(2θ) + O(A³). Expanding the force gives

```text
ωᵣ² = bᵣ cᵣ^(2D−1) / (r k)
Hᵣ = bᵣ² cᵣ^(2D−2)
Q = [4D H₁ − (D−1) H₂] / (8k)
X″ = −ω₁² X                 X(0) = 0, X′(0) = 1
Y″ = −ω₂² Y + Q X²          Y(0) = 0, Y′(0) = 0
```

The first term of Q comes from gathering at the shifted particle.
The second comes from nonlinear deposition. The small-amplitude
coefficient Q tends to k/2 as h decreases. This expansion needs
particles inside their original cells and gives no fixed-amplitude
limit after they cross. The CPU script advances X and Y by the same
centred difference as the full map. Halving A three times gave orders
2.999–3.004 for the residual in the second harmonic after division
by A. At m = 32 in D1 the predicted normalized velocity harmonic
was 0.00632672, the measured CIC harmonic 0.00632670 and the TSC
harmonic 0.00024678.

[Three wrong-method checks](mutations.txt) changed one term at a time
in private copies of the reference at m = 32. Reversing the electric
force in D1, dropping D in the D3 multiplier and gathering on the
initial D1 labels changed normalized velocity by 0.995, 0.688 and
0.00622 respectively, above the 10⁻⁹ Float64 comparison limit.

The [TSC device trial](device.jl) passed 48/48 checks on each of
[CUDA.jl 6.4.1](device641.txt) and [6.6.0](device6.txt). Position and
velocity orders ranged from 1.7254 to 1.8994 within the required
1.7–2.2 interval. The largest normalized errors against the discrete
trajectory were below 4.08 × 10⁻⁶ in Float32 and 1.08 × 10⁻¹³ in
Float64. TSC reduced all six fine-grid Float64 errors. On eight cells
in D2 and D3 it increased both errors.

## Quarter-period ion sound wave

The [original TSC experiment](../cuda_polytropic_power_2026_12_27/README.md#sound-wave)
uses four markers per cell, A = 1/128, k = 2π and 1/4 unit of time.
The CPU `HybridStepper` reproduced all three Float64 mode amplitudes
for all four meshes and three exponents within 2.56 × 10⁻¹⁴ of
[CUDA.jl 6.4.1](../cuda_polytropic_power_2026_12_27/pg1acoustic641.txt).

The four offsets a from the nearest node are ±1/8 and ±3/8, with
mean square 5/64. For q = 2π/m, the local TSC response is
1 + (1/4 + a²)(cos q − 1) + i a sin q. Differentiating its conjugate
and averaging gives the [linear density response](linear.jl).
For sound speed one, let F be the initial density rate divided by A
and ω the spatially discrete frequency. Then

```text
F / (2π) = 1 − 49 q² / 384 + O(q⁴)
ω / (2π) = 1 − 97 q² / 768 + O(q⁴)
h = 1/(4 r m)                  φ = 2 asin(h ω/2)
h F sin(r m φ) / sin φ − 1 = [−1/768 + 1/(128 r²)] q² + O(q⁴)
```

The peak occurs at a stationary point of the sine, so the phase
error contributes only at fourth order here. The spatial and time
terms have opposite signs. The script checks the fourth-order
remainder on 64, 128 and 256 cells. With r = 1 the signed linear
error changes sign between 8 and 16 cells, and the next order is
1.231. For r = 4 the nonlinear Float64 density order at γ = 3 was
1.694 on 32→64, still below 1.7.

The [r = 8 trial](acoustic.jl) passed 106 of 108 checks on each of
[6.4.1](acoustic641.txt) and [6.6.0](acoustic6.txt). All pressure and
velocity orders passed. The minimum Float64 density order was 1.738.
The table shows the final density orders with Float32 inputs.

| γ | Device | Dense Float64 evolution | Round only last position | Round every drift | Carry remainder to next drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4/3 | 1.925 | 2.203 | 2.174 | 1.363 | 2.304 |
| 5/3 | 1.625 | 2.119 | 2.033 | 1.424 | 2.027 |
| 3 | 1.434 | 1.738 | 1.670 | 1.488 | 1.643 |

The [dense experiment](sensitivity.jl) evaluates each TSC cloud by
distance and uses the periodic cotangent differentiation matrix.
With Float64 inputs it agrees with both recorded Float64 density
amplitudes within 10⁻⁹ on these meshes. In the table the initial
velocity, γ and reference pressure are rounded once to Float32,
then only the indicated coordinates are rounded. Five perturbed
orders failed. Rounding the final coordinates alone suffices to miss
the limit at γ = 3. These perturbations isolate a sensitivity, and
cannot assign the full device discrepancy to drift. The real device
also rounds weights, fields and kicks.

## Paired face heat

For the [mixed-sign study](../cuda_paired_faces_2026_12_27/README.md#independent-heat-and-wave-checks)
let A and C be the sums of active diagonal and off-diagonal
conductivities, respectively. On this diagonal wave the rate reduces
to `[A Δ₁ p + (C/4) Δ₂ p] / dx²`, where Δⱼ is the unscaled second
difference at offset j in the plane index. The CPU calculation uses
the stored pressures and retains wide differences throughout. The
coefficient of the leading symbol error is proportional to A + 4C,
which in D2 is only −5/224. Even with unrounded input the 8→16
orders are 0.9821 in D2 and 1.7337 in D3.

In D2 on 32→64 cells, the order was 1.95772 for exact sampling,
1.60049 for the stored Float32 pressure and 1.59990 on the
[device](../cuda_paired_faces_2026_12_27/face3ref.txt). The input
quantization alone changed the pointwise rate by up to 7.39 × 10⁻⁶
at 64 cells. Across all 24 cases the maximum discrepancy between CPU
and device pointwise error magnitudes was below 1.07 × 10⁻⁸.

A separate constant-guide trial replaced the anisotropic part with
a second difference between the integer offsets −b and +b along the
field. All mixed-sign orders passed, but the D2 Float64 error on eight
cells increased by a factor of 14.49. For b = (1, 2, 3), the D3
coarse order fell to 1.253 in both precisions. Those two failures
and the larger errors rule out this alternative for the study.

## Reproduction

From this directory, use a Julia environment with the package checkout,
MPI and CUDA. Run the device commands in each CUDA environment.
Use one OpenBLAS thread. The CPU reference and TSC device scripts
returned zero. The continuum, acoustic and perturbation runs returned
one with the order failures listed above. The logs replace local
machine paths with placeholders.

```sh
julia --startup-file=no -t1 --heap-size-hint=800M cpu.jl
julia --startup-file=no -t1 --heap-size-hint=800M cpu.jl --continuum
julia --startup-file=no -t1 --heap-size-hint=1100M device.jl
julia --startup-file=no -t1 --heap-size-hint=1100M acoustic.jl
julia --startup-file=no -t1 --heap-size-hint=800M sensitivity.jl
```
