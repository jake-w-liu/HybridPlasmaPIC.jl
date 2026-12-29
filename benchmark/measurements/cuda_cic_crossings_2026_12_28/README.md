# One electron per cell after CIC support changes

The [earlier diagonal-wave calculation](../cuda_wave_controls_2026_12_27/README.md#one-electron-per-cell)
predicted the quadratic harmonic while the particles stayed in their
initial cells. Here the amplitude stays at 1/16 as the grid is refined.
The particles start at cell centres in a periodic box of side 8.
Each active velocity is the same cosine of the sum of the coordinates,
with wavenumber π/4. The comparison time is 1.

## Following the planes

A plane is indexed by the sum of the initial cell indices modulo m,
where m is the number of cells on each axis. With equal displacements
x along all D axes, let a and f be the integer and fractional parts
of 1/2 + mx/8, using floor also for negative displacements. The cloud
of a particle on plane j contributes to plane j + Da + r modulo m
with weight `binomial(D, r) * f^r * (1 - f)^(D - r)` for r from 0 to D.
These weights sum to one and also gather each field component.
[planes.jl](planes.jl) uses
one real FFT on the planes, the diagonal Poisson multiplier
−i/(D r π/4) for positive frequency index r below Nyquist, and the
inverse transform. The background cancels the mean. The derivative
vanishes at Nyquist. The particle displacement stays unwrapped.

[54 checks](cx252ref.txt) included agreement to within 10⁻¹³ with
the direct Fourier sum at m = 8, 16, 32 and 64. At m = 128, 76 planes
ended with a changed cell index in each dimension. This was the first
tested resolution with periodic wraps. The physical CUDA solver ran
128 steps for each resolution through m = 256 in D1 and D2 and
m = 128 in D3. Every active component of every marker was compared.
Both [CUDA.jl 6.4.1](cx261641.txt) and [6.6.0](cx2616.txt) passed 72
checks on the RTX PRO 4000 Blackwell. The largest differences from
the discrete calculation divided by the amplitude were 4.261 × 10⁻⁶
or less in Float32 and 1.366 × 10⁻¹³ or less in Float64.

At m = 128 the maximum Float64 errors against the continuum oscillator,
divided by amplitude, were as follows.

| Dimension | Position | Velocity | Wrapped coordinates |
| --- | ---: | ---: | ---: |
| D1 | 0.00166747 | 0.00590585 | 1 |
| D2 | 0.00178108 | 0.00635946 | 152 |
| D3 | 0.00188988 | 0.00662062 | 29,184 |

Neither doubling from 32 to 64 nor doubling from 64 to 128 recovered
the required 1.7–2.2 orders. Agreement with the discrete map leaves
the original one-marker CIC continuum gate open.

## Separating time and space

For N steps, velocity Verlet on the unit oscillator has phase
φ = 2N asin(1/(2N)). For initial velocity u the displacement at time
1 is u sin(φ)/√(1 − 1/(4N²)) and the velocity is u cos(φ).
[90 checks](cx268local.txt) used this reference at N = 128, 256 and 512.
On doubling from 2,048 to 4,096 planes, the maximum error orders
ranged from 0.99917 to 0.99970. The root mean square orders were
1.475–1.500. These finer grids use only the reduced calculation.

At 4,096 planes the largest position errors occurred on sheets
that travelled 0.498–0.519 cell widths in magnitude. For velocity
the corresponding travel was 0.456–0.478 cell widths. The 40–42
slow sheets with |u| < 4/m contributed 29.5–35.7% of total squared
error for each observable. Their initial speed limits free travel
to less than half a cell in one time unit. The maximum is therefore
especially sensitive to the sheets near a change of CIC support.

## Reproduction

Use Julia 1.13.5 and the package source at `5d467ca5` with these
scripts. The project must include FFTW and HybridPlasmaPIC. For
the device run include the selected CUDA.jl version and run outside
MPI. From this directory, use one OpenBLAS thread and run the following
commands for the corresponding project.

    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" reference.jl
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" localization.jl
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" device.jl
