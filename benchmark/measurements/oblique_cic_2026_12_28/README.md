# Pressure work and magnetic flux in the CIC fields

At a fixed time the density-only pressure term −∇h is conservative,
and the magnetic field has zero divergence. These statements about
the continuum imply zero pressure work per charge around a closed
loop and zero magnetic flux out of a closed cell. The
[mixed grid operators](../../../docs/MIXED_HALL_OPERATORS.md) pass
the corresponding nodal curl and divergence checks with the enthalpy
option. The componentwise [CIC gather](../../../src/coupling/mixed_cic.jl)
in the ion push does not preserve either identity in space.

The following diagnostics use the opening loads of Cases 42 and 46
and four [shorter histories](../oblique_upstream_2026_12_28/README.md).
All original campaign settings and scores are unchanged. This identifies
a numerical discrepancy at resolved scales without measuring its effect
on the shock profiles at ages 20 through 40.

## Frozen opening states

For a square cell of side d, integrate Ex dx + Ey dy around the
counterclockwise boundary. CIC is linear along each edge, so evaluating
the gathered field at each midpoint integrates the loop exactly.
Dividing by d² gives the cell average of its curl. The particle update
uses a point gather. This loop tests the spatial field seen by a particle,
without imposing a trajectory or advancing in time.

[The Julia probe](gather.jl) uses the campaign constructor, fixes
the ions at their initial positions and calls the production Hall
operator with zero bulk velocity and uniform field to isolate pressure.
It samples every interior loop through the production gather, omitting
four cells at each axial end and retaining the periodic seam.
The table gives the mean of four RMS values for seeds 1 through 4,
in the original normalized units.

| d | Protons + He++ per cell | Force | Grid curl | Loop work per charge | Loop work / d² | Transverse force |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.5 | 64 + 16 | −Dp/n | 0.01663 | 0.02376 | 0.09505 | < 1e−16 |
| 0.5 | 64 + 16 | −Dh | < 1e−15 | 0.02349 | 0.09394 | 2.14e−5 |
| 0.25 | 20 + 5 | −Dp/n | 0.22831 | 0.04415 | 0.70645 | < 1e−16 |
| 0.25 | 20 + 5 | −Dh | < 1e−15 | 0.04211 | 0.67384 | 1.83e−4 |

The last column is the axial RMS of the transverse mean of n Ey
from pressure alone, with n the deposited charge density. At fixed x
the periodic integral of −∂p/∂y vanishes. The nodal −Dp/n preserves
that cancellation, whereas −n Dh has no discrete chain rule.
Summing q w Ey over the actual particles and dividing by box area
reproduces the volume average of n Ey for both laws. The sign of
the small net force can change with the seed. It does not establish
a systematic drift.

For a manufactured enthalpy A cos(kx + ℓy) the integrated CIC loop is
the cosine at the cell center multiplied by

    2 A [d ℓ sin(kd/2) cos(ℓd/2) − sin(kd) cos(kd/2) sin(ℓd/2)] .

The probe checks both axial and transverse controls and two oblique
waves on each mesh. For A = 1/16, kd = π and ℓd = π/2 the RMS loop
is π/32. At fixed physical wave numbers the loop divided by d²
vanishes quadratically with d. Particle noise retains modes at fixed
grid wave numbers. At fixed markers per cell, halving d in the
[full opening table](gather.tsv) leaves the loop RMS nearly unchanged.
The [NumPy calculation](verify.py) integrates endpoint values and
checks a conservative control using differences of the interpolated
potential. It [reproduced all 160 measured quantities](verify.txt)
to within 3.5 × 10⁻¹⁶ from the 16 pinned density exports. The control
does not establish momentum conservation for a different ion push.

## Evolved fields

The four undamped wall histories in a 24 × 4 box reproduced the
[pinned hashes](../oblique_upstream_2026_12_28/files.tsv). At nine
outputs from t = 4 to 6, locate the mean magnetic front as in Case 42.
The ramp starts at the first node at or beyond −3 dᵢ relative to this
front and spans 6 dᵢ. The upstream region starts at the first node at
or beyond +3 dᵢ and spans 8 dᵢ. The magnetic diagnostic integrates
−By dx + Bx dy, the outward flux per unit z through the cell boundary.
A uniform background field contributes zero to either loop.

In the [production replay](live.jl), the largest grid RMS divergence
across all 36 outputs was 1.31 × 10⁻¹⁵ or less. The largest grid RMS
curl of the isolated pressure term was below 8 × 10⁻¹⁶. The following
cell results pool the nine snapshots before taking each square root.

| Seed | d | Ramp pressure work / d² | Ramp magnetic flux / d² | Pressure edge correction | Magnetic edge correction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 0.11716 | 0.29083 | 7.46% | 4.74% |
| 7 | 0.5 | 0.12033 | 0.29550 | 7.36% | 4.70% |
| 1 | 0.25 | 0.74876 | 0.87130 | 17.53% | 6.14% |
| 7 | 0.25 | 0.76530 | 0.94609 | 16.68% | 6.84% |

The last two entries are minimum relative changes of the edge
integrals needed to close every cell loop. Let e collect the directed
edge integrals with one copy of each edge. Use the pressure contribution
for the electric field and subtract the imposed upstream field for the
magnetic perturbation. Write C e for the vector of cell circulations.
With free end edges and periodic y, C Cᵀ is the positive five-point
Laplacian on the cells with zero exterior values along x. The
least-squares correction has squared magnitude

    (C e)ᵀ (C Cᵀ)⁻¹ (C e) .

[The calculation](edges.py) sums that quantity and eᵀe over time
before taking the square root of their ratio. It checks a sine and
Fourier transform computation against a sparse incidence matrix
and a direct solve. [The output](edges.txt) includes both regions
and the opening states. These percentages refer only to the edge
integrals. They cannot be interpreted as ion heating, trajectory
errors or errors in the campaign profiles.

## Reproduction

Use Julia 1.13.5 with the project instantiated, one Julia and BLAS
thread, Python 3.12, NumPy and SciPy. The two input directories below
must be fresh. The upstream driver also generates the through and
Ohmic controls. Only the four undamped wall files enter this diagnostic.
Bitwise input checks can depend on platform and dependencies.

    export OPENBLAS_NUM_THREADS=1
    m=benchmark/measurements
    d=$m/oblique_cic_2026_12_28
    jl() { julia --project=. --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 "$@"; }
    jl "$m/oblique_pressure_2026_12_28/export.jl" exports
    jl --check-bounds=yes "$d/gather.jl" gathered.tsv
    python -B "$d/verify.py" exports gathered.tsv
    jl "$m/oblique_upstream_2026_12_28/probe.jl" wall 1 7
    python -B "$d/edges.py" exports wall
    jl --check-bounds=yes "$d/live.jl" wall

The [opening](ob180g.txt) and [live](ob180live.txt) Julia checks passed 250 and 195 assertions
respectively. A repeated opening measurement reproduced the table
byte for byte. The original mesh comparison still changes both d
and marker counts per cell.
