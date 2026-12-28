# Exact homogeneous Maxwell and particle system

One particle per cell and species, at the same fractional offset,
represents uniform number densities 1 and 1/2. Charges −1 and 2
give zero total charge. The masses are 1 and 3. The fields are
uniform and the guide field is (1/4, −1/8, 1/2). For each substep,
with A v = v × B and α = h q/(m nsub), the midpoint velocity solves

    (I − α A/2) v_mid = v_old + α E_mid / 2.

The time-averaged current is affine in the one common E_mid. In
[dense.jl](dense.jl) the response to the three unit vectors and to
zero gives this map as J₀ + C E_mid. Ampère's law then reduces to

    (I + h C/2) E_mid = E_old − h J₀/2.

The reference uses exact fractions through the endpoint and
displacement calculation. The first data set deliberately includes
speeds above the Maxwell wave speed of 1.5. It stresses the
nonrelativistic equations and periodic wrapping. The second scales
both initial velocities and electric field by 1/64. The guide field
and charge-to-mass ratios remain fixed. Both take h = 1/8.

The [serial test](serial.jl) covers spectral Float32 D1, Float64 D3
and Yee Float64 D1–3 with several species subcycle counts. The
[pencil test](mpi.jl) uses Float64 on 3×5×3 and 3×5×5 grids,
starting all particles on rank zero. Checks include wrapped position,
velocity, E, B, corrected current, the stored energy ledger, the
equation and constraint bounds, and ownership of every marker.
For the spectral method the raw current and both charge densities
are also tested independently.

| Execution | Assertions | Max absolute error in position, velocity, E, B or corrected current |
| --- | ---: | ---: |
| [Serial](hom121serial.txt) | 178 | 2.59 × 10⁻¹⁰ Float64, 2.01 × 10⁻⁴ Float32 |
| [2 ranks](hom121mpi2.txt) | 54 per rank | 4.40 × 10⁻¹¹ |
| [4 ranks](hom121mpi4.txt) | 54 per rank | 4.30 × 10⁻¹¹ |
| [8 ranks](hom121mpi8.txt) | 54 per rank | 5.70 × 10⁻¹¹ |

These runs used the implicit EM source at `e5353e08`. On the
pencils, maximum raw current and density errors were below
6.57 × 10⁻¹¹ and 5.69 × 10⁻¹² respectively. The [subsequent vacuum
inverse checks](../vacuum/README.md) repeated the complete experiment.

An [early exploratory run](initial.txt) failed 13 of 78 checks.
That exact draft of the harness was not retained. The source of
those failures is unresolved. The retained harness then passed
[78 serial checks](hom120serial.txt) and 18 per rank at
[two](hom120mpi2.txt), [four](hom120mpi4.txt) and [eight](hom120mpi8.txt)
ranks before adding the low-speed runs and extra observables.
As a further check, [simultaneous.py](simultaneous.py) solves all
substep endpoints and the field endpoint jointly using Python
fractions and checks energy conservation. It [reproduced all
396 printed first-step values](simultaneous.txt) exactly after
conversion to Float64, including 252 in the extended runs.

Use Julia 1.13.5 and one Julia, BLAS and FFTW thread with
`--startup-file=no -O1 --check-bounds=yes`. The project must contain
the checkout and for MPI also MPI.jl, PencilArrays and PencilFFTs.
Run `serial.jl` directly and `mpi.jl` with the launcher for the chosen
MPI implementation at 2, 4 and 8 ranks. The archived MPI runs
used Microsoft MPI and one output file per rank. Run
`python simultaneous.py` to verify the archived results or give
the paths of any new logs containing the rank-zero midpoint rows.
