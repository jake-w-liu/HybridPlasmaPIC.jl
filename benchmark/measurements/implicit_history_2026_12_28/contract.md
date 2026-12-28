# Audit 90 baseline contract

Baseline 1900be94e23a58ab60a1369177dd569864661445, Julia 1.13.5, CPU Float32/64,
one thread, bounds checking, diagnostics and solves restricted to private archive.
Serial Fourier D1 and periodic Yee D1, two physical CPU pencils on odd cubes.
Parent keeps other hardware, larger ranks and exact-head CI as separate gates.

A. The exact normalized defect built from stored values in the public F13 equations
must not exceed the represented solve tolerance at publication. Cover both raw
and projected Maxwell rows and the Boris endpoint discrepancy. A rounded tie must
be replayed before deciding, including a positive defect rounded to zero. Test
unchanged state on local or remote failure and a retry at half duration. The
Newton iterations and report format stay as before. No extra MPI collectives.

B. Exact closing field energy minus the reported change is the opening energy.
It lies between the energies of one required component peak per field and all
3N components at their reported maxima. Check the two limits on empty fields,
uniform extremes, and independently seeded kinetic-to-field transfer. Check
normal and proper Yee timesteps without an interval as well as F13. Preserve
all existing tolerances and archives, exact continuation on original layout.
Use the existing MPI extrema and moments collective to add one exact sum.
Measure initialization, one step, diagnosis, save, restore, memory and peak
using warmed repetitions on the same fixed physical case before and after.
Use the existing 1.5x screen where relevant. Timing on this shared machine
cannot support a speedup claim.

C. Independently sampled positions give nonuniform charge in addition to response
sampling. On three periodic axes with three unit cells per axis take two species
with m=4,16,64 independent uniform positions each, weights 1/m and opposite unit
charges. For each m take 48 disjoint stable seeds 900000 + 100m + j. Set N=27,
C=(2/3)^3, A=(7/15)^3-C^2, B=1/(8N)-1/N^2. The expected squared norm of nodal
density is 2(C-1/N)/m, variance (2m A + 4m(2m-1) B)/m^4 by independence of
the centered CIC vectors. Accept means within 3.5 standard errors and measured
RMS endpoint exponent 0.2 to 0.8, as in the existing sampling experiment.
For held-out cases compare a full coupled step to a direct dense derivative and
independent fixed-point update at h<=1/16. Preserve the existing comparison
budget of 128 times the nonlinear tolerance (1e-10) and default constraint
tolerances. Discriminate signs of curl, current and velocity kick. Check marker
IDs across pencil migration and order, signed energy and report counters.
D. Follow-up after the opening-energy controls: a reported nonzero electrical
work is impossible with identically zero current. For uniform periodic fields
without a saved opening use Cauchy-Schwarz on 2W - h〈E1,J〉. For exact Yee means
the squared difference is bounded by h²||J||² 2U0. For rounded spectral means
let delta = 2 round((E0+E1)/2) - E0 - E1, giving ||delta||² <= eps²
(3NV + 2U0 + 2U1). Bound ||E0+delta||² by 2(2U0+||delta||²). The same
rule applies to Jraw. With retained Yee endpoints check grid work directly.
Verify corrupt zero current, original exact work and physical continuation.
For subunit B and dx < B the magnetic divergence scale fixes the peak as well.
Keep the previous MPI collective count and compare to the same timing baseline.

E. Held-out iid dynamical ensemble, added after observing the static charge
data and three +101 seed moving cases above. At m=4,16,64 use 48 independent
fresh seeds 910000+100m+j. For each pair of species draw x and v as in
trial(m,seed), without the +40 drift, and advance the fully nonlinear map
for h=1/16. The full dense solve supplies the reference for all 144 updates
including rho1, E, B, Jraw, J, positions, velocities and all five signed
work terms. Require each maximum <= 128tol, the 256eps constraint gate,
the tol residual gate, exact closure and one copy of every ID at its anchor.
For independent free-stream controls x+h*v mod 3, use the same analytic
mean square and 3.5 standard-error criterion as in C. For the self-consistent
step there is no analytic variance claim. Test the broad 0.2--0.8 endpoint
exponent screen also on observed coupled charge RMS and report raw results.
This is one fixed physical time, no production or multi-node claim.

F. Follow-up to the fresh-process serial spectral diagnostic median flag
(1.528x, opposite smaller estimate in the combined serial run). The same
unmodified cold-plasma state after h=1/4 is held for all timed reads.
Run separate processes, sequentially A B B A, with A source, B candidate.
Use 11 blocks of 31 diagnostics after compilation, median of block medians
and median allocated bytes. The 1.5x screen still applies. Retain the original
flag and both sets of measurements even if results disagree.
