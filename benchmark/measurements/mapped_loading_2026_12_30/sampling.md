# Independent loading experiments for P19

These tests separate velocity sampling from the existing time and mesh sweeps.
Use Julia 1.13, one Julia and one BLAS thread. Run loading.jl in the candidate project.
Every run uses a fully coupled RK4 step of length 2^−17. The opening loading
law has zero bulk flow. At each site draw M = 2, 8, 32 velocities, independently
equal to ±1/8 with equal probability. Each contributes 1/M of its site weight.
Use 16 independent replicates per M and model, with the seeds in loading.jl.

The shear has amplitude 0.31 and periods (3, 3, 5), one unit-volume site per node.
Speed is along x. For unit axial field and cold electrons the Cartesian opening
electric field points along y with value equal to the nodal mean x velocity
smoothed by (1, 6, 1)/8 on each axis. Density is one. The flux derivative is
(Dz Ey, 0, −Dx Ey). Thus an omitted projection or a reversed Faraday sign cannot
pass the opening and endpoint comparisons.

Use three radial nodes and five by three angular nodes on a triangular annulus,
with mobile ions at radial half sites and angular nodes, in a current-free
toroidal field of strength 4/R. Independently differentiate the R and Z map.
The site weights are its absolute determinant times the logical cell measure.
Each of the adjacent radial nodes receives half, with the SBP half volumes at
the two boundaries. Speed is along z, so E is radial in cylindrical coordinates,
with magnitude (4/R) ui_z. Use the closed-face differences on E_u and U_r, whose
face values vanish, and Fourier differentiation in both angles. Compare the
complete left-handed curl, pressure compression and reservoir inflow for two
different target pressures, including the sign of both face exchanges. The wall
and interior receive distinct coefficients. Reversing the normal, omitting
the wall contribution or replacing physical volumes with equal weights must
change these signals.

Check pointwise opening density and E to 2e−12 absolute, including finite
roundoff in current and the map. Compare (beta(h)−beta(0))/h to the independent
opening curl on both grids, and the corresponding pressure quotient on the
annulus. Require 0.2% relative L2 error. This short-step derivative test allows
first-order variation over 2^−17 and ordinary subtraction error. The main annulus
frequencies scale with the inverse square of the shortest spacing (1/4).

Write the independent opening map from signed site means to scalar electric
field as A. For normalized physical volumes V, Q=Aᵀ diag(V) A. With sign means
s and speed u the mean squared field is u² sᵀ Q s. Its expectation is
u² tr(Q)/M and its variance is 2u⁴ (tr(Q²) − sum(diag(Q)²)/M)/M². Check
the sample mean against this prediction within five exact standard errors.
Report the RMS value and its delta-method standard error for the opening
electric field, the endpoint electric field and the magnetic flux change
per unit time. The latter uses all three logical components on these fixed
meshes. Fit the RMS exponent to log M over all three counts and require 0.5 ±
0.12, corresponding to a factor of at most 1.395 in the ratio of coarsest
and finest RMS. This bound allows for correlated mesh samples. The held-out
observable is the pressure change per unit time on the shaped annulus.
Report nonzero face exchanges across the ensemble. This is a short-time noise
test, independent of the wave, long rotating-gas and resource qualification.
