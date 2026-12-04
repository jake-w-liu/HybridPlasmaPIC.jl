# Resident Metal Yee electromagnetic PIC

`metal_yee_em_stepper` evolves signed, nonrelativistic kinetic particles and
their electromagnetic fields on a periodic one-dimensional Float32 Yee grid.
Particles carry all three velocity components. It uses normalized
`ε₀ = 1` and `μ₀ = 1/c²`.

```julia
using HybridPlasmaPIC
import Metal

grid = YeeGrid((128,), (1.0f0,); boundaries = (:periodic,))
# populations contains ordered D1 Float32 ParticleSet objects with private
# Metal arrays on the task device.
st = metal_yee_em_stepper(grid, populations; dt = 0.002f0, Bx = 0.1f0)
step!(st)
budget = metal_yee_em_host_diagnostics(st)
save_checkpoint("metal-yee.jls", st)
```

The constructor initializes the synchronized state. It accepts optional
transverse electric `(Ey, Ez)` and magnetic `(By, Bz)` seed pairs as ordinary
Float32 host vectors or private Metal vectors. Omitted pairs are zero. The
uniform axial `Bx` is supplied separately and remains fixed. The state exposes
`fields.E = (Ex, Ey, Ez)`, `fields.B = (By, Bz)` and `fields.rho`. The
constructor owns independent seed copies and binds the supplied particle
objects. Refetch leaves after a successful step or restart, which updates
their device bindings. The model requires its bound task device. Concurrent
direct field or particle edits are unsupported.

## Synchronized motion and current

The first half Boris kick gathers the integer-time fields. With the default
`shape=CIC()`, `Ey` and `Ez` use nodal CIC interpolation. `Ex`, `By`
and `Bz` use the owning cell's face. `Bx` is uniform. For each half kick the solver rounds the original
coefficient `q*h/(4m)` once to Float32 and checks each intermediate in the
shared nonrelativistic Boris calculation. Particles drift with the
half-kicked longitudinal velocity and deposit current from the represented
path. After the field step, the second half kick uses the new positions
and new synchronized fields.

The drift must be shorter than half a cell with at most one represented
logical crossing. Split a crossing at its cell face, including a periodic
seam. For a segment in one cell with fractional endpoints `a, b`, represented
particle charge `Q = q*w` and duration fraction `τ`, the longitudinal
impulse on the owning face is `Q*(b-a)`. The transverse impulse is
`Q*h*(vy, vz)*τ/dx`, distributed to the two nodes with weights
`1-(a+b)/2` and `(a+b)/2`. A stationary segment uses `τ=1`. This gives
the nodal identity `rho_new-rho_old + (Ix[i]-Ix[i-1])/dx = 0` in exact
arithmetic for the represented path. The diagnostic measures roundoff from
depositing and storing those quantities. The two transverse channels
integrate the same linear CIC shape over the trajectory.

Set `shape=TSC()` to use quadratic nodal charge and transverse electric
gathers. The three nodal weights on a nearest-node chart with displacement
`δ ∈ [-1/2,1/2]` are `(1/2)(1/2-δ)²`, `3/4-δ²`, and
`(1/2)(1/2+δ)²`. The face gathers for `Ex`, `By` and `Bz` use the
adjacent linear weights `1/2-δ` and `1/2+δ`. At a half-node tie the
next chart owns the endpoint. Both charts give the same weighted nodes
and faces at the join.

The TSC drift keeps the sub-half-cell displacement bound and the
represented chart and direction checks shared with Metal electrostatic
PIC. A periodic seam uses the same represented wrap and retains the
signed winding in the chart indices before deposition. There are at
most two chart segments. The longitudinal impulse uses the signed
trapezoid integral of each linear face weight. On a chart the nodal
shape derivative in cell units is the difference of the neighboring
face weights. This gives the same continuity identity before Float32
rounding. The transverse impulses use the average of each quadratic
nodal weight times the segment duration fraction. For an outer node, the
average is `(a²+a*b+b²)/6` for its linear face weights `a` and `b` at the
segment endpoints. The center weight completes the partition. A stationary
represented path contributes the full timestep at its opening weights.
A zero-length join segment contributes no impulse. Periodic indices
fold every contribution, including repeated nodes on small grids.

The initial longitudinal field uses the resident prefix Gauss solve with
the raw charge mean removed. Set `mean_electric_x` to choose its initial
uniform component. Later Maxwell steps conserve the projected Gauss
relation up to the represented continuity defect and rounding. They evolve
`Ex` through `Ex_new = Ex_old - Ix` using the full longitudinal impulse,
including its mean. Optional uniform background charge is part of the
retained deposited density. It carries no current.

The field advance uses the same magnetic half-kicks and transverse electric
curl as the [Metal vacuum solver](METAL_MAXWELL_VACUUM.md). The electric
stage subtracts all three trajectory impulse components. A fixed step must
satisfy the physical and represented Yee CFL conditions. Those field
conditions do not bound plasma oscillations or ensure that particle motion
is resolved. Fields, particles, histories, status and Gauss work stay on
Metal. One status scalar is read after candidate kernels complete. Native
nonfinite, subnormal or lost nonzero arithmetic and out-of-scope drifts
reject the candidate without publishing fields, particles or clocks.

## Diagnostics and restart

The explicit host diagnostic uses the accepted prior fields and velocities
and the three stored impulse arrays. It reports projected Gauss, charge
continuity and longitudinal Ampère defects, exact stored physical and
modified field energies, kinetic energy, and source work from the
arithmetic mean of the old and new electric fields. The modified-field work
residual checks the exact discrete Yee work identity on stored data.
The kinetic and physical field work residuals measure their own observed
balances. The step does not project energy.

Raw checkpoint and checksummed archive methods retain the synchronized
phase and those histories. A restore requires identical grid, step, speed,
background, initial mean electric field, axial magnetic field and ordered
species factors, and the same particle shape. CIC retains schema 1.
TSC uses schema 2, and its host diagnostics include the configured shape
tag. Population counts can change on restore. Initial states
verify the stored longitudinal field against a scratch Gauss replay.
Restores publish the stored fields, and the represented clock validates
by fixed-step replay. The stream finishes preparing all incoming
device buffers before publication. The archive seed is provenance.
Calling `init!(st)` instead starts a new clock and reconstructs longitudinal
Gauss from the current particles while retaining the transverse fields.

Apple GPU qualification remains necessary for signed charged seam paths,
nearest-node ties, stationary transverse current, both polarizations,
oblique velocity/axial-field coupling, continuity and work,
late numerical rejection, raw/archive continuation, and resource use.
Relativistic dynamics, broader orbits, additional spatial dimensions and
material boundaries remain separate capabilities.
