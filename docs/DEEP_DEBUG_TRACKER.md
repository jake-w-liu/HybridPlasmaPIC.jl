# Plasma simulation audit and implementation tracker

Updated 2026-12-04 (Asia/Taipei). The full simulator remains incomplete.
The [continuation handoff](CLAUDE_HANDOFF.md) identifies the pinned source,
the relevant CI runs and the work remaining.

The goal covers correctness, measured optimization and the complete CAP-001–011
implementation backlog. Source implementation, executable acceptance, physical
validation and resource acceptance are separate gates. No current evidence
establishes global absence of bugs or comparative world leadership.

## Development and verification

The [implementation workflow](IMPLEMENTATION_WORKFLOW.md) owns current work and
exclusive file ownership; the [completeness plan](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md)
owns capability requirements. This tracker records checked revisions and gaps.
Keep the shared development machine free of Julia workloads during this
resumption: package tests, compiler/JET, formatting and MPI run on GitHub.
Existing numerical assertions and tolerances remain. Every source candidate
must pass exact-revision CI before main publication; device claims also need
actual suitable hardware. No inherited process or CI run is stopped.

## Numerical accuracy standard

The existing numerical contract is normwise. Finite inputs retain the documented
range and nearest-overflow behavior, with exact or bounded wider replay where
native arithmetic cannot be certified. Cancellation is judged at the operation
scale, not by a relative error on a nearly zero component. A certificate may
retain native bits only under its documented range and arithmetic premises.
Each model guide owns its equations, centering and method-specific limits.

<a id="current-progress-2026-10-26"></a>
<a id="current-progress-2026-10-27"></a>

## Current progress

The current implementation chart and staged source slices are in the
[package tracker](OPENCODE_PACKAGE_STATUS.md). The source-only batch was
reviewed without starting new Julia or GitHub test runs.

### Fresh audit resumed on 2026-12-02

The starting revision is `f3fba9aecbeaae0009dd878feb4ff75157829d88` on `main`.
Its exact commit passed 29/29 jobs in [validation run 46798933951](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46798933951), including Julia 1.12.7 and 1.13.4, the [current stable Julia release](https://julialang.org/downloads/). Group 11 reported 86/77 whole-package JET reports and zero package-located reports. The separate [main run 46808289621](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46808289621) was canceled. The initial audit used the isolated `codex/resume-deep-debug-20261202` checkout. OpenCode's later evidence and pending items are preserved on its [execution branch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/dd735e4/GOAL.md) and checked against source and run results before acceptance.

GitHub `main` subsequently advanced to `fb29aef`, which adds a fresh-process
checkpoint continuation check for the coupled EMPIC controller. The local
integration branch merges that exact commit and retains its test registration.
The dedicated [main run 46871174440](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46871174440)
was canceled. The replacement for that revision is
[47064420949](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064420949).
Published `main` advanced again to `8dd40d7` with the TPS paper integration
and the whistler allocation test. That revision passed all 29 jobs on both
the paper branch and the separate `main` push.
[Paper preflight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064336147) · [Main push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47076677230).
The combined candidate `03f3d29` passed all 31 jobs, including 126,793
assertions in each repaired Yee group, both package compiler gates and
the 8-rank smoke, FFT and model lifecycle steps. The exact commit was
fast-forwarded to `main` on December 3, and its separate push-triggered
suite passed all 31 jobs. [Candidate CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47100669425) · [Main CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47119927786).
GitHub `main` at `bfb7785d` includes the follow-up TPS merge.
Its push-triggered suite passed all 31 jobs, including the eight-rank MPI
model lifecycle. [TPS main CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736).
The next candidate fixed four dielectric dispatch ambiguities found by Aqua.
Its first eight-rank smoke step reached the 40-minute limit. The exact-job
retry succeeded, completing all 34 checks at `1b71d9e5`. GitHub and local
`main` were fast-forwarded to that exact revision. Its separate main push
also passed all 34 jobs.
[Accepted candidate](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47174016021) · [Main push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47202630986).
The subsequent `e7c3436d` candidate partitions the MPI smoke phases. Its
eight-rank job passed the core and pressure smoke suites and the core and
metadata FFT suites. All 36 qualification jobs passed, and GitHub and
local `main` were fast-forwarded to that exact revision. Its 1,934 relative
Markdown links and anchors passed the source check. The separate main
push passed all 36 jobs.
[Main push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47203379131).
[Eight-rank job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47185224959/job/144535208641).
[Timed-out qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47174016021) · [Revised qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47185224959).
GitHub and local `main` advanced to `537efb81` after all 38 qualification
jobs passed. This revision covers the Coulomb endpoint, variable hybrid
clock, finite pencil antenna and Yee tensor source. Its group 13 runs the
original gathered-storage tests on both Julia versions. Minimum-Julia
group 11 reported 85 findings overall and zero in package locations.
The checkout passed the relative-link scan for all 1,941 Markdown links
and anchors, and the merged qualification branch was retired.
[Full qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406) · [Main push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47210293525) · [Minimum-Julia compiler job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406/job/144576952862).

Candidate `7b5a6695` carries the wall, inflow, heat, vacuum dielectric
and hosted workflow changes. The normal matrix has 41 jobs, including
independent real-MPI and distributed FFT jobs. Minimum Julia reported
88 whole-package JET findings against the existing maximum of 86.
The candidate completed 40 of 41 jobs, including the eight-rank MPI
smoke. Its temporary branch was retired and the commit was archived.
[Full qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47209557718) · [Minimum-Julia compiler gate](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47209557718/job/144622979411).
The repaired source preflight passed all 286 existing assertions on
Julia 1.12.7 and 1.13.4. JET reported 84 and 75 findings respectively,
with zero package-located reports on each runtime. The repaired revision
`5d05412a` passed all 41 jobs in the full matrix and was fast-forwarded
to local and GitHub `main`. The completed qualification branch was retired.
The push-triggered workflow for that same published `main` revision
appeared after a separate dispatch and passed all 41 jobs. GitHub canceled
the duplicate dispatch in the shared concurrency group.
[Full qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47222855423) · [Published main CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239579891) · [Duplicate dispatch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239161524).

The later bounded diffuse-plate preflight reported 87 and 77 total JET
findings on Julia 1.12.7 and 1.13.4, with one package-located finding on
each. The retained diagnostics identify a captured, updated seed and a
possible scalar-contact record reaching the Cartesian receipt. The staged
repair passes the seed directly to each unchanged draw lane and selects
the work recorder by the contact's stored velocity type. The original
compiler gates remain in effect.
[Minimum Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47237914275/job/144721651200) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47237914275/job/144721651543).

The repaired wall candidate passed 286 assertions on each Julia version,
with 86 and 76 total findings and zero package-located findings. Its
JuliaFormatter run produced an empty patch. Revision `454b7df2` passed
all 41 qualification jobs and was published to `main`. The temporary
qualification branch was retired. Its automatic push event is tracked
against the exact published revision.
[Repaired source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239758232) · [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239755031) · [Full qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47242571150) · [Published CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47256842189).

The later pressure-remesh candidate reported 89 and 79 total findings
with one package-located report on each runtime. The compiler reported
independently nullable pressure receipts and an inferred union of mesh
precisions during adaptive ion storage. The repair admits matching
receipts and rounds velocities using the actual represented step scalar.
[Minimum Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239878124/job/144728488472) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47239878124/job/144728488652).

The balanced electromagnetic current preflight reported two package-located
findings on both Julia versions. A second run confirmed that the pressure
receipt finding was gone and that the remaining report came from an inferred
`Nothing` reaching the inverse transform's `BigInt` assertion. The corrected
path admits all three factors as a typed tuple before starting any inverse
transform. Both Julia versions passed all 286 source checks at that
revision. Julia 1.12.7 reported 85 compiler findings, and 1.13.4 reported
75, with zero package-located findings on each. The formatter produced
an empty patch. Direct extreme-range acceptance remains open.
[First findings](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47240806545) · [Pressure repair retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47241510857) · [Current inverse retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47243899523).

The next source batch adds first-drift capture to the bounded Yee open
particle policy. An opposite-plate arrival shares the ordinary capture
clock, limits its current to the exact live duration, and retains both
receipts under its birth ID. Schema 15 replays the path and checks the
newborn slot and wall data. Direct current, work and continuation checks
remain open. [Bounded PEC inflow](YEE_TERMINAL_CAPTURE.md#prescribed-opening-inflow-on-the-pec-faces).

Adaptive Yee field-aligned electron heat uses exact leaf averages of the
accepted Hall magnetic field and paired translated overlaps. The geometry
evaluation cancels a shared volume factor before computing each direction.
Schemas 39–41 bind the positive heat update and regrid replay. Uniform-field
comparison, mixed-leaf transport, restart and cost measurements remain open.
[Adaptive electron heat](ADAPTIVE_YEE_HYBRID_PIC.md).

Schemas 42–44 add bounded Spitzer diffusivity at the mean represented heat
density of each projected leaf pair after Joule and prescribed heating.
Positivity admission uses the configured maximum diffusivity. The physical
flux cap and exact paired work remain part of restart replay. Direct hosted
transport, saturation, continuation and cost checks remain open.
[Field-aligned Spitzer heat](ADAPTIVE_YEE_HYBRID_PIC.md).

The first heat source check reported one package-located finding on Julia
1.12.7 and 1.13.4. The compiler could route the aligned stencil through the fixed and
Spitzer exchange enumerator. The repaired method explicitly accepts those
two stencil types and keeps the aligned policy on its magnetic-field method.
[Compiler diagnostics](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47245684694) · [Repair checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47246704066).

The repaired heat snapshot passed all 286 existing checks on both Julia
versions. JET reported 86 and 75 findings, with zero package-located
findings. The minimum-Julia log also recorded a dimension warning in the cold
EMPIC parity scan and a conversion warning in the annular wall receipt.
The staged spectrum scan binds the grid and array rank. The first annular
repair still left two return layouts paired with the wrong constructor in
JET's inference on both Julia versions. The next repair branches on the
concrete wall receipt and checks the matching event type before constructing
the report. This candidate passed all 286 existing source checks on each
Julia version, with 85 and 75 whole-package JET findings and zero
package-located findings.
[Parity diagnostics](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47246704066/job/144751689720) · [Annular diagnostics](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47251570986) · [Annular repair checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47252930335).

The finite-Larmor guide-field slab now admits optional unequal-weight
parallel exchange when the pair has identical exact ring rows. Schema 18
replays the weighted reflection, represented-current admission, sampled and
rejected events, and signed mechanical kinetic rounding. The combined
snapshot passed all 286 existing source checks on both Julia versions,
with zero package-located JET findings. Hosted physical comparison,
restart and resource checks remain open. [Fixed-ring exchange](SLAB_GYROKINETIC.md#finite-larmor-parallel-exchange-on-equal-ring-rows) · [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47248954492).

Serial and native-pencil antennas now integrate a piecewise-linear reservoir
power schedule over the accepted source clock. It credits the midpoint map
independently of the field-drive envelope. Serial schemas 9–10 and native
schema 11 replay the schedule and represented source work. Direct multi-knot
energy, rollback and actual-rank continuation checks remain open.
[Serial source](ANTENNA_HYBRID.md) · [Native pencils](DISTRIBUTED_HYBRID_ANTENNA.md).

Finite-mass ionization now admits independently depleting, moving neutral
streams. Schemas 17–18 bind their exact center-of-mass admission, selected
stream, Jacobi recoil and the resulting random state. Source review traced
stock depletion, zero births, late overdraw and the raw and archive restore
paths. The combined snapshot passed all 286 existing source checks on both
Julia versions, with 84 and 74 whole-package JET findings and zero
package-located findings. Direct simulation, statistics and restart checks
remain due. [Ionization model and checkpoints](IONIZING_ELECTROSTATIC.md) · [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47253679424).

Native Open Hall can now schedule each ion source face independently.
It integrates accepted exposure once per face and maps the existing
per-ID age draw to the exact birth time. Schemas 17–24 validate carry,
IDs and most recent birth counts across matching and changed layouts.
Actual-rank birth timing, rollback and restart checks remain due.
[Profiled face flux](DISTRIBUTED_MIXED_HALL_PIC.md#profiled-face-flux).

Exceptional EMPIC current recovery now reuses an unnormalized transform
and applies the grid and odd-factor normalization to the reconstructed
current before rounding. This avoids rounding the grid normalization
inside every band. The change has source review. Direct numerical,
conditioning and resource checks remain open.
[Current range](EMPIC_RANGE_PLAN.md).

The Yee ten-moment electron fluid can apply isotropization and magnetic
gyrotropization together in each existing pressure half-kick. Both laws
use the original trace and density. Their exact convex combination
preserves trace and rounds the tensor once. Schema 13 binds both original
laws for fixed and live ions. The combined source snapshot passed all
286 existing checks on both Julia versions, with 84 and 74 whole-package
JET findings and zero package-located findings. Mixed-rate physics, rollback
and restart checks remain due.
[Electron fluid](YEE_COLD_ELECTRON_FLUID.md) · [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47255173664).

The toroidal annulus can seed normalized electron pressure from the same
sampled poloidal flux label that sets the magnetic field. G-EQDSK import
requires an explicit electron pressure scale and binds a separate
pressure profile extension choice. The checkpoint retains the physical
field. Source review covered interpolation, both flux orientations,
independent boundary coverage and nonnegative storage. Hosted import,
equilibrium and restart checks remain due.
[Annulus initialization](TOROIDAL_ANNULUS_HYBRID.md#imported-axisymmetric-magnetic-seed).

Resident Metal Yee electromagnetics now offers TSC charge, staggered
gathers and matched trajectory currents for all three electric
components. Schema 2 binds the shape on raw and archive continuation.
Source review covered stationary drift, chart ties, the periodic seam
and final publication. Apple GPU compiler, runtime and restart evidence
remain due. [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md).

The resident CUDA Yee solver now uses the corresponding TSC charge,
staggered gathers and trajectory currents in schema 2. Both devices
share the positive endpoint-factor average of the quadratic transverse
shape. Actual NVIDIA numerical, rollback and restart verification remain
due. [CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md).

Annular pressure boundary data can now be prescribed per poloidal and
toroidal node, or copied from the represented initial radial pressure
traces. Schemas 29–56 bind the profiles on restore. The same incoming
SAT row evaluates the nodal target and records its work. Hosted boundary
and continuation checks remain due.
[Boundary and restart](TOROIDAL_ANNULUS_HYBRID.md).

Native Fourier pencils now support a fixed-axis diagonal electron heat
operator. The pressure stage uses one cached exact-factor normalized
multiplier and the original conservative global projection. Restart
binds the represented coefficients and reconstructs the symbol on the
receiving spectral pencil. Source review covered zero conductivity,
Nyquist modes, the strict pure-diffusion timestep bound and existing
Ohmic and antenna composition.
[Diagonal conduction](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#constant-directional-conduction).

MPI/CUDA electrostatics now stages TSC on slabs with at least two cells.
Both migration routes use bounded scalar charge and electric halos.
Schemas 3–4 bind TSC through matching and changed-layout restore.
Source review traced the width-two merge, coincident neighbor ranks,
both stage fields and publication rollback.
[Multi-device source](CUDA_MPI_ELECTROSTATIC.md).

Adaptive Yee capture and open modes now admit a fixed subset of PEC
collectors. A first contact group must consist entirely of selected
faces. This applies to resident and newborn work, while the prescribed
emitter retains its own configuration. Schema 19 binds the selection
around the original physical checkpoint and revalidates the contact
group and face ledgers.
[Selective collectors](ADAPTIVE_YEE_EMPIC.md#select-collecting-faces).

The active implementation pass uses source and equation review. The
new staged slices above still require the corresponding numerical,
restart, resource and hardware checks after implementation.

The subsequent source snapshot `3f24e646` passed all 286 existing
preflight assertions on each runtime, with 85 and 76 total JET findings
and zero package-located findings. It includes the rotating mixed walls,
cold-leaf conduction, sampled NGP calendar and temperature schedule.
The direct physics, restart and performance campaigns for these new
paths remain open.
[Source preflight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47220804241) · [Hosted formatting](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47220804187).
The fixed-ring checkpoint now passes its concrete slab model and pair
policy into the canonical replay. The revised snapshot `273fb946`
passed 286 existing assertions per runtime. JET reported 84 findings on
Julia 1.12.7 and 75 on Julia 1.13.4, with zero package-located findings
in each job. The new equal-ring exchange still needs direct physics
and continuation checks.
[Minimum Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47225950971/job/144680189255) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47225950971/job/144680188624).
Serial Open Hall stages affine prescribed heat on the accepted dyadic RK4
clock and replays the latest signed heat split. Its 132 existing Open Hall
assertions passed on each Julia runtime. Both native pencil variants now
sample affine heat at their projected RK4 stages. The live-ion generation
replays heat phase across matching and changed layouts. Direct affine and
MPI checks remain open. [Hosted serial Open Hall checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47228792860). Serial and
native pencil antennas stage constant-power reservoir replenishment.
Adaptive Hall heat now stages periodic Cartesian tensor transport on
exact leaf overlaps. These implementations have source review.
The existing antenna suite passed 42,077 assertions on each Julia runtime.
Direct power, thermal and resource checks remain open. [Hosted antenna checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47228793768).
[Open Hall heat](OPEN_HALL_THERMAL_BATH.md#affine-prescribed-heat-flux) · [Pencil reservoir](DISTRIBUTED_HYBRID_ANTENNA.md#reservoir-power-supply) · [Adaptive tensor heat](ADAPTIVE_YEE_HYBRID_PIC.md#constant-tensor-transport).
The mixed-wall preflight reported 12 package-located checks on both
runtimes for a possibly absent RNG captured by the axis loop. Minimum
Julia also found an extra tuple conversion through the wall constructor.
The repair dispatches deterministic and diffuse contacts before forming
their axis loops and binds the normalized face pair type.
[Minimum Julia witness](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47226515626/job/144682139928) · [Latest Julia witness](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47226515626/job/144682140455) · [Repair preflight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47230212520).
The repair passed 286 existing assertions per runtime, with 85 whole-package
JET findings on minimum Julia, 75 on latest and zero package-located
findings on both. This validates the compiler gate. The mixed wall's
direct physical and continuation checks remain open.
The native isothermal CIC or TSC hybrid now has a global-cell Coulomb source
with carried Ohm refresh and native schema-10 restart. CUDA electrostatic
PIC adds periodic TSC with the same stencil for charge and both force
gathers. Existing source checks passed 286 assertions on each of Julia
1.12.7 and 1.13.4 at the earlier native CIC candidate. JET reported 85
and 75 findings with zero in package code. Existing shared CUDA scalar
checks passed 5,596 assertions per runtime on the same tree. The later
native TSC policy, actual-rank and NVIDIA device execution, and restart
qualification remain open.
[Native collisions](DISTRIBUTED_COLLISIONAL_HYBRID.md) · [CUDA electrostatics](CUDA_ELECTROSTATIC.md) · [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47231257263) · [Shared scalar checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47231257166).
The finite-mass impact source binds its exact CM threshold and replays
primary selection, Jacobi draws and the latest birth phase in schemas
15/16. Both scalar and CM-tabulated cross sections use the same batch
replay. The finite-mass Yee tensor source
adds constant and density-temperature magnetic-axis relaxation with
schemas 11 and 12. Adaptive Yee
external heat binds the base-cell power profile through remesh.
Adaptive Yee Hall also stages barotropic pressure with path density.
Schema 37 replays the physical ion–electron work pair and schema 38
replays signed electron mesh work separately from magnetic mesh work.
The pressure form is cached between physical steps on the same hierarchy.
Bounded Yee schema 14 also replays exact opening-time temperature and
tangential drift profiles with the shared adaptive interpolation.
[Bounded inflow](YEE_TERMINAL_CAPTURE.md#kinetic-thermal-inflow).
The quasineutral electric solver writes its eliminated tail into the
result storage and still checks each original electric row. Hosted
qualification and measured costs remain open.
[Impact source](IONIZING_ELECTROSTATIC.md#finite-mass-impact-recoil) · [Yee tensor](YEE_COLD_ELECTRON_FLUID.md#magnetic-axis-pressure-relaxation) · [External heat](ADAPTIVE_YEE_HYBRID_PIC.md#prescribed-external-electron-heat).
The following integration stages passive inner and outer annulus restitution
with schemas 17–20. The wall records ideal normal kinetic loss and velocity
rounding separately and replays the latest impacted Cartesian trajectories.
The staged kinetic ledger accumulates exact changes from the stored
velocities during the marker traversal. It compares that total against
the independently admitted wall receipts. This removes two whole-species
kinetic scans. Material drift and restart replay also share the mesh's
exact anchor budget across markers. Raw and archive writes replay the
detached checkpoint once through the canonical writer. Hosted runtime and
allocation measurements are pending.
[Annulus wall contract](TOROIDAL_ANNULUS_HYBRID.md#stationary-normal-restitution-ion-walls).
The next annulus source assigns independent stationary specular, passive
restitution or thermal laws to either face. It shares the contact budget
and keys thermal draws by the full flight order. Schemas 21–24 bind both
laws and replay the contact sequence. Direct hosted wall-order, work and
restart qualification remains open.
The rotating mixed policy adds a signed speed independently to either
thermal face. Schemas 25–28 bind the opening and cumulative axial wall
reaction and verify its mechanical work before replay and publication.
Stationary faces keep their passive work checks. Hosted mixed-speed and
restart qualification remains open.
[Mixed annulus walls](TOROIDAL_ANNULUS_HYBRID.md#independent-inner-and-outer-wall-laws).
The staged thermal report constructor accepts the exact typed stage,
contact and two-face ledger produced by the model. The minimum-Julia
compiler trace reached an unconstrained tuple conversion through the
previous implicit constructor. The serialized report fields stay the same.
[Minimum-Julia trace](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47218315352/job/144653571110).
Mapped shear and gyrokinetic restore still admit the original storage
graphs before detachment. The detached payload now runs the field replay
once and passes its admitted populations directly to preparation. The
sheared checkpoint publishes the endpoint already loaded for field replay,
reusing its copied coordinates, velocities and flux.
[Sheared hybrid](SHEARED_PERIODIC_HYBRID.md) · [Gyrokinetic restart](SLAB_GYROKINETIC.md#diagnostics-and-restart).
Finite-Larmor electromagnetic pairs stage a parallel exchange on identical
represented ring rows. The selected distinct markers keep their positions
and moments and exchange canonical velocities. Schema 17 retains the
pre-source canonical rows and RNG for deterministic replay. The fixed-ring
step reuses admitted radii and moments. Unequal-ring responses and direct
hosted validation remain open.
[Fixed-ring parallel exchange](SLAB_GYROKINETIC.md#finite-larmor-parallel-exchange-on-equal-ring-rows).
The fixed-ring preflight found a broad checkpoint dispatch and three
Base conversion reports from an untyped ring lookup. The source now
binds the pair replay and ring lookup to their concrete checkpoint, row
and stage inputs. The existing compiler gates still apply.
[Minimum Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47223205758/job/144670602179) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47223205758/job/144670602827).
The next compiler pass on Julia 1.12.7 and 1.13.4 reported two package
findings after the typed stencil repair. The slab checkpoint now binds
its storage precision for the Fourier potential replay. The adaptive
heat configuration now admits only its existing typed diffusion state
or `nothing`. Requalification uses the same zero package-report gate.
[Minimum Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47216050052/job/144645738772) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47216050052/job/144645738302).
The bounded 1D3V Yee integration also stages independent passive restitution
at each PEC plate. Schema 11 replays both drift legs, the same three current
components, heat, velocity rounding and the final kick. Elastic configurations
retain schema 10.
[Bounded Yee wall contract](YEE_TERMINAL_CAPTURE.md#passive-normal-restitution).
Staged schema 12 lifts the one-contact limit for closed bounded Yee when
explicitly requested. It replays exact drift legs and their three current
components. Passive contacts use exact intermediate velocities and an
independent represented loss check at the sole final normal-velocity store.
Direct three-hit, mixed-coefficient, rollback and restart qualification
remains open.
[Multiple Yee wall contacts](YEE_TERMINAL_CAPTURE.md#bounded-multiple-wall-contacts).
The existing bounded Yee suite passed 107,309 assertions on each of
Julia 1.12.7 and 1.13.4 for the staged reflection revision. The new
multi-contact oracle and raw/archive cases remain open.
[Existing Yee regressions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47224743072).
Adaptive Yee thermal inflow also stages rectangular regions on PEC faces.
The exact rectangular area drives scalar or time-profiled flux and the two
keyed position draws map into the strict rectangle interior. The inner schema
15 records the original bounds and replays the grouped openings. The Ohmic
envelope retains schema 13.
[Adaptive inflow contract](ADAPTIVE_YEE_EMPIC.md#kinetic-thermal-inflow).
Staged adaptive wall schema 18 assigns stationary specular, restitution
or diffuse laws independently to PEC faces. Simultaneous contacts constrain
all touching normals. Only diffuse faces supply free tangential samples
and share their heat and reaction. The shared Whitney path and grouped
contact budget apply. Direct corner, repeated-event and checkpoint
qualification remains open.
[Independent PEC face laws](ADAPTIVE_YEE_EMPIC.md#independent-stationary-pec-face-laws).
Adaptive source schema 16 stages piecewise-linear Cartesian temperature
on that same launch path. Metered source count and carry still come from
the independent flux law. The opening samples the represented knot data
with exact times and replays the existing keyed velocities and positions.
Staged schema 17 samples independent signed tangential drift on that same
clock. It reuses the temperature interpolation and prepares the launch
frame once per source cohort. Direct mixed-flux, temperature, drift, patch
and grouped replay qualification remains open.
A subsequent adaptive Hall candidate evaluates capped scalar Spitzer
diffusivity from post-Joule electron heat. Its fixed timestep bound uses
the configured maximum diffusivity. Schemas 22–24 replay the paired heat
transfers and any pending remesh. Hosted nonlinear diffusion and resource
qualification remain open.
[Spitzer heat contract](ADAPTIVE_YEE_HYBRID_PIC.md#bounded-spitzer-diffusivity).
Source audit found that checkpoint dispatch omitted the Spitzer remesh
format (schema 24). Restore now derives the accepted remesh format from
the destination policy with the same function used by the writer and
replay validator. The destination and reconstructed mesh still undergo
complete validation before publication. Direct hosted Spitzer remesh
continuation remains open.
[Checkpoint dispatch](../src/io/adaptive_yee_hybrid_checkpoint.jl).
The adaptive Spitzer source also stages a face-temperature policy. It
interpolates the post-Joule state across each face segment before evaluating
the bounded diffusivity. This admits heat into a cold neighbor while
using the same conservative transfer, positivity bound and flux cap.
Schemas 25–27 bind and replay the policy. Face links store the two exact
width fractions and area-to-distance scale once per hierarchy. The
interpolated step reuses these factors for temperature and transfer.
Direct cold-front, mixed-level interface and raw/archive qualification
and resource measurements remain open.
[Cold-leaf transport](ADAPTIVE_YEE_HYBRID_PIC.md#cold-leaves-with-interpolated-face-temperature).
Adaptive composite ES now stages corner-bias activation and removal at
grounded conductors with zero fixed affine gradient. Schema 18 retains
the initial electrode reference and uses each physical and remesh
witness's original corner, displacement and material inputs. Schema 19
captures those inputs during an ordinary regrid, before the first profile
update. The raw and archive writers replay the detached payload once.
[Corner bias contract](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#completed-state-corner-voltage-change).
The published open Hall suite includes SAT damping and reservoir births
in D2/3 and a two-dimensional width/amplitude sweep. The next source
candidate checks the same density floor and finite momentum while storing
the candidate moments, with the failing node in the error. Staged serial
TSC uses the same folded bounded stencil for moment deposition and the
Boris gather, with shape-bound restart schemas 8–14. Staged native-pencil
TSC routes the same folded nodes to their owners, with matching or changed
MPI layout restart in schemas 5–8. Actual-rank verification remains open.
[Distributed mixed Hall ions](DISTRIBUTED_MIXED_HALL_PIC.md).
[Published qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47185224959).

Before the new restitution and patch changes, preflight `f9951268` passed
286 existing source checks and 107,309 existing bounded Yee assertions
on each supported Julia runtime. Its source check reported zero
package-located compiler findings on either runtime. The integrated TPS
studies also passed 4,396 assertions per runtime. New material and patch
oracles remain open.
[Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47204334392) · [Bounded Yee](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47204333967) · [TPS studies](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47204999043).

The later source preflight `5d912faa` failed the compiler gate on each
Julia runtime. On Julia 1.12.7, JET reported 91 findings overall and three
in package code. The raw diagnostics identify independent coefficient and
link types in the adaptive heat loop and broad implicit vector conversions
in the Yee wall receipt constructor. The staged repairs bind coefficients
to their stencil, and build checkpoint receipts from the exact field,
position, velocity and contact types. Both compiler limits remain in effect.
[Minimum-Julia failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47212530969/job/144633432247) · [Latest-Julia failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47212530969/job/144633432864).

SpectralOperators `8266c9f`, the dependency repository's `main`, passed all
five jobs on December 3. [SpectralOperators CI](https://github.com/jake-w-liu/SpectralOperators.jl/actions/runs/47062488582).

### Project-wide implementation and verification

| Work-package status | Count | Share of 44 |
| --- | ---: | ---: |
| All package gates complete, including verification | 2 | 4.5% |
| Scoped implementation and science checks accepted, further work pending | 3 | 6.8% |
| In progress | 37 | 84.1% |
| Open | 2 | 4.5% |
| **Total** | **44** | **100%** |

The two complete packages cover baseline reconciliation and CI/compiler
regressions. The three science-accepted packages cover scoped serial collisions,
bounded Yee and species scheduling.

The support matrix has 36 model and capability families with implemented
source for a documented scope. A family can cover several work packages.
Of the 37 in-progress work packages, 28 still require production source
or a campaign implementation. Nine have qualification as their next planned
work. The delivery record lists completed source slices and the checks
actually run for each recorded revision.
[Implementation and qualification](OPENCODE_PACKAGE_STATUS.md#implementation-and-qualification).

The milestone checklist has 23 legacy checks, one complete milestone and 55
open milestones. Checked or complete rows account for 24 of 79 (30.4%).
[Work packages](OPENCODE_PACKAGE_STATUS.md) · [Support matrix](OPENCODE_SUPPORT_MATRIX.md#model-family-rows) · [Milestones](OPENCODE_ACCEPTANCE_TRACKER.md).

During implementation, source review and the existing GitHub suite run
alongside each other. Release qualification uses the exact revision on
Julia 1.12 and latest stable. New regression tests follow the implementation
phase.

The earlier `48af2c9` run passed 26 of 31 jobs. Groups 5 and 11 failed on
both Julia versions, and formatting failed. Both focused adaptive
electrostatic jobs passed. The findings table records the corresponding
repairs and their qualification.
[Working procedure](IMPLEMENTATION_WORKFLOW.md) · [Full run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751) · [Focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822638605).

The local simulator integration includes the initial TPS source at `45db66e`
and the later studies and follow-ups from `research/tps-studies-integration`
through `ac2dd82`. Merge `c043872`
preserves both changelog additions and the paper verifier's checked-byte
reads and independent fitting checks. Follow-up merge `3c98f65` adds the
native magnetic pulse, endpoint rates, prepared forecast and force CLI.
Merge `7c1f2b3` adds the forecast CLI and scoring follow-up. Merge `ecf10ab`
adds the prepared-wave seed and the independent census replay. Merge
`c04db3a` adds the census continuation, fresh prepared-wave endpoints and
force workflow, and independent checks for the eight-case nonlinear matrix.
Merge `602f3ba` adds the independent supplied-work table control and merge
`9197764` adds the fresh endpoint and conditional work verifier. Merge
`ee2b820` adds rendering for six surface and layer figures, and merge
`c7e0dee` retains the prepared-arm exclusion in the full supplied-work table
control. Merge `d9b3da2` requires the physical scoring stages, and merge
`730616d` adds the separate calibrated native census with independent binary
replay. Merge `918c922` checks the original physical operator in every
adaptive contour lane. Merge `6964091` publishes each completed plan receipt
by rename and integrates the paper's coarse-grid census record. Merge
`67eeb9b` adopts the initial-value solver's padded FFT byte bound and wide
sample-count controls. The merge of published `8dd40d7` includes its whistler
allocation test and keeps the candidate's checked machine-word FFT padding.
The test compares the complete Julia allocation requests and counted
allocation calls across step counts, and verifies detection of injected
per-step growth. The separate BigInt benchmarks retain their byte limits.
CI group 2 registers four initial and twelve extended TPS source tests. All
34 files in the pulse checker’s two external source manifests matched
their expected SHA-256 digests in the local priority-two archive. CI on
the merged simulator tree, full study review and independent archive
reproduction remain open. The
separate paper data repositories under `PLASMA` remain available to the
independent workflow. The initial paper run at `45db66e` passed 28/29 jobs.
Its only failure was the Julia 1.12 whole-package compiler count of 87 against
the cap of 86. Package-located reports were zero.
[Paper benchmarks](../benchmark/tps_papers/README.md) · [Paper CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46856057335).

The initial workspace cleanup removed 102 clean idle auxiliary checkouts
already reachable from the main baseline and pruned 19 missing directories.
The subsequent passes removed four more idle checkouts reachable from main
and seventeen whose source changes were integrated on the simulator branch.
Another pass removed 16 integrated, idle checkouts whose only
local file was an ignored Julia manifest. The exact manifests are in
`HybridPlasmaPIC.jl/.git/hpic-worktree-local-files/`, indexed by checkout
name and revision. Archive refs preserve the removed revisions. One
December 2 scan counted 348 registrations and zero prunable, with 199
integrated checkouts that still had local files or edits, 131 whose tips
were outside the candidate's history, and 18 protected checkouts. The latest
count before the consolidation was 354 registrations. The consolidation
removed 25 sibling checkouts with byte-identical committed changes in the
integration history. The original tips are under `refs/archive/hpic-integrated/`.
The one ignored manifest was moved to `hpic-worktree-local-files/` under the
shared Git directory. The Git metadata receipt
`hpic-worktree-cleanup/receipt-95756f00a1f4.jsonl` records each original path,
revision and matching integration commit. The post-removal inventory found
329 registrations and zero prunable. Of the remaining worktrees, 216 retained
local content, 89 clean or manifest-only tips lacked exact integration evidence,
and 24 were protected, including the main and paper checkouts. The 31 clean
checkouts whose tips and checkout metadata predate November 15 were moved
into the workspace’s `.hpic-worktree-archive/` with their exact branches and
indexes. Their original paths, tips and Git archive refs are in
`hpic-worktree-cleanup/relocated-c04db3ac0bfc.jsonl`, with 297 project-prefixed
checkouts still directly beside the main checkout. Use `git worktree move`
with the archived and original paths from the receipt to restore a checkout.
The next pass archived the integrated 3D implicit Yee and mirror-pair worker
checkouts under `refs/archive/hpic-integrated/`. The receipt is
`hpic-worktree-cleanup/receipt-ecf8564-workers.jsonl`. The next pass verified
and archived both adaptive inflow worktrees, the fixed-displacement
electrostatic worktree and the annular contact worktree. Their refs and
matching integration commits are recorded in
`hpic-worktree-cleanup/receipt-d372e89-workers.jsonl`. The latest inventory
counted 332 registrations and zero prunable before new worktrees were added.
On December 3, four clean worker checkouts with byte-identical integrated
source were archived and removed, including both adaptive media checkouts,
profiled Neumann and anchored annular drift. The receipt is
`hpic-worktree-cleanup/receipt-6964091-workers.jsonl`. The post-removal
inventory found 339 registrations and zero prunable. Two further physics
checkouts and three CI repair checkouts were archived after their committed
source was integrated. Their original tips and integration matches are in
`receipt-8929d57-workers.jsonl` and `receipt-0671132-ci-workers.jsonl` under the
same Git metadata directory. Three more clean CI repair worktrees were
archived after their source matched the integration tree byte for byte.
`receipt-3c5e9eb-ci-workers.jsonl` records their paths and refs. The last scan
found 347 registrations and zero prunable, including new implementation worktrees.
Three further clean CI worktrees were moved into `.hpic-worktree-archive` with
their original Git state. `relocated-7b1277d-ci-workers.jsonl` records the
previous paths, archived paths and pinned tips.
Nine later CI and staged implementation worktrees were archived the same
way. Their recovery paths and original commits are in
`relocated-ab686a0-staged-workers.jsonl`.
Eight clean completed source worktrees were removed after matching their
production changes to the staging history and pinning their original
commits. The recovery receipts are `receipt-da2b3dd-persistent-hybrid.jsonl`
and `receipt-2b90783-source-workers.jsonl` in the shared Git metadata.

### Workspace consolidation

The four primary project checkouts are clean and have only local `main`.
The workspace root also contains the audit evidence and reference directories.
The other three repositories each have only GitHub `main`. Their primary
checkouts and the HybridPlasmaPIC checkout retain their local data. Historical
checkouts with tracked, untracked or ignored files remain available in the
hidden workspace archives. The checkout inventory is
`workspace-cleanup/worktree-content-inventory-20261204.json` in the primary
Git directory.
The separate linked paper worktree was relocated intact into
`.research-worktree-archive/`. The relocation is recorded in
`workspace-cleanup/relocated-priority3-maintenance-20261204.jsonl`.
HybridPlasmaPIC has one local branch, `main`. The qualification branch
was retired after publication of `5d05412a`. GitHub retains the staged
source branch and the full qualification branch for the next batch.
The superseded qualifier `7b5a6695` was retired after all its jobs
finished, and its exact tip remains archived. Three original annulus,
orthotropic dielectric and radiating EMPIC worker checkouts were removed
after pairing their patches with the reconciled versions on `main` and
verifying their recovery refs. The original workspace-level workflow
file was moved into the recovery archive with its hash preserved.
The corresponding receipts are
`retired-failed-qualification-ref-20261204.tsv`,
`retired-original-model-worker-checkouts-20261204.jsonl` and
`archived-workspace-root-workflow-20261204.json` under
`workspace-cleanup/` in the primary Git directory. Three clean TPS
scratch checkouts outside the workspace were removed after checking
their patches against `main`. Their Git refs, audit logs and research
data remain available. The receipt is
`workspace-cleanup/retired-tps-scratch-source-checkouts-20261204.jsonl`.
The seven remaining TPS scratch checkouts were then retired after their
tracked content was matched to published history. Their original manifests
and worktree metadata are under
`.hpic-worktree-archive/tps-scratch-manifests-20261204/`. The receipt records
their source revisions and manifest hashes in
`workspace-cleanup/retired-tps-scratch-manifest-checkouts-20261204.jsonl`.
Another 26 local checkouts were retired after preserving their only local
files and Git metadata. Of these, 23 are reachable from `main`. The other
three matched the integrated gyrokinetic declaration, resident CUDA path
or whistler allocation checks. Their recovery files are under
`.hpic-worktree-archive/integrated-manifest-recovery-20261204/`. See
`workspace-cleanup/retired-integrated-manifest-checkouts-20261204.jsonl`.

An earlier pass removed twelve clean archived worktrees after matching
their changed file bytes to published history and pinning their original
tips and unique reflog commits.
The receipt is
`workspace-cleanup/retired-exact-integrated-archived-workers-20261204.jsonl`
in the primary Git directory. A subsequent pass retired three clean
compiler and planar NGP worktrees whose last patches match staged history.
The original tips remain pinned. That pass is recorded in
`workspace-cleanup/retired-dec04-patch-integrated-model-workers.jsonl`.

The original December 4 inventory counted 372 HybridPlasmaPIC Git worktrees.
Of these, 198 had tracked changes, 16 had untracked files only, 41 had
ignored files only and 117 were clean. The top level also contained
23 linked SpectralOperators worktrees, its primary checkout and separate
repositories and evidence directories. The HybridPlasmaPIC primary had
two tracked changes and five untracked files, including prior radiation
work, as well as ignored validation artifacts. At that point it was behind
GitHub `main`. Two idle clean worktrees already in verified revision `03f3d29`
were removed. Their original tips and paths are recorded in
`receipt-03f3d29-green-worktrees-20261204.jsonl` under the shared Git
metadata. Another 166 idle worktrees were relocated intact into
`.hpic-worktree-archive/legacy-20261204/`. Each retained its root directory
identity, commit and local Git status. The relocation receipt is
`relocated-03f3d29-legacy-20261204.jsonl`. The same cleanup retired 91
local branches merged into green `03f3d29` with no active checkout and
pinned 54 additional reflog tips from those branches. The ref receipt is
`archived-local-branches-03f3d29-20261204.jsonl`. There were 227 local
branches and 147 top-level HybridPlasmaPIC-prefixed folders after this pass.
Subsequent passes relocated 19 more historical HybridPlasmaPIC worktrees
and removed four clean model worker checkouts after exact source
comparisons. The receipts are in the primary Git directory under
`workspace-cleanup/relocated-historical-20261204.jsonl` and
`hpic-worktree-cleanup/receipt-b43ff2a-december-model-workers.jsonl`.
Another 74 merged local branches were retired after verifying that their
archived checkout contents survived detachment. That pass left 153 local
branches. The receipt is
`hpic-worktree-cleanup/retired-merged-archive-branches-03f3d29-20261204.jsonl`.
An atomic GitHub update retired 42 branches already reachable from
`03f3d29` while preserving their tips in
`hpic-worktree-cleanup/archived-remote-branches-03f3d29-20261204.jsonl`.

The local SpectralOperators `main` was fast-forwarded to the verified
`8266c9f`, and its local manifest hash matched before and after. All 23
auxiliary worktrees were relocated intact. After matching the scaled
operator predecessors with the released source and tests, the
SpectralOperators repository has only local and GitHub `main`.
A later cleanup removed 13 idle, clean checkouts whose commits were
reachable from `main` or whose patches matched it. Four more checkouts
were removed after confirming their combined code and tests matched the
reconciled main commit. Original heads and unique reflog commits remain
pinned. The SpectralOperators receipts are
`workspace-cleanup/retired-integrated-spectral-checkouts-20261204.jsonl`
and `workspace-cleanup/retired-reconciled-spectral-checkouts-20261204.jsonl`.
Six checkouts with local or ignored files remain in the archive.
The December 3 noon cutoff moved another 85 idle HybridPlasmaPIC
checkouts with their original directory identity and unchanged Git
status. The receipt is
`workspace-cleanup/relocated-before-dec3-noon-20261204.jsonl` in the primary
Git directory. The cleanup also archived one unregistered October source
copy. The audit evidence directory remains at the location recorded in the
frozen handoff manifests. A verified snapshot of the live primary's tracked
diff and five untracked files is under
`workspace-cleanup/primary-snapshot-20261204._an2ukkt/`.
The final top-level pass relocated 40 more idle checkouts and verified their
Git status at the new paths. See
`workspace-cleanup/relocated-final-top-level-20261204.jsonl`. The only
HybridPlasmaPIC-prefixed sibling left at the workspace root is the audit
evidence directory cited by the handoff manifests.
A further pass removed 89 clean archived worktrees after pinning exact
trees and reflog tips. See
`workspace-cleanup/removed-clean-archived-worktrees-20261204.jsonl`.
After the paper integration passed all 31 checks, four merged GitHub
validation branches were retired with their tips pinned in
`workspace-cleanup/retired-green-paper-validation-branches-20261204.jsonl`.
Another 38 integrated local branches were retired after checking archived
worktree status and pinning reflog tips. That pass left 115 local
branches. Ten finished GitHub preflight branches and three integrated
acceptance branches were then retired. The three local acceptance branches
were retired after checking their archived worktree status. The repository
had 112 local and 13 GitHub branches after those checks. The receipts are
`workspace-cleanup/retired-green-paper-integrated-local-20261204.jsonl`,
`workspace-cleanup/retired-hosted-preflight-branches-20261204.jsonl`,
`workspace-cleanup/retired-patch-equivalent-acceptance-20261204.jsonl` and
`workspace-cleanup/retired-patch-equivalent-acceptance-local-20261204.jsonl`.
Five more completed compiler and diagnostic branches were archived on
GitHub. Local cleanup archived 103 historical branch names and eight
paper scratch branch names, preserving original tips, reflogs and
worktree status. Three redundant clean source workers were removed
after pinning their exact trees. The only locally named branch is now
`main`. Unique historical work remains recoverable for reconciliation.
The exact original tracked and untracked files are pinned by the local recovery ref
`refs/archive/hpic-primary-working-state-20261204`. The receipts are
`retired-compiler-and-diagnostic-preflights-20261204.jsonl`,
`archived-historical-local-branch-names-20261204.jsonl`,
`archived-paper-scratch-branch-names-20261204.jsonl` and
`removed-staged-source-worktrees-20261204.jsonl` under the primary
Git directory's `workspace-cleanup/`. The old CUDA hybrid integration
branch was retired after matching production and checkpoint source and
checking the factory's updated scalar-indexing policy. Its receipt is
`retired-resident-cuda-branch-20261204.json`.
The primary was fast-forwarded to verified `bfb7785d` after preserving the
seven original local files under
`workspace-cleanup/primary-originals-20261204.2bpx32x2/`. The receipt lists
the original byte hashes and the checkpoint ref. The primary status is
clean at the published revision, the only local branch is `main`, and the
workspace root contains the four primary repositories, references and audit
evidence. The separate priority-3 manuscript maintenance worktree moved
intact into `.research-worktree-archive/`. The relocation preserved its
directory identity, branch, tracked tree and clean status. Its manuscript
repository's primary `main` remains at `567cd6a9`. See
`workspace-cleanup/relocated-priority3-maintenance-20261204.jsonl`. A scan of 220 older
archived worktrees reachable from published `main` found 197 with tracked or
untracked local files and 23 with ignored files. These archived worktrees
retain that content. Three superseded qualification refs were retired with
their exact trees under `refs/archive/hpic-retired-ci/`. The completed dielectric and residence
preflight branches were also archived after all five workflows passed.
After the two accepted December 4 main promotions, the published
qualification refs and both integrated historical goal branches were retired.
Their original commits, recovery refs and checked runs are in
`workspace-cleanup/retired-published-qualification-20261204.jsonl`. The
active qualification and source-preflight refs remain until their jobs finish.

The subsequent cleanup archived the standalone workspace-level HybridPSTD
workflow intact. The workspace root sits outside the four Git repositories.
Clean worktrees for affine Hall heat, powered pencil antennas, and seeded
hybrid collisions were removed after their source matched the integrated
patches. Further patch-equivalent and reviewed historical copies were retired
with their original revisions and reflogs pinned. The local receipts are
`archived-workspace-root-workflow-20261204.json`,
`retired-affine-heat-and-pencil-power-workers-20261204.tsv`,
`retired-native-hybrid-collision-worker-20261204.tsv`,
`retired-equivalent-model-worktrees-20261204.jsonl` and
`retired-reconciled-model-workers-20261204.tsv` under `workspace-cleanup/`.
`retired-cuda-tsc-and-impact-recoil-workers-20261204.tsv` preserves the
clean original snapshots for the same CUDA and finite-mass impact features.

The final layout and green-main branch checks are tracked in
the [workspace workflow](IMPLEMENTATION_WORKFLOW.md#workspace-consolidation).
[Paper integration CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736).

| Surface | Fresh audit entry points and obligations | Coverage at this snapshot |
| --- | --- | --- |
| CAP-001 / CAP-010 collisions and sources | Local pair ownership, arbitrary weights, reaction growth, RNG and source composition and restore. Measure full init/call/diagnostic/restore cost on serial and production backends. | Source map identified. Serial periodic antennas accept fixed profiles. The MPI pencil hybrid adds a fixed or timed Fourier mode with exact magnetic work and schema-5 restart. Periodic ES ionization now selects targets from tabulated relative-energy hazards and can compose with finite recoiling elastic scattering. Equal-weight recombination adds removed IDs, neutral moments, radiative and field work, and schema-9 composition. Reaction and restart validation and device composition remain open. [Recombination](IONIZING_ELECTROSTATIC.md#cell-local-electronion-recombination). [Ionization](IONIZING_ELECTROSTATIC.md) |
| CAP-002 bounded and open EM | Exact cloud charge/current/gather and source work. Compare actual wall events, absorbers and field/particle evolutions with independent oracles. | Traced the closed and periodic users of the path primitive. Bounded 1D3V Yee now uses one stationary transfer per exact arrival group and deposits all three current components over each live interval. Schema 6 retains grouped work and particle loss. Prescribed opening-phase inflow from either PEC face reuses the stationary plate transfer and the complete live path. Schema 7 retains the birth IDs and signed work. An exact rate-scheduled thermal reservoir now generates these rows for either plate and verifies source inventories and latest draws in schema 8. General materials, broader inflow laws and runtime remain open. [Kinetic inflow](YEE_TERMINAL_CAPTURE.md#kinetic-thermal-inflow). [Inflow](YEE_TERMINAL_CAPTURE.md#prescribed-opening-inflow-on-the-pec-faces) [Grouped capture](YEE_TERMINAL_CAPTURE.md#tied-and-successive-arrivals) |
| CAP-003 / CAP-004 MPI and devices | Actual pencil distributions, owned/ghost/transport/restart, CUDA/Metal residency, range and real hardware resources. | Baseline real MPI at 2/4/8 ranks, two-rank physical models and both CUDA host jobs passed. Reviewed CUDA count/binding admission and distributed checkpoint preparation. The native CUDA slab advances and routes actual migrants between ranks, with bounded multiwrap winding. Changed-rank restart streams each old shard through one reader and remaps its exact field and particle values. Small exact pencil receipts use a bounded variable-length gather with the original rank-order fold. The mixed Hall Krylov dot accumulates the same represented products as integers on a common dyadic scale before the global sum. Metal source implements private-device 1D transverse vacuum Yee and charged nonrelativistic D1/3V Yee EM, with raw/archive restart. MPI latency, device runtime and resources, and multi-node evidence remain open. [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md) · [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md) |
| CAP-005 implicit solvers | True residuals, midpoint amplification, budgets, rejection/retry, schema and full-call resource targets. | Reviewed one independent spatial Hall-wave amplification case. Nonlinear timestep advice, further coupled regimes and resource acceptance remain open. |
| CAP-006 geometry, gyrokinetics and AMR | Annulus and map metrics, weighted adjoints, equilibrium and phase control, FLR and composite regridding. | The full-vector slab guide field advances gyrocentres and differentiates their finite-radius rings. The separate constant-guide kinetic electromagnetic policy uses the exact ring adjoint and paired perpendicular Ampère operator. Adaptive composite ES adds fixed corner voltages via an exact multi-affine Q1 lift and schema-4 restart. Fixed dielectric regions add weighted Gauss and electrode reaction work with schema 5. Sourced Yee Maxwell transfers piecewise-constant linear and Ohmic media across completed-state regrids. Independent execution and resource acceptance, the toroidal axis, broader material laws and adaptive hybrid remain open. [Adaptive electrostatics](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) · [Electromagnetic slab](SLAB_GYROKINETIC.md#electromagnetic-slab-with-kinetic-electrons) · [Sourced regridding](ADAPTIVE_MAXWELL_SOURCED.md#remesh-a-completed-state) |
| P20, P23 and P24 source integrations | Follow repeated stationary wall events, integrate a nonconstant Neumann profile on the actual Q1 leaves, and preserve the fixed Maxwell material regions through live-particle regrids. | Candidate `3700331` adds complete standalone annular drift with exact rational wall anchors. Candidate `b5f7051` adds profiled Neumann loads and schema-7 work replay. Candidate `3da416f` couples fixed lossless regions to the adaptive Whitney PIC solver. Candidate `c065725` adds live-particle Ohmic current, separate Joule work and schema-13 physical and remesh replay. Candidate `bcb146d` binds annular material drift and its CIC mesh view to the exact Cartesian phase. Candidate `07b5cef` couples stationary specular walls to the ion and field source halves and saves wall phase and work in schemas 5–8. Runtime and independent physical acceptance remain open for these changes. |
| CAP-007 scientific validation | Independent wave and nonlinear profile datasets, refinement, uncertainty and accuracy-matched comparisons. | Case 28 source records both codes’ time-resolved perpendicular-shock fields and ion moments, aligns the fronts and reports density, magnetic field, flow and pressure. The published paper generators also supply surface, trapped equilibrium and frozen ion-acoustic comparators. Candidate `7d4a2a4` adds the oblique thermal EMPIC observer with a finite-c reference, raw mode histories and a 28-profile refinement campaign. Campaign execution, Case 28's pinned build and run, matched references and paper archive regeneration remain open. [Case 28](../validation/28_hybridvpic_perp_shock/README.md) · [Paper benchmarks](../benchmark/tps_papers/README.md) |
| CAP-008 species and time control | Legacy versus scheduled/full-time phase, continuity, actual branch forces and controller/restore state. | Found shared field ordering, controller verification receipts and planar initialization defects. Candidate fixes are integrated. Controller portability, effectivity, NGP, resource and composition gates remain open. |
| CAP-009 full-Hall open shocks | Mixed projection, divergence/current and work, SAT/reservoir/birth, reflectivity and timestep ranges. | Native MPI stages account for projected Hall induction, independent boundary heat and capped field-aligned conduction. Live ions migrate transversely and leave at x faces. Optional inflow uses exact carried face flux and rank-independent birth samples on a fixed runtime. Same- or changed-layout checkpoints retain accepted fields, exact work and reservoir phase and validate them before publication. Actual MPI continuation, hardware and full shock comparisons remain open. [Mixed Hall MPI](DISTRIBUTED_MIXED_HALL_OPERATORS.md) · [Live ions](DISTRIBUTED_MIXED_HALL_PIC.md) |
| CAP-011 electron physics | Heat flux, full momentum drag, inertia, pressure tensor work, stability and checkpoint policy. | Periodic face conduction treats cold and warm cells on Cartesian 1D–3D grids, with a multidimensional positivity bound and policy-8 restart for D2/3. The finite-mass 1D Yee fluid adds conservative Fourier face heat after adiabatic Euler transport and replays its latest heat update in schema 5. The ten-moment law transports all six pressure components with zero heat flux, rotates them with the magnetic field and saves them in schema 6. Optional constant-rate isotropization preserves the trace before rounding and uses schema 7. Periodic tensor conduction transports all six components and replays the final source half-kick in schema 8. Quasineutral 1D CIC inertia uses a reciprocal differentiated-current solve, optional adiabatic pressure and source-reviewed energy pairing. [Quasineutral inertia](QUASINEUTRAL_INERTIAL_HYBRID.md). Policy 9 adds field-aligned periodic cold fronts with a joint donor cap and a finite-step ideal entropy bound. Schema 9 adds a field-aligned coefficient to all six tensor heat components with local convexity and represented positive-definiteness gates. Runtime, broader tensor heat laws and broader-domain and resource gates remain open. [Field-aligned tensor heat](YEE_COLD_ELECTRON_FLUID.md#field-aligned-tensor-heat). [Face conduction](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md) · [Yee fluid heat](YEE_COLD_ELECTRON_FLUID.md#electron-heat-conduction) · [Ten-moment pressure](YEE_COLD_ELECTRON_FLUID.md#ten-moment-pressure) |
| P42–P43 integration and release | Full applicable independent audit pass, measured tradeoffs, all required hardware, Julia compatibility, publication and docs. | Initial audit pass underway. Complete coverage and release acceptance remain open. |

| Finding or implementation | Evidence | Fresh state |
| --- | --- | --- |
| Group 5 ionization and drift | Both runtimes hit the required `name` keyword at `src/integrators/ionizing_electrostatic.jl:361` on the published candidate, before either the particle or RNG phase could advance. Drift hit an undefined `ion_mass`. [Julia 1.13.4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751/job/143259782613) · [Julia 1.12.7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751/job/143259782764). | The ionization step now supplies its existing context to the validator. The integrated `a88e0a9` uses the weighted species mass; the later split computes and binds the electron endpoint before rounding. The existing group 5 checks are pending at the exact new revision. |
| Group 11 compiler reports | JET reported 12 package-located findings on each runtime, plus a concrete elastic Yee restore warning for a missing material heat field. Whole-package totals were 99 on Julia 1.12.7 and 89 on 1.13.4. [Julia 1.13.4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751/job/143259782412) · [Julia 1.12.7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751/job/143259782465). | Drift no longer reassigns the value captured by its rounding closure. Slab collisions carry the first event, law and original field work into the second event. Yee checkpoint restore admits the legacy zero wall heat and type-checks the material wall fields before publication. Exact-head JET remains pending under the existing gates. |
| TPS initial-value FFT sizing | The initial paper run's Julia 1.12 compiler log had one extra diagnostic relative to the green baseline. The stack reached `Unsigned(::BigInt)` through `nextpow` in `tps_linear_iv.jl:143`. [Paper job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46856057335/job/143372784306) · [Green baseline job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46798933951/job/143180052806). | `ec567a6` binds sample counts and padding to checked machine-word dimensions before allocation, for both the Volterra and beam transforms. Exact-head compiler and response checks remain open. |
| Formatter | The published candidate failed the package-wide JuliaFormatter check. [Formatting job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46822608751/job/143259782617). | The GitHub artifact for preflight `08c5762` was applied in `75fd2b6`. The formatted source still needs exact-revision package and formatter verification. [Formatter preparation](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47061528489). |
| Slab inventory declaration | Both Julia versions rejected the separator-free `@NamedTuple` inventory declaration during precompilation. GitHub reported `Expected } or ,` at `slab_gyrokinetic_pic.jl:173` for `08c5762`. [Julia 1.12](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47061528810/job/144097968757) · [Latest Julia](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47061528810/job/144097969261). | The inventory keeps the same charge, mass and electron-density fields with a concrete `NamedTuple` type. Focused retests and full CI are due. |
| December 3 GitHub preflight | Candidate tree `85d5694` matches preflight `f0ae177`. The formatter returned an empty patch, and both existing ionization suites passed. The broader check reached the tests and reported the annular scalar-duration error plus JET totals of 294 (93 package-located) on 1.12 and 262 (91 package-located) on latest stable. [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47062219500) · [Ionization](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47062219260) · [Compiler and annulus](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47062219730). | Annular SAT, bounded Yee, open Hall, adaptive Maxwell, collision, checkpoint and solver type fixes are under exact-source review. Full CI and promotion remain due. |
| Source handoffs awaiting integration | The detached staging tip `643bc4b` combines full-time EMPIC radiation, diagonal adaptive electrostatic permittivity, diffuse annular ion walls, unequal-weight recombination, the frozen Hall right preconditioner, weighted gyrocentre pairs and diagonal materials for adaptive Yee Maxwell and live EMPIC. The new constant-guide pair law uses schema 11. Cartesian diagonal Yee media use exact Whitney and Raviart–Thomas material forms, nested field schema 3 and zero conductivity. | `refs/archive/hpic-staged/model-batch-20261203` pins the local source. These implementations are outside the frozen CI candidate. Their physical steps, raw and archive continuation, compiler paths and resources await qualification. |
| Next source batch | Merge `332d6f5` reconciles the staged work with the full-CI candidate `518d6d7`. It adds opt-in TSC to actual-pencil Coulomb ES and nonrelativistic EM, constant-guide interspecies gyrocentre pair relaxation with schema 12, and particle storage admission for indexed Boris updates. | Runtime, resources and MPI remain due. Check TSC seams and both restart layouts, unequal-mass cell pairing and two-half conservation, and the existing CPU and actual Metal storage and timing controls. The batch remains on the local staging ref. |
| Cross-population mirror collisions | Staged `85f1640` adds weighted fixed-parallel perpendicular energy exchange between two gyrocentre populations in planar or full-vector mirrors. It uses the original local magnetic field and ring work at each marker. Schema 14 binds the ordered populations and reuses detached RNG and collision restore. | Source review traced the positive-weight disjoint pairing, transfer, field refresh and checkpoint dispatch. Hosted weighted-invariant, continuation, rejected-step rollback and resource checks remain open. [Pair source](SLAB_GYROKINETIC.md#interspecies-pairs). |
| Rotating toroidal thermal walls | Staged `01ba2f8` adds independently configured azimuthal rotation at the inner and outer thermal walls. The Cartesian contact path checks wall-frame heat and rounding, and the ledger derives mechanical work from the axial wall impulse. Schemas 13–16 bind the rotation and replay the latest contacts. | Source review traced sample generation, per-face work, state publication and restart dispatch. Hosted analytic angular-work, zero-speed reproduction, corruption rejection and continuation checks remain open. [Thermal walls](TOROIDAL_ANNULUS_HYBRID.md#diffuse-thermal-ion-walls). |
| Full tensor adaptive electrostatic materials | Staged `2f7b1d5` admits exact symmetric positive-definite tensors and adds both mixed Q1 derivative orientations to the material stencil. It uses the original solve and work paths, evaluates the complete normal displacement, and stores canonical regions in schema 9. | Source review traced unequal-width integration, material regrid admission and checkpoint dispatch. Hosted mixed quadrature, affine transverse flux, electrode work, incompatible remesh rejection and restart remain open. [Dielectric regions](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#piecewise-constant-relative-permittivity). |
| Completed adaptive Neumann profile changes | Staged `f43b1294` adds repeated changes between physical steps and compatible regrids. Schema 11 retains the latest transition, each retained historical receipt's original profile and the exact prior work totals. Schema 10 remains readable. | The existing adaptive ES suite passed on Julia 1.12.7 and 1.13.4 with the repeated-update source present. Direct manufactured potential, signed work, adjacent replay, corruption rollback and continuation remain open. [Adaptive ES](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#completed-state-neumann-profile-change) · [Hosted checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47160834119). |
| Completed adaptive voltage change | Staged `f0edcebb` supports one change between active corner-voltage profiles before the first regrid. It uses the same boundary work owner as the Neumann path, separates the electrode reference jump and retains the old physical receipt under schema 12. | The existing adaptive ES suite passed on both Julia versions with the voltage source present. Direct voltage, work and corruption cases, quantitative resource acceptance remain open. [Voltage change](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#completed-state-corner-voltage-change) · [Hosted checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47166350356). |
| Composed adaptive electrostatic profiles | The boundary setters accept repeated and simultaneous active corner and Neumann changes. Schema 13 binds historical profiles to the latest boundary, physical and mesh evidence while preserving the exact folded work. | Source reviewed against the original weighted Gauss residual and its reciprocal work pairing. Direct mixed-interface, migration, restart, rollback and resource checks remain open. [Corner voltage changes](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#completed-state-corner-voltage-change). |
| Completed adaptive dielectric and boundary changes | The staged setters recompute Gauss for active material, imposed Neumann displacement and corner profiles at fixed particles and clock. Schema 14 replays an isolated dielectric change, schema 15 retains repeated changes and compatible regrids, and schema 16 retains atomic and interleaved material and boundary exchanges. Both original Q1 work identities and the independent electrode-reference ledger are checked. | The existing adaptive suite passed 463/463 checks on both Julia versions at `1d317472`. Both Julia versions passed 286 source checks and all nine Aqua checks. JET reported 86 findings on 1.12.7 and 77 on 1.13.4, with zero in package code on either. Direct mixed-history continuation, promotion, rollback and measured resources remain open. [Adaptive suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47186451887) · [Source checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47186452396) · [Dielectric transition](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#completed-state-dielectric-change). |
| Adaptive vacuum and dielectric transitions | Staged `432c4115` reuses the canonical unit Q1 operator for vacuum, keeps both exact original-operand identities and restores every retained field with its historical material. Schema 17 persists the first crossing, and the profile and electrode diagnostics expose the marker and retained remesh offset. [Profile guide](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#coupled-material-and-boundary-profiles). | Source review covered standalone and joint setters, regrids, raw and archive schemas, and preservation of earlier active-only layouts. The existing adaptive electrostatic suite passed 463/463 on each Julia version at preflight `9629c843`. Manufactured work, rejection rollback and continuation remain unverified. [Adaptive checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47202148756). |
| Staged compiler follow-up | The initial staged preflight reported eight package-located findings per runtime. The next checks reported two findings per runtime, then one after the ballistic stage ownership fix. The last measured package totals were 91 on Julia 1.12.7 and 74 on Julia 1.13.4. | The remaining package-located finding was the scalar path-density remesh dispatch that had been removed during cleanup. `3bddcdc9` restores that route and binds the reported Hall, emission, radiation and annular paths. Existing compiler limits still apply. [Initial run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47156704637) · [Last measured run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47162174827) · [Current retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47164025867). |
| Planar charge jump and NGP ownership | `bcc73fab` and `8987b11a` implement the zero-duration longitudinal current impulse. `401e7ec3` exports the localizer. `ad9942ba` and `feda3c37` compose the one-sided Euler–Heun and jump phases, including the physical mean current, exact work and metered localization and state receipts. | Whole-macro scheduling, checkpoint continuation and direct hosted physics and resource checks remain open. [Smooth candidate](EMPIC_COUPLED_ERROR_CONTROL.md#one-sided-smooth-ngp-candidate). |
| Detached planar NGP macro | `87e38074` and `557cb7a0` add a whole-boundary candidate with a shared meter for retries and exact source and represented clocks. It carries outgoing ownership through ordered smooth intervals and jump groups and checks work and resource totals. | The persistent common-clock and nominal-deadline models now consume this macro. Direct event, deadline and resource qualification remain open. [Planar controller guide](EMPIC_COUPLED_ERROR_CONTROL.md). |
| Persistent planar NGP | The synchronous periodic D1 model uses full-time particle and field storage. It validates the outgoing phase against the shared work cap before publishing and replays the latest macro from its predecessor in raw and archive schema 1. Schema 2 replays fixed exact species deadlines and decision receipts. Schema 3 retains future proposal changes and reconstructs the last macro using its historical admission and pending deadlines. Staged schema 4 samples the accepted shared interval hint for the next macro, retaining the exact pending deadlines and historical caps. | Source reviewed. Sampled-cadence qualification, source intersections, restart across FFT plans, independent event and deadline oracles and resource measurements remain open. [Persistent NGP](EMPIC_COUPLED_ERROR_CONTROL.md#persistent-synchronous-planar-ngp). |
| Planar macro continuity | The optional live diagnostic replays the accepted macro under its historical schedule and verifies the full charge change against every represented smooth and jump impulse. It observes the original Fourier range and reports the DC and Nyquist components separately. | Source reviewed. Independent endpoint sums, alternating and cancelling jumps, replay and observational budget rollback remain open. [Continuity observation](EMPIC_COUPLED_ERROR_CONTROL.md#observe-complete-macro-continuity). |
| Planar macro load order | The first macro preflight failed to load on both Julia versions because it loaded the rejection method before the coupled controller defined its exception type. [Hosted logs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47169823068). | The module now loads the macro after the coupled controller and before the persistent models. Hosted requalification is pending. |
| Planar calendar inference and heat-row arithmetic | After the load-order fix, the Julia 1.12.7 preflight passed 284 of 286 assertions, including all nine Aqua checks. JET reported 88 total and one package-located finding at the nominal budget call. [Compiler log](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47176484077/job/144503644897). | The following candidate binds the proposal and decision rows before budget checks and uses typed elementwise heat addition. The zero package-finding requirement and cap of 86 remain in force. |
| Julia 1.12 compiler cap | Preflight `866c4c58` passed on latest Julia with 79 overall JET reports. Julia 1.12.7 reported 88 overall against the existing maximum of 86. Both runtimes had zero package-located findings. The existing ionization regressions passed on both runtimes. | `86814227` binds the reported planar and reaction code to its actual array and replay types. [Measured compiler checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47164025867) · [Ionization checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47164036739) · [Follow-up compiler run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47166337127). |
| Focused compiler acceptance for the combined model batch | Preflight `0547285e` passed on Julia 1.12.7 and 1.13.4. JET reported 83 overall on minimum Julia and 74 on latest under the existing cap of 86. Both jobs had zero package-located findings. | `bcb31a96` checks the matching planar stage at the chart boundary and keeps the finite neutral feedback publication on its partial-weight event type. `c93e1716` applies the hosted formatting artifact. The complete 34-job suite is the release gate. [Compiler CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47168315771) · [Formatter artifact](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47168322542). |
| Resistive adaptive Hall and live ions | `fd76933b` weights the exact Whitney mass by fixed scalar or per-leaf resistivity. Faraday and ion friction use paired cochains, and the work ledger records nonnegative Joule work. The persistent model transfers the profile conservatively and replays it in schemas 4–6. | Independent damping and weighted Gram checks, restarted continuation, rollback and resource measurements remain open. [Induction](ADAPTIVE_YEE_HALL_INDUCTION.md#resistivity) · [Persistent model](ADAPTIVE_YEE_HYBRID_PIC.md#checkpoint-and-continuation). |
| Passive adaptive electron Joule heat | The coupled step integrates the accepted current against each weighted Whitney leaf block. The persistent model accumulates extensive heat, transfers it by exact overlap and replays physical and remesh phases in schemas 7–9. | Source reviewed. Independent leaf integrals, remesh and restart qualification, electron pressure feedback and broader transport remain open. [Electron Joule heat](ADAPTIVE_YEE_HYBRID_PIC.md#electron-joule-heat). |
| Finite antenna reservoir on physical pencils | The staged native source reduces the exact original overlap, curl norm and represented magnetic energy on the existing pencils. It uses the shared reciprocal midpoint and global rounding guard. Schema 8 retains the original owned field and curl for matching or repartitioned replay. | Source reviewed. Hosted actual-rank impulse, signed work, collective rollback and old/new restart qualification remain open. [Distributed reservoir](DISTRIBUTED_HYBRID_ANTENNA.md#finite-reciprocal-reservoir).
The staged serial finite reservoir also accepts constant supply power.
It uses the represented source clock to add exact work before the existing
midpoint exchange. Schemas 7 and 8 bind and replay the supply. Direct
powered-source and restart qualification remains open.
[Powered serial reservoir](ANTENNA_HYBRID.md#supply-power-to-the-finite-reservoir). |
| Smooth full-time endpoint Coulomb | The staged CIC/TSC controller publishes its accepted fields and source rows with velocities scattered on the common boundary. It keeps exact signed endpoint changes and the preceding accepted field-stage operands. Outer schema 4 replays the source and closing RNG before restore. | Source reviewed. Hosted coupled phase, retry, exact restart and independent source-order controls remain open. [Full-time endpoint](COLLISIONAL_EMPIC.md#full-time-coupled-endpoint). |
| Variable collisional hybrid intervals | The staged serial wrapper applies the original post-field Coulomb and thermal source at the accepted interval and refreshes carried fields. Schema 5 keeps exact source runs and replays the rounded simulated clock and joined midpoint-velocity phase. | Source reviewed. Hosted composition, retry, thermal closure and raw/archive replay remain open. [Collisional hybrid](COLLISIONAL_HYBRID.md). |
| Rechecked variable clocks and source replay | The repaired exact source preflight `fdc531c5` passed 286/286 checks on both Julia versions and all nine Aqua checks on each. Julia 1.12.7 reported 85 JET findings overall and Julia 1.13.4 reported 75, with zero package-located findings on either. [Julia 1.12.7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47193076983/job/144563608204) · [Julia 1.13.4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47193076983/job/144563607680). | The repair types checkpoint interval, heat-region and neutral-residence storage and admits the rollback witness before restoration. The existing coupled EMPIC suite passed 3,578/3,578 on both runtimes. Direct new feature science and full exact-release CI remain open. [EMPIC regressions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47193076791). |
| State-dependent Yee ten-moment isotropization | Staged `f1c8791a` evaluates a capped local rate from the density and pressure trace at each source half-kick, using original represented operands. Schema 10 replays both source stages and reuses the heat-stage witness where applicable. [Model and limits](YEE_COLD_ELECTRON_FLUID.md#ten-moment-pressure) · [Source preflight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47194928705). | Source review covered field and density phase, exact trace and positivity, storage publication and restore dispatch. The focused jobs passed 286/286 assertions on each Julia version. JET reported 86/76 findings overall and zero package-located findings. The source replay now explicitly requires its adiabatic history. Independent density/temperature scaling, rate cap, heat composition, rollback, raw/archive continuation and full-call resource claims remain open. |
| Limited adaptive electron heat flux | Staged `858fec52` caps the signed transfer at each periodic face or refinement segment in proportion to the represented interval and area. Each face shares one exact transfer, and the underlying convexity bound is preserved. Schemas 19–21 bind and replay the cap across raw and archived restarts. [Adaptive model](ADAPTIVE_YEE_HYBRID_PIC.md#face-heat-flux-cap). | Direct cap, polarity, remesh, corruption rollback and resource acceptance remain open. |
| Zero-Larmor electromagnetic slab pair exchange | Staged `4f24b66b` fixes the TSC rows at the gyrocentre and exchanges weighted perpendicular energy at fixed canonical parallel momentum. Schema 16 replays the two original collision halves from opening coordinates, moments and Xoshiro state plus the accepted closing coordinates. [Slab model](SLAB_GYROKINETIC.md#zero-larmor-perpendicular-pair-exchange). | The existing slab regression suite passed 102/102 on each Julia version at preflight `e56eb591`. Independent point-row, unequal-weight, late-failure, continuation and resource acceptance remain open. [Slab regressions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196638744). |
| Profiled bounded Yee thermal inflow | Staged `e334b1de` integrates an exact finite piecewise-linear source profile to determine each opening cohort. Scalar and profiled channels use the existing keyed velocities and plate and live-path work. Schema 9 binds the original knots and replays the exact cohort. [Inflow guide](YEE_TERMINAL_CAPTURE.md#kinetic-thermal-inflow). | Independent quota, knot, capacity rollback, restart and physical source checks remain open. |
| Profiled adaptive thermal inflow | Staged `a9094dd2` shares the exact Yee flux integral and multiplies by the physical collector face area. Schema 14 binds the profile and checks the latest inner opening window. The existing retained inner trace supplies the source draw operands, including inside the schema-13 Ohmic wrapper. [Adaptive collector](ADAPTIVE_YEE_EMPIC.md#kinetic-thermal-inflow). | Preflight `f2f9f6b6` passed 286/286 existing checks on both Julia versions with 84/75 JET reports overall and zero package-located findings. Mixed profiles, nonunit face area, grouped rollback and raw/archive continuation after regrids remain unverified. [Source check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47200002366). |
| Stationary specular bounded Yee walls | Staged `e5d2dfe9` admits one strict drift contact per marker, deposits the paired segments in the original transverse stencil and telescopes the longitudinal impulse. Schema 10 replays the opening state through the closing fields and particles. [Specular wall model](YEE_TERMINAL_CAPTURE.md#stationary-specular-particle-walls). | Independent current, zero wall work, rejection rollback and raw/archive continuation remain due. |
| Pencil Coulomb ownership pass | Staged `d70d985a` checks ownership during the canonical bin lookup for each positive-weight marker in an active source. The inactive route checks ownership directly. The local index, source draws and accepted records retain their existing policies. [Ownership contract](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#cell-ownership-and-particle-order). | Source review followed both ES and EM wrappers and the canonical binner. Actual MPI execution and complete-call resource measurements remain open. |
| Time-ordered ballistic donor residence | Schema 14 integrates exact periodic donor crossing intervals and competing hazards from the opening finite stock with a fixed post-drift primary sample. It retains accepted draws, event time, donor and exact debit through raw and archive replay. | The existing ionization suite passed 1,561/1,561 checks on both Julia versions with the residence code present. Direct ordered-hazard statistics, zero exposure, budget rollback and restart remain open. [Hosted ionization](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47188180805) · [Residence policy](IONIZING_ELECTROSTATIC.md#integrate-ballistic-donor-residence). |
| Adaptive electron heat diffusion | The staged periodic operator integrates paired projected-normal face fluxes after Joule deposition with uniform or regional diagonal diffusivity and admits each hierarchy under an exact positivity bound. The face weights use harmonic half-cell resistances. With zero resistivity the passive reservoir diffuses with zero Joule deposits. Schemas 10–18 replay signed leaf exchange and remesh phases. | Source reviewed. Independent face and seam integrals, transverse-gradient convergence, regrid and restart rollback, and resource measurements remain open. [Thermal diffusion](ADAPTIVE_YEE_HYBRID_PIC.md#electron-heat-diffusion). |
| CI critical path | The local staged workflow runs the existing physical-pencil tests in separate jobs on both Julia versions, keeping all 2-, 4- and 8-rank smoke tests. In the previous 8-rank job, the model suite ran for 32m40s after the FFT metadata step. | The frozen release retains its 31-job workflow. The staged workflow requires a hosted 34-job run with all six model combinations; compare queue and runtime evidence afterward. [Workflow scope](../handoff/history/CI_RELIABILITY_PLAN.md#independent-physical-pencil-jobs). |
| Hosted action runtimes | The eight-rank qualification emitted GitHub's Node 20 migration warning. Staged `35171efe` updates the hosted checkout, artifact upload, Julia setup and cache, and Python setup actions to their Node 24 versions. Julia selectors, assertions and cache keys are preserved, and caches still save on successful jobs. [Julia setup migration](https://github.com/julia-actions/setup-julia/releases/tag/v3.0.0) · [Cache settings](https://github.com/julia-actions/cache#caching-even-if-a-job-step-fails). | The YAML structure matches after accounting for the action versions and explicit cache save policy. Exact hosted action execution remains due. |
| Hosted gathered-storage split | The prior latest-Julia group 1 job ran for 52m21s. At `537efb81`, the same existing files are split between group 1, which passed in 18m37s, and group 13, which passed in 26m22s. The minimum-Julia group 1 passed in 27m26s. [Prior latest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47149683736/job/144407363637) · [Latest group 1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406/job/144576952745) · [Latest group 13](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406/job/144576953044) · [Minimum group 1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406/job/144576952647). | These are individual hosted job durations. Minimum-Julia group 13 passed in 37m58s. [Minimum group 13](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47196776406/job/144576952982). |
| Persistent adaptive Yee hybrid PIC | The staged [persistent model](ADAPTIVE_YEE_HYBRID_PIC.md) owns one accepted phase on a fixed periodic mesh with prescribed or path-derived positive density. In the path policy, exact leaf residence and nodal charge come from the same trajectory traversal. Raw schemas 1–2 and the archive check the configuration, clock, path deposit and work by replaying the latest canonical transition. One compatible topology and fan serve both induction and orbit coupling. | Source review traced the constructor, solver and checkpoint dispatch. Hosted Float32/64 continuation, rejected restore, winding and signed work, concurrency and cost remain open. Additional closures and geometry remain open. |
| Completed adaptive Hall regrids | Staged `8ab0248` transfers exact magnetic face cochains and preserves divergence and periodic fluxes. It redeposits the unchanged ions and publishes signed mesh work with the replacement hierarchy at the same clock. Schema 3 replays the preceding physical phase and consecutive remeshes. | Hosted refinement and coarsening oracles, positivity and failure rollback, corruption and raw/archive continuation remain open. [Hybrid regrids](ADAPTIVE_YEE_HYBRID_PIC.md#regrid-an-accepted-boundary). |
| Ballistic recombination products | Staged `7d3ff5b` retains exact neutral phase for opt-in unequal-weight charged recombination. Older products follow periodic ballistic trajectories and newborns start at the accepted source endpoint. Raw and archive schema 11 retain a coalesced interval history and detach same-step birth clock values. | Source review traced birth phase, pre-publication storage admission, exact time replay and checkpoint dispatch. Hosted variable-interval winding, same-step products, charged-step rejection and restart remain open. [Reaction model](IONIZING_ELECTROSTATIC.md#cell-local-electronion-recombination). |
| Neutral product reuse | Staged `cef990da` admits a finite, homogeneous ionization target population from older ballistic recombination products. It debits exact weights and retains the primary cooling and target-frame work through schema 12. | Source review traced next-step activation, canonical relative hazards, detached stock debit and replay. Hosted direct depletion, momentum, transaction and corrupted-checkpoint cases remain open. [Product reuse](IONIZING_ELECTROSTATIC.md#reuse-ballistic-products-for-ionization). |
| Cell-local neutral product reuse | The staged source samples older ballistic donor products in the same periodic cell as each primary at the opening of the post-drift ionization source. Schema 13 replays the sampled donor cells and finite debits from the retained duration runs and source positions. | Source reviewed. Same-cell and adjacent-cell controls, periodic winding, rejected overdraw, corrupted provenance and EM or distributed composition remain open. [Reuse policy](IONIZING_ELECTROSTATIC.md#reuse-ballistic-products-for-ionization). |
| Sparse wide-range field energy | The Float64 field-square accumulator skips exact zeros in both bin passes. The staged sparse path also avoids a dense exponent table when few values span a broad range and uses the original exact scalar sum. | Source reviewed. Whole-step allocation traffic and peak memory on the integrated revision remain open. [Historical G9 branch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/1c832d7b95d3535933e5441f493e3742a1c9e85c). |
| Adaptive Hall induction prerequisite | Staged `288132a` adds the fixed-topology Hall spatial operator on compatible Whitney and Raviart–Thomas forms. The bounded prescribed-density midpoint step adds an exact curl update with a fresh residual, divergence and energy check. `d885348` adds prescribed ion velocity and `f87aaa5` adds the weak ion edge current rate and its paired work. | Independent quadrature, uniform and refined Hall response, temporal order and resource measurements remain open. The fixed-periodic persistent model uses this operator for live ions. [Operator and midpoint step](ADAPTIVE_YEE_HALL_INDUCTION.md). |
| Adaptive orbit electric gather | Staged `9a77453` integrates Whitney fields over the same leaf and seam pieces used by current deposition. It checks exact electric work against the edge-path contraction and defines stationary and shared-face behavior. `26c7f3d` reuses each set of lifted edge values within this check. | Independent affine-field, signed winding and deposition comparisons, hosted regressions and resource measurements remain open. [Path gather](ADAPTIVE_MAXWELL_SOURCED.md#deposit-prescribed-particle-paths). |
| Prescribed adaptive ion orbit | An exact shared Whitney and Raviart–Thomas path gather feeds the canonical Boris update. The periodic orbit returns its stored endpoint and signed winding, checks both original midpoint residuals and accounts for the exact kinetic change using deposited electric work and signed residual work. | Uniform-field and refinement oracles, wrapped-store and rollback controls, compiler and resource checks remain open. The orbit is a prerequisite for a coupled adaptive hybrid step. [Orbit and acceptance](ADAPTIVE_MAXWELL_SOURCED.md#prescribed-periodic-ion-orbit). |
| One-step adaptive hybrid | Staged `c80827c` couples live nonrelativistic ions and ideal Hall induction on a fixed periodic topology with prescribed positive density. Accepted paths pass exact charge continuity, original field and orbit residuals, and the signed coupled work identity. | Original-row oracles, uniform and refined convergence, hosted runtime and resource verification remain open. The persistent model reuses the same step for evolution and replay. [Coupled scope](ADAPTIVE_YEE_HYBRID_STEP.md). |
| Annular scalar and restore defects | The annular pressure stages reused the scalar step name for a metric tuple, and the checkpoint reader reused the name of the key function for a tuple. The first caused the preflight's `Rational{BigInt}(Tuple)` error. The compiler also identified the checkpoint call. | `543b0bb` keeps the duration scalar through SAT. `009d49e` repairs the checkpoint key comparison and narrows validated annulus and gyrokinetic source paths. The annulus and static and dynamic composite electrostatic tests then passed on both Julia versions. [Repaired-tree preflight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064369375). |
| Compiler repair scope | The repaired tree `ab0b9ae` reduced package-located reports from 93 to 2 on Julia 1.12.7 and from 91 to 2 on 1.13.4. Whole-package reports fell from 294 to 128 and from 262 to 104. Both totals exceeded 86. [Prior compiler results](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47062219730) · [Repaired-tree results](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064369375). | The next tree added fixes at the reported clock, adaptive Maxwell, wall, restart, implicit Yee, slab, Raycon and TPS call sites. The focused longitudinal and implicit Yee runs each passed on both Julia versions. [Longitudinal CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064370320) · [Compiler retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47069911850) · [Implicit Yee CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47069922327). |
| Remaining compiler findings | On candidate `563cb4d`, Julia 1.12.7 reported 97 findings and 1.13.4 reported 83. Each reported one package-located `length(::Nothing)` call in thermal inflow replay. Both jobs had zero runtime errors. [Julia 1.12 report](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47069911850/job/144126374292) · [Julia 1.13 report](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47069911850/job/144126374801). | The next tree narrows the thermal replay rows, capture ledger, adaptive charge and regrid inventories, antenna receipt, elastic bath, annulus loading and TPS rows. The slab solvers again call CG directly with their original settings. Existing limits remain in force. [Exact-tree compiler retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47073100929) · [Formatter preparation](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47073106127). |
| Full qualification found dielectric dispatch ambiguities | The Julia 1.12.7 job at `7907d976` passed JET with 83 total and zero package-located reports. Aqua found four overlaps between diagonal and full-tensor tuple methods at dimension zero. [Full CI job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47169707775/job/144479378896). | The tensor-only overloads now admit the canonical two- and three-axis tensor shapes. The focused source-representation workflow also runs the existing Aqua checks. The repaired focused jobs passed on Julia 1.12.7 and 1.13.4, with 84 and 75 JET reports, zero package-located reports and all nine Aqua checks on each. Full qualification continues. [Repaired focus](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47172848448) · [Full qualification](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47174016021). |
| Eight-rank MPI smoke timeout | The first full run at `1b71d9e5` hit its 40-minute limit after all eight ranks passed ion collections. The earlier `7907d976` job passed the same subsequent evolving-pressure suite. [Timed-out job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47174016021/job/144494811986) · [Passing comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47169707775/job/144479378182). | The staged workflow isolates dependency preparation, core and evolving-pressure regressions, limits numerical threads per rank, and streams both test logs. The first complete attempt passed 33 of 34 jobs, and a rerun targets only the timed-out job. Under the revised workflow, both eight-rank smoke steps passed in 32m49s and 5m12s. FFT and whole-release acceptance remain open. [Revised eight-rank job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47185224959/job/144535208641). |
| Variable-interval source preflight | At `b1184cd5`, Julia 1.13.4 passed 285/286 checks, including nine Aqua checks. JET reported two possible mixed-precision calls at the collisional interval replay and 81 total findings. Julia 1.12.7 flagged the same calls and 91 findings against the existing cap of 86. [Julia 1.13 job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47191109407/job/144556584695) · [Julia 1.12 job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47191109407/job/144556585060). | The replay binds one supported clock precision and validates its rollback receipt. Heat and residence constructors admit their exact internal storage types. The same compiler checks are required on the repaired candidate. |
| Julia 1.12 dependency reports | Candidate `99fb97f` reached zero package-located findings on both runtimes. Julia 1.13.4 passed 277/277 checks with 78 total reports. Julia 1.12.7 reported 88 overall against the cap of 86 and passed the other 276 checks. Candidate `6f915636` retained those totals. Candidate `041e0c52` reduced the Julia 1.12.7 total to 87. Both runtimes still had zero package-located reports. [First retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47073100929) · [Second retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47076257385) · [Third retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47077847196). | Candidate `dcbb899` extends the exact binary scale to the dyadic dot, uses dense TPS exterior streaming blocks, and binds stored slab pair receipts and implicit relativistic diagnostics to their validated layouts. Full CI remains pending. [Compiler run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47079611385) · [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47079616668). |
| Julia 1.12 compiler follow-up | The `dcbb899` run again passed on Julia 1.13.4 and reported 87 overall on 1.12.7. Both jobs reported zero findings in package code. The dyadic dot and relativistic diagnostic reports disappeared. The 1.12 report now includes the AMR rescaling and validated phase construction paths. [Julia 1.12](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47079611385/job/144159784630). | Candidate `f6cedd53` binds slab and annular state at their constructors, keeps native AMR rounding by precision, and narrows the source and diagnostic calculations. [Compiler retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47082006612) · [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47082011955). |
| Residual and stored receipt types | For `f6cedd53`, each compiler job reported a package-located assertion in the shared implicit Yee metric setter. Julia 1.12.7 reported 88 findings overall and Julia 1.13.4 reported 79. Both jobs completed the physics regressions with zero runtime errors. [Compiler logs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47082006612). | `c498eb3` validates the metrics layout before unpacking, requires an opening receipt for adaptive electrode contact, and binds the checked composite charge vector in restart replay. `f201853` gives the sheared state constructor the same concrete field types as its owning constructor. [Compiler retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47084211694) · [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47084219388). |
| Focused CI passed | On `4d01e61`, both Julia versions passed all 277 focused checks. Julia 1.12.7 had 85 compiler reports and Julia 1.13.4 had 76, with zero package-located reports on either version and the existing cap of 86. [Julia 1.12.7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47084211694/job/144175808212) · [Julia 1.13.4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47084211694/job/144175810372). | `595e484` applies the formatter layout. Merge `43699bc` includes the published paper and whistler checks without changing the preflight's solver code. Full exact-revision CI remains the publication gate. |
| Full CI groups 5 and 11 | The exact release candidate `518d6d7` passes both original failing groups on Julia 1.12.7 and 1.13.4. Group 5 executes both the electron–ion drift and ionization regressions. Group 11 reports 85 and 76 findings respectively, with zero package-located reports on both. Formatting also passes. | The full run finished with 29 of 31 jobs passing. Both Group 1 jobs failed as recorded below. [Candidate run 47085566517](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47085566517). |
| Full CI Yee concrete calls | Group 1 at `518d6d7` reports four concrete compiler assertion failures on each of Julia 1.12.7 and 1.13.4. Each job records 126,789 passing assertions and zero runtime errors. The compiler traces reach a missing spare field as a drift output and a possible Boolean index at the final particle store. The ionization and electron–ion drift and whole-package compiler checks pass on both Julia versions. [Julia 1.12.7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47085566517/job/144180569415) · [Julia 1.13.4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47085566517/job/144180569529) · [Full matrix](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47085566517). | `b6a11bf` keeps a concrete output buffer for every remaining drift interval, binds the exact particle point rows and uses the validated dense particle index. The existing concrete compiler and physics checks, package-wide analysis, and formatting are running on `08de42d`. [Yee retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099246441) · [Compiler](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099251584) · [Formatter](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099256407). |
| Yee retest passed | The existing Yee regression step passes on both Julia versions at `08de42d`, including the concrete compiler calls. Julia 1.12.7 and 1.13.4 each record 107,309 passing assertions. Both package checks pass all 277 assertions and report zero package-located findings, with totals of 86 and 76. | `6bf42cf` applies the formatter's layout. The full CI matrix for `03f3d29` is running on [candidate run 47100669425](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47100669425). [Yee retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099246441) · [Compiler gate](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099251584). |
| Exact endpoint workspace | The 1.12.7 preflight at `08de42d` adds one Base diagnostic in the dimension inference of the typed `zip` collector. The package gate passes at its existing limit. [Compiler job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47099251584/job/144228345497). | Staged `a50f093` fills and alternates two exact particle endpoint inventories across successive contact groups. The compiler count, complete capture and restart behavior, and allocations still need hosted verification for this source. |
| Weighted mirror gyrocentre pairs | Staged `64d5c6c` exchanges the weighted perpendicular energies at fixed positions and parallel velocities in the planar and full-vector mirrors. It records balanced transfer, represented rounding and finite-radius field work. Schema 13 binds the weighted mirror law and its marker weights. | Hosted Float32 and Float64 checks, independent conservation and field-work controls, late rollback, and raw and archive continuation remain open. [Mirror guide](SLAB_GYROKINETIC.md#mirror-guide-perpendicular-energy-exchange). |
| Mixed Hall projection tolerances | Both Julia versions reported `_from_exact(::Type{T}, ::T)` at `src/fields/mixed_hall_projection.jl:441`. The nested validator captured the enclosing `r` and `a`, so later work and state validation overwrote the exact solver pair. The adaptive electrostatic checks passed on the same tree. [Open Hall failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064369586) · [Adaptive CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47064369356). | `a7271b7` gives each validation call independent scalars before forming its exact pair. Both Hall jobs passed on the corrected tree. Full qualification remains open. [Hall retest](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47067256422). |
| Yee peak-memory units | `benchmark/yee_peak_memory.jl` applied a Linux factor of 1,024 to `Sys.maxrss()`. Julia documents bytes on [1.12.7](https://github.com/JuliaLang/julia/blob/v1.12.7/base/sysinfo.jl#L371-L379) and [1.13.4](https://github.com/JuliaLang/julia/blob/v1.13.4/base/sysinfo.jl#L407-L415). | Corrected in `d4939e1`. Linux readings from the old implementation were overstated by that factor. Peak differences from separate processes remain observational. |
| Exact Yee path cost | `src/coupling/shapes.jl` previously evaluated three clipped fourth powers even off the support. On the right tail their exact combination simplifies to `t²/2 + a²/12`. `src/coupling/yee_transverse.jl` computed the path even when both transverse source factors were exactly zero. | Consolidated the exact primitive and skip the zero terms in `d4939e1`. Compare warmed allocation traffic for the same EM profiles on both Julia versions, with preserved independent path/current, seam and rollback controls. Timings and peak evidence are separate observations. |
| Electromagnetic slab ring work | Zero-radius phases all return the same represented centre and exact TSC row. Charge density and Ampère skin coefficients factor by species before marker weights. | `47f769d` evaluates the zero-radius row once and hoists species ratios outside the marker loops in deposition and the Ampère matrix action. Exact weights and gradients retain their prior algebra. Runtime and resource measurements remain open. [Electromagnetic slab](SLAB_GYROKINETIC.md#electromagnetic-slab-with-kinetic-electrons) |
| Isothermal pencil preflight | VERIFIED at `8593430:ext/pencil_mixed_hall_step.jl` lines 71–83 and 111–113. The isothermal branch reached the common scratch inventory with an unassigned conduction local. | `a18c6e0` initializes the optional work before either closure branch. The aligned extension keeps the existing isothermal scratch inventory. Actual-rank execution remains open. [Field stages](DISTRIBUTED_MIXED_HALL_OPERATORS.md) |
| Implicit Hall wave | The reduced shock CN controls do not exercise an independently assembled nonuniform coupled ion/field mode. `test/test_implicit_hybrid.jl` now compares the published samples to the exact two-component midpoint amplification on a closed helical subspace. | Both Julia 1.12.7 and 1.13.4 passed all 6,083 focused checks at `f3f7d6e`, including all 48 new amplification checks. [Focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46813507641). |
| Checkpoint fields by name | `src/io/checkpoint.jl` accepts named fields in any order but dispatches restore by identical key sequence. Legacy collection and Yee raw restores can update particles before reaching that method. Other callers can reject admitted field orders while staging. | The shared repair in `7b54d3b` matches admitted names and keeps exact-inventory copies for strict controller stages. Legacy collection and Yee tests exercise reordered raw state. Strict schema 4 still rejects reordered keys. Runtime and compiler revalidation are pending. |
| Controller verification receipts | `_ec_validate_phase` replayed the trial but trusted its saved cost receipt, allowing coordinated decreases across the four matching force-counter totals. | `fe45793` compares the saved receipt with the replay meter delta. A consistent edit of all four totals is the regression witness. |
| Planar seeded field | Coupled initialization recovered only the mean after the charge solve cleared all zero-effective-wavenumber entries. An even grid also has a longitudinal Nyquist null. | `ffb350d` preserves exact parity means in the planar coupled initializer. Independent even/odd vacuum tests check Ex at initialization and after a step. |
| Large Float64 field energy | A conservative UInt128 term count diverted every 128³ three-component field to elementwise exact-rational allocation. | `7aa879a` tracks an additional limb lazily and reduces the same exact weighted sum. Its regression crosses a real bin overflow. Performance measurements remain pending. |
| Sparse exact field energy | The exact reducer multiplied by four and added a big integer for each exponent position. A Float64 zero also extended the measured exponent span down to the subnormal bin. | Zero values are skipped in the Float64 census and both formats reduce occupied bins with exact combined shifts. Existing independent exponent and carry controls are in full CI. Resource measurements are pending. |
| Exact ion moment reuse | The mixed, sheared and annular models converted the same velocity components at every stencil node. Exact deposition also reconverted each axis weight for every multidimensional product. | The shared traversal converts stored axis weights and velocities once per marker. Mixed Hall reuses the two canonical SBP volumes and groups its grid-charge sum before applying the weights. Stencil indices, signed terms and final rounding are preserved by exact arithmetic. Runtime and cost measurements remain open. |
| Adaptive Q1 stiffness storage | In the Cartesian hierarchy, every leaf at one level has the same represented box widths. The solver stored a separate exact stiffness matrix for every leaf and checked all those matrix containers for aliasing. | Each occupied level now owns one exact stencil. Leaf indices select the matrix during the existing original-charge apply and diagonal assembly. Validation still reconstructs the coefficients, indices and electrode reaction independently. Exact restart and resource measurements remain open. |
| Open Hall particle inventory | The shared exact inventory converted velocities in the momentum scan and again in a separate kinetic-energy scan. | One scan accumulates weight, weighted velocity and weighted squared speed. Applying each species' mass and charge once gives the same exact totals used by serial and distributed exit checks. Runtime and resource measurements remain open. |
| Exact CIC index admission | The mixed and annular coordinate guards formed BigInt rationals per particle and axis to compare the represented coordinate against two integer limits. | Both guards use Base's exact mixed Float32/Float64 and Int comparisons. The upper bound keeps its two indices of headroom even when the integer limit rounds upward in the floating format. Runtime and cost remain open. [Julia 1.12.7 comparison](https://github.com/JuliaLang/julia/blob/v1.12.7/base/float.jl#L590-L635) · [Julia 1.13.4 comparison](https://github.com/JuliaLang/julia/blob/v1.13.4/base/float.jl#L588-L633) |
| TPS initial-value reference identity | The initial-value verifier hashed the NPZ and JSON references, then reopened their paths for decoding. | The verifier decodes the same bytes it checked. The comparison remains tied to its pinned reference if an independent worktree updates a file during the run. Archive regeneration remains pending. |
| Flux limiting | Serial periodic pressure stages now use the actual pressure/density quotient, joint odd/Nyquist constitutive cap, actual prepared-flux cap, projected entropy and policy-4 persistence. | `66841d9` integrates constant and Spitzer conduction. Both Julia releases passed 1,893 checks in the [focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46814377199). Broader science and resource gates remain open. |
| Field-aligned flux limiting | The stage computes a full three-component tensor flux from its actual B and counts unresolved spatial components in the same cap as retained and Nyquist channels. | A constant-coefficient anisotropic candidate preserves isotropic specialization and adds policy-5 restore. Controls cover the full tensor, equal-coefficient limit, actual stage and restart. [Domain](FLUX_LIMITED_ELECTRON_CONDUCTION.md). |
| Homogeneous electron drift and recoil | The present massless hybrid derives electron flow and has no independent recoil mass. A finite homogeneous electron reservoir supplies that degree of freedom for this source. | The source stages symmetric decay, heats the reservoir and reports represented defects. Integer fixed-point coefficients retain small transfers and surviving tails independently of MPFR. Mass, momentum and kinetic energy share one exact marker scan, and unchanged populations reuse those totals. Allocation and elapsed time remain unmeasured. [Equation and pending scope](ELECTRON_ION_DRIFT_EXCHANGE.md). |
| Hall projection range | With masked thickness-5 x data `(0, δ, 0, 0, 0)` and `δ = nextfloat(0.0)`, the central `−δ/2` row rounds to zero under nearest rounding. The weighted full row sum is therefore `δ/2` despite the exact SBP dependence. | `67711d6` solves on an independent structural row basis and still checks all physical constraints, work and energy. Both Julia runtimes passed 132 checks, including 16 new mixed-row controls. [Open Hall run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46814695759). |
| Whistler intermittent allocation | Latest-Julia [initial collision-campaign job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46735756397/job/142959034172) recorded 736 bytes against the 512-byte extra-allocation gate. A rerun passed and the original log did not identify the failing profile. | `4bdb36a` logs the precise sample only when it exceeds the original gate. The allocator cause remains unverified. |
| CUDA caller policy | The constructor called `CUDA.allowscalar(false)` even before validating loaded device arrays. [GPUArraysCore](https://github.com/JuliaGPU/GPUArrays.jl/blob/master/lib/GPUArraysCore/src/GPUArraysCore.jl) writes the caller task and default for future tasks for this Boolean method. | `9ad6b98` removes the setting change. A scoped NVIDIA control and the existing scalar-disabled lifecycle tests cover the next device check. The GitHub runner inventory has zero self-hosted runners. |
| Distributed restart resources | `ext/pencil_hybrid_checkpoint.jl` prepared each decoded rank object, deep-copied the entire payload, then validated and prepared it again. Both passes copied all particle leaves. | `8c9f96d` retains the first validated prepared result. Actual-pencil tests cover a single-rank checksum failure, intact public state, and successful later restore with the same collective. MPI execution and measured resource improvements are pending. |
| Material wall slice | Passive normal restitution is integrated in the charged longitudinal Yee event solver, including contracted departure bounds, represented contact heat and momentum, and schema-2 state. | `5b814b7` adds real two-interval charged coupling and passive heat/rollback/restart controls. Elastic schema 1 is retained. Multidimensional and repeated-contact acceptance remains open. |
| Thin/unequal pencil ownership | Retain real pencil decomposition and use an independently computed Fourier field with a charged marker crossing the periodic corner. | `4ac6fa0` checks one- and two-cell owners, density, self-force and migration. `4792b21` runs actual-pencil model lifecycles on 2, 4 and 8 ranks on minimum/latest Julia. Execution is pending. |
| Accounted transport antenna | An owned spatial profile and optional signed envelope change B after its coupled pressure and transport map. The final canonical Ohm/predictor refresh uses the driven field and separate carried ion force. | Source review traced direction rejection/rollback, actual magnetic work and complete timed/constant transport snapshots. The finite serial reservoir exchanges signed magnetic work, admits recharge, and records pre-source fields and midpoint phase in schemas 5/6. Runtime acceptance and additional receivers remain open. [Antenna source](ANTENNA_HYBRID.md). |
| Time-dependent antenna | A piecewise-linear gain over a fixed spatial curl has an exact signed source impulse across each represented interval. | The production step integrates a detached pulse over any knot crossings, uses the shared magnetic source owner, and carries the last interval in schema 2. The fixed driver retains schema 1. Source-reviewed. [Envelope and work](ANTENNA_HYBRID.md). |
| Electrostatic restart on more ranks | The changed-layout manifest validated saved filenames against the source rank count but digest count against the destination rank count. A manifest with two saved files and digests necessarily failed before restore on four ranks. | The shared manifest now validates both counts against the source. The existing half-to-full communicator case must pass the actual MPI gate. |
| Vacuum Maxwell restart on different ranks | Schema 1 stores logical bounds and memory permutation in each verified rank file. | The opt-in reader exchanges compact source bounds and prepares the six fields with the same physical intersection copier as electrostatic restart. Actual-rank exact restoration, checksum rollback and continuation are registered. [Policy and filesystem cost](DISTRIBUTED_MAXWELL_CHECKPOINT.md). |
| Evolving Hall pressure on actual pencils | Each distributed RK stage evaluates Ohm and electron compression using the same pressure and magnetic state. Strict pressure gates precede the next collective transform. | The pressure stays rank-owned. Exact scalar compression, rate and stored-energy observations commit with the physical step and schema-2 repartitionable restart. Actual-rank runtime remains open. [Distributed pressure](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#evolving-adiabatic-pressure). |
| Constant isotropic conduction on actual pencils | The actual stage quotient uses one globally centered and scaled physical pencil. The native full-Nyquist Laplacian is projected to zero global mean before its heat rate is combined with the canonical pressure source. | Source review traced collective ordering, the midpoint-density diffusion guard, exact accepted heat receipts and schema-3 matching/repartitioned restart. MPI run, wave/decay accuracy, rollback and throughput remain open. [Pencil conduction](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#constant-isotropic-conduction). |
| Resident CUDA electrostatics | Device CIC or TSC deposits all signed mobile charge, cuFFT solves the projected Poisson equation, and two native half-kicks surround the drift and its refreshed field. Raw charge retains the projected DC and Nyquist modes for diagnostics. | Source review traced stream/context restoration before typed publication, device work ownership and changed-count restart. Device lowering, actual numerical equivalence, rollback and performance remain open. [CUDA electrostatics](CUDA_ELECTROSTATIC.md). |
| Relativistic actual-pencil EMPIC | The native fields drive canonical relativistic priming and kicks while the corrected midpoint current uses physical velocity. Subluminal representation is checked again after each private kick. | Source review traced collective admission, global radical-energy and momentum reductions, and schema-2 matching and changed-layout restart. Runtime, near-light-speed rollback, scaling and relativistic collisions remain open. [Pencil EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md). |
| Charged electromagnetic restart on different ranks | The schema-1 manifest already identifies the original charged pencil boxes. | The new opt-in restore stages all eleven carried fields, both charge endpoints, complete markers and clock, then checks physical charge on the destination communicator. The registered rank test includes checked rank-phase and neutrality rejection. [Policy and verification](DISTRIBUTED_EMPIC_CHECKPOINT.md). |
| Isothermal hybrid restart on different ranks | The existing hybrid restart owns all eighteen arrays and enforces typed phase, exact cached physics and strict density admission. | The opt-in path stages the full original carried hybrid state across new pencil ownership. It also shares the particle-copy path with ES and EM, appending borrowed selected rows into private storage without making an intermediate particle copy. [Policy and verification](DISTRIBUTED_HYBRID_CHECKPOINT.md). |
| Conductive absorption by face | The serial staggered scalar layer has an exact global damping receipt. In a corner, the sum of the local rate fractions equals one, so the represented per-sample decrease can be attributed once across both damped halves. | The opt-in face ledger checks its sum against the preexisting global receipt and persists in schema 2. The actual pulse-return comparison and corner/rollback/restart controls are registered. [Current scope](YEE_CONDUCTIVE_LAYER.md). |
| Implicit hybrid timestep advice | A ready stepper has simultaneous stored owners and fields. The positive ion charge-to-mass ratios, cell dimensions, odd Fourier symbols and moments yield particle-transport, gyro, electron-flow and frozen Hall/pressure scales. | The new overload supplies phase-resolution advice while the nonlinear step retains its independent acceptance checks. [Scope and limits](IMPLICIT_HYBRID.md#timestep-advice). Runtime and kinetic refinement remain open. |
| Empty electrostatic ionization | Rate conversion ran before establishing whether any electron could sample the rate. A box of unit volume with zero particles, two neutrals and a maximum finite cross section was rejected on conversion of an unused rate. | Empty and other inactive cases skip rate conversion. A compact empty-population control checks phase progress, zero births, intact inventory and unchanged RNG. |
| Ionization cooling receipt cost | The composed solver calculated exact energy and momentum for every electron before sampling and again after a hit. Unchanged electrons cancel out and cold newborns contribute zero before phase priming. | The canonical cooling loop now records the exact difference per selected primary. A sparse unequal-weight control checks the represented receipt. The `ionization-resources` workflow compares complete steps at the pre-change revision and candidate with identical fixtures, precision and Julia runner. |
| Ionization checkpoint birth phase | Saved last-birth velocities were checked only against sums derived from those same rows. A changed transverse velocity paired with matching edits to the last and total receipts still satisfied that validation. | Restore replays the canonical cold half-step with the carried electric field and interval on private vectors, then checks all stored velocities and the original receipts before publication. The focused raw restore test includes the coordinated edit and checks rollback. |
| Adaptive electrostatic chronology | A shifted interval could satisfy the saved duration and ending clock while disagreeing with the fixed sequence of rounded time additions. | The checkpoint owner now verifies current and retained epoch origins and the last interval against the fixed clock. It batches additions inside each Float32/64 exponent band and reuses the canonical rounding at crossings. [Adaptive model guide](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md). |
| Adaptive electrostatic resource paths | Each KDK step deposited the same new charge three times. The final kick changes velocity, and exact charge uses positions, weights and species charge. Restore rebuilt the hierarchy/operator from the same record twice, even though the first candidate copied all current payload storage. | KDK and regrid reuse the transaction-local deposition with a fresh original-operator residual. Restore checks the incoming alias graph, reconstructs each required payload once and detaches the retained history and phase. Measured resource acceptance is pending. |
| Adaptive mixed axes | Periodic seams identify only wrapped coordinates. The grounded faces make the remaining free Q1 block coercive and balance net source charge with their reaction. | The per-axis mask now governs hierarchy, adaptation, tensor cloud support, drift, wall and seam diagnostics, and raw/archive restore. The mixed source is reviewed. [Mixed boundary contract](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md). |
| Affine adaptive electrode bias | The fixed voltage has zero stiffness on every free row. Its boundary reaction and vacuum energy are retained. Work from the exact endpoint source projection also checks against the clamped cloud path. | Both kicks, exact work, diagnostics, adaptation and schema-2 restart use the biased field. Execution, range, convergence and general electrode/material laws remain open. [Electrode model](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#fixed-electrode-voltages). |
| Adaptive Q1 geometry reuse | Each dyadic level has one exact cell width per axis, so translating a leaf does not change its local stiffness. The step, ready-state check and restore prepare candidates using geometry already admitted or freshly constructed in the same operation. | The operator assembles one stencil per level and keeps independent leaf matrix containers. Duplicate in-call geometry reconstruction was removed. Runtime and resource measurements remain open. |
| Temperature-dependent field-aligned conductivity | One positive temperature factor scales the reference tensor. Enclose it together with the cap using the squared Spitzer factor on the original quotient. | The anisotropic Spitzer source uses the existing 3V/Nyquist cap, entropy and stage/advisory bounds. Policy 6 retains its reference and law. Tensor runtime and multidimensional cold fronts remain open. [Tensor conduction](FLUX_LIMITED_ELECTRON_CONDUCTION.md#field-aligned-spitzer-conductivity). |
| Positive conduction through cold fronts | Each hot-donor face flux moves equal and opposite energy through the actual pressure cells. Two SSPRK2 half maps around each Hall RK4 subcycle admit mixed cold and warm pressure under the frozen-density convexity bound. | Source review traced the heat cap, positivity, storage defects, cold transitions, rollback and policy-7 restart. Runtime, independent entropy and convergence checks, and complete-call cost remain open. [Face conduction](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md). |
| Homogeneous electron–ion drift mass binding | `rg -n '\bion_mass\b' src` at `de017cc` finds one read inside the active pair loop and no definition. The owning moment record already holds the exact weighted ion mass. | The source passes `ion_moments[i].mass` into the pair solve. The registered drift-exchange suite still needs execution on this revision. |
| Advected finite-mass electrons | Cold donor, barotropic and adiabatic electron fluxes share the longitudinal Ampère impulse. Adiabatic Euler transport evolves independent internal energy from the same conservative flux family. Optional mobile ions add exact Whitney cloud current before storage. | Source review traced periodic material-energy flux cancellation, the admissible Euler row and represented storage, exact ion continuity, joint Gauss, the work ledger and schema-4 adiabatic restart. Runtime, wave, heat-source and resource qualification remain open. [Electron fluid](YEE_COLD_ELECTRON_FLUID.md). |
| Native pencil TSC | The ES and EM routes use the same canonical 27-term tensor stencil for gathered fields and original-factor moments. Each wrapped node has its own pencil owner. Remote requests deduplicate nodes while moment deposition retains repeated stencil terms. | Source review traced matching and repartitioned ES schema 2 and EM schema 3, both EM movers, and collective rejection by the CIC-only local Coulomb wrappers. Native hybrid adds the same TSC gather and charge-weighted four-channel deposit with one exact MPI exchange. Schema 6 binds TSC and the participating thermal, Ohmic or antenna policy. Actual MPI seam, continuity, restart and resource evidence remains open. [Pencil ES](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md) · [Pencil EM](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) · [Pencil hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md). |
| Bounded Yee capture in the drift | The exact earliest wall quotient splits the linear drift. The field advances with all live current components during each interval. An isolated longitudinal impulse transfers the arriving cloud to the plate before survivor completion. | Source review traced event time, two live work brackets, passive wall accounting and schema 5. Runtime, tied or multiple captures, continuous-force contact and backend physics remain open. [Capture](YEE_TERMINAL_CAPTURE.md#earliest-capture-during-the-drift). |
| Resident CUDA periodic Yee EM | The resident drift and charge deposit use the same wrapped CIC fractions. Face impulse follows the signed path and transverse impulses integrate the nodal hats over its time intervals. Both staggered Maxwell polarizations advance between Boris half-kicks. | Source review traced Yee signs, discrete Gauss bootstrap with the even Nyquist mode, synchronized rotating buffers and shape-specific checkpoint with a replay of the actual field rows. NVIDIA compiler, numerical, restart and resource gates remain open. [CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md). |
| Evolving gyrotropic electrons | The projected pressure moment evolves perpendicular and parallel pressure with the actual stage magnetic direction and electron strain. The same represented tensor supplies the Hall pressure force. | Both pressures participate in rollback and restart. The current, tensor strain and RK work defects are distinct. Runtime, convergence, finite-mass inertia and broader tensor laws remain open. [Evolving gyrotropic electrons](EVOLVING_GYROTROPIC_ELECTRONS.md). |
| Spatial electron–ion cell drag | The cellwise source applies the same closed pair impulse and heat to actual local weighted markers and finite electron mass. Independent cells share precomputed transfer factors. | The spatial fields, particle velocities and source ledgers publish together. Exact source clocks and budgets persist across raw/archive restore. Runtime, field-coupled inertia and electron transport remain open. [Spatial drag](ELECTRON_ION_CELL_DRAG.md). |
| Evolving open Hall electron pressure | Stored scalar pressure evolves in the same projected RK stages as B. The SBP endpoint flux uses the represented electron velocity and the applicable inlet pressure. | Stage Ohm, pressure work, face enthalpy, controller and schema-2 restart are source reviewed. Pressure transport refinement, physical boundary qualification and broader closures remain open. [Evolving pressure](OPEN_HALL_EVOLVING_PRESSURE.md). |
| Insulated open Hall conduction | Each edge moves equal and opposite internal energy through the actual SBP volumes. A directional conductivity tuple scales each axis consistently with the controller’s row bound and schema 6. Exact edge entropy and the rounded rate increment stay separate. | The coupled RK4 and controller retain positivity, a diffusion step bound and separate enthalpy. Schema 3 checks the conductive configuration and history. Mixed-grid refinement and exact-head runtime remain open. [Open conduction](OPEN_HALL_EVOLVING_PRESSURE.md#insulated-conductive-heat-flux). |
| Open Hall Robin electron heat | Each actual stage exchanges signed heat at its SBP face with a fixed-temperature bath. Inward and outward work, joint entropy and represented rate defect use the same local stage pressure and density. | The accepted fine-stage receipt enters total energy balance separately from enthalpy. Schema 4 validates the policy and restores both face histories. Physical relaxation, rejection, restart and runtime remain open. [Robin heat](OPEN_HALL_THERMAL_BATH.md). |
| Global-cell Coulomb stream | A stock rank RNG follows whichever rank owns a cell and the order in which it visits records. The opt-in mode orders by stable particle ID and keys draws to the physical cell and source phase. | Actual-pencil ES/EM restore reuses the bare field remappers, retains the source epoch and checks global charge and particle moments before publication. MPI runtime, statistics and device sources remain open. [Global stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md). |
| Reduced drag coupled to relativistic EMPIC | Apply drag after each actual Lorentz kick before current-generating drift. Velocity-centre intervals retain the previous accepted fast or species phase. The gathered loop reuses invariant radiation scales per kick. | Local commits `7e19a73`, `3d4ac5f`, `00e0c84` and `743781c` cover fixed and variable staggered macro intervals and ordinary or persistent schedules in schemas 1–5. Independent current, mixed-cadence order, restart and resource qualification remain open. [Radiation timing](RADIATING_EMPIC.md#time-levels-and-current-for-staggered-policies). |
| Native pencil gyrotropic electron pressure | Both pressures evolve with Hall RK4 using native derivatives of the represented tensor and stage electron strain. | Local commit `7856e03` retains both pressure arrays, tensor force, thermal history and matching or changed-layout restart. New actual-rank manufactured evolution, rollback, restart and cost remain open. [Native pencil CGL](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#evolving-gyrotropic-electrons). |
| Conservative gyrocentre pairs | The constant-guide pair law conserves parallel momentum and energy before rounding. With a static mirror, the mechanical momentum vectors and configuration-dependent parallel phase factors stay fixed, while both markers exchange perpendicular energy using their own local B. | Local commits `054b799` and `48033d7` retain exact represented rounding, field work and RNG state in schemas 9 and 10. Independent same-cell distributions, signed field work, restart and resources remain open. [Pair relaxation](SLAB_GYROKINETIC.md#optional-conservative-gyrocentre-pair-relaxation). |
| Periodic tensor implicit Yee | Exact tensor-orbit current and paired gathers enter the shared Newton solve. The 3D integration handles the degree-nine cloud products and keeps a signed-rule bound on the represented continuity defect. | Local commits `95756f0` and `1031ac5` support both kinematics and both Gauss constraints in 2D3V and 3D3V, with schemas 4 and 5. Independent oblique references, multiple wraps, physical work, restart and resources remain open. [3D model](IMPLICIT_YEE_EM.md#three-dimensional-periodic-geometry). |
| Adaptive kinetic PEC inflow | Area-weighted demand accrues per inner interval. Births that reach PEC during that interval contribute the exact live Whitney current and matching signed wall transfers under one ID. | Local commits `ecf8564` and `3fa24db` retain draws, counts and recent first-flight captures through regrid and schemas 11/12, with earlier open formats readable. `dd3291f` reuses validated launch energy in grouped diagnostics. Statistics, first-flight reference cases, rollback, restart and cost remain open. [Adaptive inflow](ADAPTIVE_YEE_EMPIC.md#kinetic-thermal-inflow). |
| Adaptive fixed Neumann displacement | The outward displacement contributes an exact Q1 boundary load on the same master rows as volume deposition. The gauge requires volume charge to match the boundary integral. | Local commit `9c4e474` combines the signed face loads with dielectric and fixed-potential boundaries, validates regrids and retains the fixed profile in schema 6. Independent physical and executable qualification remain open. [Prescribed flux](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#prescribed-outward-displacement). |
| Cartesian annulus contact | Exact quartic signs give the physical wall residual without squaring ambiguity. Sturm isolation records the first outward contact before possible re-entry and returns outward-safe time bounds. | Local commits `d372e89` and `c6f5942` add exact first-contact and stationary specular reflection queries for circular and elongated annuli. The reflection verifies strict inward orientation and reports opposite impulses and represented kinetic rounding. The coupled annulus also advances stationary specular ion walls. Independent analytic qualification and cost remain open. [Contact query](TOROIDAL_ANNULUS_HYBRID.md#cartesian-outward-contact-queries). |
| Error-matched effectiveness campaigns | Frozen observations use the raw independent uncertainty bounds and fixed resource budgets. Trials report phase times, memory, any applicable communication, and failures. | Local commits `d384a9c` and `e1e9c49` add the scorer and cold CPU wave producer on a common physical grid. Measurement execution, independent cross-code workloads and MPI/device scaling remain open. [Campaign guide](../validation/ERROR_MATCHED_CAMPAIGN.md). |
| Charged transverse conductivity | Damping only transverse E/B leaves the closed 1D continuity and plate equations unchanged. Work is evaluated across the actual charged map before the final damping half. | Graded attenuation, exact per-face loss and matching active restart are source reviewed. Reflection, runtime and open particle coupling remain open. [Charged layer](YEE_TRANSVERSE_CONDUCTIVE_PIC.md). |
| Full winding in compatible implicit Yee | A full period has nodal basis integral `dx` and edge integral 1. Both are exact on the admitted tiling and apply to each signed full winding before the original short remainder. | The original continuity, work and residual gates still cover the expanded path. Schema 2 restores valid schema 1 and uses the expanded rule on later steps. Runtime and broader geometry remain open. [Implicit Yee](IMPLICIT_YEE_EM.md). |
| Compatible adaptive Yee fields | The 3D hierarchy supplies oriented leaf faces, split coarse/fine edge lines and periodic seam pairs. Leaf Hodge weights and shared face traces give reciprocal curl operators and exact admissible constant-field checks. | Topology, conservative restriction, vacuum evolution, both Gauss diagnostics and fixed-topology restart are source reviewed. Convergence, remeshing and local time remain open. [Adaptive vacuum](ADAPTIVE_MAXWELL_VACUUM.md). |
| Toroidal annulus rotating load | Rigid toroidal flow in the analytic vacuum field balances the interior centrifugal force against ion and electron pressure gradients. The quiet tensor quadrature represents the local Maxwellian through fifth order in each velocity coordinate before storage. | The original mapped cell volumes and represented major coordinate supply marker weights, Cartesian velocity and the associated nodal pressure seed. Coupled runtime and boundary-qualified equilibria remain open. [Rotating load](TOROIDAL_ANNULUS_HYBRID.md#finite-temperature-rotating-load). |
| Toroidal annulus imported magnetic seed | Interpolate the poloidal flux and toroidal profile at the actual annular nodes. Form the stored poloidal flux from the left-handed SBP/Fourier curl and the toroidal component from the nodal metric. | Initialization checks the represented divergence and freezes the actual radial traces. Manufactured field, divergence convergence, contact and restart execution remain open. [Imported seed](TOROIDAL_ANNULUS_HYBRID.md#imported-axisymmetric-magnetic-seed). |
| Static planar gyrokinetic mirror | The tilted Cartesian field has zero divergence and `b ⋅ curl(b)=0`, so the guiding-centre Jacobian uses the actual field magnitude. | The same cached stage ring drives deposition and gathering, including its centre derivative. The characteristics, local magnetic-moment energy and schema-3 restart are source reviewed. Independent bounce, FLR and runtime qualification remain open. [Mirror geometry](SLAB_GYROKINETIC.md#static-planar-mirror-geometry). |
| Local gyrokinetic polarization | Paired periodic differences use the local perpendicular tensor and its exact transpose. The unchanged adiabatic projector and zonal stiffness leave only the constant null mode. | The stage solve, original residual, diagnostic quadratic and schema-4 field recheck share the same rows. Runtime, convergence and resources remain open. [Local polarization](SLAB_GYROKINETIC.md#local-perpendicular-polarization). |
| Pitch diffusion in the planar gyrokinetic mirror | Each fixed-position collision uses the original local magnetic magnitude. The new magnetic moments drive depositor rings and the mirror force at all four stages. | Exact local kinetic rounding, represented field work and the advanced stream are staged together. Schema 5 restores either field policy. Coupled weak order, restart execution and resource checks remain open. [Pitch scattering](SLAB_GYROKINETIC.md#optional-local-lorentz-pitch-diffusion). |
| Kinetic electrons in slab gyrokinetics | Both signs drive each common electrostatic stage and move with their own gyrocentre charge and mass. Exact background-free inventory neutrality and positive vacuum permittivity retain parallel modes. | Source review traced both vacuum operators, signed characteristics, physical energy, atomic admission and schema-6 restart. Runtime, kinetic dispersion and general geometry remain open. [Kinetic electrons](SLAB_GYROKINETIC.md#kinetic-electrons-with-finite-vacuum-permittivity) |
| Reduced electromagnetic gyrokinetic slab | Shared exact ring values and derivatives drive charge, projected parallel current, the positive Ampère skin term and the canonical mover. | Source-reviewed `af3a1e8` advances the four RK rates and endpoint with signed kinetic species and a constant guide. Schema 8 replays the original kinetic current from the fields and canonical phase. Oblique Alfvén and energy refinement, rollback, raw/archive continuation and resources remain open. [Electromagnetic slab](SLAB_GYROKINETIC.md#electromagnetic-slab-with-kinetic-electrons) |
| Ohmic transport in native pencil Hall PIC | The same stage current drives full resistive Faraday and positive electron Joule heating. Particles gather the separately carried ideal force. The resistive curls use the represented odd symbols. | Source review traced the paired heat and magnetic-work receipt, induction residual, diffusion limit, collective phase and schema-4 repartitioned restart. MPI decay, rollback and resource measurements remain open. [Pencil hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md). |
| Relativistic implicit Yee | Proper momentum and Maxwell fields use one coupled midpoint solve. Directed dyadic reciprocal gamma bounds define a subluminal drift and enclose physical signed kinetic change while preserving the discrete work identity. | Source review traced both transverse currents, Gauss/continuity, the energy interval, atomic admission and schema-3 restart. Runtime and compatible higher-dimensional evolution remain open. [Implicit Yee](IMPLICIT_YEE_EM.md). |
| Resident Metal electrostatic PIC | Signed nodal CIC or TSC and a paired face gather drive the particle kicks. A device-resident prefix scan constructs the projected periodic field. Each staged drift contributes signed face current, using the exact linear face-weight integral per TSC segment before Float32 storage. | Source review traced queue and publication order, charge/work receipts, cross-cell indexing and shape-bound raw/archive restart with a device replay of the saved field. The TSC mode uses schema 2 and preserves the CIC schema 1. Apple GPU execution, accuracy, rollback and measured cost remain open. [Metal electrostatics](METAL_ELECTROSTATIC.md). |
| Resident Metal isothermal hybrid | In-place radix-2 butterflies apply the odd D1 spectral derivative for the Hall fields. The device advances matched CIC or TSC moments and field gathers, Boris drift and frozen-moment RK4 substeps. | Source review traced buffer ownership, both transverse signs, candidate publication and shape-bound raw/archive field replay. Apple GPU compilation, matched waves and lifecycle, rollback and resources remain open. [Resident Metal hybrid](METAL_HYBRID.md) |
| Finite recoiling neutral bath | The elastic kernel samples the incoming Maxwellian and records changed represented marker energy and momentum at each accepted collision. Equal and opposite exchange updates the finite elastic bath before the later ionization transaction can publish it. | Source review traced the nonlinear bulk and thermal split, negative-thermal rejection, independent RNG and schema-5 restore. Statistical, restart and resource gates remain open. [Neutral sources](IONIZING_ELECTROSTATIC.md#recoiling-elastic-reservoir). |
| Open Hall field-aligned heat | Paired forward and backward entropy gradients use the actual stage temperature and magnetic field. The adjoint adds exact opposite edge powers and keeps ideal interior entropy nonnegative. | Schema 7 retains the capped Spitzer coefficients and independent face histories. Oblique convergence, runtime, cold states and distributed aligned heat remain open. [Field-aligned heat](OPEN_HALL_EVOLVING_PRESSURE.md#field-aligned-conductive-heat-flux) |
| Open Hall prescribed thermal flux | At each actual pressure stage a face applies signed power from its area and fixed heat flux. Accepted fine stages retain ideal and represented quadratures. | Source review traced the SBP-volume rate, pressure rejection, exact elapsed-time receipts and restart under schema 5 or directional-conduction schema 6 with an independent policy at each face. Runtime and resource gates remain open. [Thermal boundaries](OPEN_HALL_THERMAL_BATH.md#prescribed-heat-flux). |
| Native distributed mixed Hall field stage | Pencils keep entire SBP x lines on each rank and transpose transverse modes through the mixed plan. The raw field stage uses final represented Ohm and curl rows, and reduces work on each partitioned x face. | Source review traced ownership, Nyquist, transpose, SAT, perpendicular projection and fixed-moment RK4 publication with evolving pressure. Live particles and reservoirs, transport closures, restart, and actual ranks and devices remain open. [Mixed pencils](DISTRIBUTED_MIXED_HALL_OPERATORS.md). |
| Vertically elongated toroidal annulus | Elongation changes the Jacobian and the radial–poloidal Gram terms of the actual field and particle stages. The reciprocal frame sets pressure gradients, normal E and matching area work. | Source review traced the exact wall classification, original-root inverse rounding, tabulated seeds, RF deposition and shaped restart. The G-EQDSK magnetic reader maps standard records into the same axisymmetric seed. Geometry, coupled run and resource qualification remain open. [Annular geometry](TOROIDAL_ANNULUS_HYBRID.md). |
| MPI/CUDA electrostatic ownership | Each rank owns device-resident fields and particles on its slab. The global Gauss phase uses rank-local scans, a scalar halo and exclusive rank prefixes. Device scans compact stayers and host MPI stages only migrant records. | Source review traced device UUID binding, raw windings, direct rank migration, collective publication and checksummed restart across rank counts. Actual GPUs, rollback, live load balancing and scaling remain open. [MPI/CUDA electrostatics](CUDA_MPI_ELECTROSTATIC.md). |
| Prescribed adaptive Yee trajectories | Virtual edge chains preserve each endpoint's nodal shape. Exact Whitney path integrals across coarse/fine tiles and periodic cuts give the reciprocal electric gather and original nodal continuity. | The sourced field advance checks the original Gauss rows at initialization and the bulk Gauss change and signed modified-energy work before each publication. Nodal charge and work restart with the fields. Runtime qualification remains open. [Sourced Maxwell](ADAPTIVE_MAXWELL_SOURCED.md). |
| Adaptive Yee linear media | Positive per-leaf permittivity and inverse permeability scale the electric and magnetic Hodge blocks and reference diagonals. The scaled operators drive restricted Ampère, charge, field energy, Ohmic midpoint and timestep admission. | Source review checked the uniform wave and damping limits, the weighted quadratic bounds and field schema 2. The coupled particle solver also uses these weighted fields. Interface convergence and complete-step cost remain open. [Linear media](ADAPTIVE_MAXWELL_VACUUM.md) |
| Adaptive Yee Ohmic regions | Leaf conductivity weights the canonical electric Hodge. The midpoint impulse closes Ampère, all-node material continuity and nonnegative Joule work with the same candidate fields. | Sourced schema 3 replays the last Ohmic step. Coupled EMPIC schema 13 replays the latest particle-driven step and material remeshes. Runtime damping, interface transmission and per-leaf time stepping remain open. [Ohmic regions](ADAPTIVE_MAXWELL_SOURCED.md#ohmic-material-regions) |
| Material-aware sourced Yee regrid | Positive-volume overlap transfers the three material profiles while preserving physical interfaces. Whitney and RT transfer preserve the curl, remapped divergence and seam flux. A gradient corrects the weighted Gauss row. | `6f244de` replays pending transfers in schema 4 and keeps exact mesh work separate from source and Joule work. `1d4de7c` bounds incoming dyadic addresses before reconstructing their ancestor chain. Runtime conservation, rollback, continuation and resource measurements remain open. [Sourced regridding](ADAPTIVE_MAXWELL_SOURCED.md#remesh-a-completed-state) |
| Adaptive Yee synchronized global substeps | Each prescribed current or recomputed coupled path drives its own Maxwell interval. The candidate carries exact continuity, fixed inner clock, field and kinetic work, and per-interval wall events through one publication. | Source review traced intermediate ownership, telescoping work, rollback, and the mesh-work bridge for restart after regrid. Runtime comparison, resources and per-leaf time integration remain open. [Coupled substeps](ADAPTIVE_YEE_EMPIC.md#global-coupled-substeps). |
| Adaptive Yee magnetic gather | A leaf's oriented face fluxes determine the Raviart–Thomas reconstruction on its shared fan. Internal face cycles preserve the Whitney curl, and each tetrahedron receives its exact volume share of the leaf divergence. | Construction checks shared normals, the represented divergence map and constant-vector reproduction. Runtime remains open. [Adaptive Yee coupling](ADAPTIVE_MAXWELL_SOURCED.md#deposit-prescribed-particle-paths). |
| Self-consistent adaptive Yee PIC | The actual two-kick particle drift supplies the Whitney current for the same fixed-topology Maxwell step, including represented periodic winding. | Fields, particles, charge and work commit together. The final kick accumulates the exact kinetic change from changed stored components. Raw/archive restore recomputes nodal charge. Runtime, convergence, remeshing, subcycling and backends remain open. [Adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md). |
| Synchronized adaptive Yee regrid | New edge and face integrals come from the old Whitney and RT fields. Independent exact gates compare transferred curl, seam flux and volume-remapped magnetic divergence. | A gradient restores bulk electric Gauss on the new particle charge. Mesh work and schema-3 restart preserve the new hierarchy and previous physical phase. Runtime, local time and ranks/devices remain open. [Regridding](ADAPTIVE_YEE_EMPIC.md#synchronized-regridding). |
| Field-driven adaptive Yee marking | The exact vertex envelopes of Whitney E and speed-scaled RT B supply a field oscillation indicator. Face neighbors include periodic seams. Coarsening, buffering and balance closure share the topology budget before transfer. | Source review traced the indicator against the canonical field formulas and the shared guarded regrid transaction. Estimator accuracy, large-tree cost, CFL rejection and restart execution remain open. [Mesh selection](ADAPTIVE_YEE_EMPIC.md#select-the-hierarchy-from-the-fields). |
| Raycon heat transfer to annular electrons | Exact increments of the selected absorption history set a calibrated axisymmetric profile. Radial and poloidal CIC and stored SBP volumes preserve the assigned in-domain power. | The actual electron pressure stages consume the profile and work commits with the completed step. Schema 2 preserves the fixed profile and exact exposure. Runtime, calibration, refinement and two-way feedback remain open. [RF heating](RAYCON_ANNULUS_HEATING.md). |
| Raycon amplitude history | The amplitude driver could index or reduce an empty segment list after a one-sample ray. A failed Maslov transform at a conversion also left the prior segment's success status visible. | The initial sample and actual stop reason survive. Flattened trajectory storage and one-pass amplitude assembly replace history-wide copies. Valid-ray numerical regression and performance remain open. |
| Adaptive Yee PEC wall contacts | Exact drift groups simultaneous, repeated and endpoint contacts. The specular law has zero wall work. The restitution law uses per-face passive normal coefficients and deposits the actual flight legs. | Both policies retain wall impulse and compatible current. Restitution reports signed wall work and drift velocity rounding in schema 4. Diffuse thermal walls use keyed flux-weighted draws, publish exact charged flight and wall receipts, and replay each contact in schema 6. Absorbing contacts deposit the full live path into persistent PEC charge and retain signed impact receipts in schema 7. Source-reviewed `e571e4d` adds tangential wall flow to the same thermal path, separates wall-frame heat and mechanical energy, and binds the profile in schema 8. Runtime sampling, Galilean heat transfer, refined-mesh impact, continuation and moving PEC geometry remain open. [Tangential walls](ADAPTIVE_YEE_EMPIC.md#tangential-motion-of-thermal-material) [Absorbing contacts](ADAPTIVE_YEE_EMPIC.md#absorbing-pec-particle-contacts) [Thermal contacts](ADAPTIVE_YEE_EMPIC.md#diffuse-thermal-pec-particle-contacts) · [Restitution contacts](ADAPTIVE_YEE_EMPIC.md#passive-pec-particle-restitution). |
| Moving cold neutral stock | The strict ionization threshold and primary cooling use the neutral rest frame. The birth pair inherits the prescribed lab drift. | Actual weight depletion, primary recoil, signed bath work and phase defects are separately accounted and saved through schema 2. The stationary sampling order and schema 1 are retained. Runtime, warm neutrals and dynamic recoil remain open. [Ionizing electrostatics](IONIZING_ELECTROSTATIC.md). |
| Finite neutral velocity distribution | Exact per-stream thresholds and represented relative-speed hazards govern both the event probability and target draw. Each birth debits its own stock. | Private growth and RNG share the transaction. Signed bath and phase work and birth labels support restored stock reconstruction in schema 3. Runtime, continuous target kinetics and reverse reactions remain open. [Neutral streams](IONIZING_ELECTROSTATIC.md#finite-neutral-velocity-distribution). |
| Prescribed cold neutral elastic scattering | The canonical MCC scatters carried primaries before the ionizer reads their velocities. The elastic exchange uses a separate prescribed reservoir and RNG, including after ionizing stock is exhausted. | Source review traced unchanged endpoint charge, exact represented energy/momentum, detached diagnostics and schema-4 restart around each ionization policy. Rate/angle, threshold coupling, late rejection and runtime restart remain open. [Ionizing electrostatics](IONIZING_ELECTROSTATIC.md). |
| Variable-step Coulomb ES | A carried leapfrog velocity cannot be treated as a synchronous endpoint for symmetric scatter. Electric velocity Verlet supplies true endpoint velocities on both sides. | The opt-in source uses Coulomb half intervals around a full electric step and publishes its advanced RNG with the synchronous boundary. Scope is serial periodic ES. Weak stochastic order remains unverified. [Split and restart](COLLISIONAL_ELECTROSTATIC.md). |
| Repeated longitudinal Yee contacts | A one-cluster remainder gate rejected every later contact in the same requested step. | The opt-in cluster sequence runs canonical current deposition and longitudinal electric work per interval, carries contact uncertainty and stores a schema-3 receipt. D2/3 walls and runtime qualification remain open. [Contacts and restart](YEE_IMPACT_LONGITUDINAL.md). |

[Yee resource baseline](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46813273232) passed both Julia jobs. Median two-step Float64 allocation traffic was 555,368/551,944 bytes longitudinal, 3,307,896/3,306,488 bytes zero-transverse EM, and 5,255,712/5,253,600 bytes nonzero-transverse EM (minimum/latest Julia). The [focused checkpoint run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46813693890) at `7b54d3b` passed 3,562 checks on each runtime. The primary checkout's seven protected file hashes and the accepted compiler ledger were rechecked. No Julia or MPI workload ran on the shared machine.

The [Yee candidate](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46813446393) passed 107,309 checks per job on Julia 1.12.7 and 1.13.4 at `f3f7d6e`. Observations below compare ordinary warmed steps within each Julia version across separate GitHub runners. Columns show minimum/latest Julia pairs. Allocation traffic and process high-water RSS remain distinct from timing and lifetime/resource acceptance.

| Float64 profile | Baseline two-step traffic (bytes) | Candidate two-step traffic (bytes) | Candidate 10,000-step peak increase (bytes) |
| --- | ---: | ---: | ---: |
| Longitudinal | 555,368 / 551,944 | 555,576 / 552,968 | 268,034,048 / 188,936,192 |
| Electromagnetic, zero transverse current | 3,307,896 / 3,306,488 | 2,904,360 / 2,902,552 | 972,644,352 / 897,994,752 |
| Electromagnetic, nonzero transverse current | 5,255,712 / 5,253,600 | 5,088,464 / 5,084,672 | 1,199,788,032 / 1,102,635,008 |

The broader branch has [31 required CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46817237403), including actual-pencil lifecycle checks on 2, 4 and 8 ranks per supported Julia version. It integrates [fixed-profile antenna](ANTENNA_HYBRID.md), [changed-layout electrostatic restart](DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md), [local Lorentz pitch diffusion with actual gyro-ring evolution](SLAB_GYROKINETIC.md), and [bounded cold-neutral ionization with actual growth and advanced-stream restart](IONIZING_ELECTROSTATIC.md). These slices require exact-head remote acceptance. The [matched collision resource campaign](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46816742822) now includes balanced and clustered 3D occupancies.

The [format gate at `f3f7d6e`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46813416312/job/143229023477) failed on the implicit Hall test layout. The [later runner-generated formatter patch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46814377333) covers that test and six other files. All seven source blobs were unchanged from the formatter input revision to the application point. A [broader formatter run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/46817789413) covers the later additions. The final required formatting gate is still pending.

### November handoff history

**Historical handoff snapshot (2026-11-09):** follow the [detailed OpenCode plan](OPENCODE_IMPLEMENTATION_HANDOFF.md) and [complete acceptance tracker](OPENCODE_ACCEPTANCE_TRACKER.md). All workers have finished and frozen their work; OpenCode has not started. Code baseline is `5aa6285`, CGL integrated but unexecuted. The nine-path controller is frozen and unadopted; flux conduction is an unapproved proposal. **VERIFIED current loader blocker:** `src/models/empic_collection.jl:1430/1854`, confirmed by [job 129005385324](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42570140304/job/129005385324) and the [MPI artifact](../handoff/2026-11-09/ci/MPI_FAILURE_ARTIFACT.json). New 91/99-report JET failures still need complete disposition. Main has not received this unaccepted stack. The plan and [priority register](../handoff/2026-11-09/ISSUE_REGISTER.json) supersede assignments and current-tense work descriptions in the dated development history below; those records retain their exact historical scope.

**OpenCode execution entry (2026-11-09):** the packet verified PASS and the
seven primary hashes still match. P01 repaired both parser ternaries and the new
implicit-hybrid JET inference (`d95ba9c`), adopted the frozen nine-path
projected Euler–Heun EMPIC controller with canonical registration (`dd2c268`),
and repaired the Cartesian-AMR `_CartesianAMRPatch` valid-mask constructor plus
schema-4 checkpoint tag admission (`93acac8`). Focused and full exact-head CI,
formatter/JET recount, native replay and all scientific/resource/hardware gates
remain open. See [the live package status](OPENCODE_PACKAGE_STATUS.md) and
[the execution log](../handoff/history/OPENCODE_EXECUTION_LOG.md); the 79-row statuses below are
not raised by source presence.

### Development history before handoff

On 2026-11-09, main was `9b4d363806722319c2241e4af04ed1ed1da00119`.
[Run 41813949753](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41813949753)
passes all 26 jobs: eleven test groups on actual Julia 1.12.7 and 1.13.3,
formatting, and real MPI at 2/4/8 ranks. All 26 raw job logs were retained and
matched to that exact revision. Group 11 records 86/79 whole-package JET reports
and zero package-located reports; the full reports remain in the logs.
These results apply to that revision. See [current progress](#current-progress)
for the December integration and its acceptance evidence.

Post-pause source reconciliation found that the prior bounded source stack,
compatible implicit Yee EM, corrected scalar storage/clock/restore paths and new
independent species-schedule/implicit-hybrid/slab oracles are already on main.
The historical dirty primary checkout and its seven recorded file hashes are
unchanged; new work uses isolated current-main checkouts.

The November handoff recorded **23 checked / 56 open / 79 total (29.1%)**.
The earlier 14/79 count and the dated handoff count remain part of the
milestone history. [Current milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md).

SpectralOperators **0.1.9 is registered, annotated-tagged and
[released](https://github.com/jake-w-liu/SpectralOperators.jl/releases/tag/v0.1.9)**
from `76898af`, tree `34b2dd609fdb6c74cba95ff89ca533a5db87b9e5`.
Both candidate and main five-job runs pass; every Julia job passes 28,145
assertions on the minimum/latest matrix across Linux/macOS. Registration,
tag target and complete release notes were read back. HPIC requires 0.1.9.

Work recorded during implementation before handoff:

- Canonical Boris certificate premises are repaired: quotient residual
  underflow, DD range/mode/domain admission, full low-word distance and symmetric
  exact-zero products. No tolerance is relaxed. Both minimum/latest focused jobs
  pass at `a15be1c`: 6,142 assertions each, including all 21 new boundary checks;
  full integrated compiler/CI/resource acceptance remains required.
- Completed-boundary [dynamic composite ES](DYNAMIC_COMPOSITE_ELECTROSTATIC.md)
  is source-implemented and integrated: canonical field reconstruction, physical
  steps, actual mesh-energy exchange, old-mesh history and complete restart.
  Root read the full five-file family/callers. Both minimum/latest focused jobs
  pass at `16321a9`: 136 assertions each, including 76 new dynamic controls.
  Full integrated CI and broader scientific/resource acceptance remain open.
  The separate grounded D2/3 family below adds multidimensional source;
  hybrid/EM, subcycled and backend AMR remain open.
- Compatible implicit Yee EM source audit found no confirmed production defect
  in its reviewed scope. Two independent transverse vacuum/cold-plasma oracles
  pass both minimum/latest focused jobs at `62f985f`: 366 assertions each,
  including 38 new transverse checks. Full integrated CI remains required.
  Fresh source/algebra review qualifies published Ex accuracy: its physical
  Ampere residual also contains continuity, old-Gauss and final-store primitives;
  solver convergence alone does not bound it by the nonlinear tolerance. The
  guide now states this actual contract; no production gate was changed.
- Real physical-pencil ES/EM/hybrid/Maxwell evolution and checkpoint owners were
  read. Existing MPI CI covers primitives, not those actual model lifecycles;
  [compact charged lifecycle controls](DISTRIBUTED_MODEL_ACCEPTANCE.md) are now
  registered on actual 2 ranks for minimum/latest Julia. The corrected latest
  job at `7ea6ae8` passes on actual Julia 1.13.3: charged rank summaries record
  3,728/3,725 passing checks and vacuum-Maxwell 146/147. Its exact head, launcher
  and raw log were checked. Minimum/full/scientific/resource acceptance remains
  open. Primitive MPI success is not relabeled as physical-model acceptance.
- The resident CUDA family is source-reviewed and integrated through the
  canonical optional-backend and IO registrations as an unaccepted candidate.
  The latest hosted extension/admission job passes 38 checks on actual Julia
  1.13.3 at `38d1cd1`; its raw log and checkout were checked. Minimum-host and full
  integrated gates remain pending. Actual NVIDIA compiler, numerical, rollback
  and cost acceptance are open. This repository currently has no self-hosted runner
  listed by its Actions API; that does not establish hardware unavailability
  elsewhere.
- The genuine [toroidal-annulus hybrid](TOROIDAL_ANNULUS_HYBRID.md) has complete
  eight-file source review and canonical map/module/writer integration. Actual
  particles, metric magnetic flux and adiabatic pressure evolve together, with
  explicit electrical/thermal reservoir work and full physical restart. Compact
  independent geometry/source and coupled lifecycle controls pass 3,861 checks
  each on actual Julia 1.12.7/1.13.3 at `7ea6ae8`, including 94 coupled controls
  ([focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42560980780)).
  The later source adds axisymmetric magnetic-table import. Compiler, formatting,
  science and resource acceptance for the current revision remain open alongside
  solid axis, material walls, coupled equilibria, mesh geometry and backends.
- [Implicit hybrid](IMPLICIT_HYBRID.md) now has the canonical joint velocity/B/pe
  solve, exact third residual gate, complete signed pressure work and full
  schema2 restart. Original gamma type/value is retained without mutable numeric
  backing in fixed configuration. The missing archive reader delegates to the
  existing restore owner. Source review and registrations are complete;
  minimum/latest spatial/coupling/failure/IO and historical schema1 continuation,
  full CI, science and resources remain pending. The old 19-field isothermal
  report/config/schema1 are preserved by literal source checks.
- [Field-aligned scalar conduction](FIELD_ALIGNED_CONDUCTION.md) has complete
  eight-owner source review, exact frozen adoption, module/diagnostic/IO wiring
  and compact independent operator/lifecycle/restart controls. It uses actual
  stage B, all three field components, diagonal Nyquist channels and two bounded
  preparations. Policy 3 retains full carry; missing plain/collisional archive
  readers delegate to canonical restore. All new runtime, compiler/format,
  scientific and resource acceptance remains pending.
- [Adaptive D2/3 composite electrostatics](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
  has full seven-owner source review, exact final adoption and module/IO
  registrations. It evolves signed/neutral species with constrained Q1 fields,
  physical tensor clouds and actual KDK/work, multilevel regrids and complete
  old-mesh history/restart. Independent dense quadrature/constraint/field and
  actual lifecycle controls are registered; all new remote/scientific/resource
  acceptance remains pending. The periodic extension below shares these owners;
  neutral-Neumann, material, mixed axes, EM, subcycling and backends remain open.
- [Persistent species schedules](EMPIC_SPECIES_IMPLEMENTATION.md#persistent-nondividing-species-schedules)
  have complete source review and exact five-file adoption: nominal deadlines,
  all-row actual segment currents, once-chosen bootstrap, sampled-state limits,
  physical clocks/work and fixed-source shadow. Schema3/policy2 restores the
  full pending calendar, proposal, fields/Jraw and receipts without recentering.
  Review corrected a missing canonical duration gate and missing reference
  current volume factor before publication. Independent essentials are registered;
  all new runtime/scientific/resource acceptance remains pending.
- [Periodic multidimensional AMR](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
  has complete thirteen-file source review/adoption and canonical integration:
  seam equivalence before hanging constraints, arbitrary-width exact image
  bands, explicit physical neutrality, gauge/all-row residual admission, actual
  lifted multiwrap paths, wrapped adaptation and complete old-mesh restart.
  Root corrected the missing periodic tracer unit-mass admission guard; grounded
  reports/schema and compatible-Yee lift arithmetic have literal source checks.
  The 402-line independent essential is registered; all new remote, scientific
  and resource acceptance remains pending.
- Reduced [NGP electron-ion thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md)
  has complete six-file source review/adoption and canonical integration. Its
  positive backward-Euler star uses original normalized coefficients and exact
  actual ion energy payment by stored pressure, with bounded materialization,
  entropy admission, cold-frame RNG and complete schema2 continuation/rollback.
  The independent 352-line essential covers physical coefficients, actual
  moments/force, cold draws, sparse/late failure and raw/archive continuation.
  It is registered in full/focused CI; all new executable, scientific and resource
  acceptance remains pending. Its integration is pushed at `c742258`; the
  [focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42580430039)
  and full CI remain queued at this snapshot.
- The CIC/TSC extension has complete four-owner source/223-line guide review and
  exact adoption on `c742258`. Actual stored-shape incidence, periodic duplicate
  images and explicit partition/charge defects feed an ordered conservative
  frame/node edge sweep. Each causal electron node pays that edge's actual ion
  kinetic change; native budgets telescope. Historical receipt bounds use the
  approved derived IEEE/Cauchy caps; actual evolution retains tighter component
  gates. Complete policy2/schema3 includes fixed shape/order, frame/node chains,
  full endpoint/RNG restore and default/NGP preservation. The independent
  317-line essential checks off-node D1–3 weights, physical rates, exact pair
  heat flux, actual budgets/feedback, cold/sparse/late undo and malformed/raw/archive
  continuation. All new runtime/scientific/resource acceptance remains pending.
  Consistent electron-ion drag, inertia and backends remain open.
- [CGL ion-ion composition](COLLISIONAL_CGL.md) has complete source/guide review
  and canonical integration: original invariant binding, full anisotropic
  rollback, existing trial-B tensor force and distinct schema4 physical/RNG
  restart through the single restore owner. The thermal/field/force/collision/
  energy algorithms are unchanged. Root restricts the coefficient type to the
  four documented floating types and distinguishes actual stored isotropy
  `Cpar/Cperp` from ideal reference parameters. The independent 238-line essential
  covers charged D1–3 composition, fresh source invariants, all anisotropic
  fields, mixed precision/empty populations, real field/sampled-RNG rejection,
  fixed-context wide coefficients and complete malformed/raw/archive continuation.
  All new runtime/scientific/resource acceptance remains pending. Flux-limited
  scalar conduction is now in read-only source/physics design; evolving local
  two-pressure and electron collisional anisotropy remain open.
- Coupled EMPIC error control has an approved 415-line V3 contract and active
  seven-path production implementation, with an independent guide/essential
  worker. It uses a full-time projected Euler/Heun pair, distinct endpoint
  charges, original-factor force expressions, explicit attempted-work budgets
  and complete distinct controller/restart. Its first mode admits CIC/TSC;
  existing scheduling modes retain their contracts. No new runtime/order/error
  effectivity or resource acceptance is inferred from the derivation.
  The full CAP-001–011 end-state remains required.

The full runner explicitly registers the transverse Yee reference beside the
existing family tests. MPI multi-rank and distributed FFT primitive tests run
separately from the newly registered actual-pencil lifecycle gate.
Registration alone is not an assertion-coverage proof. Scientific,
independent-code, refinement, boundary/geometry/composition and measured resource
work remain governed by the capability plans.

Required formatting at `5703c95` fails in
[job 128983114162](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42562939210/job/128983114162).
The retained Julia 1.12.7/JuliaFormatter 1.0.62 log and generated fourteen-file
patch establish a formatting failure. Root composed that exact patch with the
later conduction source; inverse/reapply checks recover all prior files and
preserve the intervening changes. The repair and newer source still require
exact-head remote acceptance. A manual `format-candidate` preparation now
produces a runner-generated patch; its completion is separate from the required
full-CI formatting check. No physics/compiler/resource gate is removed.

The `5703c95` pressure-focused jobs report 5,267 passing assertions and twelve
errors each: `test_transport_hyperresistivity.jl:172` calls
`transport_io_public_state`, whose defining IO test was missing from that focused
list. The repaired list follows the full runner order by including
`test_transport_electrons_io.jl` before hyperresistivity; assertions are unchanged.
Both focused reruns remain required. Separately, the `7ea6ae8` minimum-Julia
group 11 reports 96 JET findings against the fixed cap of 86 and zero
package-located findings. Full trace comparison retains all prior 86 diagnostics
and identifies ten additions through canonical binding construction/stores and
annular normal-face construction. The source repair preserves admitted precision
with exact typed private constructors and direct immutable dense-face values;
all numerical/validation/phase/IO bodies remain unchanged by literal inverses.
Broad-element public-vector and previous face-order essentials plus a focused
whole-JET route are registered. This repair still needs exact-head remote
acceptance; the cap, filters and historical compiler ledger are unchanged.
The latest-Julia `7ea6ae8` group 11 also fails: actual Julia 1.13.3 records 88
reports against the same 86 cap and zero package-located reports. Full trace
comparison preserves all prior 79 latest-runtime chains and finds nine additions.
Six match the reviewed minimum-runtime additions; the remaining three traverse
the same binding/range and dense-view source owners with runtime-library frame
differences. The `566ddc1` repair and its whole-JET route remain unexecuted at
this snapshot. These diagnostics establish a compiler gate failure, not a
demonstrated wrong numerical result.

The earlier `5fec151` candidate also fails both group-11 gates: actual Julia
1.12.7/1.13.3 reports 94/87 whole-package findings against the unchanged 86 cap,
with zero package-located findings. Root retained both raw logs and compared
every displayed leaf and ordered frame chain: all match the reviewed `7ea6ae8`
set, with only its two/one annular additions absent. All prior 86/79 chains
remain; the same eight binding-construction/store additions enter source owners
byte-identical between those revisions. The `566ddc1` canonical binding repair
still requires its current-head compiler run. No additional numerical failure
is established by these diagnostics.

## Historical implementation evidence through 2026-11-02

The records below retain their original source review, failed candidates,
measurements and acceptance boundaries. Pending statements in this historical
section describe the recorded revision, not current main. Current exact-head
CI is above; current family acceptance is in each linked model guide. The old
34-entry full compiler-review ledger remains preserved and is not silently
extended by a green CI badge.

| Work | Verified integration state | Remaining work |
| --- | --- | --- |
| Canonical complete energy-budget total | [Current source](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#current-complete-budget-source-2026-11-02) retains original reservoir expressions when complete bounds cannot certify the native sum; component values/default expressions, custom ElectronClosure fallback, one spectral J and true-Inf/CGL-singular behavior remain. Root reviewed all five changed owners and independent math/source audit; reproduced76 text/byte checks | No new tests/execution. Numerical/termination, compiler/CI, integration/concurrency and fixed ordinary/cold resource acceptance remain open. Historical V6 is still rejected; lazy sharp bounds imply no measured speed or cost-gate acceptance |
| Mixed full-Hall operator prerequisite | [Source](MIXED_HALL_OPERATORS.md) supplies cached D2/3 mixed derivatives, raw isothermal full-Hall RHS, represented transpose, exact stored-source magnetic/face-work ledger and constrained field/rate projector. Root read complete source/callers; normal face removal is inside the singular multiplier operator and fresh equation/direct/work gates precede output publication | Native adjoint/FFT accuracy, MINRES convergence/constraints/work, runtime rollback, compiler/CI and resources remain unexecuted. A complete particle/reservoir/SAT/pressure/time/restart family is still CAP-009 work |
| Synchronous coupled implicit hybrid | [Complete source](IMPLICIT_HYBRID.md): all ion v and B in one represented Boris-map/Faraday residual, bounded Newton–GMRES, strict density, fresh action/final gates, staged endpoints/work report and distinct complete checkpoint/archive. Root read the full core/IO/guide and canonical callers; old ShockCN source is recovered by literal shared-storage expansion | No tests added/run. Runtime convergence/order/dispersion, work and momentum error, failed-solve rollback, exact restart, compiler/CI and cost acceptance remain deferred. Evolving pressure, orbit averaging, EM and backends remain open |
| Optional conduction workspace dispatch | GitHub logs at `617707c` identify overlapping `HybridStepper` and `Nothing` validator methods on both actual Julia 1.12.7/1.13.3. The existing `Nothing` method now also constrains the stepper; real quotient checks and all callers are unchanged | Existing evolving/transport, zero-κ reduction/restart and collision-composition regressions await exact-revision GitHub revalidation. The separate strict scalar-pressure comparisons remain open |
| Canonical exact Yee current retention | Private raw-sum and grid-candidate owners retain the same exact deposition kernel and conversion; the old wrapper preserves its return, errors and public/native routing by expansion. The conditional [carried wall-coverage derivation](BOUNDED_EVENT_COVERAGE_CONTRACT.md) has source review | Independent fixed CIC/cloud raw charge/current and conversion checks await exact-revision GitHub acceptance. The reflection source candidate consumes these owners; exact-revision runtime, convergence and cost acceptance remain pending |
| Longitudinal event value-owner prerequisites | Private duration-free exact source-row and unrounded rational source-work owners are extracted. Literal expansion restores the prior complete Maxwell and diagnostic files; existing native/current/public routing and signed-zero distinctions remain | Direct exact-row/work and unchanged-caller checks await exact-revision GitHub runtime/compiler/format acceptance. The [event-local source candidate](YEE_IMPACT_LONGITUDINAL.md) implements wall stages and carried-certificate enforcement; independent impact convergence/restart and exact-revision GitHub gates remain open |
| Antenna finite-curl range and publication | Storage preflight rejects workspace/field overlap, shared B components and writable metadata. Nonzero-step admission requires nearest/gradual mode and finite B/materialized curl. The same local B-dt*curl expression exact-classifies large or nonfinite native output; all finite candidates stage in private work before B publication | Fixed-row public cancellation, finite-native/true-overflow boundary, late rejection, ordinary-bit and actual-mode controls are implemented in the existing forcing suite but unrun. Exact GitHub runtime/compiler/format and cost acceptance remain pending. An unrepresentable materialized curl rejects explicitly; completion from original E through dt remains separate, with no measured FFT cause or speed claim |
| Original-factor package loading and relativistic accuracy | The unchanged carrier specialization now loads after its type. Parent `7189d75` retains six kick violations per runtime. Bounded correction `308cb45` completes all 60 stable stages on actual 1.12.7/1.13.3 with zero production violations/unresolved stages; six raw-native violations remain | [Retained failures and scoped verification](../handoff/history/RELATIVISTIC_NORMAL_ACCURACY_PLAN.md): both-runtime particle essentials pass 25 groups / 5,687 assertions, including nine positive batch and 15 zero-scale checks. All fixed-observation batch flags are false. Full exact-revision CI/compiler, extreme replay theorem and resource acceptance remain pending |
| Arbitrary EM populations | [Synchronous CPU EMPIC collection implementation](EMPIC_SPECIES_IMPLEMENTATION.md) reuses summed charge/current, Maxwell and particle owners with staged publication, optional relativistic motion, physical diagnostics and schema-1 restart | Source/caller review and legacy extraction proofs complete. Both-runtime essentials pass nonrelativistic checkpoint/archive and strided destinations. The measured absolute/resolved continuity criteria and previously unreached relativistic rollback/restart cases pass all 194 focused assertions on actual Julia 1.12.7 and 1.13.3 at [`82a7499`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41285023160). Original uniform measurements and failed parent logs are retained. Full exact-revision CI/compiler/format, multirate collections and backends remain open |
| Ohmic dissipation diagnostic | `a356c6b` pushed; 4,218 new assertions per runtime also pass after root integration; ordinary array/view profiles retain 0 B and complete local compiler trees match the parent | [All six exact-SHA CI jobs and complete compiler review pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40369103017); [repair evidence](../handoff/history/RESISTIVE_DIAGNOSTIC_RANGE_AUDIT.md) |
| Near-light relativistic kicks | Fresh stored-velocity witnesses show large native Lorentz-factor errors; earlier candidates failed the unchanged init/prime/step gates. Sealed `64526e2` passes current-dependency numerical, task/resource, actual Metal and complete compiler integration | [V5 integration](PARTICLE_KINEMATICS_RANGE_PLAN.md#relativistic-accuracy-and-qualification) passes all 23 root commands on both runtimes, with 48 clean concrete analyses and complete compiler/source comparison. `fd0a168` passes [all six exact-SHA CI jobs and complete compiler review](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40407584532). Output-domain closure and trajectory-wide accuracy remain separate |
| Relativistic output closure | C1 checks rounded Boris/prime publication against the unchanged supported velocity domain, preflights initialization and restores complete public relativistic EMPIC state on an advance error | [Local acceptance](../handoff/history/RELATIVISTIC_OUTPUT_PUBLICATION_PLAN.md): focused/legacy/neighbor 50,147/46,725/75,380 assertions per runtime; all eight resources, both actual Metal and formatting pass. Four complete compiler collections retain baseline zero-report failures under reviewed bounded comparison. Independent supplement checks 128 failure configurations, 664 stage rows and 52 full profiles. `1bc618b` is pushed; [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40694351554) passes all six jobs: 1,242,177/1,242,178 assertions on actual Julia 1.12.7/1.13.3. Both full compiler trees (24/21 reports, 243/181 frames) match accepted `430bf48` after checked source-line mapping; C2/C3 remain unimplemented |
| Stored charge/mass and Boris accuracy | CPU uniform/gathered and nonrelativistic hybrid, electrostatic and EMPIC kick owners carry original q,m through the canonical expression. Joint scalar/batch bounds and writable-storage checks guard native replay; unresolved finite inputs use exact replay. Retention comparisons use the shared stored-bit converter. Nonrelativistic priming and prediction retain original factors, joint term-scale accuracy admission and exact endpoint replay. Both relativistic EMPIC owners carry the factors through range repair and C1 publication | [Implementation and essential regressions](BORIS_ACCURACY_IMPLEMENTATION.md) are integrated with the IEEE repair. GitHub package/compiler, format and MPI checks remain pending. Euler/relativistic phase and endpoint GitHub validation, full normal relativistic accuracy and device original-factor follow-ons remain open |
| Stored scalar admission and checkpoint factors | The canonical original-factor owner shares stored IEEE sign/zero classification with targeted Hybrid charge, three collection weight and timestep gates. Native signed-zero charge returns before division. Scalar Hybrid/CAM-CL save/restore now enforce finite signed q and positive finite m, retaining valid extreme ratios and all other legacy snapshot value policies | [Bounded contract](PARTICLE_CHARGE_MASS_RANGE_PLAN.md#stored-scalar-admission-and-checkpoint-compatibility): fixed-row requested/active FTZ, stored-word, public-push and rejection-preservation controls are implemented but unrun. Exact GitHub runtime/compiler/format and cost acceptance remain pending; no measured FTZ defect or complete mode-pipeline claim |
| Native Boris exact-overflow boundary | The CPU accuracy guard checks a finite margin; unresolved outputs use the exact nearest-even overflow boundary in the canonical replay | Included in the Boris implementation; final GitHub CI is pending. Native device semantics retain their separate domain; [contract](BORIS_ACCURACY_IMPLEMENTATION.md) |
| IEEE exact conversion context | Stored-input extraction uses integer decomposition, and five output paths share direct IEEE bit packing. The allocation repair applies the bounded IEEE sign before creating a BigInt; the BigFloat expression is retained. Concrete integer-word publication now preserves scalar format through abstract inference | Completed minimum/latest package jobs pass 1,251,271/1,251,272 assertions. Their four pack-related non-leaf compiler findings are retained; concrete-publication follow-on verification remains pending. No report ceiling changed. Original resource evidence remains bounded, with no prior SIGSEGV cause or full caller-mode guarantee claimed |
| Coordinate nearest-overflow classification | Pre-repair corpora retain both finite-to-infinity and infinity-to-finite errors on both runtimes | Canonical CPU correction passes 4,786 endpoint/bit/alias/model-owner and 46,725 legacy assertions per runtime; 108 paired resource profiles retain all 36 ordinary 0 B profiles. Full compiler/Aqua comparison and formatting pass. Actual Metal integration passes 3,543 assertions per runtime; the broader 22-file matrix passes 117,819 / 117,820 assertions on actual minimum/latest Julia. Correctness commit `a29da03` is pushed; [its exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40751545173) passes all six jobs and complete compiler review: 1,246,963 / 1,246,964 assertions on actual Julia 1.12.7 / 1.13.3, with whole unfiltered compiler forests byte-equal accepted C1. A separate finite zero-product optimization passes 7,366 focused assertions per runtime and the same 108 paired profiles, reducing all 36 affected profiles to 0 B with identical recorded output bits; actual Metal passes 3,543 and full legacy passes 46,725 assertions per runtime; all 88 complete compiler/Aqua captures match both parents. Source composition is byte-exact; optimization `8d7473f` passes all six exact-SHA jobs and complete compiler review (1,249,543 / 1,249,544 assertions, whole forests byte-equal C1); [contract, proof and costs](PARTICLE_KINEMATICS_RANGE_PLAN.md#coordinate-overflow-follow-on) |
| Finite physical mass-ratio range | The retained eight parent EMPIC cases lose finite physics through an overflowing derived q/m; C1 originally rejected and restored state. Both current EMPIC prime/kick owners now preserve original factors through range repair and publication | Focused axial, variable/subcycled phase, restart and rollback essentials pass on both runtimes at `308cb45`; [scoped verification](../handoff/history/RELATIVISTIC_NORMAL_ACCURACY_PLAN.md). Full package/compiler acceptance, normal relativistic accuracy, hardware pipelines and C2/C3 remain open; [factor plan](PARTICLE_CHARGE_MASS_RANGE_PLAN.md) |
| Radiation force-span completion | A fresh exact-cancellation witness loses finite damping after a small squared force underflows; both baseline runtimes fail six of seven exponent cases. Frozen numerical source passes 54,863 affected, 108 task/resource and 11,447 independent numerical/public checks per runtime; full local compiler trees match the parent and the hand error derivation is reviewed | `07792ab` pushed after post-integration checks (54,877 affected assertions per runtime); [all six exact-SHA CI jobs pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40374929835); [force-span proof and costs](RADIATION_FORCE_SPAN_PLAN.md); [canonical model](../handoff/history/RADIATION_REACTION_PLAN.md) |
| Mixed Hall/damping RK4 timestep | Frozen production `_rk4_Bp!` grows an accepted k=16 Fourier mode by 1.4668 on both runtimes because separate axis limits do not constrain the joint complex rate | Isolated canonical helper repair with an exact polynomial stability certificate, rectangle sweeps, production-mode and extreme-scale gates; V2 passes 23,432 focused assertions per runtime, preserves all 48 warmed allocation profiles and non-RK4/undamped bits, and retains complete 29/27-report compiler forests; root registry-only integration also passes all six focused/resource/compiler commands. `a7fb3c8` is pushed; [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40393658443) fails the separate packet BigInt allocation gate on both runtimes; formatting and MPI pass. [Allocation investigation](WHISTLER_ALLOCATION_CI_DIAGNOSIS.md) remains open; the limit is unchanged. [Contract and evidence](RK4_MIXED_STABILITY_PLAN.md); the separately pushed BigFloat caller-context repair retains its failed exact-SHA allocation run and is included in the green `fd0a168` revision recorded below |
| Bounded BigInt packet counters | Frozen parent traces identify 397 additional BigInts in 100-step range iteration. Canonical exact conversion of positive BigInt counts fitting Int passes 12,956 focused and 78,801 covered assertions per runtime, 3,418 complete history records, all 148 resource profiles and full compiler comparison | [Counter optimization](../handoff/history/WHISTLER_BIGINT_COUNTER_PLAN.md) passes final typed-resource, test-extension/compiler and source review; pushed separately as `cd8b94d`; [all six exact-SHA CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40423035764) and both complete compiler-tree comparisons pass; original 4,096-byte gate is unchanged. All four focused Ubuntu diagnosis jobs pass, retaining raw byte variation on both revisions; historical failure cause remains unproved; the bounded-counter revision has passed exact-SHA CI |
| BigFloat timestep caller context | On the frozen parent, precision 11 with η=10^200 yields an actual RK4 amplification of 1.296709 on both runtimes; isolated and root repairs pass 25,828 assertions, 48 identical-bit/zero-allocation native profiles, Aqua and complete compiler comparisons per runtime | [Directed context repair](../handoff/history/BIGFLOAT_TIMESTEP_CONTEXT_PLAN.md): `36d1794` [completed with failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40402702024): minimum Julia, formatting and all MPI jobs pass; latest Julia fails the separate packet allocation gate. The containing `fd0a168` has all six jobs and complete compiler review green; NUM-001 MPFR runtime concurrency remains separate and open |
| MPFR runtime concurrency (NUM-001) | Stock defect remains. Native suite/core/prebootstrap and bounded standalone annotation/AST/warning reviews pass; installed Julia is unchanged | [Runtime tracker](../handoff/history/MPFR_CONCURRENCY_PLAN.md): precise private-copy continuation passes; original copy/query failures and unknown writers remain. All ten LLVM-config queries and the single batched system-image metadata query pass their strict before/after guards. Independent review checks every raw record, 599 exact path/UUIDs, 605 architecture contexts and 7,149 dependencies. Metadata correspondence is accepted with explicit cache/attribute/delayed-marker limits. The original-Make source/tool/prerequisite packet is prepared. One external-directory `make --version` call exits zero; full 1,155-row loader review and all input/source guards pass. Makefile/target, analyzer, bootstrap, lifecycle and platform gates remain open |
| Infinite-strength Fourier filter | Shared SpectralOperators repair pushed as `bf90307`, followed by verification docs `0e17596`; all local MPI 1/2/4/8 campaigns and both runtime suites pass | [All four dependency CI jobs pass](https://github.com/jake-w-liu/SpectralOperators.jl/actions/runs/40370364916); 0.1.4 registered/tagged/released and registry-only resolution verified; first HPIC consumer `489b073` is pushed; root registry-only MPI1/2, Aqua and complete 29/27-report compiler comparisons pass on both runtimes; [all six exact-SHA HPIC CI jobs and complete compiler review pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40384459829) |
| Inverse FFT intermediate range | A second finite-input witness overflows in the unnormalized inverse despite finite mathematical output; shared repair `bdc5d3c` has full serial/MPI/compiler/resource gates and [all four CI jobs green](https://github.com/jake-w-liu/SpectralOperators.jl/actions/runs/40374238781); 0.1.5 is registered/tagged/released | At `f830b2a`, HPIC required registered 0.1.5; root MPI1/2 convolution, child provenance, Aqua, 24 concrete analyses and complete compiler comparisons pass on both runtimes; `f830b2a` passes [all six exact-SHA CI jobs and complete compiler review](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40390380009); [bounded evidence](../handoff/history/DISTRIBUTED_INVERSE_HEADROOM_REPAIR.md); no CAP-003 completion claim |
| Distributed Fourier metadata aliases | Canonical eleven-line collective guard passes all sealed MPI1/2/4/8 campaigns and root registry-only MPI1/2, Aqua and complete compiler integration on both runtimes | `494faab` passes [all six exact-SHA CI jobs and complete compiler review](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40398004888); [admission contract and retained resource exception](../handoff/history/DISTRIBUTED_METADATA_ADMISSION_REPAIR.md); actual 32-bit execution remains unverified |
| Distributed FFT precision | `3a9c85d`: all six exact-SHA jobs and full compiler review pass | [Precision record](../handoff/history/DISTRIBUTED_FFT_PRECISION_PLAN.md); resources/scaling and runtime acceptance of the coupled distributed sources below remain open |
| Distributed field operators | `4fafe4a` derivative and `4724947` gradient/divergence/curl/Laplacian/projection/filters landed; exact-SHA CI and full compiler review pass | [Operator stages](../handoff/history/DISTRIBUTED_OPERATOR_IMPLEMENTATION_PLAN.md); coupled ES/EM and restart sources below await actual-rank/runtime acceptance; broader hybrid families and cluster scaling remain open |
| Local multispecies Coulomb | `1b7b8b7` standalone CPU operator has all six jobs and full compiler review; `cda63f1` normwise update/rate scheduling is included in green descendant `4724947` | Actual-pencil [collisional ES](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) and [EM sources](DISTRIBUTED_COLLISIONAL_EMPIC.md) supply admitted complete-cell ownership; actual-rank acceptance, broader MPI families, device pairing and cost campaigns remain open; [local contract](LOCAL_MULTISPECIES_COULOMB_PLAN.md) |
| Collision-aware electrostatic PIC/restart (CAP-010) | Fixed-step CPU Float32/64 generic CIC ES collections compose canonical private field candidates with local Coulomb scattering at new positions and carried half-time velocities. The wrapper owns its sole clock; full state/RNG staging and distinct nested ES restart retain the declared phase | Source-reviewed with exact legacy helper inverses and independent IO/core review; no tests added or run. Runtime/stochastic/restart, compiler/format/CI and resource acceptance deferred. [Scope](COLLISIONAL_ELECTROSTATIC.md); exclusive borrowing is required because an extra same-h inner step is not detectable from ES phase metadata |
| Rank-owned collisional electrostatic PIC | Actual-pencil fixed-step ES candidates compose unchanged local Coulomb scheduling over owned logical cells/global dx, with explicit canonical-cell ownership admission and staged per-rank stock RNG. Sole inner clock/source ledger and distinct complete physical/RNG generation preserve phase | Root read full core/IO/guide/canonical seams; reproduced48 source checks and closed draft metadata-alias/stale-phase findings. No tests added or run. [Guide](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md); actual-rank/statistical/rollback/restart/compiler/format/resources and broader families remain open |
| Collision-aware electromagnetic PIC/restart (CAP-008/010) | Generic periodic EMPIC composes local Coulomb scattering with the fixed common-half phase or with an integer endpoint shared by dividing species. The endpoint policy supports variable macro intervals, opposite Boris kicks using the same represented force, signed kinetic work and schema-2 phase/RNG restart | Source review traced canonical step, nominal per-row lag, half Faraday update, signed Boris maps, unchanged drift current and checkpoint validation. Numerical/stochastic, rollback/restart, compiler/CI and resource acceptance remain open. [Scope and acceptance](COLLISIONAL_EMPIC.md) |
| Two-sided EMPIC Coulomb split (P37) | The first half collision acts on the supplied full-time velocities at initialization or on the previous integer frame. The canonical drift uses the impulse, publishes its actual current, and stages the second half collision at the new integer frame. | Source review traced independent old/new species intervals, one staged RNG, both work receipts and policy-2 restart. Noncommuting references, weak-order, rollback, runtime and cost remain open. [EM collision phase](COLLISIONAL_EMPIC.md#ordering-publication-and-diagnostics). |
| Collision-aware hybrid/restart (CAP-010) | `2b2420b`: all six jobs and full compiler review for isothermal composition. Ideal evolving and S1/S2 transport extensions have source-reviewed pressure/force/RNG rollback and restart; focused `213ed8c` essentials pass both runtimes. Historical [`4f328f3` composition essentials](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41291530286) pass four groups / 2,925 assertions each on actual Julia 1.12.7/1.13.3; later source changes retain separate acceptance gates. S3b original-quotient conduction composition and quotient/outer-force independence are implemented; fixed-model comparison preserves original scalar values across BigFloat copying; new full/essential checks pending | Anisotropic/inertial composition, electron-ion heat exchange, other models, variable/higher-order splitting, additional sources, MPI/device RNG; [guide](COLLISIONAL_HYBRID.md) |
| Scalar/CGL and S1 Ohm pointwise range | Complete signed represented-factor replay repairs overflowing/subnormal intermediate products, including the carried S1 force-plus-ηJ split, with ordinary order retained; canonical scalar and anisotropic callers and essential exact-vector/public controls reviewed | [Scope and remaining original-product derivative work](IDEAL_FORCE_SOURCE_RANGE_WORK_ORDER.md): exact GitHub CI pending; original J/gradp/tensor/density generation and broader source-aware Faraday remain open |
| Bounded scalar Hybrid Faraday | Scalar `de2=ηH=0` stages retain original represented constitutive products on finite product-range events through the existing dyadic FFT owner; shared serial/replicated-MPI kernels retain their numerical-phase ownership | [Bounded scope and remaining source work](IDEAL_FORCE_SOURCE_RANGE_WORK_ORDER.md): exact GitHub CI pending; normal swallowed variation, general FFT conditioning, broader operators/backends, full lifecycle and resource acceptance remain open |
| Scalar pressure source completion | Ideal and S1 Ohmic stages reuse complete signed pressure on range events; per-axis routing is paired with the registered SO 0.1.8 floor for certified axis-null conditioning | [Pressure range plan](SCALAR_PRESSURE_RATE_RANGE_PLAN.md): signed mixed-axis reconstruction, exact GitHub CI and public resource acceptance remain pending. General active-mode conditioning, standalone Euler and later RK scaling remain separate |
| RK4 affine range | Guarded original-duration combinations are shared by HybridStepper B-only and B/pressure stages, preserving represented rates and ordinary expressions. [Historical focused run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41289773560) passes all 23 groups / 22,400 assertions on each actual Julia 1.12.7/1.13.3, including coefficient/weighted sums, native bits, public Ohmic heating and 10 substep-resolution controls | Root checked complete logs and byte-identical current affine owner/four test files. [Scoped contract](TRANSPORT_SOURCE_RANGE_PLAN.md#original-duration-rk4-affine-combinations): current full/compiler/format/resources and later conduction/coupled changes remain unaccepted |
| Serial curl headroom, storage and scaled terms | SpectralOperators main `8bf69f4` contains D1 active-transverse headroom, nine serial storage guards and the borrowed scaled-curl API over one derivative owner. Root source inverses preserve ordinary arithmetic. Candidate `f1eb13f` specializes tuple-family traversal and applies the actual formatter patch, retaining every gate | Main [run 41378026613](https://github.com/jake-w-liu/SpectralOperators.jl/actions/runs/41378026613) failed 45 zero-allocation checks per Julia job and formatting. Candidate [run 41436256658](https://github.com/jake-w-liu/SpectralOperators.jl/actions/runs/41436256658) passes formatting and 27,939 assertions on actual Julia 1.13.3 Linux; three Julia jobs remain queued. Numerical/allocation/ordinary-bit acceptance, original-E antenna adoption and release remain pending. 0.1.9 is unregistered/untagged; HPIC still requires registered 0.1.8 |
| Scalar pressure/Faraday diagnosis | Historical [SO-0.1.8 consumer CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41279917633) retains two exact-array Faraday failures on each actual Julia 1.12.7/1.13.3. Historical [S3a essentials at 33f9a687](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41291045814) reach all 33 groups with 5,140 passes and two strict Faraday failures per runtime (SO0.1.8/JET0.13.1); current assertions remain. Existing pressure essentials now print canonical replay risks/scales, native/original-source results, copied curl-null-Ex control and actual stage versus unchanged independent matrix oracles | Strict assertions remain; the normal common-scale explanation is an untested hypothesis. Probe runtime, actual branch/scale cause and exact-head acceptance remain pending GitHub. [Bounded contract](IDEAL_FORCE_SOURCE_RANGE_WORK_ORDER.md#remote-pressurefaraday-diagnosis) |
| Electron transport S2 (hyperresistivity) | Serial periodic CPU implementation includes positive Nyquist-completed heat and complete represented field/pressure/Faraday sources; requires registered SO 0.1.8 with focused exact-matrix consumer controls | [Implementation and verification tracker](TRANSPORT_SOURCE_RANGE_PLAN.md): exact-revision GitHub CI and full resource acceptance remain pending. Bounded scalar `ηH=0` original-product completion is implemented separately; general original-product admission, source-aware hyperresistivity and later transport stages remain open |
| Electron conduction S3b (CAP-011) | `ConductingElectrons` prepares original exact `Q(pe)/Q(n)`, removes each axis null background, uses two normalized terms and the full stored-k/Nyquist operator, then projects rational line means before complete signed pressure publication; required restart policy 2 rejects policy 1 | Exact preparation/projection properties have source review; FFTW accuracy remains qualified. Compact independent source, range, retry and policy controls await GitHub. Broader conditioning, complete-step costs, transport models/backends and total coupled acceptance remain open. [Declared scope](EVOLVING_ELECTRONS.md#constant-isotropic-conduction-source-candidate) |
| Electron transport S1 (CAP-011) | `a6d20d3`: all six jobs and full compiler review. Serial constant-η `TransportElectrons` carries the matched force and heating; fixed-step S1/S2 and original-quotient S3b collision composition are implemented with new CI pending | S2 verification and S3–S8 conduction, backends, anisotropy and inertia; [contract](EVOLVING_ELECTRONS.md#constant-ohmic-transport) |
| Event-free 1D3V Yee EM coupling | `YeeElectromagneticPIC` source candidate adds both transverse polarizations, exact masked path currents, synchronized full-vector Boris/Yee stages, scoped rest/impact guards, diagnostics and distinct restart | [Declared source contract](BOUNDED_PARTICLE_COUPLING_PLAN.md#event-free-1d3v-electromagnetic-source-candidate): new and prerequisite exact-revision GitHub runtime/compiler/format gates remain pending; general nonlinear stability, transverse wall coupling and resource/backends remain open |
| Bounded Yee 1D3V terminal capture | The particle completes its live longitudinal and transverse currents and final kick. The isolated longitudinal death row transfers the finite cloud to its PEC plate, and the represented kinetic plus death work must be passive. | Source review traced plate Gauss, the separate live/death work, optional transverse losses and schema-4 restart. Runtime, tied or multiple contacts and distributed/device material physics remain open. [Capture policies](YEE_TERMINAL_CAPTURE.md) |
| Closed Yee original-force lifecycle | The event-free longitudinal and 1D3V EM source candidates retain rational original-geometry E/B through canonical Boris with original q/m and full-dt half; only final half-kick velocities round. Schema 2 records the shared force policy and rejects the former map | [Contract](BOUNDED_PARTICLE_COUPLING_PLAN.md): independent underflow/overflow/cancellation, magnetic rescue, late-final-kick rollback/retry and schema continuation controls are implemented but unrun. Exact-revision runtime/compiler/format and complete-step resource acceptance remain pending; no ordinary native-bit preservation or new conservation/stability claim |
| Event-local longitudinal reflection | `YeeImpactLongitudinalPIC` source candidate implements original-factor finite-cloud reflection on a closed 1D grid for nonrelativistic CPU Float32/64 particles: zero contacts or one connected certified cluster per external step, conservative carried physical remainder checks, staged ledgers and distinct restart | [Model guide](YEE_IMPACT_LONGITUDINAL.md): exact-revision GitHub numerical, convergence, rollback/restart, JET/compiler, formatting/CI and complete-step cost acceptance remain pending. Broader wall laws, multiple clusters, transverse walls and backends remain open; CAP-002B is not complete |
| Isolated passive longitudinal capture | `YeeAbsorbingLongitudinalPIC` source implements nonrelativistic CPU Float32/64 finite-cloud KDK with original forces, zero or one uniquely isolated certified-passive capture per external step, full death current, dynamic exact plates, separate capture ledgers, stable Vector compaction and distinct restart. Survivor carry handles the force jump separately from reflection | [Model guide](YEE_ABSORBING_LONGITUDINAL.md): GitHub numerical/convergence, rollback/restart, JET/compiler, formatting/CI and complete-step resource acceptance remain open; current remote checks are recorded above. General material/sheath laws, multiple captures, transverse walls and backends remain open; CAP-002B is incomplete |
| Bounded Maxwell / particle coupling | Vacuum/cavity and prescribed-current fields are landed. Static point/CIC and finite physical-width cloud owners are retained; event-free longitudinal/1D3V EM, one-cluster reflection and one isolated passive longitudinal capture have source implementations | The [current-series bounded suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41286511307) passes 38 groups / 106,082 assertions on Julia 1.12.7/JET0.13.1. New coupled/reflection/capture runtime/format/compiler/resource acceptance, broader wall events and backends remain open; historical point force/contact/wall failures are retained. [Contract](BOUNDED_PARTICLE_COUPLING_PLAN.md) |
| Broad Yee collection compiler checks | At `1c44d1d`, Julia 1.12.7/JET0.13.1 passes all ten broad checks; Julia 1.13.3 with the same JET passes six and reports four indexing errors after 675 physics passes, before cloud/field files | Compact public reinterpret and rank-rejection controls are added, pending GitHub. Broad JET assertions remain unchanged. Three Base-only indexing observations are wired before assertions in the existing manual workflow; source diagnosis remains open, with no production fix or runtime cause established |
| Closed Yee compiler and context controls | Historical `ac84217` longitudinal essentials passed initialization 55/55 on both Julia 1.12.7 and 1.13.3/JET0.13.1, but failed all 16 concrete compiler checks; latest also failed two composed subnormal controls and four broad Yee checks ([run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41287708255)) | Later `adfdb3e` supplies an explicit stored-bit control, and `a0ecf6b` retains concrete owned vector candidates through the shared PIC staging owner. Public views, diagnostic/injectivity owners and compiler assertions are unchanged. Their exact-revision compiler/runtime/cost checks remain pending; no runtime cause or clearing is established |
| CPU collection ordinary-store admission | Periodic ES/EM collections and closed Yee models share known Const/AtomicMemory ancestry rejection in the canonical particle owner, before alias checks or publication. All leaves and fixed populations are included for lifecycle and independence | Essential constructor/init/restore snapshot controls await GitHub on both Julia versions. Existing numerical owners, schemas and compiler gates remain unchanged; writable host storage and alias detection are caller requirements. [ES contract](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md#ordinary-store-admission-2026-11-01), [EM contract](EMPIC_SPECIES_IMPLEMENTATION.md#ordinary-store-admission-2026-11-01) |
| ES/EM collection injective publication | ElectrostaticPIC and shared EMPIC/EMPIC1D collection preflights now use the existing particle injectivity owner for every leaf. Repeated-cell strided views reject before staging or restore; scalar movers and numerical kernels are unchanged | Source-reviewed against actual Julia 1.12.7/1.13.3 range/view owners; no tests added or run. Runtime/compiler/resource acceptance remains open pending the corresponding remote results. [ES contract](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md#ordinary-store-admission-2026-11-01), [EM contract](EMPIC_SPECIES_IMPLEMENTATION.md#ordinary-store-admission-2026-11-01) |
| Graded scalar-conductivity Yee layer | Fixed-step D1–3 CPU E/B midpoint damping surrounds the canonical KDK candidate with exact staggered profiles, actual loss/source-work/signed field-defect budgets, staged publication and distinct full nested restart/archive | Root read full core/IO/guide and reproduced 30 source inverses; no tests added or run. [Guide](YEE_CONDUCTIVE_LAYER.md); reflection/stability/numerical, restart/compiler/format/resource acceptance and coupled PIC integration remain open |
| Directional ADE Yee PML | Source-free D1–3 CPU causal directional memories use canonical Yee differences and original-duration midpoint KDK; signed exchange/field-defect budgets and distinct complete checkpoint/archive stage with fields/history | Root full source/caller review and 30 source-preservation checks reproduced; no tests added or run. [Guide](YEE_PML.md); reflection/convergence/long-time stability, rollback/restart, compiler/format/resource acceptance, general CPML and coupled sources/PIC remain open |
| Serial Yee vacuum checkpoint/archive | Distinct field-only schema retains actual staggered fields, grid/boundary/speed configuration and synchronized clock. Incoming complete validation/detachment precedes six ordinary copies and typed clock stores; current replaceable field/clock values do not gate restore | Source-reviewed only; no tests added or run. Restart/compiler/format/CI and resource acceptance deferred. [Guide](MAXWELL_VACUUM_CHECKPOINT.md); scalar-conductivity and directional PML source have their own restart, while coupled boundaries and broader CAP-002 integration remain open |
| Rank-owned periodic electrostatic PIC | Actual physical-pencil CIC anchor ownership, complete remote gather/exact charge transport, direct migration and canonical leapfrog now compose the distributed Poisson owner, with exact global charge/energy/momentum diagnostics. Explicit grid DC projection and separate physical/grid charge ledgers are required; particles, fields and clocks stage before publication | Source-reviewed only; no tests added or run. Actual-rank numerical/liveness, compiler/format/CI, restart and resource acceptance deferred. [Guide](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md); [matching-layout checkpoint source](DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md) retains full particles/fields/phase, with acceptance deferred; broader hybrid/EM families and scaling remain open |
| Physical-pencil ES checkpoint | Distinct checksummed manifest/rank generations preserve complete local particles, density/E and variable-step phase. Incoming fields, typed phase, ownership, cached factors and physical neutrality validate collectively; complete same-type replacements permit stale destination values and changed local counts before ordinary publication | Root full source/caller review and literal Maxwell delegate/whole-file inverse completed; no tests added or run. [Guide](DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md); restart/liveness/compiler/format/resource acceptance and changed-layout support remain open |
| Rank-owned periodic electromagnetic PIC | Actual-pencil all-mobile nonrelativistic CIC collections share exact remote moment routing, gather/migration and canonical prime/Boris/midpoint/local-field owners; corrected current, carried B/velocity history and eleven physical fields publish collectively after complete preparation | Root full core/diagnostic/guide/caller review and42 source-preservation checks reproduced; no tests added or run. [Guide](DISTRIBUTED_EMPIC_IMPLEMENTATION.md); actual-rank numerical/liveness/rollback, compiler/format/resources and broader families remain open; [complete checkpoint source](DISTRIBUTED_EMPIC_CHECKPOINT.md) now retains actual fields/current/phase, with restart acceptance deferred |
| Physical-pencil EM checkpoint | Distinct matching-layout schema preserves complete ordered particles, E/B/J/rho endpoints and sole timestep/clock phase; checksummed generations and all-rank detached preparation precede fixed publication, deriving local count cache from incoming leaves | Root read full IO/guide/current A contracts, verified frozen files/published dependencies and reproduced literal ES save-tail specialization. No tests added or run. [Guide](DISTRIBUTED_EMPIC_CHECKPOINT.md); runtime continuation/liveness/rollback/compiler/format/resources and changed-layout restart remain open |
| Rank-owned collisional electromagnetic PIC | Fixed-step actual-pencil EM candidate composes shared owned-cell Coulomb scattering at new positions/carried-half velocities, preserving all eleven fields and preceding drift current. Sole inner clock/source ledger and one-generation complete per-rank RNG/physical persistence support migrated counts and stale-value restore | Root read full core/IO/guide/shared seams and reproduced 49 text checks, including whole legacy EM/CES/ES/module inverses and 14 unchanged adjacent owners. CES readonly metadata prepares earlier; allocation/error-timing identity is not claimed. No tests added or run. [Guide](DISTRIBUTED_COLLISIONAL_EMPIC.md); actual-rank/statistics/rollback/restart/compiler/format/resources and broader families remain open |
| Rank-owned isothermal hybrid | Actual-pencil positive-ion CIC collections share canonical prime/Boris/midpoint, Ohm/Faraday and RK4 owners; strict density, frozen midpoint moments, endpoint predictor and complete eighteen-field/particle/phase publication. Global diagnostics keep log maps local and reduce exact scalar enclosure endpoints | Root read full core/guide/callers and reproduced13 source checks, including four whole-file inverses. No tests added or run. [Guide](DISTRIBUTED_HYBRID_IMPLEMENTATION.md); [complete checkpoint source](DISTRIBUTED_HYBRID_CHECKPOINT.md), actual-rank numerical/rollback/liveness/compiler/format/resources, broader closures and differentiated original-source Faraday range recovery remain open |
| Physical-pencil hybrid checkpoint | Distinct matching-layout schema retains all eighteen carried fields, complete ordered particles and initialized/primed/last_dt/time/step; original typed cached configuration and incoming phase/ownership validate, with count rows derived from incoming leaves | Root read full337-line IO/85-line guide/current A, verified frozen files/dependencies and reviewed canonical seven mechanics; no tests added or run. [Guide](DISTRIBUTED_HYBRID_CHECKPOINT.md); continuation/liveness/rollback/compiler/format/resources and changed-layout restart remain open |
| Rank-owned periodic Poisson field | `distributed_poisson_field!` composes the canonical serial Poisson mode with existing distributed transforms and exact scalar charge reduction. Exact represented neutrality or an explicit uniform compensator is required; all three fields stage before publication | Source-reviewed only; no tests added or run. Numerical/actual-rank/liveness, compiler/format/CI and resource acceptance deferred. [Scope](DISTRIBUTED_POISSON_FIELD.md); the distributed ES source now composes ownership, complete CIC transport, migration and stepping; broader families remain open |
| Rank-owned periodic Maxwell vacuum | A physical-pencil source model now composes three existing collective curls into synchronized spectral KDK, complete scalar rows, strict spectral CFL and staged six-field publication. Global energy/divergence diagnostics exchange scalar data without gathering fields | Source-reviewed; no tests added or run. Runtime/actual-rank/compiler/format/resource acceptance is deferred. Matching-layout restart is source-implemented with [checksummed generations and detached restore](DISTRIBUTED_MAXWELL_CHECKPOINT.md); restart/liveness acceptance and CAP-003 completion remain open; separate coupled ES/EM sources are available. [Contract](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md) |
| ES restore input lifetime | The existing collection restore detaches and revalidates all incoming leaves before sequential copies, preserving live input cycles and verbatim stored fields. Ordinary Vector and owner-binding capacity is reserved first | The source-reviewed ne/E1 cycle case and unchanged ES suite await GitHub. Ordinary file deserialization already detaches inputs; no measured file-corruption, resource-exhaustion recovery or speed claim. [Contract](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md#restore-input-ownership-2026-11-01) |
| Hybrid collection restore factor fixtures | Historical latest-Julia run [`41278700054`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41278700054) retains two no-throw/state-difference pairs. Source review found a negative fixture that contradicts the existing positive finite original-factor contract. Essentials now require successful verbatim restore for overflow/zero-rounded quotients and reject genuinely nonfinite mass with unchanged rollback assertions | Test/doc correction only; no production admission or schema change. Exact-head runtime/format/compiler acceptance pending. [Contract](../handoff/history/MULTISPECIES_HYBRID_PLAN.md#contract-and-ownership) |
| Specialized EMPIC1D populations | [S1 source](../handoff/history/EMPIC1D_SPECIES_IMPLEMENTATION_PLAN.md) implemented and reviewed: actual Ex/Ey/Bz synchronous CPU populations, physical diagnostics, complete staged publication and distinct detached restart | Legacy helper expansion and independent source/caller review complete; essential current/phase/failure/restart and concrete compiler checks are registered but unrun. Exact-revision remote runtime/compiler/format and cost gates remain pending. Planar inputs are explicit; S2 species schedules and phase/schema are separate. Generic EMPIC{1} already carries both transverse polarizations |
| Fixed EM population stored zeros | Generic and specialized collections share exact stored-IEEE-zero validation for all fixed velocity components; specialized mobile v_z retains its planar check | Source/caller review complete. Existing EM essentials include pre-stored subnormal, signed-zero, caller-mode restoration and constructor/init/zero-step/incoming-restore snapshots. Runtime/compiler/format acceptance and the old arithmetic predicate's actual FTZ observations remain pending GitHub |
| Generic D1–3 per-species schedules | Explicit `species_stride` opts into the shared specialized schedule/history owner with full-vector Boris kernels; every mobile population still drifts/deposits current at each fast interval. Future setter, independent history, nominal diagnostics and complete schema2 with validated schema1 migration are implemented; default Nothing/schema1 remains | Root read the complete changed source/callers and reproduced 33 text/source inverses; no tests added or run. [Contract](EMPIC_SPECIES_IMPLEMENTATION.md); runtime/numerical/compiler/format/resource acceptance, nondividing/adaptive schedules and collision/backend intersections remain open |
| Specialized per-species schedules | [S2 source](../handoff/history/EMPIC1D_SPECIES_IMPLEMENTATION_PLAN.md#s2-dividing-per-species-multirate-schedule) integrated after root/independent review: dividing coarse kicks, every-fast drift/current, independent staged histories, atomic future setter, nominal diagnostics and schema-2/policy-1 with tagged S1 migration | Root reproduced 30 core and 29 IO source checks; interior-event/legacy/physical-refinement, rejection/retry, public persistence and concrete compiler controls are registered. Exact-revision remote runtime/compiler/formatter and complete-step resource gates remain pending. No general temporal-order, stability or measured speed claim |
| CPU model factor admission | Hybrid/CAM-CL and electrostatic collections validate original finite q and positive mass through the same owner as their movers, preserving sign/storage/neutrality checks | [Factor plan](PARTICLE_CHARGE_MASS_RANGE_PLAN.md): essential nonzero-field full-model, variable-step, invalid-mass and checkpoint checks await GitHub CI |
| Electrostatic species collections | `d46029e` landed and included in green descendant `4724947` | Synchronous arbitrary EM collections are implemented with acceptance pending; multirate and parallel/device integration remain open. [ES scope](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md) |
| Linear CN and moment deposition | `03e4eb3` CN range repair is exact-SHA green; packet hoist `cf2c4c5` and fused deposition `a9b7d7c` are included in green descendant `4724947` | Broader coupled implicit solve; preserve historical failed allocation gates and their corrections |
| Production dispersion | Parallel production histories and oblique Hall case 35 are landed; containing `4724947` passes the package/CI gates | Complete long manual campaigns and broader thermal, kinetic, EM, profile and matched-cost comparisons; [oblique record](../handoff/history/OBLIQUE_HALL_VALIDATION_PLAN.md) |
| Native Metal factor admission | Both push boundaries share original q,m validation and reject charged nonfinite/zero/subnormal quotients before launch, retaining normal-ratio native kernels | [P4a/P4b scope](PARTICLE_CHARGE_MASS_RANGE_PLAN.md): portable CI and actual remote-device checks pending; original-factor recovery, priming and resident stepping remain open |
| GPU gathered push / resident solver | Primitive and actual-Metal audits continue; earlier fixed-latency failures and flush-to-zero evidence remain retained | [Midpoint preflight repair](GATHERED_FIELD_STORAGE_PLAN.md#midpoint-output-storage) and root integration pass 5,230 CPU and 416 actual-Metal assertions per runtime, 54 matched resource profiles, 18 concrete analyses and full compiler review; `a79a07b` passes [all six exact-SHA CI jobs and complete compiler review](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40400955427). A separate reversed-view gathered-input/particle alias defect is reproduced; V1 failed 36 of 144 admission allocation profiles; sealed V2 `849294c` passes both-runtime numerical/Metal, admission and whole-public resource, Aqua and full compiler gates. Current-main integration passes all 27 commands: 57,632 CPU / 3,135 actual-Metal assertions, 198 exact whole-push profiles, 90 clean concrete analyses and complete root-only compiler comparison per runtime; `0f78536` passes [all six exact-SHA jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40411920570) and complete compiler review. Complete resident solver remains planned |
| Complete energy-budget costs | The earlier V6 324-profile campaign is held after a failed fixed-cost profile | Optimize against the retained baseline before freezing a new candidate; no global optimization claim |
| Full simulator scope | CAP-001–011 each remain open in whole or part | [Capability stages, owners and acceptance gates](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md) |

The takeover CI archive retains every completed run, including failures. Green
containing revisions do not retroactively turn an earlier failed run green.
Packet-allocation failures, Julia 1.13.3 configuration-ownership errors and the
shock allocation failure remain recorded with their later corrections.

| Exact revision | All six jobs / complete compiler review | Assertions, minimum / then-latest Julia |
| --- | --- | --- |
| `3a9c85d` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40272482296) | 798,477 / 798,478 (1.12.7 / 1.13.2) |
| `1b7b8b7` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40272777081) | 943,734 / 943,735 (1.12.7 / 1.13.2) |
| `4fafe4a` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40275193467) | 947,424 / 947,425 (1.12.7 / 1.13.2) |
| `03e4eb3` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40275287900) | 964,186 / 964,187 (1.12.7 / 1.13.2) |
| `4724947` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40325153253) | 1,120,137 / 1,120,138 (1.12.7 / 1.13.3) |
| `2b2420b` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40326554556) | 1,122,494 / 1,122,495 (1.12.7 / 1.13.3) |
| `a6d20d3` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40328070085) | 1,125,567 / 1,125,568 (1.12.7 / 1.13.3) |
| `e2e8690` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40351097909) | 1,125,567 / 1,125,568 (1.12.7 / 1.13.3) |
| `cd55831` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40356956306) | 1,126,839 / 1,126,840 (1.12.7 / 1.13.3) |
| `a356c6b` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40369103017) | 1,131,057 / 1,131,058 (1.12.7 / 1.13.3) |
| `3ecad23` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40372406585) | 1,131,057 / 1,131,058 (1.12.7 / 1.13.3) |
| `07792ab` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40374929835) | 1,131,379 / 1,131,380 (1.12.7 / 1.13.3) |
| `489b073` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40384459829) | 1,131,403 / 1,131,404 (1.12.7 / 1.13.3) |
| `b583e41` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40387210497) | 1,131,403 / 1,131,404 (1.12.7 / 1.13.3) |
| `f830b2a` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40390380009) | 1,131,431 / 1,131,432 (1.12.7 / 1.13.3) |
| `494faab` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40398004888) | 1,149,950 / 1,149,951 (1.12.7 / 1.13.3) |
| `a79a07b` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40400955427) | 1,153,785 / 1,153,786 (1.12.7 / 1.13.3) |
| `fd0a168` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40407584532) | 1,177,842 / 1,177,843 (1.12.7 / 1.13.3) |
| `0f78536` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40411920570) | 1,208,583 / 1,208,584 (1.12.7 / 1.13.3) |
| `cd8b94d` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40423035764) | 1,215,746 / 1,215,747 (1.12.7 / 1.13.3) |
| `e72db6c` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40432412307) | 1,215,746 / 1,215,747 (1.12.7 / 1.13.3) |
| `430bf48` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40669600872) | 1,215,746 / 1,215,747 (1.12.7 / 1.13.3) |
| `1bc618b` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40694351554) | 1,242,177 / 1,242,178 (1.12.7 / 1.13.3) |
| `62354b6` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40714267478) | 1,242,177 / 1,242,178 (1.12.7 / 1.13.3) |
| `8ddf60c` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40718143412) | 1,242,177 / 1,242,178 (1.12.7 / 1.13.3) |
| `b3ca3db` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40722234699) | 1,242,177 / 1,242,178 (1.12.7 / 1.13.3) |
| `80688ab` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40731208296) | 1,242,177 / 1,242,178 (1.12.7 / 1.13.3) |
| `a29da03` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40751545173) | 1,246,963 / 1,246,964 (1.12.7 / 1.13.3); whole compiler forests byte-equal accepted C1 |
| `8d7473f` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40753722133) | 1,249,543 / 1,249,544 (1.12.7 / 1.13.3); whole compiler forests byte-equal accepted C1 |
| `8829c5e` | [Pass after one targeted MPI8 retry](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40764837006) | 1,249,543 / 1,249,544 assertions; both whole compiler forests byte-equal accepted C1. Original 30-minute timeout and earlier rejected retry request remain retained; no cause or billing exception established |
| `8151ced` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40769542333) | 1,249,543 / 1,249,544 assertions; both whole compiler forests byte-equal accepted C1 |
| `7b8cbd3` | [Pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40772196744) | 1,249,543 / 1,249,544 assertions; both whole compiler forests byte-equal accepted C1 |
| `adb16c5` | [Pass after one targeted MPI8 retry](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40780817426) | 1,249,543 / 1,249,544 assertions; both whole compiler forests byte-equal accepted C1. Original MPI8 timeout remains retained; no cause or billing exception established |
| `d0d04f4` | [All six jobs pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41266147063) | 1,249,543 / 1,249,544 assertions on actual Julia 1.12.7 / 1.13.3. Complete compiler trees retain 24/21 reports; every rendered difference was reviewed against the registry-matched JSON/StructUtils source updates. MPI 2/4/8 core and metadata phases pass without retries. This CI partition checkpoint does not accept subsequent numerical changes |

Complete CI compiler reports are reviewed from unfiltered archives. Earlier
runs match accepted `1097076` after source-backed line/path mappings. The
`430bf48` run resolves JSON 1.13.0 and StructUtils 2.11.2: minimum Julia retains
all 24 diagnostic leaves and HPIC entry frames, while the upstream JSON parser
call path removes one internal frame (244→243). Latest retains all 21 reports
and 181 frames with eight source-backed relocations. All four old/new dependency
Git trees match General. The full raw difference and explicit disposition are
retained in takeover `ci/40669600872/complete-compiler-review-root-v3.json`;
no diagnostic was suppressed. Earlier review evidence remains in
`ci/complete-review-ledger.json` and `ci/stdlib-build-prefix-proof-v1.json`.
Fresh confirmed defects retain their raw reproduction commands and outputs:
kinematics `probe-nearlight-v2.jl` / `probe-nearlight-v2.log` and
`probe-alias-v1.log`; radiation `takeover/radiation-span-before.jl` and both
runtime logs; distributed filtering `distributed-takeover/filter-repro-v2-*.log`.
These are VERIFIED bounded findings; they are not a whole-project audit result.
RK4 `a7fb3c8` has a confirmed [packet allocation CI failure](WHISTLER_ALLOCATION_CI_DIAGNOSIS.md), with its numerical checks and local resource campaign retained. No cause is yet established: all eight local packet-only observations on both revisions/runtimes, including coverage, pass. BigFloat `36d1794` also has a completed latest-Julia package failure at that same allocation gate (5,488 bytes); minimum Julia, formatting and all three MPI jobs pass. The later containing `fd0a168` is green with complete compiler review; this does not rewrite the failed earlier run. Metadata `494faab`, midpoint `a79a07b` and near-light `fd0a168` now have all six jobs and complete compiler review accepted above. Diagnostic `f93e17d` has a completed [latest-Julia package failure](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40416957675) at the unchanged packet allocation assertion: 4,896 bytes exceeds 4,096, with 1,208,583 assertions passing and one failing; minimum Julia, formatting and all MPI jobs pass. The byte-variation cause remains unproved. Gathered-field `0f78536`, counter `cd8b94d` and documentation `e72db6c` each pass all six exact-SHA jobs and both complete compiler-tree reviews, as recorded above. No billing block has been observed.

## Earlier evidence and retained gates

The entries below retain the history of earlier frozen candidates. Current
integration state and remaining work are recorded above.

- [x] Reconfirmed the full implementation objective on 2026-10-25: CAP-001–011
  remain active, including missing coupled solvers, backend integration and
  restart. Passing a primitive or this collision slice closes none of those
  dependent capabilities.
- [x] Repair exact sampled identity rotations in the canonical legacy Coulomb
  pair update. Original velocities and draw order are preserved without a
  tolerance cutoff; full ordinary outputs and warmed allocation counts match
  frozen `839c109`. Final source/evidence review found no further confirmed
  defect within this exact-identity change. Pushed `a18f09d`; exact-SHA CI remains.
- [x] Repair the independently confirmed nonzero-angle variance underflow in
  `2a5cc12`; fixed latency and local-collision composition remain open.
  **VERIFIED:** `legacy-variance-underflow-v1.jl` fails four of eight assertions
  on each runtime against both frozen main and the null repair. Float32
  `g=1e12, gcoeff=1e-12` and Float64 `g=1e100, gcoeff=1e-100` lose finite
  transverse kicks near -1e-12 and -1e-100 when variance rounds to zero before
  its square root. `coulomb-null/variance-underflow-review-v1.json` records
  complete commands, source hashes and independent BigFloat references.
  The canonical sampler now carries the complete angle and stable increment;
  same-version seeded determinism and draw ordering are retained. Historical
  output differences are recorded; local-collision composition remains open.
  The [bounded repair plan](LOCAL_MULTISPECIES_COULOMB_PLAN.md#numerical-range-and-pairing) explicitly records
  the stable-increment arithmetic migration and independent physical gates.
- [x] Superseded by the normwise standard: the two V7 witnesses below are
  componentwise cancellations whose errors (0.25 against a stage scale near
  1/(2e²); 1 against a face scale near 4/e²) lie far inside the normwise
  bounds now asserted by the bounded-Maxwell suite. Original record:
  Complete the combined Maxwell cancellation repair. **VERIFIED:** independent
  root witnesses fail on Julia 1.12.7 and 1.13.2 against frozen V7. A scaled
  curl returns zero instead of approximately 0.25 (six passes/two failures per
  runtime); a face integral returns `(0,0)` instead of `(1,-1)` (four passes/two
  failures). The complete original products must survive cancellation before
  final scaling. Source hashes, exact commands, logs and the owner review are in
  `bounded-maxwell/root-review-v1.json` and `ROOT_REVIEW_V1.md` in the retained
  evidence directory. Prior resource passes do not clear these numerical failures.
- [x] CAP-001 V8 repairs the component-product witness; a fresh unequal-mass
  Float32 cancellation witness then fails 12 checks on each runtime. V9 guards
  the widened result against the original pair scale. The corrected permanent
  suite passes 140,303 assertions per runtime, including 24,304 structured
  boundary checks and 48 cancellation checks. Child normalization checks pass
  7,590 + 100 assertions and confirm settings restoration. Two earlier suite
  runs retain a missing-import fixture error; they are not marked green.
- [x] Legacy ordinary differential checks pass 8,064 assertions per runtime.
  Float16/BigFloat checks pass 672 per runtime after warming the exact measured
  state. Identical-parent and reversed-order controls reproduce and reverse the
  previous three allocation differences, respectively; strict byte equality
  remains the gate. The underlying runtime allocation owner is unclassified.
- [x] V8 neighboring suites pass 49,720 assertions and the example runs on both
  runtimes. V9 concrete checks/Aqua pass; complete package compiler trees match
  V8 after checked source-line mapping (29/27 reports). One generic sampler
  entry changed relative to the accepted parent; its complete callee chain,
  signature and diagnostic match, with concrete execution checked separately.
- [x] V10 repairs a second Float32 widening defect: intermediate rounding can
  cross the Float32 overflow midpoint even when the exact sampled result rounds
  to a finite value. The retained witness fails six checks per runtime before
  repair. V10 passes all 30, plus 810 neighboring/component and 30 public
  acceptance/rollback checks. Its full registered suite passes 141,143 assertions
  per runtime, with all 108 ordinary allocation profiles still at zero bytes.
- [x] Final V10 concrete/Aqua checks pass; complete compiler trees match V9 after
  checked unchanged-line mapping (29/27 reports). Strengthened preconversion
  bounds pass 16,198 checks and adjacent limits pass 5,564 per runtime. The
  manual source-level arithmetic review is complete for the frozen expression
  and checked runtime operations; tests alone are not a proof over bit patterns.
- [x] V10 neighboring regressions pass 49,720 assertions per runtime; the public
  two-species example runs successfully on Julia 1.12.7 and 1.13.2.
- [x] The fixed-cost harness passes 104 mutation-sensitivity checks and 56 tiny
  replay/resource profiles per runtime. These are harness checks, not timing
  acceptance. Exceptional completion adds 30 mutation checks and eight tiny
  profiles per runtime. The full harness is frozen at 304 profiles per runtime;
  an exclusive timing window remains required.
- [x] Three fresh implementation agents started successfully on 2026-10-25:
  linear CN, electrostatic species collections and bounded Maxwell vacuum/cavity.
  Earlier agent quota errors are historical; they do not describe current service
  availability. Root retains collision acceptance, integration and CI ownership.
- [ ] CAP-001 fixed performance measurements, final
  review, code push and exact-SHA CI remain open. The fixed-cost design is
  recorded before measurement; no timing campaign has started.

- [x] A fresh CN resource preflight verifies **21 failed / three passing**
  ordinary profiles on each runtime. Ten alternating same-input measurements
  agree exactly: at precision 256, `(3,2)` allocates 590,528 bytes versus 3,360
  in the parent. Integer/mixed coefficient packets at n=128 allocate about
  2.5–2.62 MB versus roughly 24 KB; default Float64 packets match the parent.
  No latency acceptance ran. The agent is optimizing this confirmed regression
  before promotion, preserving every numerical gate and failed measurement.
  Evidence: `linear-cn-range/repair-v1/root-resource-preflight-v1-commands.json`
  and both runtime TOML/log records in the retained evidence directory.

- [x] Normalization `1097076` and progress documentation `7d83dc7` both pass all
  six exact-SHA CI jobs. Complete logs verify 723,136 / 723,137 assertions on
  Julia 1.12.7 / 1.13.2. Full compiler trees match reviewed `ba3694c` after
  checked unchanged-line mappings (24 / 21 reports).
  [Normalization run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40042288497),
  [documentation run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40046655381).
- [x] Progress revision `438b1c2` passes all six exact-SHA jobs, with
  723,136 / 723,137 assertions. Complete compiler trees are byte-identical to
  reviewed `1097076` (24 / 21 reports); source, tests and package manifest
  declarations are unchanged. [CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40171266893).
- [x] Progress revision `c5e8472` passes all six exact-SHA jobs and
  723,136 / 723,137 assertions. Its complete compiler trees are byte-identical
  to reviewed `1097076` (24 / 21 existing reports); no source-line normalization
  is needed. [CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40174249763).
- [x] Progress revision `a00429a` passes all six exact-SHA jobs and
  723,136 / 723,137 assertions. Complete compiler trees are byte-identical to
  accepted `1097076`, including all frames, signatures and messages (24 / 21
  existing reports). [CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40178897440).
- [x] Progress revision `b6387b2` passes all six exact-SHA jobs and
  723,136 / 723,137 assertions. Both complete compiler trees are byte-identical
  to accepted `1097076` (24 / 21 reports), with unchanged package source/tests.
  [CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40181327407).
- [ ] Finish the first [production dispersion slice](../handoff/history/PRODUCTION_DISPERSION_PLAN.md).
  Both runtimes pass the first frozen 324-metric campaign and 6,785 independent
  initializer/configuration assertions. A separate long reversed history
  exposes accumulated phase-rounding error; compensated accumulation passes
  the unchanged accuracy checks and all 2,642 permanent fit assertions in both
  actual test sandboxes. Independent raw-data replay checks all 46 histories and
  rejects 200 modified records per runtime; all four plots export on both.
  Corrected CSV metadata distinguishes run duration from fit duration. Resource
  checks compare with measured bare-array storage after retaining the original
  invalid payload-only estimate. Pushed as `839c109`; exact-SHA CI remains. No global simulator
  completeness or optimization claim follows from these passes.
- [x] Repair the inherited Boris coefficient range failure found during the
  ES collection audit. **VERIFIED:** finite q/m and dt with zero fields produce
  `(NaN, NaN, NaN)` because the former `src/particles/boris.jl` formed an
  overflowing coefficient before field multiplication. The Float32/64
  equilibrium witness retained two passes, two failures and two errors on the
  pre-repair Julia 1.12.7 run
  (`electrostatic-species/zero-field-large-charge-before-112.log`).
  **CLOSED 2026-11-30:** the retained witness now passes 6/6 on Julia 1.13.1 at
  `8644e7f`; both precisions report `q/m*dt = Inf` but a direct zero-field kick
  of `(0,0,0)`, and `step_espic!` preserves positions and velocities. The
  complete-expression/certificate repair is `a15be1c`; the exact-head 29/29 CI
  run 42832925198 covers the registered Boris accuracy group. The frozen V7
  collection implementation and held radiation work remain separate.
- [x] Earlier documentation `0461c80` and `5f99e3d` also pass all six jobs,
  625,494 / 625,495 assertions and the same complete compiler comparison.
  [First run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40031897947),
  [second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40038593016).

- [x] Rechecked the [official Julia downloads page](https://julialang.org/downloads/):
  the then-current stable was 1.13.2, released 2026-10-14. Native and complete CI logs
  verify execution on 1.13.2 alongside minimum supported 1.12.7.

- [x] GROWTH-001 pushed as `16c9776`; [all six exact-SHA jobs pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39465803412).
  Downloaded logs verify 507,988 assertions on Julia 1.12.7 and 507,989 on
  1.13.2. Complete JET trees retain 23/22 diagnostic leaves against `b3e2eb6`;
  the only changed frame is a generated Base type-variable name. No findings
  were suppressed. The earlier `c4da551` documentation push also passes all six jobs.
- [x] [All six exact-SHA CI jobs for 6e7051b pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40011896911).
  Complete logs verify 625,491 / 625,492 assertions on Julia 1.12.7 / 1.13.2;
  full compiler trees are byte-identical to reviewed `ba3694c` (24 / 21 reports).
  This does not clear the separate failed revisions' shock allocation gate.
- [x] [All six exact-SHA CI jobs for `0fec43b` pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40024662957).
  Complete logs verify 625,491 / 625,492 assertions on Julia 1.12.7 / 1.13.2;
  both full compiler trees are byte-identical to reviewed `ba3694c` (24 / 21 reports).
- [x] Recovered CI logs and exact Git source into persistent evidence storage.
- [x] Reproduced COLL-001 against `16c9776` on both runtimes: 3,834 passes,
  127 behavior failures, no fixture errors in the reconstructed public suite.
- [x] Reconstructed COLL-001 passes final local gates on both runtimes:
  91,372 focused assertions, 2,358 isolated endpoint assertions, 54,959
  neighboring assertions, 34 concrete compiler checks and 24 scalar checks.
  All 120 ordinary full outputs and allocation counts match the parent per
  runtime. Full compiler groups match (30/27 reports); only group ordering
  differs on minimum Julia. Independent review found and repaired the public
  compact-range BigFloat conversion gap, then found no further confirmed defect.
- [x] COLL-001 pushed separately as `b251cb7`; all 351 committed Julia blobs
  match the validated candidate, remote main matches, and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for b251cb7 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39885899763).
  Downloaded complete logs verify 599,360 / 599,361 passing assertions on Julia
  1.12.7 / 1.13.2. Both complete compiler trees retain the reviewed 23 / 22
  diagnostic messages; changed source and dependency frames remain recorded.
  The full local Julia 1.13.2 run finished with 599,361 passes, zero failed
  assertions and one error in the metadata subprocess harness. Its child
  selects a manifest-free checkout instead of the resolved active environment;
  `full1132.log` retains the failed command and dependency-load error. A separate
  harness repair was pushed as `2993f5a`. This local full-suite run is not green.
- [x] Reconstruct and locally accept GROWTH-002 in a separate persistent worktree.
  Fresh serial probes retain 30 passes/30 failed integrity checks on both
  runtimes. Both reproduce negative MPI byte displacements. Frozen V2 passes
  all six focused MPI runs (2/4/8 ranks on both runtimes); a subsequent safe
  singleton witness finds a position-read exception outside the collective
  failure stage. V3 closes that path and passes all six focused MPI runs,
  8,495 direct assertions and 99,191 combined assertions per runtime. Complete
  single-thread compiler groups match the parent; the retained threaded entry
  context differences are reviewed in the plan. Both final full two-rank
  integration commands pass. All 34 command logs, frozen sources and unchanged
  committed Julia files are checked. Resource measurements and complete output comparisons are recorded
  in [the repair plan](MIGRATION_STORAGE_PLAN.md).
- [x] GROWTH-002 pushed separately as `7c6e1e4`; all 353 committed Julia files
  match the validated candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for 7c6e1e4 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39892881923).
  Downloaded complete logs verify 600,993 / 600,994 passing assertions on Julia
  1.12.7 / 1.13.2. Complete compiler trees match the reviewed CI trees with
  23 / 22 diagnostic messages. All six job-log hashes are retained.
- [x] Reconstruct ENERGY-010's Float32 field-energy accuracy repair in a separate
  persistent worktree. Fresh exact-`b251cb7` probes reproduce all four large-grid
  errors on both runtimes; 120 characterization assertions pass per runtime.
  Float64 and smaller-grid controls are exact. Frozen V5 now passes 18,862
  focused assertions, all 164 measured owner profiles, 50 concrete compiler
  checks and 210 concurrency assertions per runtime. Earlier failed candidates
  remain retained. The frozen composition onto `7be1916` passes 21,313 focused
  assertions per runtime and the same resource, mutant, concrete compiler and
  concurrency gates. Full package compiler trees match (30/27 reports). All
  11 native command logs, 272 frozen sources and 348 unchanged committed Julia
  files are checked. [Acceptance details](../handoff/history/MAGNETIC_ENERGY_ACCURACY_PLAN.md).
- [x] ENERGY-010 pushed separately as `5c2796b`; all 357 committed Julia files
  match the validated candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for 5c2796b pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39897058507).
  Downloaded complete logs verify 614,784 / 614,785 passing assertions on Julia
  1.12.7 / 1.13.2. Both full compiler trees retain 23 / 22 diagnostic messages
  and match the reviewed parent after checked source-line shifts. All six
  job-log hashes and the archive hash are retained.
- [x] Locally accept the separately repaired periodic migration seam inconsistency.
  Both runtimes retain 144 control passes and 72 failed invariants against
  `b251cb7`; the public boundary folds the rounded upper endpoint while rank
  lookup and migration do not consistently do so. The separate candidate passes
  the original 216 assertions, 27 concrete compiler checks, 54,480 neighboring
  assertions and real 2/4/8-rank routing on both runtimes. All 108 ordinary
  complete-output/allocation samples match per runtime; each resource command
  passes 667,584 assertions. Complete package compiler groups match (30/27).
  [Separate repair plan](MIGRATION_STORAGE_PLAN.md#periodic-ownership).
- [x] Periodic seam repair pushed separately as `e8925e8`; all 355 committed
  Julia files match the validated candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for e8925e8 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39893248890).
  Downloaded complete logs verify 607,041 / 607,042 passing assertions on Julia
  1.12.7 / 1.13.2. Complete compiler trees match the reviewed CI trees with
  23 / 22 diagnostic messages. All six job-log hashes are retained.
- [x] Locally accept the measured interval-validation allocation improvement.
  Both runtimes pass 21,723 neighboring assertions and 40 concrete compiler
  checks. All 270 complete public-output/RNG samples match per runtime, with
  zero candidate allocation in all samples. Complete package compiler groups
  match the parent (30/27). [Plan and evidence](../handoff/history/INTERVAL_VALIDATION_ALLOCATION_PLAN.md).
- [x] Interval validation pushed separately as `7be1916`; all 356 committed
  Julia files match the validated candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for 7be1916 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39895197004).
  Downloaded complete logs verify 609,492 / 609,493 passing assertions on Julia
  1.12.7 / 1.13.2. Complete compiler trees match the reviewed CI trees with
  23 / 22 diagnostic messages. All six job-log hashes are retained.
- [x] Repair the metadata subprocess environment; both runtimes reproduce the
  dependency-load error from a resolved external environment. Keep both child
  processes and all checksum assertions; source identity is checked explicitly.
  Both runtimes pass all 80 metadata assertions and six rejection controls in
  both external and checkout environments, then pass the same checks on the
  final `5c2796b` composition. [Plan](../handoff/history/TEST_SUBPROCESS_ENVIRONMENT_PLAN.md).
- [x] Metadata harness repair pushed separately as `2993f5a`; all 357 committed
  Julia files match the validated candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for 2993f5a pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39897483287).
  Complete logs verify 614,784 / 614,785 passing assertions on Julia 1.12.7 /
  1.13.2. Both full compiler trees match the field-energy CI baseline (23 / 22
  reports); all six log hashes are retained.
- [x] Locally accept PIC-007, the separately reproduced legacy longitudinal-current
  modal quotient loss. Both runtimes pass 24 baseline characterization checks.
  V1/V2/V3/V4 retain failed cost matrices. V4 passes 433,206 guard comparisons
  and 1,438 numerical assertions on each runtime, but its minimum-version
  matrix has one latency failure. V5 replaces the minimum operations with
  equivalent direct comparisons and passes the same guard and numerical gates
  on both runtimes, then all 200 cost/state assertions per runtime across 40
  profiles with zero allocation. Both final lanes pass 37,916 complete EM
  neighboring assertions, six concrete compiler checks and 96 exceptional
  output/state assertions. Complete package compiler trees match the parent
  (30/27 reports). All 358 committed Julia blobs match the validated candidate;
  held changes are unchanged. [Bounded repair plan](../handoff/history/EMPIC_LEGACY_CURRENT_MODE_PLAN.md).
- [x] PIC-007 pushed separately as `7b50b51`.
- [x] [All six exact-SHA CI jobs for 7b50b51 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39905400737).
  Complete logs verify 616,222 / 616,223 passing assertions on Julia 1.12.7 /
  1.13.2. Both full compiler trees match the metadata-repair CI baseline
  (23 / 22 reports); all six log hashes and the archive hash are retained.
- [ ] Reconstruct the remaining ENERGY-004 complete-budget composition against
  the accepted field-energy source; retain the earlier rejected cost matrices.
  The isolated implementation and numerical checks are in progress. Root has
  reviewed validation, canonical component ownership and exact-offset completion;
  both timing-harness controls now pass 12,673 assertions and 3,072 pairs per
  runtime. These validate the measurement protocol, not candidate speed.
  The expanded numerical tail passes 678 assertions on each runtime. The first
  zero-state resource gate retains 307 passes and 72 allocation failures per
  runtime. V2 passes all 379 zero-state and 65 signed-state resource assertions
  on each runtime, matching parent bytes in 126 zero-state and 16 signed
  profiles. Both versions pass 2,346 numerical and 5,760 lower-bound checks;
  the timing screen rejects the third minimum-version profile at median ratios
  1.683 / 1.651. The remaining 57 profiles and latest lane are unrun. V2 remains
  rejected; further optimization, full integration and CI remain open.
  V3 passes the expanded untimed gates but its fixed timing screen rejects
  Float64/4/unit/iso at ratio-of-medians 1.524693 (limit 1.5); paired median
  1.458859 passes. Thirty Float32 profiles pass; the remaining 29 minimum
  profiles and all 60 latest profiles are unrun. V4 passes all untimed gates
  and 66 concrete compiler checks per runtime, but its fixed screen rejects
  Float32/4/unit/polyhalf at median ratios 1.525357 / 1.535156. The remaining
  57 minimum profiles and all latest profiles are unrun. Complete-owner
  profiling informed V5 arithmetic changes. A subsequent public zero-sign
  probe retains 54 passes / 18 failures: exact quadratic cancellation can return
  negative zero with a zero polytropic reservoir. The canonical offset branch
  is repaired in V6; no V5 timing was accepted. Both V6 lanes pass 16,030 focused
  assertions, the unchanged 72-assertion sign probe, 5,760 endpoint checks,
  379 / 65 / 121 zero/signed/small resource assertions, 193 kinetic-underflow
  checks and 66 concrete compiler checks. The fixed small-profile timing screen
  passes all 60 profiles and 11,761 assertions per runtime, with unchanged
  source/protocol hashes. Maximum median ratios are 1.485094 / 1.459885
  (limit 1.5). Both subsequent component suites pass 125,263 assertions,
  mutation controls pass 16, and four-thread independent-workspace checks pass
  182 per runtime. The first cold quadratic matrix retains all 72 profiles,
  864 passes and two failures of the zero-compilation requirement; all numerical
  assertions pass. A shared-sampler V2 still fails one latest-runtime compilation
  check. A marked trace identifies FFTW plan-finalizer compilation inside sampled
  calls. V3 retains fixture grids through the matrix and records their teardown
  separately; all original numerical and zero-compilation gates stay unchanged.
  Both runtimes pass 867 quadratic and 1,083 computed-current assertions across
  72 profiles each. Every one of the 216 samples per matrix has zero compilation.
  The broader fixed matrix rejects V6 at ordinary minimum-runtime profile
  192/324: median ratios 1.533852 / 1.521902 exceed 1.5. The command retains
  37,631 passes and two failures. All later profiles/lanes are unrun; the
  candidate is not retried or promoted. Final composition remains held.
  [Current evidence and remaining gates](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#complete-budget-composition).
- [x] Locally accept the NGP nearest-node boundary repair on `bf2a8bc`.
  Both CPU runtimes reproduce 14 baseline failures; actual Metal retains 13.
  The shared upward-tie owner passes 7,472 focused, 46 concrete compiler,
  1,410 actual-Metal integration and 204 additional scalar-type assertions
  per runtime. Prior complete CPU coupling/solver integration passes 49,590
  assertions per runtime; checked source composition records the sole added
  CPU difference (the accepted unused-helper removal). Complete final compiler
  trees match (30 / 27 reports). All 126 fixed cost profiles per version preserve
  outputs and 0-byte allocation; maximum median ratios are 1.210 / 1.195,
  within the fixed 1.5 gate. All controls pass. Fifteen final command logs,
  276 frozen Julia files and 356 unchanged committed files are checked.
  [Plan and evidence](NGP_NEAREST_NODE_PLAN.md).
- [x] NGP pushed separately as `df75656`; all 361 committed Julia files match
  the validated candidate, remote main matches and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for df75656 pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39912564815).
  Complete logs verify 623,694 / 623,695 assertions on Julia 1.12.7 / 1.13.2.
  Full compiler trees match the Metal uniform-push CI baseline (23 / 22 reports).
- [x] Locally accept the separate Metal uniform-push repair. Both supported
  runtimes reproduce the parent's recursive dispatch and stack overflow from an
  initialized state. The kernel reuses the canonical scalar Boris update and
  validates host parameters before launch. Each runtime passes 778 focused
  actual-device assertions, 894 full backend assertions, 57,583 CPU neighboring
  assertions, 14 concrete compiler checks and 60 state/resource assertions.
  Complete package compiler trees match (30 / 27 reports). All 274 frozen Julia
  files, 355 unchanged committed files and 14 command logs are checked; held
  changes are unchanged. [Plan and measured limits](../handoff/history/METAL_UNIFORM_PUSH_PLAN.md).
- [x] Metal uniform-push repair pushed separately as `bf2a8bc`; all 359 committed
  Julia files match the candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for bf2a8bc pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39909168466).
  Complete logs verify 616,222 / 616,223 passing assertions on Julia 1.12.7 /
  1.13.2. Both full compiler trees match the legacy-current CI baseline
  (23 / 22 reports); all six log hashes and the archive hash are retained.
- [ ] Repair Metal gathered-field preflight. Both actual-device runtimes retain
  114 passes and 51 failed assertions, with all 45 finite-input CPU/device
  controls passing and no fixture errors. That historical owner used raw
  `q/m`, `T(dt)` and no finite-sample preflight; retained public witnesses are
  `metal-gathered-validation/baseline*.log`. P4a now validates original factors
  and dt. The remaining finite-field/publication gap has a new source candidate
  developed on `7926fe8` and integrated after independent source review: shared status, guarded canonical native updates and explicit
  field storage admission, preserving ordered publication for particle aliases.
  Essential tests and remote compiler/device/cost gates are pending. The older
  implementation measurements below do not accept this changed source.
  V1 passes the original 165 and full 6,394 integration assertions on each
  runtime. Both parent differential preflights pass all 120 alias
  checks and retain 234 passes / six resource failures: the 262,144-particle
  profiles add at least 9,344 host bytes, exceeding the fixed 8,192-byte limit.
  Full allocation profiling attributes all additional sampled bytes to the
  reduction. V2 uses a per-call atomic flag; its independent device probe passes
  344 assertions per runtime. The full V2 sequence retains a test-loading error
  (optional macro expanded before import). The corrected fixture passes the
  original 165 and full 6,426 integration assertions on each runtime. All 120
  alias checks and 240 untimed cost/state checks pass per runtime; maximum
  extra host allocation is 4,048 / 4,016 bytes, within the unchanged 8,192-byte
  limit. Full package compiler trees match (30 / 27 reports). Complete concrete
  device captures retain 24 matching parent diagnostic leaves plus three
  upstream status-transfer/kernel-launch reports; every full signature and
  caller path is retained and reviewed. The fixed minimum-version timing matrix
  passes all four identical/doubled controls but retains 254 passes and 46
  latency failures; all 30 profiles are recorded. Latest-version timing is
  unrun. V2 is rejected. A separate six-profile fence intervention preserves
  complete outputs (54 checks); its observations motivate further profiling,
  not a relaxed gate or acceptance claim. V3 queues conditional device commits
  after validation and reads status at the end. Both runtimes pass 6,459 full
  integration checks and 2,034 expanded alias/rejection checks; additional host
  bytes are at most 1,088 / 1,040. Full package compiler trees match, and all
  device diagnostics are retained/classified. V3 still fails 44 latency assertions
  across 23 minimum-version profiles; latest timing is unrun. V4 reuses the
  canonical scalar Boris update in one guarded kernel for disjoint arrays and
  retains the existing ordered path for aliases. Both runtimes pass 6,783
  integration checks, 864 heterogeneous disjoint comparisons, 865 range checks
  and 2,034 expanded alias/rejection checks. Full package trees match (29/27);
  all device diagnostics are retained and classified. The first V4 timing run
  stops on a failed parent-only doubled-work control before measuring candidate
  profiles. Its single calibration sample was 0.830592 seconds, but subsequent
  one-call batches were near 0.0013 seconds. A separately versioned five-sample
  median calibration passes deterministic and real identical/doubled controls
  on both runtimes. Its complete minimum-version V4 matrix then retains 298
  passes and two latency failures: D3/N1/midpoint reaches 1.798107 / 1.765316
  against the unchanged 1.5 limits. The other 29 profiles pass; latest timing
  is unrun. V4 is rejected. V5 composes the existing scan and disjoint update
  with a device-memory barrier only for one-group launches. Both runtimes pass
  16,935 integration assertions and all numerical, alias, resource and compiler
  gates. The fixed minimum-version matrix passes all four controls, then retains
  296 passes and four latency failures: D3/N1/midpoint and D3/N257/nonmidpoint
  exceed the unchanged 1.5 limits. Latest timing is unrun. V5 is rejected and
  retained unchanged. V6 initializes a per-call shared-storage status through
  Metal's public array constructor. Both final integration runs pass 17,571
  assertions; full compiler trees match and every additional device report is
  classified. The corrected lifetime fixture passes 636 checks per runtime;
  the original fixture's uninitialized positions invalidate both earlier
  lifetime results. V6 minimum timing passes all 30 profiles and four controls
  (maximum ratio 1.382485). Latest timing stops at the doubled-work/non-midpoint
  control: ratio of medians 1.490785 fails the required >1.5 threshold while
  the paired median 1.992524 passes. No latest candidate profile ran. V6 remains
  held; no retry, relaxed gate or unmeasured hardware-cause claim follows.
  No gathered-push candidate is accepted or pushed.
  [Repair plan](../handoff/history/METAL_GATHERED_VALIDATION_PLAN.md).
- [x] Locally accept the shock CN field-solve repair. Both runtimes retain the
  parent's 66 control passes and 50 failures across 28 direct/public profiles.
  **VERIFIED:** public resistive decay at `dt=4` gives maximum field 3.125
  versus direct CN 0.533709 (`shock-cn-solve/baseline-*.toml` and logs).
  The residual-checked matrix-free solve and full-step transaction pass 666
  broad and 24 independent boundary assertions per runtime, including
  solver-history aliases, stationary fields, absorption/growth and restart.
  All RK4 state/allocation comparisons match. Four first-matrix timing flags
  pass the one prescribed reverse-order confirmation within 1.10; both matrices
  are retained. Fresh matched compiler records match 28 minimum and all 27
  latest records, with two removed and one reviewed generic KdV record on
  minimum Julia. Matched concrete KdV/FFT checks pass 86 assertions and the
  existing 61-assertion suite in all four processes; complete outputs match.
  All 363 Julia files in the final composition match the validated candidate.
  [Contract, limitations and measured repair costs](../handoff/history/SHOCK_CN_SOLVE_PLAN.md).
- [x] Shock CN repair pushed separately as `ce52836`; all 363 committed Julia
  files match the accepted candidate and held hashes are unchanged.
- [x] [All six exact-SHA CI jobs for ce52836](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39999012813)
  pass. Complete Julia 1.12.7 / 1.13.2 logs verify 624,178 / 624,179 assertions.
  Both full compiler trees are byte-identical to the reviewed `ba3694c` trees
  (24 / 21 reports); these commits differ only in Markdown. The minimum-only
  generic JSON traversal originates in `_zero_ion_moments!(..., u::Any)`;
  production callers use typed three-array tuples, and all six concrete
  signatures have zero reports on both runtimes (72 owner/storage assertions
  each). No diagnostic is suppressed. `ba3694c` also passes all six jobs.
- [x] Locally accept the exported memory-status constructor repair. Both runtimes
  verify that keyword/full-positional construction accepts negative byte counts
  rejected by the checked wrapper (185 passes, ten failed rejection assertions).
  All current telemetry callers use the wrapper. The repair plan now explicitly
  applies that existing nonnegative-integer-or-missing contract to every public
  constructor, with the intentional raw-constructor compatibility tightening
  documented. Fresh exact-parent reproduction and 21 metadata cases per runtime
  precede the canonical inner-constructor repair. Both candidate lanes pass
  1,313 permanent and 195 original witness assertions, 116 backend checks
  including actual Metal, and 49 concrete compiler checks. The full package
  trees match the parent (29/27 reports); all 27 ordinary allocation profiles
  remain at zero bytes. Both fixed 27-profile cost matrices pass; the existing
  checked wrapper's maximum median ratio is 1.046512 / 1.038560 across the two
  runtimes. Added raw-constructor validation costs are retained in the plan.
  Pushed separately as `c810eb0`; all 364 committed Julia files match the
  validated candidate and held hashes are unchanged.
  [All six exact-SHA CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40005434857)
  are not green: Julia 1.12.7 records 625,490 passes and one allocation failure
  at `test/shock_total_flux/reuse_resources.jl:53` (1,501,504 bytes exceed the
  unchanged 1,492,110.4-byte bound). The shock owner and this test are byte-identical
  to green `ce52836`; attribution remains open. The other five jobs pass. No
  rerun or relaxed allocation bound is accepted as a repair.
  [Repair contract and checklist](../handoff/history/BACKEND_MEMORY_CONSTRUCTOR_PLAN.md).
- [x] Reconcile external-validation READMEs with the checked runners: missing
  reference output fails; NHDS compares the eigenvalue oracle; VPIC compares
  scalar metrics. Record current gates and unresolved source/cache provenance
  instead of asserting fresh historical measurements. This documentation
  revision `61356f1` and the earlier plan revision `ff4a973` have all six
  exact-SHA CI jobs green. Complete logs on each verify 623,694 / 623,695
  assertions and unchanged full compiler trees (23 / 22 reports).
- [x] Repair the separate linear CN multiplier range defect. The pre-repair
  baseline retained 18 control passes and 35 failed exact-rational assertions
  per runtime, including a finite-timestep whistler packet; fixed-width
  multiplication also lost phase while retaining unit modulus. **CLOSED
  2026-11-30:** the canonical repair `03e4eb3` passes all six exact-SHA CI jobs
  and full compiler review, and the registered `test_linear_cn_range.jl`
  (16,762 assertions) is green in the 29/29 exact-head run 42832925198 at
  `8644e7f`. The historical 18/35 and expanded failure matrices remain retained
  as pre-repair evidence. The separate frozen scalar/whole-packet cost contract
  and broader coupled-implicit work stay open under CAP-005/P16; they are not
  this range defect.
  [Scope and planned acceptance](../handoff/history/LINEAR_CN_RANGE_PLAN.md).
- [ ] Repair NORM-001: V7 passes 99,481 permanent assertions per runtime,
  plus isolated signed-root, endpoint and precision suites. Four-thread checks
  pass 6,525 assertions each. All 720 exceptional profiles per runtime satisfy
  the frozen allocation bound with zero measured compilation. All 60 concrete
  signatures have zero compiler reports; complete package trees match the
  reviewed parent. V6 fixes the retained singleton-Metal and BigFloat precision
  failures. V7 replaces reflective Metal inspection with a per-call atomic flag;
  784 boundary/lifetime and 96 complex-device assertions pass each. Native CUDA
  remains unavailable. Frozen V1 costs retain 630 passes / 12 failures before
  candidate profiles; independent probes verify the adaptive-broadcast warmup
  gap and per-call reduction inference. V7 warmed probes report zero compilation.
  V2 now passes all 306 fixed-cost profiles and six controls per runtime with
  zero measured compilation. Machine CPU allocation is unchanged; declared
  BigFloat/device bounds pass. Latency regressions reach 4.31 times the parent
  on CPU and 2.62 times on Metal, so optimization remains open. Final source
  review passes; the repair is integrated and exact-SHA CI remains required.
  [Detailed acceptance tracker](../handoff/history/NORMALIZATION_RANGE_PLAN.md).
- [x] Locally accept NUM-002, the shared complete-rational BigFloat materializer. Both
  original baselines retain 212 passes / 111 failures; V1 passes all 323 checks
  and the 15,150-check independent endpoint/public-owner matrix per runtime.
  The existing 49,080 exact-arithmetic checks and 148,054 neighboring assertions
  also pass. Corrected per-worker TLS tests pass 4,201 checks, and 270 exceptional
  resource profiles pass 1,081 checks per runtime. Full compiler trees match
  (29 / 27 reports); all 75 frozen ordinary cost profiles and controls pass
  per runtime, with zero extra warmed bytes and maximum ratios 1.170083 /
  1.183004 against the 1.25 limit. The original faulty threaded fixture is
  retained and explained. Pushed separately as `245e73a`; all 366 committed
  Julia/Project files match the accepted snapshot. All six exact-SHA CI jobs
  pass with 625,494 / 625,495 assertions; full 24 / 21 compiler trees match the
  reviewed parent after checked unchanged-source line mappings.
  [Contract and acceptance tracker](../handoff/history/EXACT_BIGFLOAT_CONVERSION_PLAN.md).
- [x] Complete the older `083082d` exact-SHA CI review: all six jobs pass,
  623,694 / 623,695 assertions run on Julia 1.12.7 / 1.13.2, and both full
  compiler trees match the reviewed baseline (23 / 22 reports).
- [ ] Resolve the shock-total allocation failure in `c810eb0`, `d6bce16` and `f850b84`
  minimum-Julia CI. `d6bce16` records 1,754,288 bytes against 1,733,265.6;
  the first two runs retain 625,490 passes / one failure and matching full compiler
  trees. Local ARM probes, including actual CI coverage/bounds flags, pass
  all original cases with maximum ratio 1.014246 and zero sample compilation.
  Attribution remains open. The test now reports type/count/profile and all
  byte, compilation and GC samples when its original gate fails. AST comparison
  proves the fixture, warmups, observations and assertions unchanged. Both
  runtimes pass 120 original checks; deliberately replaying the exact state
  produces all 12 expected allocation failures and all 12 diagnostic records.
  No tolerance, sample filtering, GC policy or retry was changed.
  The documentation-only `f850b84` successor also records 625,490 passes / one
  failure: 1,736,112 bytes exceed 1,733,300.8 at the same assertion. Five other
  jobs pass. Both complete compiler trees equal reviewed `ba3694c` (24/21).
  [Retained failed run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/40017267108).
  The diagnostic-only `f1410b7` successor passes all six jobs, with 625,494 /
  625,495 assertions and unchanged full compiler trees. That passing run yields
  no new failure samples and does not establish the cause of earlier failures.

- [ ] Complete remaining audit/implementation tracks listed below.

Recovery limitation: the earlier `/tmp` candidate and evidence directories are
no longer present. Old process handles are unavailable. The historical records
below describe prior observations; their local artifacts cannot currently be
rechecked and are not acceptance evidence for reconstructed code. New source,
logs and manifests live outside `/tmp` at
`../HybridPlasmaPIC-audit-evidence/2026-10-23`; the ionization worktree is
`../HybridPlasmaPIC-ionization-20261023`. Existing held radiation changes remain
excluded from this repair.

## Historical evidence (artifacts subject to the recovery limitation)

- **VERIFIED — PERF-006:** the isolated rank-lookup candidate passes 46,188
  focused, 16 concrete compiler and 137 MPI/quality integration checks per
  runtime. Complete migration output fingerprints match across all 35 samples
  per runtime while allocation falls by 59.68–84.19% on Julia 1.12.7 and
  47.04–76.16% on 1.13.2. No elapsed speedup is claimed. Complete package compiler
  trees match baseline (22/21 reports, no added or removed groups). Pushed as
  `b3e2eb6`; all 11 committed files and remote main matched the promotion manifest
  at that push.
  Its [exact-commit CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39432448426)
  passes all six jobs. The package logs verify actual Julia 1.12.7/1.13.2 and
  504,062/504,063 assertions. Complete CI compiler trees retain 23/22 reports
  with no added or removed groups. All six downloaded log hashes were checked.
  [Evidence and contract](../handoff/history/RANK_CLASSIFICATION_ALLOCATION_PLAN.md).

- **VERIFIED — GROWTH-002:** serial migration can partially replace particle
  storage before a late view conversion fails, and periodic position wrapping
  can change aliased weights from 1.25 to 0.25. Both runtimes retain 36 control
  passes and 24 failed integrity checks. The append repair does not cover this
  separate path. The first private serial candidate passes 216 checks per
  runtime. A fresh repeated-owner probe retains six failures per runtime in
  both baseline and that candidate. V2 then passes 240 initial and 870 expanded
  serial checks per runtime, plus focused real 2/4/8-rank rejection/recovery
  runs on both runtimes. Byte-count/displacement preparation is a further
  confirmed gap. V4 passes 1,262 focused checks per runtime, but its first
  concrete compiler gate retains six failed assertions. Matched captures on
  both runtimes verify that the serializer diagnostics already exist on the
  baseline, with only the expected preparation-wrapper frames added.
  V4 also passes all six focused real-MPI runs across both runtimes; full
  fixture-loaded and unloaded package trees match baseline on both runtimes.
  Both full two-rank suites pass, with
  all eight MPI command/log hashes and frozen sources checked. V5 preserves
  the revised growth/rank source; its seven-path union is verified, and native
  checks on the combined snapshot are running.
  [Evidence and repair plan](MIGRATION_STORAGE_PLAN.md).

- **VERIFIED — GROWTH-001:** public append probes reproduce partial growth
  after a late nonresizable field and inconsistent lengths with shared storage
  on both Julia versions. The corrected ionization fixture also reproduces
  partially changed populations; V2 retains 172 passes and 48 failed invariants
  per runtime, with all RNG/success controls passing. The repair contract and
  preserved failures are in the [particle-growth plan](PARTICLE_APPEND_PLAN.md).
  Candidate V1 passes all 220 original checks on minimum Julia, but its
  allocation gate and two expanded-test fixtures require correction. V2 fixes
  the measured resize-check allocation; V3 repairs the fixtures without
  changing V2 production code. Both V2 runtimes pass 226 original/resource
  smoke checks and 3,060 retained-capacity append checks. V3 passes 1,784
  focused checks on each runtime. Tiny
  append costs increase and are recorded in the plan. A fresh finite-state
  cross-species backing-storage probe then reproduces 24 baseline and 12 V3
  failed assertions per runtime. V3 and its first rank-integration snapshot
  must not be promoted. The revised combined candidate preserves both rank
  and append coverage and passes 4,236 focused checks on both Julia versions;
  both also pass 47,838 neighboring integration and 52 concrete compiler
  checks. All 120 ordinary-birth output samples per runtime match V3 exactly,
  with identical allocation bytes and zero measured compilation/recompilation.
  Complete unloaded and fixture-loaded compiler trees match committed
  `b3e2eb6` on both runtimes (22/21 reports, no changed groups); all 92 reference
  source/extension blobs match that commit. The old-parent comparison retained
  a path-normalization failure; a same-file proof and corrected commands are
  recorded in the plan; all four corrected comparisons now pass. Both original
  neighboring suites pass 43,941 assertions. Restoring a missing historical
  baseline from its exact Git commit also completes all four original compiler
  comparisons, with no changed report groups. The revised seven-file repair
  passes its local gates and is pushed separately as `16c9776`;
  [exact-commit CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39465803412)
  remains pending. Original failures and rejected candidates remain retained.

- **VERIFIED — COLL-001:** ionization can miss eligible births, leave primary
  energy unchanged, or select an event with an erroneously saturated probability
  when finite velocity components have an unrepresentable norm. Both Julia
  versions reproduce 30 energy/threshold failures and 18 probability/state
  failures, with all independent arithmetic/RNG controls passing.
  [Evidence and repair plan](../handoff/history/IONIZATION_ARITHMETIC_PLAN.md). The corrected
  near-threshold probe adds 19 reproduced failures per runtime, with 77
  arithmetic/RNG/control passes and no fixture errors. It also demonstrates
  a Float32 birth at exact threshold equality and missed Float64 births just
  above threshold. The original ambiguous RNG fixture remains retained. The
  V2 repair passes 53,519 focused and 5,879 integration checks per runtime;
  complete compiler trees remain unchanged, and ordinary full-call outputs and
  allocations match the parent. A separate BigFloat
  endpoint probe then reproduces 12 failures per runtime in the new primitive,
  with 78 other assertions passing. V1/V2 are rejected. V3 passes those
  endpoints but a wider-precision probe exposes six integer-intermediate
  failures per runtime; V3 is also rejected. V4 passes 53,521 focused checks
  per runtime plus 252 child-process endpoint checks. Both integration suites
  pass 5,879 assertions. Ordinary outputs and allocations match the parent,
  while exact-fallback costs are recorded separately. Both concrete compiler
  gates and all four complete package comparisons pass. Its 92-file comparison
  parent matches pushed `16c9776`. Parent CI and separate promotion/CI remain
  required; the arithmetic repair has not been promoted.

- Documentation checkpoint `0da4e09` is pushed to `main`; all six committed
  documentation blobs and the remote SHA match the promotion manifest.
  Source/test trees match `ffdb522`; held radiation files are excluded.
  Its [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39401716377)
  passes all six jobs: 502,711/502,712 assertions on actual Julia
  1.12.7/1.13.2, formatting and all MPI ranks. Complete compiler trees match
  the accepted baseline (23/22 reports, no added or removed groups). No billing
  exception is used.

- Inertia and zero-state resource repair is pushed as `ffdb522`; all 16
  committed blobs and remote main were verified after promotion. Its
  [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39150381077)
  passes all six jobs: 502,711/502,712 assertions on actual Julia 1.12.7/1.13.2,
  formatting and all MPI ranks, with unchanged complete compiler trees (23/22).
  Complete-total composition is the next ENERGY-004 implementation, with its
  [pre-edit contract](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#complete-total-evaluator-pre-edit-brief)
  recorded before candidate edits.

- Complete-budget candidates remain isolated. V8 passes 13,636 permanent/Aqua,
  770 threaded, 12,689 shared-field, 3,681 solver, 453 shock and 38,055 checkpoint
  checks per runtime; fixture-loaded full compiler trees remain unchanged.
  V7's controlled cost gates retain all values and bytes, but one of 324 minimum
  Julia profiles reaches 1.536× and one of 16 signed latest-Julia profiles reaches
  1.515×, above the 1.5 target. V9 bound reuse and the wider reduction pass both profiled cases at
  0.94–1.05×. V10 passes permanent/compiler/threaded/field gates but its component
  regression catches a stale private test alias. V11 migrates that caller,
  preserves its limits and passes 49,321 component, 14,128 permanent/Aqua,
  770 threaded and 12,689 shared-field checks per runtime, with unchanged
  complete compiler trees. Its first timing matrix fails three profiles
  (1.572× minimum Julia; 2.218×/1.569× latest). V12 shares closure validation
  after profiling and passes formatting/migration, but its small timing matrix
  fails four/five latency checks on minimum/latest Julia with all values and
  bytes unchanged. Identical-function controls then fail eight/two timing
  profiles on minimum/latest Julia with no compilation or GC time. A longer
  calibrated protocol remains unaccepted: its first prototype has a slowdown
  wrapper allocation mismatch and an identical-call timing failure.
  The corrected 50 ms/48-pair prototype passes 16 numerical/allocation
  preflight assertions on each runtime, but also fails identical-call timing
  bounds on minimum Julia (9,342 passes, two failures). Latest Julia passes
  all 9,344 control assertions. The protocol remains rejected. Thread-clock
  diagnostics pass 436 assertions per runtime: across six selected cases,
  CPU-time ratios span 0.982–1.016 while elapsed ratios span 0.793–1.369.
  These diagnostic observations do not accept the candidate or establish an
  external process as the cause.
  No composition change has been promoted.
  [Evidence and contract](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#scalable-total-certificate-pre-edit-brief).

- **VERIFIED — ENERGY-010:** exact-`ffdb522` magnetic-energy probes on both
  Julia versions return 3,092,971.5 for a uniform Float32 160³ field whose
  rational integral is 3,200,000 (3.34464% error). All eight Float64 controls
  are exact. The ordinary scalar reduction reproduces each public result.
  [Evidence and implementation plan](../handoff/history/MAGNETIC_ENERGY_ACCURACY_PLAN.md).

- **VERIFIED — remaining ENERGY-004:** 316 baseline witness assertions per runtime establish complete-budget and inertia range failures. Inertia V2 now passes all local gates: 2,846 focused, 1,987 budget, 12,689 shared-field and 666 cost assertions per runtime, unchanged complete compiler trees and formatting. The rejected 1.32–1.33 GB zero-state allocation is reduced to 3.15/6.29 MB at 64³. Its exact-SHA CI now passes all six jobs; complete-total composition remains required. [Evidence and phased plan](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#complete-budget-composition-and-inertia--current-energy-004-scope).

- Exact-node reuse passes canonical local acceptance on Julia 1.12.7/1.13.2: 25,091 focused, 462 shock/Aqua and 480 cost assertions per runtime, complete compiler trees (22/21 unchanged), migration and formatting. Measured large cold allocation is 50.4–50.8% of the pushed owner, with ordinary outputs/allocation unchanged. The earlier tuple-return regression is retained. Pushed as `99760f0`; its [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39147850360) passes all six jobs, including 499,865/499,866 assertions on actual Julia 1.12.7/1.13.2 with unchanged complete compiler trees (23/22). [Contract and evidence](../handoff/history/SHOCK_ENERGY_FLUX_RANGE_PLAN.md#exact-node-reuse-optimization-brief).

- Complete shock totals are pushed as `dd539da`. Its [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39146029176) passes all six jobs, including 499,511/499,512 assertions on actual Julia 1.12.7/1.13.2 and unchanged complete compiler trees (23/22). Both native versions pass all focused, resource, shock, Aqua and complete compiler comparisons. All 12 committed blobs and the remote SHA match the final promotion manifest; the held radiation work is excluded.

- Shock component range repair is pushed as `daea194`. Its [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39144368129) passes all six jobs: 491,943/491,944 assertions on Julia 1.12.7/1.13.2, formatting and all MPI ranks. Full compiler trees remain unchanged at 23/22. All 14 committed blobs and remote main matched the promotion manifest. ENERGY-009 separately tracks complete-total arithmetic.

- Complete polytropic energy is pushed as `7104c61`, with all six [exact-SHA CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39141208484) green: 474,774/474,775 assertions on actual Julia 1.12.7/1.13.2, formatting and all MPI ranks. Complete compiler trees remain unchanged at 23/22. Both native integration lanes also pass: 3,681 solver, 453 shock and 38,055 checkpoint assertions each. [Full evidence](../handoff/history/CI_RELIABILITY_PLAN.md#complete-polytropic-energy-integration).

- Algebraic dispatch/compiler correction and CI test repairs are pushed as
  `15662e1`, with [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39137529999)
  fully green: 446,514/446,515 assertions on actual Julia 1.12.7/1.13.2, formatting and all MPI ranks. Complete CI compiler trees remove the two targeted reports with no added groups. The nine-file promotion includes six checked source/test paths and
  three trackers; held radiation files are excluded. Full native/compiler
  evidence and explicit remaining gates are recorded below. No pending or
  failed run is classified as green.

- Isothermal correction `6e7fb01` is pushed to `main` with its 15 checked Julia
  source/test paths and tracker documentation. Both native versions pass 15,427
  permanent assertions plus a smoke check and 72 concrete compiler checks.
  Formatter/documentation changes preserve all 205 source/test executable syntax
  trees. [Exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39129297310)
  has finished with the fixture failure recorded below; corrected-source native broad checks pass and replacement CI acceptance stays open.
  Held radiation files are excluded. The traversal optimization is pushed as
  `5323c4d`, with its [own CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39129564503)
  fully green. Pressure correction `0d8c8e8` is also pushed with
  [its own run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39129830419).
  It passes 27,704 focused plus 1,314 independent assertions per native runtime,
  and 172/156 concrete compiler checks. Native broad acceptance continues on the final repaired source; the two failed
  historical revisions retain their exact outcomes.


- Two exact-SHA latest-Julia package jobs have failed: `0d8c8e8` has 14
  allocation-byte equality failures after 446,177 passes; `6e7fb01` has one
  uninitialized-position fixture error after 404,763 passes. The
  `6e7fb01` minimum-version job passes 404,768 assertions. The `0d8c8e8` minimum-version job has finished with 446,175 passes and 15 failures in the same two byte-equality assertions. Both historical runs remain failed. All six jobs for `5323c4d` are successful.
  TEST-002/003 track the corrections and retained logs; no billing exception
  applies. [Evidence](../handoff/history/CI_RELIABILITY_PLAN.md#october-18-failed-package-checks-and-corrections).

- **VERIFIED — CLOSURE-002:** the pushed pressure owner rejects union-element
  input/output arrays in 15 of 27 storage/coefficient combinations where the
  legacy owner succeeds. Both runtimes pass 69 witness assertions. The isolated
  first dispatch correction passes 316 storage/broadcast assertions per runtime
  but retains two full-package diagnostics. V2 restores complete compiler trees
  to the 22/21 baseline and passes concrete, threaded, allocation and Aqua
  gates on both runtimes. Each native focused suite passes 57,165 assertions. The correction and both CI test
  repairs are implemented; exact-SHA GitHub acceptance now passes in `15662e1`.
  [Evidence and correction](../handoff/history/POLYTROPIC_ENERGY_RANGE_PLAN.md#algebraic-storage-dispatch--closure-002).

- The isolated complete polytropic cold-integral component passes 273 checks on
  each native runtime, including the huge-gamma midpoint witnesses, plus 12
  compiler and 195 threaded assertions. The ordinary component passes 1,429
  numerical and 351 quality/resource/threaded checks per runtime, with 54
  measured calls allocating zero bytes. Gamma-one V4 passes 1,006 numerical,
  151 quality/resource/threaded and 28 general-resource checks per runtime.
  Canonical V3 passes 70,219 focused assertions per runtime, with unchanged
  complete compiler trees and passing concrete/concurrency gates. V4 exposes
  a 2.27 GB cumulative-allocation distinct-density case. The isolated fixed-log
  correction passes 15,086 component, 862 retained gamma-one, 120 public resource
  and 223 quality/concurrency assertions per runtime; all 24 measured public
  profiles allocate zero bytes. Canonical V5 passes 85,433 focused assertions per runtime, both complete
  compiler comparisons (22/21), 1,679 quality/Aqua and 1,608 threaded assertions
  per runtime, plus 223 direct fixed-log checks and 577 independent public
  range checks per runtime. The reviewed 20-file source/test overlay is integrated; both native broad lanes and exact-SHA GitHub acceptance now pass. [Scope and evidence](../handoff/history/POLYTROPIC_ENERGY_RANGE_PLAN.md).

- VALID-001 charge conservation passes local acceptance on **1.12.7 and 1.13.2**:
  29,113 complete solver/restart assertions, 13,268 numerical/compiler/quality
  assertions, 2,273 concurrent checks and 504 resource/oracle checks per version.
  The unchanged 1,000-step wave passes at 2.88e-12 against 1e-8. The exact tested
  source is pushed as `e9c4fa7`; [its CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38767093527)
  is fully green: 368,455/368,456 assertions on actual Julia 1.12.7/1.13.2,
  plus formatting and all MPI ranks. [Contract and costs](../handoff/history/CHARGE_DEPOSITION_CONSERVATION_PLAN.md).

- That campaign advanced to **Julia 1.13.2**, listed as the then-current stable
  release (October 14) on the [official downloads page](https://julialang.org/downloads/manual-downloads/),
  checked again October 20. Existing 1.13.1 results retain their exact tested version;
  the then-latest fully green pushed revision was `ffdb522`. Its [exact CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39150381077)
  passes all six jobs: 502,711/502,712 assertions on actual Julia 1.12.7/1.13.2,
  formatting and all MPI ranks. No billing exception is used.
  The minimum-version gate remains 1.12.7.

- Pushed revisions `afc324f`, `b73abfe`, `2330379`, and `2bc7085`
  each pass both package jobs, formatting and
  2-/4-/8-rank MPI. That revision passes 369,711/369,712 assertions on actual
  Julia 1.12.7/1.13.2. No billing exception is used.
  [Exact revisions and logs](../handoff/history/CI_RELIABILITY_PLAN.md#acceptance-run-at-afc324f).

- Pushed `240f77c` now has fully green [GitHub run 38741178196](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38741178196):
  actual Julia **1.12.7 passes 357,258 assertions** and **1.13.2 passes 357,259**;
  formatting and 2-/4-/8-rank MPI jobs also pass. Package-analysis counts are
  22/21, respectively. This establishes latest-stable acceptance for this SHA;
  later revisions retain their own pending gates.

- Pushed `4cd642c` has fully green [run 38750764319](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38750764319):
  actual Julia 1.12.7 passes 358,978 assertions and 1.13.2 passes 358,979, with
  23/22 JET reports. Formatting and all MPI ranks pass. Pushed `6ad7276` also has
  a fully green [run 38754771205](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38754771205):
  359,870/359,871 assertions on actual 1.12.7/1.13.2, with 23/22 JET reports.
  Scheduling repair `4c03c87` also has a fully green
  [run 38750474902](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38750474902):
  357,258/357,259 assertions on actual 1.12.7/1.13.2, with 23/22 JET reports.
  The later `e9c4fa7` run also passes as recorded above.
  No billing block is evidenced. [Per-revision evidence](../handoff/history/CI_RELIABILITY_PLAN.md).

- Docs revision `e339350` has fully green
  [run 39091128686](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39091128686):
  369,711/369,712 assertions on actual Julia 1.12.7/1.13.2, plus formatting and
  all MPI ranks. Revision `1150ed3` also has all six jobs green in
  [run 39093601976](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39093601976):
  369,711/369,712 assertions on actual Julia 1.12.7/1.13.2, with 23/22 JET reports.
  No billing exception is evidenced.

- The evolving-pressure implementation passes local acceptance on Julia
  **1.12.7 and 1.13.2**: 2,290 broad regression assertions, 336 resource checks,
  996 final energy/concrete/Aqua checks and 650 four-thread checks per runtime.
  Real two-rank MPI reruns pass on both. Complete final compiler report trees
  match the baseline (22/21 reports); concrete field-owner checks add no reports.
  Independent pressure physics, 3D transport, restart and rollback evidence is
  in the [implementation plan](HYBRID_ENERGY_MODEL_PLAN.md#evolving-pressure-implementation-tracker).
  The [user guide](EVOLVING_ELECTRONS.md) describes the ideal massless scope and
  positivity/timestep limits. Its example runs on both versions. Documentation
  and formatting preserve executable ASTs across all 186 candidate Julia files.
  Pushed as `013a70b`; [its exact-revision CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39097756477)
  has all six jobs green: 374,060 assertions on actual Julia 1.12.7 and 374,061
  on 1.13.2, plus formatting and all MPI ranks. Package JET counts remain 23/22.

- Completed [GitHub run 38722319490](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38722319490)
  at `55d996b` passes formatting, the 2-/4-rank MPI jobs and both package jobs:
  **352,519 assertions each**, in 66m46.4s on Julia 1.13.1 and 137m59.4s on
  1.12.7; JET reports 21/22. Its only failure is the 8-rank step's explicit
  20-minute timeout after passing checkpoint publication and moment-buffer
  validation. The bounded timeout repair and subsequent local repairs require
  acceptance in the next run; no billing block is evidenced. The combined native source passes JET
  (22/21 reports), Aqua and three concrete repair analyses on both versions.

- GitHub run [38710456393](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/38710456393)
  at `fadc03f` is not green: Julia 1.13.1 cannot resolve the JET 0.9–0.11
  constraint against the current registry; the 8-rank checkpoint publication
  test reports missing rank files. Formatting and 2-/4-rank jobs pass; the
  Julia 1.12 package job ends with 352,282 passes and five failures: four
  RayCon normalization comparisons and one KdV error-ordering assertion. JET
  and Aqua pass. No billing block is evidenced.
  The local repairs pass both native-version gates and the delayed 8-rank
  replay. Fixes `fadfbf1` (MPI ordering) and `f0c9ce9` (JET compatibility/import)
  are included in that push; final GitHub acceptance remains pending. Logs: `/tmp/hybrid-ci-38710456393-julia-latest.log` and
  `/tmp/hybrid-ci-38710456393-mpi8-artifact/mpi-smoke.log`.

- The immutable `6341c4b` full `Pkg.test()` suites pass **352,287 assertions
  each** on native Julia 1.13.1 (132m00.6s) and 1.12.7 (160m03.1s), both exit 0.
  All 266 recorded Julia and environment files per version retain their snapshot
  hashes. These snapshots include archive inference, checkpoint serialization
  and continuity repairs; later KdV, RayCon, threaded-alias and held radiation
  work are excluded. Logs: `/tmp/hybrid-full-6341c4b-julia{112,113}.log`;
  source/environment hashes: `/tmp/hybrid-full-6341c4b-manifest.json`.

- Full package suites finished at immutable `fe519e9`, each with a separately
  resolved native environment. Julia 1.13.1 passes **338,415 assertions** in
  55m10.4s (exit 0). Julia 1.12.7 passes **338,414**, with one failed JET gate in
  68m53.2s (exit 1): 31 reports exceed the unchanged ceiling of 30. These include
  the electromagnetic field-energy and serial-publication fixes. Logs:
  `/tmp/hybrid-full-fe519e9-julia112.log` and
  `/tmp/hybrid-full-fe519e9-julia113.log`; snapshot hashes are in
  `/tmp/hybrid-full-fe519e9-manifest.json`. Later continuity and checkpoint
  serialization repairs, and uncommitted radiation work, are excluded.
  JET-002 tracks the failed integration gate; latest-version success does not
  establish that the minimum-version suite is green.
- The immutable `d2c3da7` full package suite passed **294,035 assertions** on
  each of Julia 1.13.1 (62m33.3s) and Julia 1.12.7 (82m43.6s); both processes
  exited successfully. The real two-rank MPI run also passed and exited successfully.
  Each version resolves its own environment. Logs:
  `/tmp/hybrid-full-d2c3da7-julia112.log`,
  `/tmp/hybrid-full-d2c3da7-julia113.log`,
  `/tmp/hybrid-full-d2c3da7-mpi2-julia112.log`. These runs include the clock,
  public-drift and moment-buffer repairs; later work is excluded.
- Starting revision: `905ea1b`; clean worktree; remote `main` matched that revision.
- Inspected package exports, manifests, CI, contribution rules, README, tests,
  validation catalog, hybrid integrators, coupling kernels, and checkpoint paths.
- At the initial audit, native gates used Julia 1.12.7 and 1.13.1. Later
  campaigns used 1.13.2 and 1.13.3. CI includes the minimum supported minor
  (1.12) and the moving latest stable version (`1`).
- Initial full suites were started in the live worktree on Julia 1.13.1 and
  1.12.7. Concurrent test/code edits mean these runs cannot prove the final
  revision; both were stopped through their own launch sessions after this was confirmed.
  Final full-suite checks use immutable checkouts. The initial 1.13.1 SHA
  compatibility finding is fixed; HDF5 and PencilFFT extensions have now
  precompiled successfully in both fresh version runs.
- Full package suite at fixed `1138317` on Julia 1.13.1: **106,662/106,662 tests
  passed**. Julia 1.12.7: **106,661 passed, 1 failed**; the sole failure was
  the JET report-count gate (31 findings against a ceiling of 30). The checkpoint
  inference repair passes focused JET checks on both versions without increasing
  the ceiling. Full-suite runs at immutable `c76e39c` passed **117,438/117,438
  tests on each of Julia 1.12.7 and 1.13.1** (48m56.7s and 37m37.6s respectively;
  both processes exited successfully). Later fixes have separate focused
  evidence and still require a final integrated run. Logs:
  `/tmp/hybrid-full-1138317-julia112.log` and `/tmp/hybrid-full-1138317-julia113.log`.
  New-run logs: `/tmp/hybrid-full-c76e39c-julia112.log` and
  `/tmp/hybrid-full-c76e39c-julia113.log`.
- Full package suite at immutable `67f01b7` on Julia 1.13.1 finished with
  **131,350 passed and 1 failed** in 81m34.8s. The collision rollback assertion
  compared uninitialized position storage containing `NaN` with `==`;
  `test/test_collisions.jl:653` and `src/particles/particle_set.jl:59` identify
  the fixture and allocation contract. The deterministic fixture repair passes all 512 collision assertions on
  each Julia version (`/tmp/hybrid-collision-fixture112.log` and
  `/tmp/hybrid-collision-fixture113.log`). The Julia 1.12.7 run passed all **131,351 assertions** in 95m08.0s and exited successfully. Logs:
  `/tmp/hybrid-full-67f01b7-julia112.log` and
  `/tmp/hybrid-full-67f01b7-julia113.log`. These snapshots include serial
  multispecies core/restart/diagnostics but exclude later AMR geometry,
  guiding-centre position, alias and MPI collection repairs.
- Julia 1.13.1 quick validation at fixed revision `b200c76`: **150/150 metrics
  passed across 20 cases**, no skipped results. Command:
  `julia +1.13.1 --project=validation validation/run_validation.jl --quick --no-plots`.
  Evidence: `/tmp/hybrid-validation-b200c76.log` and
  `/tmp/hybrid-validation-b200c76-results/artifacts/validation_summary.csv`.
- Julia 1.13.1 full electromagnetic suites at fixed `b62da7b`: **7,707/7,707
  assertions passed** across 40 test sets, including the new subcycling and
  Float32 cases. Log: `/tmp/empic-subcycling-b62da7b-julia113.log`.
- Julia 1.13.1 combined I/O, reproducibility and MPI checks at fixed `9856971`:
  **4,820/4,820 assertions passed** across 44 test sets. This includes the new
  two-species EM restart implementation. Log: `/tmp/hybrid-io-9856971-julia113.log`.
- CI run `38414172669` passed formatting and real MPI smoke at 2, 4, and 8 ranks.
  Its package suites were superseded by subsequent required pushes. Local full
  suites continue independently of push-triggered CI cancellation.
- Aqua passed all 9 quality checks on Julia 1.13.1 at `b62da7b`;
  the full JuliaFormatter 1.0.62 scan passed too.
- Baseline kernel harness: derivative 2.67 µs / 0 B; CIC deposit 305.29 µs for
  12,800 particles; hybrid step 1.54 ms for 3,200 particles. These are local
  measurements, not portable performance targets.
- Fused vector gather: all 304 deposition/gather assertions passed on
  Julia 1.12.7, including exact scalar equivalence and zero allocation. The repository benchmark
  measured 2.41–3.28× speedups against three scalar gathers with zero bytes allocated in
  every 1D–3D/NGP/CIC/TSC case. Hybrid and CAM-CL regression suites also passed.

## Audit coverage matrix

Each row requires domain/algorithm, implementation/error-path, resource, and
performance review. “Pending” means no current-run completion claim.

| Surface | Current work | Evidence needed to close |
| --- | --- | --- |
| Grids and spectral operators | Inventory complete; detailed pass pending | Manufactured solutions, boundary/Nyquist contracts, dependency tests |
| Particle storage/loading/pushers/boundaries | Coupling and step timing traced; remaining pass pending | Conservation, order, boundary maps, particle identity, invalid state |
| Deposition/gather/moments | Vector gather optimization verified; moment audit remains open | Adjointness, all shapes/dimensions/types, scalar equivalence, allocations |
| Electron closures and Ohm law | Integration traced; detailed pass pending | Tensor/force oracles, conservation budgets, dissipative terms |
| Hybrid/CAM-CL integration | Variable-step repair verified, including coupled-field convergence | Analytic timing, temporal order, subcycles, restart, MPI equivalence |
| Electrostatic/electromagnetic PIC | Timing, subcycling and restart verified; remaining audit open | Constant-force trajectory, Maxwell waves, charge continuity, mobile species |
| Hall-MHD, gyrokinetics, AMR | Hall-MHD domain/transaction/performance pass completed with no further confirmed defect; gyrokinetic position repair verified; AMR independent dyadic and finite-volume pass verified | Integrate latest Hall fixes into final full suites; reduce measured gyrokinetic costs and assess extreme BigFloat resource bounds |
| Collisions and radiation | Prior fixes exist; fresh pass pending | Conservation/rates, sampling, unequal weights, numerical robustness |
| Shocks/injection/campaigns | Inventory complete; detailed pass pending | RH laws, inflow flux, multidimensional/restart and published comparisons |
| Diagnostics and ray/Raycon solvers | Inventory complete; detailed pass pending | Independent references, units, transport/conversion invariants |
| Checkpoints/archives/field I/O | Independent audit active; defects confirmed | Configuration identity, exact bytes/checksums, atomic failure, restart |
| Threads/MPI/distributed FFT/GPU | Interfaces inspected; full pass pending | Real multirank tests, backend equivalence, ownership, hardware benchmarks |
| Packaging/quality/examples/validation | Full suites pass 117,438 assertions on each Julia version at `c76e39c`; later changes have focused checks | CI-version tests, Aqua/JET findings, formatting, examples, validation cases |

## Verified findings and fixes

| ID | Finding / acceptance criterion | State | Evidence / next action |
| --- | --- | --- | --- |
| PERF-001 | Vector gather repeats the same stencil three times | Pushed (`58fa769`) | 304 focused assertions plus hybrid/CAM-CL suites pass; reproducible speed/allocation comparison in `benchmark/benchmarks.jl` |
| IO-001 | `save_run` rejects its own valid dictionary output | Pushed (`d1db13d`) | Exact serialized bytes hashed under schema 4; 159 metadata/archive/field/async assertions pass, including cross-process and corruption cases |
| TIME-001 | ES/EM PIC accepts changed `dt` but uses the wrong half-step interval | ES pushed (`def6548`); EM pushed (`66ae6f3`) | ES suite passes including 180 new assertions; full EM suites pass 5,530 assertions; variable-step Maxwell/gyro convergence and charge/Gauss checks pass |
| IO-002 | Same-grid checkpoint silently accepts different model parameters | Pushed (`236d5d9`) | Restore saved model/shape parameters, reject incompatible concrete types; custom mutable configuration and alias tests pass |
| IO-003 | Truncated field file allocates declared payload before checking available bytes | Pushed (`c7b1c6f`) | 76 field/async/metadata assertions pass, including malformed extents, bounded allocation, empty and 0D arrays |
| IO-004 | HDF5 silently writes incorrect values from column-gapped views; range-backed arrays throw | Pushed (`b228b3f`) | 61 extension assertions pass, covering exact data/type/shape, contiguous-buffer identity and error recovery |
| TIME-002 | Hybrid/CAM-CL/MPI use incorrect kick interval after changing dt | Pushed (`236d5d9`) | 277 phase/convergence/MPI assertions; hybrid/CAM-CL/MPI regressions and real 2-rank suite pass; fixed-step comparison with original code is bitwise equal |
| IO-005 | Checkpoint restore fails on matching-length particle views and can partially mutate destination | Pushed (`236d5d9`) | 271 checkpoint/archive assertions pass, including 60 view/unsupported-resize assertions |
| PKG-001 | SHA compatibility excluded Julia 1.13’s bundled SHA 1.0 | Pushed (`4b5611d`) | Installed-version compatibility check plus 60 metadata assertions pass on each of Julia 1.12.7 and 1.13.1 |
| RESTART-001 | CAM-CL lacked checkpoint/archive methods and requires persistent magnetic state | Pushed (`1138317`) | 710 checkpoint/archive/MPI assertions pass, including 1D–3D, Float32/64, phase resets, edited fields, timestep/subcycle changes, malformed-state rejection, and exact continuation |
| CI-001 | Only Julia 1.12 was exercised; the test pipeline could mask failures | Pushed (`68b854d`) | YAML/matrix/artifact wiring checks pass; explicit CI Bash returns 1 for failed pipelines and 0 for successful ones; full version suites running separately |
| FORMAT-001 | Three files failed CI's JuliaFormatter 1 formatting rules | Pushed (`cf53bc4`) | Read-only scan with JuliaFormatter 1.0.62 identified exactly three Julia files; formatting-only repairs are idempotent and their diff was inspected. Contributor instructions now specify the CI formatter major |
| CFL-001 | Timestep recommendation lost representable results through intermediate overflow/underflow | Pushed (`27b4c8d`) | Valid 4-cell grid of length 1e-80 returned zero instead of the 512-bit oracle's 1.4184965709927286e-162. Logarithmic evaluation passes 3,802 helper/range/coupled-stability assertions on each of Julia 1.12.7 and 1.13.1 (`test/test_phase_helpers.jl`) |
| RESTART-002 | Electrostatic PIC lacked checkpoint/archive support | Pushed (`b200c76`) | Julia 1.13 combined IO/repro/MPI: 1,194 assertions; Julia 1.12 final focused suite: 540 assertions. Covers Float32/64, 1D–3D, exact variable-step continuation, changed fields, invalid destinations, views, empty populations, and archives |
| SUBCYCLE-001 | General EMPIC lacked electron subcycling | Pushed (`c5fef77`) | Julia 1.12.7 full EM suites: 7,257 assertions; added permanent Float32 coverage: 450 assertions in a separate final-file run. Includes independent constant-field oracles, 1D equivalence, 2D/3D charge/Gauss checks, changing dt/counts, mobile-ion coupled convergence. Default n_sub=1 arrays match prior code; allocations unchanged and scale linearly with subcycles |
| GYRO-001 | Guiding-centre drift loses finite results by reconstructing perpendicular speed squared from magnetic moment | Pushed (`2eeecd6`) | Direct moment-based grad-B drift; independent 2,048-bit equations cover extreme and ordinary Float32/64 inputs, charge signs, mass, zero moment, and failed-update rollback. Fusion suite: 256 assertions passed on each of Julia 1.12.7 and 1.13.1, including 76 new assertions; warmed push remains allocation-free |
| RESTART-003 | EM PIC lacked restart/archive support for two species and their staggered phases | Pushed (`9856971`) | Julia 1.12.7 combined I/O/reproducibility: 4,692 assertions, including 3,620 EM assertions. Covers legacy/general 1D–3D, Float32/64, all shapes, mobile/immobile and relativistic/nonrelativistic runs, exact continuation, diagnostics, changing dt/subcycles, invalid-state rollback, views and empty populations. Log: `/tmp/hybrid-io-empic-final112.log` |
| HALL-001 | Final Hall-MHD projection/Ohm evaluation can throw after changing public fields | Pushed (`f1f946e`) | Candidate fields are fully evaluated before copying to the public state. 114 Hall assertions pass on each of Julia 1.12.7 and 1.13.1; 108 independent before/after comparisons on 1.12 cover 1D–3D, Float32/64, three closures and projection on/off, with bitwise-equal successful steps and unchanged allocations. Failure tests compare every public field and preserve array identities. Logs: `/tmp/hall_transaction_final_tests.log`, `/tmp/hall_transaction_final_comparison.log`, `/tmp/hall-transaction-julia113.log` |
| TIME-003 | Finite solver steps overflow simulation time or wrap the integer step counter | Pushed (`f437600`) | Shared preflight covers hybrid, CAM-CL, Hall-MHD, both EM families and MPI. Clock and variable-step regressions pass 953 assertions on each of Julia 1.12.7 and 1.13.1; covers 1D–3D, Float32/64, moving particles, evolving fields, whole-state rollback, zero steps, Int boundary and EM substep rounding. Logs: `/tmp/hybrid-clock-final112.log`, `/tmp/hybrid-clock-final113.log` |
| JET-001 | Dynamic checkpoint field names widen inference to unrelated fields; Julia 1.12 full-suite JET gate fails | Pushed (`c76e39c`) | Typed field bundles and explicit ion-presence branches retain the existing schema. Frozen repair: JET reports 24 on Julia 1.12 and 22 on Julia 1.13, both below the unchanged ceiling of 30; no checkpoint reports. Concrete capture/validate/restore checks report zero across six families on both versions. I/O/repro: 4,692 assertions pass; eight serialized fixtures remain byte-identical. Logs: `/tmp/hybrid-io-typed-fields-*.log` |
| HALL-002 | Hall-MHD rejects stationary density exactly at the shared Ohm-law floor | Pushed (`d950dde`) | Inclusive bound matches the floor operation. Hall suite: 402 assertions pass on each of Julia 1.12.7 and 1.13.1; 288 new assertions cover exact/adjacent representable densities, three closures, 1D–3D, Float32/64, unchanged stationary fields and rejected-state rollback. Logs: `/tmp/hall_inclusive_floor_julia112.log`, `/tmp/hall_inclusive_floor_julia113.log` |
| HALL-003 | Final magnetic projection can produce an infinite electric field that Hall-MHD accepts | Pushed (`f96502c`) | Validate final E before committing candidate fields. Hall suite: 558 assertions pass on each of Julia 1.12.7 and 1.13.1; 156 new checks include unchanged rejected state, an unprojected retry and a finite projected neighbor. Independent comparison: 108 successful steps match prior fields/clock exactly, with unchanged allocations. Projected nonfinite B is already rejected by the spectral curl input guard (16 additional checks). Logs: `/tmp/hall_final_e_final_julia112.log`, `/tmp/hall_final_e_final_julia113.log`, `/tmp/hall_final_e_final_comparison.log`, `/tmp/hall_projected_b_guard.log` |
| RESTART-004 | Hall-MHD has no checkpoint/archive interface and carries inactive stage history | Pushed (`5c47d75`) | Add no-particle methods preserving all public fields and the retained stage `lapJ`. Focused Hall tests: 2,418 assertions on each Julia version; combined I/O/repro on 1.12: 7,110 assertions. Covers Float32/64, 1D–3D, three closures, initialization/live states, model changes, mutable closure ownership, array identity, rejection rollback and exact continuation. JET remains 24 reports on 1.12 and 22 on 1.13; Hall capture/validate/restore concrete analysis has zero reports. Logs: `/tmp/hybrid-io-hall-regressions112.log`, `/tmp/hybrid-io-hall-focused113.log` |
| GYRO-002 | Parallel velocity loses representable results by rounding field projection, force, acceleration and final addition separately | Pushed (`e9991e9`) | Compensated binary factors retain the complete expression; exact rational evaluation handles uncertain cancellation/range boundaries. Fusion: 550 assertions pass on each Julia version; 59,623 independent certificate/range/physical assertions pass on 1.12, including Float16 residual-underflow witnesses. Measured nonstationary and certified-equilibrium paths allocate 0 B; an uncertified mass=3 equilibrium still allocates 8,296 B. Local nonstationary latency increased about 20%; certified-equilibrium latency increased 36–44%. Logs: `/tmp/gyro_certified_final_112.log`, `/tmp/gyro_certified_final_latest.log`, `/tmp/gyro_certified_interleaved_performance.log` |
| PERF-002 | Hall-MHD repeats forward transforms for each velocity-gradient axis | Pushed (`870b544`) | Shared gradient in 2D/3D removes 12/24 forward FFTs per RK4 step. Hall tests: 627 assertions pass on each Julia version, including independent helical-wave, fourth-order convergence and nonlinear advection oracles. 108 normal-grid trajectory comparisons are exact; extreme anisotropic scaling can round differently. Benchmark `benchmark/hall_mhd_gradients.jl`: median baseline/current CPU ratios 1.085 at 128² and 1.133 at 64³; wall results vary, including mixed 2D repeats. Allocations increase 384 B/step in 2D/3D, unchanged in 1D. Logs: `/tmp/hall_gradient_final_julia112.log`, `/tmp/hall_gradient_final_julia113.log`, `/tmp/hall_gradient_final_comparison.log`, `/tmp/hall_gradient_repo_benchmark.log` |
| MSPEC-001 | Hybrid/CAM-CL accept one population despite existing multispecies moment deposition | Pushed (`b57d11e`) | Serial collection initialization/evolution preserves charge-weighted shared moments and independent q/m. Both Julia versions pass 2,286 integrated assertions, including 918 new collection checks. Independent uniform orbit, Boris force balance and wave-matrix convergence pass; 180 old/new scalar states agree exactly. Latest-Julia package JET remains 22 reports; all 24 concrete collection calls have zero reports; Aqua passes 9 checks. Example passes both versions with maximum velocity error 2.162e-8. Benchmark reports 18,992–35,456 B/two-ion step on Julia 1.13; alias checks account for 9,216–19,200 B and are a measured optimization target. Scalar extraction adds 16 B in 1D and 32 B in 2D/3D on Julia 1.12; latency samples vary. Logs: `/tmp/hybrid-multispecies-reviewed112.log`, `/tmp/hybrid-multispecies-reviewed113.log`, `/tmp/hybrid-multispecies-core-jet113.log`, `/tmp/hybrid-multispecies-benchmark113.log`, `/tmp/hybrid-multispecies-scalar-comparison.log` |
| AMR-001 | General scale division introduces nonzero curvature on exact affine profiles | Pushed (`d23dec5`) | Power-of-two normalization and a TwoSum rounding certificate preserve exact curvature; uncertain cases use the existing Rational fallback. BigFloat stored precision is retained, with directed rounding handled exactly. New tests: 7,223 assertions; existing AMR: 62, on each Julia version. Additional 166,013 independent oracle assertions pass on 1.12. Ordinary Float32/64 reductions allocate 0 B; measured local latency rises 19–26%. Logs: `/tmp/amr_curvature_final_julia112.log`, `/tmp/amr_curvature_final_julia113.log`, `/tmp/amr_curvature_final_resources.log`. Geometry and prolongation have separate confirmed findings; the AMR audit remains open. |
| RESTART-005 | Multispecies hybrid evolution requires ordered population restart and archives | Pushed (`ecb8c86`) | Shared capture/restore preserves all species and Hybrid/CAM-CL phase. Full I/O/repro on 1.12: 8,694 assertions; focused final-file collection suite on 1.13: 1,584 assertions, including 144 continuation configurations. Malformed later populations, shared empty storage and incompatible destinations reject before mutation; independent source/destination views and typed empties work. Final production JET remains 24/22 reports on 1.12/1.13, with zero reports in all 12 concrete scalar/collection I/O calls; eight scalar fixtures remain byte-identical. Logs: `/tmp/hybrid-io-collection-verified-regressions112.log`, `/tmp/hybrid-io-collection-handoff-focused113.log`, `/tmp/hybrid-io-collection-verified-jet112.log`, `/tmp/hybrid-io-collection-v4-jet113.log`. Hybrid clock and EM empty-alias repairs remain separate confirmed follow-ups. |
| MSPEC-002 | Collection energy/momentum budgets are absent; empty collection momentum fails | Pushed (`67f01b7`) | Extend canonical budgets and kinetic reduction; preserve heterogeneous nonempty momentum collections. Both Julia versions pass 1,098 diagnostics/regression assertions with independent 512-bit physical sums, all closures/inertia, unequal masses/weights, views and typed empties. Latest-Julia JET remains 22 package reports, all 24 concrete diagnostic calls have zero reports; Aqua passes 9 checks. Warmed energy/momentum particle reductions allocate 0 B for Float32/64 in 1D–3D. Logs: `/tmp/hybrid-multispecies-diagnostics112.log`, `/tmp/hybrid-multispecies-diagnostics113.log`, `/tmp/hybrid-multispecies-diagnostics-jet113.log`. |
| AMR-002 | Cell centers lose finite coordinates through intermediate overflow and rounded half-cell indices | Pushed (`06b637a`) | Complete-coordinate fused evaluation with exact half-index bounds and Rational fallback; Float16 widens to Float64 to avoid double rounding. Both Julia versions pass 9,388 AMR assertions, including 2,103 geometry checks. Additional 250,242 exact-oracle assertions pass on 1.12. Ordinary Float16/32/64 center calls allocate 0 B; local varying-index measurements show no regression. Logs: `/tmp/amr_center_final_julia112.log`, `/tmp/amr_center_final_julia113.log`, `/tmp/amr_center_resources.log`. Prolongation repair evidence follows. |
| AMR-003 | Premature slope rounding erases representable reconstructed children | Pushed (`c083043`) | Complete-child reconstruction shares the curvature rounding certificate; uncertified results use exact stored inputs. Julia 1.12.7 passes 710,102 assertions: 15,198 permanent/existing and 694,904 additional exact-oracle checks. Julia 1.13.1 passes the same 15,198 permanent/existing assertions. This includes both sides of the smallest-normal boundary. Ordinary measured profiles allocate 0 B; extreme cancellation allocates 4,096–8,664 B and boundary fallback 2,120–3,144 B. Logs: `/tmp/amr_prolong_boundary_final_julia112.log`, `/tmp/amr_prolong_boundary_final_julia113.log`, `/tmp/amr_prolong_boundary_final_cpu_resources.log`, `/tmp/amr_prolong_boundary_cold_resources.log`. Stored-precision restriction evidence follows. |
| AMR-004 | Restriction loses stored BigFloat bits before cancellation at lower working precision | Pushed (`ffb23ae`) | Complete dyadic averages retain both child operands. Each Julia version passes 15,468 permanent/existing AMR assertions; 1.12 additionally passes 186,072 independent exact averages and 101 public finite-volume/convergence/ownership/failure checks. Ordinary hardware restriction allocates 0 B; retained BigFloat samples allocate 3,064–12,008 B. Logs: `/tmp/amr_restrict_final_julia112.log`, `/tmp/amr_restrict_final_julia113.log`, `/tmp/amr_restrict_resources.log`, `/tmp/amr_final_public_audit.log`. Public finite-volume checks passed; a later dependency audit found AMR-005. Arbitrary BigFloat exponent-span resource use has not been validated. |
| AMR-005 | Exact-output conversion can round twice through ambient BigFloat precision | Pushed (`e5b082a`) | Shared integer quotient/remainder conversion rounds Float16/32/64 directly, independent of ambient BigFloat settings; BigFloat materialization preserves exact operands and caller rounding. AMR centers, curvature, prolongation and restriction use the shared owner. Corrected independent dyadic/neighbor oracles pass 1,196,587 assertions on Julia 1.12.7 and 65,268 on 1.13.1; 40 concrete JET calls per version have zero reports. The isolated 1.12 package analysis has 26 reports against the unchanged ceiling of 30 (`/tmp/shared_exact_jet_package112.log`); a count within the gate does not classify each report. Ordinary hardware AMR paths remain 0 B; extreme prolongation measures 4,096/4,768/10,272 B for Float16/32/64. Bounded stored-BigFloat samples measure 25,088–112,640 B; arbitrary exponent-span resources remain unverified. Logs: `/tmp/shared_exact_final_julia112.log`, `/tmp/shared_exact_final_julia113.log`, `/tmp/shared_exact_amr_jet112.log`, `/tmp/shared_exact_amr_jet113.log`. Gyro migration is a separate pending change. |
| IO-006 | Shared empty storage escapes alias checks and couples particle resize/write operations | Pushed (`9397d9b`) | Canonical alias checks trace data parents and mutable view indices for empty storage, retaining disjoint nonempty views. Final focused suites pass 1,752 assertions on each Julia version; broad 1.12 regressions pass 4,073 across 51 testsets. Original corruption repros pass 4/4. Package JET remains 24/22, with zero findings in all 48 concrete calls on each version. Two-population validation allocation falls from 9,216–19,200 B to 3,456–7,040 B across 1D–3D; cross-population helper remains 0 B. Logs: `/tmp/hybrid-empty-alias-v3-regressions112.log`, `/tmp/hybrid-empty-alias-handoff-focused113.log`, `/tmp/hybrid-empty-alias-v3-jet112.log`, `/tmp/hybrid-empty-alias-v3-jet113.log`, `/tmp/hybrid-empty-alias-v3-allocation.log`. Intra-population checkpoint aliasing and clock validation remain separate confirmed repairs. |
| MSPEC-003 | MPI hybrid APIs lack ordered ion collection evolution | Pushed (`ac88424`) | Canonical raw moment/push/predictor stages serve serial and MPI paths; collection preflight is collective. Final frozen v3: Julia 1.13.1 real 2-rank collection tests pass 48,049 assertions per rank; 1.12.7 real 8-rank suite passes, including 13,993 collection assertions per rank. Earlier v2 real 4-rank suite passed 25,329 collection assertions per rank; v2 integrated serial/MPI regressions pass 95,567. Scalar before/after comparisons preserve 180 serial and 72 MPI states exactly. Latest-Julia package JET at v2 has 20 reports and Aqua passes all 9 checks; final v3 concrete calls execute successfully with zero init/moment/nonmigrating reports and the same two Serialization reports as the scalar migration baseline. Density-floor narrowing and scratch alias regressions are covered. Two-rank benchmark smoke at 256 proton +128 alpha particles per rank measures 125,376 B maximum local allocation per two-ion step; this is not cluster scaling evidence. Logs: `/tmp/hybrid-multispecies-mpi-v3-2rank113.log`, `/tmp/hybrid-multispecies-mpi-v3-8rank112.log`, `/tmp/hybrid-multispecies-mpi-v2-integrated112.log`, `/tmp/hybrid-multispecies-mpi-v3-concrete-jet113.log`, `/tmp/hybrid-multispecies-mpi-v3-benchmark-2rank113.log`. Distributed collection restart is now verified in MPI-002. |
| MPI-001 | A destination validation failure on one rank leaves other checkpoint destinations restored | Pushed (`230fd58`) | VERIFIED: the baseline two-rank probe changes rank 0 while rank 1 rejects a non-resizable view (`/tmp/hybrid-mpi-restore-collective-probe.log`). Canonical restore preflight now finishes collectively before mutation. Final real two-rank tests pass on both Julia versions: 216 assertions on the failing rank and 258 on the healthy rank, including missing/corrupt files, incompatible state, unchanged destinations and successful continuation. Serial restore/repro/MPI regressions pass 2,342 assertions across 40 testsets on 1.13.1. Package JET has 24/22 reports on 1.12/1.13; all 30 concrete calls execute successfully on each. Latest Julia has zero concrete reports. Eight CAM-CL calls on 1.12 retain three reports each, exactly matching the unchanged baseline; no permanent gate was weakened. Logs: `/tmp/hybrid-mpi-restore-v2-2rank112.log`, `/tmp/hybrid-mpi-restore-v2-2rank113.log`, `/tmp/hybrid-mpi-restore-v2-serial113.log`, `/tmp/hybrid-mpi-restore-v2-jet112.log`, `/tmp/hybrid-mpi-restore-v2-jet113.log`, `/tmp/hybrid-mpi-restore-baseline-jet112.log`. The first test snapshot incorrectly compared copied Ref identities; final tests compare values. This preflight guarantee does not cover failures during subsequent allocation/copy. |
| GYRO-003 | Position loses finite updates by rounding drift, displacement and coordinate terms separately | Pushed (`109fe7a`) | Complete scaled displacement retains streaming, electric, magnetic-gradient and curvature terms through the final coordinate addition; exact fallbacks use the shared conversion owner. Each Julia version passes 2,422 fusion assertions; independent oracles add 157,888 on 1.12.7 and 245,045 on 1.13.1. Each version passes 60 concrete JET calls with zero reports and 76 runtime checks; matched package analysis retains 24 reports. All 16 measured ordinary hardware cases remain 0 B. Alternating local batches measured mixed-field costs 30–76% higher than `e9991e9`; equilibrium costs range from 21% lower to 17% higher. These shared-machine timings are not portable limits; further optimization remains open. Bounded retained-BigFloat pushes allocate 88,120–121,800 B; arbitrary exponent-span resources are unverified. Logs: `/tmp/gyro_shared_frozen_regressions112.log`, `/tmp/gyro_shared_frozen_regressions_latest.log`, `/tmp/gyro_shared_final_jet112.log`, `/tmp/gyro_shared_final_jet_latest.log`, `/tmp/gyro_shared_final_performance100k_settled.log`, `/tmp/gyro_shared_final_bigfloat_allocations.log`. Public drift and ring-averaging follow-ups remain open. |
| TEST-001 | Collision rollback test compares uninitialized positions containing NaN | Pushed (`44f749f`) | VERIFIED: the 1.13.1 full milestone log shows identical position vectors containing NaN failing `==`; the ParticleSet constructor allocates positions with `undef`. Initialize the fixture explicitly without changing the rejection or unchanged-state assertions. The full collision file passes 512 assertions across 32 testsets on each Julia version. Logs: `/tmp/hybrid-full-67f01b7-julia113.log`, `/tmp/hybrid-collision-fixture112.log`, `/tmp/hybrid-collision-fixture113.log`. A new integrated run is still required. |
| TEST-002 | Pressure resource gate equates allocator byte capacities with invariant allocation work | Pushed (`15662e1`); exact-SHA CI green | VERIFIED: `0d8c8e8` latest/minimum Julia CI records 14/15 failures only in two exact-byte equality assertions. Full allocation-call counters are unchanged in the displayed repeated samples. The replacement compares every allocation counter against compressed scalar work, retaining all numerical and zero-byte controls. [Evidence and contract](../handoff/history/CI_RELIABILITY_PLAN.md#october-18-failed-package-checks-and-corrections). |
| TEST-003 | EMPIC subcycling fixture initializes weight but leaves position undefined | Pushed (`15662e1`); both full native files and exact-SHA CI pass | VERIFIED: `6e7fb01` latest-Julia CI records one setup error after 404,763 passes. Constructor and validator identify undefined position storage and the finite-position check. Initialize the one test particle at the origin; preserve all rejection/rollback assertions and test deliberately poisoned storage. [Evidence](../handoff/history/CI_RELIABILITY_PLAN.md#october-18-failed-package-checks-and-corrections). |
| MOM-001 | Particle weights used as moment scratch are silently overwritten | Pushed (`d2c3da7`) | VERIFIED: baseline scratch aliasing changes weight 0.4 to 9.6 and bulk velocity (2, 3, 4) to (2, 6, 24). Shared output/scratch preflight now precedes mutation in serial and MPI moment APIs. Final focused tests pass 1,956 assertions on each Julia version; real two-rank tests pass 264 per rank on each. An earlier fixture error is recorded in the [repair plan](MOMENT_STORAGE_PLAN.md), alongside 2,145 passing neighboring assertions and the unchanged allocation gate. Package JET has 24/22 reports; all 36 concrete calls per version have zero reports and 72 analysis/runtime checks pass. Matched old/new results pass 288 checks exactly; all 18 warmed cases allocate 0 B, with paired local latency ratios 0.80–1.24. Logs and exact coverage are in the plan. |
| IO-007 | Overlapping components within one particle population corrupt checkpoint restoration | Pushed (`5af7a73`) | VERIFIED: the old EMPIC restore overwrites saved positions (0.2, 0.4) with velocities (0.6, 0.8); the final candidate rejects before mutation. A shared allocation-free component predicate now serves checkpoint and hybrid collection validation. Julia 1.12.7 broad IO/repro/collision/collection/diagnostic regressions pass 15,871 assertions across 101 testsets; Julia 1.13.1 final focused coverage passes 3,220, including every component pair, empty arrays, mutable view indices, later ion failures and exact view continuation. All 96 concrete JET calls per version have zero reports; package reports and leaf diagnostics match the 9397d9b baseline exactly (26/24). Warm validation measures 0 B across Float32/64, 1D–3D and concrete/erased storage types. Logs: `/tmp/hybrid-intra-alias-original-baseline113.log`, `/tmp/hybrid-intra-alias-original-fixed113.log`, `/tmp/hybrid-intra-alias-v3-regressions112.log`, `/tmp/hybrid-intra-alias-v3-focused113.log`. Shared clock validation and configuration-to-particle aliases remain separate follow-ups. |
| PIC-001 | The general EMPIC continuity diagnostic suppresses changes in total charge | Pushed (`43b6587`) | VERIFIED: 12 Float32/64, 1D–3D, odd/even baseline cases report zero for a uniform charge increment whose normalized residual is one (`/tmp/empic_dc_residual_probe112.log`). Retain true DC while excluding only derivative-null non-DC modes. Both Julia versions pass 3,923 assertions across all 10 complete affected caller testsets. An existing transverse-wave test was corrected: it retains the original non-DC relative bound and adds a density-scale absolute charge bound with an injected DC negative control; its frequency and Gauss checks are unchanged. Six concrete JET analyses have zero reports and 12 runtime assertions pass on 1.12. Warm allocations are unchanged in all six measured type/dimension cases. Logs: `/tmp/empic_dc_final_callers112.log`, `/tmp/empic_dc_final_callers113.log`, `/tmp/empic_dc_jet112.log`, `/tmp/empic_dc_resources_before.log`, `/tmp/empic_dc_resources_after.log`. |
| IO-008 | Hybrid checkpoint state accepts a nonfinite or negative clock that cannot advance | Pushed (`ba7da29`) | VERIFIED: 24 baseline clock cases restore successfully and then fail a positive step (`/tmp/hybrid-clock-baseline-probe.log`). The shared clock validator now rejects invalid time before save/restore. Each Julia version passes 1,590 focused assertions across nine family/layout variants, valid origins, exact continuation, archives and unchanged destinations. Julia 1.12 neighboring regressions pass 8,413 assertions across 46 testsets. Package JET reports 24/22 on 1.12/1.13 against the unchanged ceiling of 30; all 20 concrete clock checks per version have zero reports. Logs: `/tmp/hybrid-clock-v1-regressions112.log`, `/tmp/hybrid-clock-v1-jet112-native.log`. MPI save/load reach the shared validator; distributed invalid-clock save coordination is not covered by this slice. |
| GYRO-004 | Public drift helpers lose finite cross components through independent field normalization | Pushed (`3dd9f24`) | VERIFIED: tiny components disappear and a near-parallel cross differs by about 11.8% (`/tmp/gyro_public_drift_repro112.log`). Raw cross terms now retain their complete physical coefficient. Each Julia version passes 221,373 fusion, exact-range, physical and retained-precision assertions plus 165 mixed-input checks. All 88 concrete JET calls per version have zero reports and 104 runtime assertions pass; the fresh Julia 1.12 package gate has 24 reports against the unchanged ceiling of 30. Ordinary Float32/64 calls remain 0 B, but paired local normal-case latency is 1.90–4.25× the baseline; extreme fallbacks allocate 11,112–26,216 B. This correctness repair is not an optimization claim. Logs: `/tmp/gyro_public_drift_frozen_regressions112.log`, `/tmp/gyro_public_drift_frozen_regressions_latest.log`, `/tmp/gyro_public_drift_clean_jet_package112.log`, `/tmp/gyro_public_drift_clean_concrete112.log`, `/tmp/gyro_public_drift_compiler_resources_latest.log`, `/tmp/gyro_public_drift_performance112_run2.log`. Ring averaging and measured cost reduction remain open. |
| MPI-002 | Failed MPI save can destroy the previous rank file; collection restart is absent | Pushed (`aba03a9`) | VERIFIED: generation publication preserves the previous checkpoint on recoverable pre-publication failures; ordered collection restart shares serial validation and restore. Both-version real two-rank tests pass 360 continuation checks per rank and final 30 restore-failure +48 publication checks per rank. The complete two-rank Julia 1.12 suite passes. Schema 1 compatibility, external symlink ownership, cleanup error preservation and successful retries are covered. Warmed resource checks pass 120 assertions with no accumulating generations. Package JET is 26/25 against unchanged ceiling 30; all 24 concrete calls per version execute. [Plan and evidence](../handoff/history/MPI_CHECKPOINT_PLAN.md) classify the reports and scope limitations. |
| PIC-002 | Finite light speed and finite curl lose representable Maxwell updates through intermediate range loss | Pushed (`0f53361`) | VERIFIED: the baseline zero-field vacuum acquires nonfinite fields when squared light speed overflows. The complete-expression repair passes 9,501 EM assertions on each Julia version; all 64 ordinary configurations retain exact state and allocation counts. Julia 1.12 package JET retains 24 reports; all 16 concrete helper/ParticleSet-ion calls have zero reports. Optional-Nothing findings exactly match the baseline. [Evidence, resource costs and follow-up plan](EMPIC_RANGE_PLAN.md). |
| PIC-003 | Raw spectral curl and half intervals lose representable complete Maxwell updates | Pushed (`8e7d5be`) | Scaled derivative bands and original timestep operands cover magnetic priming/centering/advancement and electric updates. Both Julia versions pass 19,765 complete EM assertions; all 54 concrete compiler signatures have zero reports, package count matches baseline 26. All 64 ordinary states and allocations remain exact; exceptional measured steps allocate 36,040–1,359,512 B. Shared-machine timings are mixed, including specialized 1D vacuum CPU increases of 11.6–18.2%. [Evidence and limits](EMPIC_RANGE_PLAN.md). |
| PIC-004 | Squared finite wavenumbers erase nonzero Poisson/Gauss projections | Pushed (`4f4fec4`) | Shared complete-expression projection preserves finite Fourier results and exact null classification. Both Julia versions pass 27,434 ES/EM assertions; 108 concrete JET signatures each are clean, package reports match the baseline, and 146 ordinary state/allocation comparisons pass. Local vacuum timing costs remain visible; FFT/density boundaries are separate PIC-005 work. [Scope, costs and evidence](EMPIC_RANGE_PLAN.md). |
| GYRO-005 | Ring phase, geometry and sample accumulation lose finite results | Pushed (`de6151d`) | VERIFIED: the Float16 constant-one mean becomes 0.5 at 8,192 samples and zero at 70,000; 12,000 points overflow the phase. Complete geometry and streaming certified accumulation pass 268,187 assertions on each Julia version. All 118 concrete JET calls per version have zero reports; the package gate retains 24. Ordinary calls remain 0 B but measured paired latency is 3.78–20× slower; optimization remains open. [Evidence and performance plan](../handoff/history/GYRO_RING_PLAN.md). |
| PIC-005 | Density subtraction, FFT materialization and standalone residual arithmetic lose finite continuity results | Diagnostic range repair pushed (`1214234`); bounded current correction staged | Both Julia versions pass 29,113 final EM/EM1D/IO assertions, 33 concrete compiler checks and bitwise ordinary/allocation comparisons. Package findings match baseline. The staged correction retains original densities and projected coefficients through the bounded inverse domain. The staged inverse admits an exact common odd denominator within one additional potential binary band. Direct hosted qualification, spectra outside that bound and severe arbitrary-grid cancellation remain open. [Pipeline scope](EMPIC_RANGE_PLAN.md); [diagnostic contract, resources and remaining limits](../handoff/history/CONTINUITY_DIAGNOSTIC_RANGE_PLAN.md). |
| PIC-006 | Legacy transverse Nyquist subtraction overflows or loses subnormal means | Pushed (`b73abfe`); GitHub green | Both runtimes reproduce 68 range witnesses. The final source adds complex compatibility controls and passes 1,090 focused/resource/concurrency assertions. Final combined quality passes 14,100/version, with complete concrete/package reports matching unchanged source. Final complete EM/EM1D/checkpoint integration passes 29,473/version. Exact-revision GitHub CI passes 369,711/369,712 assertions plus formatting and all MPI ranks. [Contract and costs](../handoff/history/EMPIC_NYQUIST_RANGE_PLAN.md). |
| PIC-007 | Legacy longitudinal current narrows the first modal quotient before completing it | Pushed (`7b50b51`); all six exact-SHA CI jobs green | Both runtimes pass 37,916 complete EM assertions, six concrete compiler checks, unchanged complete compiler trees, 40 ordinary resource profiles and 16 exceptional profiles. [Scope and evidence](../handoff/history/EMPIC_LEGACY_CURRENT_MODE_PLAN.md). |
| PERF-003 | Ordinary gyro ring points repeat complete expansion work | Pushed (`bc7e209`) | Cached lossless alignment and compensated phase products retain fallback and exact sample-mean behavior. Both Julia versions pass 269,015 regressions and 70,308 independent geometry checks; 124 concrete calls per version have zero reports, package count stays 24 on 1.12. Measured default 16-point time falls 18–37%, retaining 0 B; three-point/fallback results are mixed and compilation costs rise. [Evidence and limits](../handoff/history/GYRO_RING_PLAN.md). |
| RR-001 | Radiation inputs can overflow during conversion and silently skip cooling | Pushed (`fdca823`) | VERIFIED: converted inputs now reject before mutation, including invalid no-op calls. Both Julia versions pass 1,810 forcing/particle/orbit assertions; all 27 concrete JET calls per version have zero reports, with package counts unchanged at 26/25. All 27 measured ordinary configurations preserve exact velocities and 0 B allocation (82 comparison checks); shared-validator error/tuple checks pass 54 on baseline and final code. [Evidence and remaining arithmetic plan](../handoff/history/RADIATION_REACTION_PLAN.md). |
| RR-002 | Radiation arithmetic loses finite cooling through intermediate overflow/underflow | Serial gates pass; concurrent failure open | VERIFIED: 12 Float32/64 cases give unchanged or zero velocities instead of finite exponential-substep results; 48 independent high-precision witness checks pass on each version (`/tmp/hybrid-radiation-baseline112.log`, `/tmp/hybrid-radiation-baseline113.log`). [Plan](../handoff/history/RADIATION_REACTION_PLAN.md). |
| RR-003 | Weak radiation drag can increase represented particle speed | Fixed in `6d9b0b74` and present on `main` | VERIFIED: The original Float16/32/64 witnesses increase stored squared speed under positive drag. The existing weak-drag suite passed 9,003 assertions on each of Julia 1.12.7 and 1.13.4 at the later forcing candidate. [Plan](../handoff/history/RADIATION_REACTION_PLAN.md) · [Hosted forcing checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47228793768). |
| REL-001 | Rounded velocity norms admit superluminal stored components | Pushed (`43881de`) | VERIFIED: shared preflight now compares exact stored components near the boundary. Both Julia versions pass 12,801 new boundary/rollback assertions and 1,810 neighboring checks; all 18 concrete compiler calls per version have zero reports, package counts remain 26/25. All 27 ordinary measured cases retain 0 B allocation; exact boundary cases allocate 3,168–3,248 B. [Plan and evidence](../handoff/history/RELATIVISTIC_VALIDATION_PLAN.md). |
| NUM-001 | Concurrent MPFR shared-cache updates corrupt BigFloat transcendental results | Native cause verified; runtime integration open | Standalone C and Julia probes reproduce wrong pi with both installed runtimes. The final C sample fails in 1/8 and 6/8 stock processes; repaired-shared and pristine-unshared controls each pass 8/8. Both temporary configurations pass fresh concurrent radiation checks on both Julia versions. Installed runtimes remain unchanged. [Prepared upstream report](../handoff/history/MPFR_UPSTREAM_REPORT.md), not submitted; [full evidence and remaining work](../handoff/history/MPFR_CONCURRENCY_PLAN.md). |
| IO-009 | Configuration links to solver storage detach during restart | Pushed | VERIFIED: capture/restore reject retained model/shape links to evolving fields, particles, clocks, FFT plans, packed buffers and dictionary backing allocations. Both Julia versions pass 8,354 final ownership checks, 15,100 neighboring checks and real two-rank MPI integration (173/165 checks); all 16 concrete JET calls per version have zero reports. [Evidence and separate serialization gaps](../handoff/history/CHECKPOINT_CONFIGURATION_PLAN.md). |
| IO-010 | Internal configuration views and native handles can detach during serialization | Pushed (`876baf7`) | Final source passes 12,950 focused assertions, 16 clean concrete compiler analyses and real two-rank MPI (296/340 checks) on each Julia version. Package reports match the earlier baseline. Preceding v4 passes 118,065 neighboring assertions/version; final shared-index extension is covered separately. All 18 standard configuration guards retain 0 B allocation. [Contract, exact snapshots, resources and limits](../handoff/history/CHECKPOINT_CONFIGURATION_PLAN.md#io-010-final-verification). |
| IO-011 | Failed serial checkpoint serialization truncates the previous checkpoint | Pushed (`fe519e9`) | Atomic publication preserves prior files across serializer/write/flush/close/rename errors and reports cleanup failures. Both Julia versions pass 23,747 neighboring assertions and 293 focused checks; four concrete compiler paths are clean and package findings match baseline. [Publication contract and resource evidence](../handoff/history/SERIAL_PUBLICATION_PLAN.md). |
| ENERGY-001 | EM field energy loses finite complete integrals through squared fields, c and cell volume | Pushed (`bef9802`) | Complete-integral cold evaluation passes 27,896 ES/EM assertions on each Julia version. All 24 concrete compiler calls per version are clean; package reports match baseline. Ordinary results stay exact and allocate 0 B; measured latency remains an optimization target. [Scope, resource investigation and evidence](../handoff/history/ENERGY_RANGE_PLAN.md). |
| ENERGY-002 | Relativistic particle energy rejects valid extreme speeds or loses finite weighted results | Included in green `240f77c` | Each native version passes 2,138 permanent assertions, existing budgets, concrete/package compiler checks, Aqua and 398 four-thread checks. Ordinary calls retain exact baseline outputs and 0 B allocation; measured larger-case overhead remains 1.247–1.986× on 1.12 and 1.426–1.846× on 1.13. The three integrated source/test files match the verified snapshot. [Plan and remaining gates](../handoff/history/ENERGY_RANGE_PLAN.md). |
| ENERGY-003 | Energy documentation equates Ohmic quadratic form with total loss and overstates reduced-inertia conservation | Documentation pushed (`2330379`); physical extensions planned | VERIFIED: source equations and 17 exact symbolic assertions give nonzero moving-ion balance terms. Existing tests cover fixed-ion inertia. Numerical APIs and forces are unchanged; a new pressure closure initially targets the ideal massless case. [Balance, witnesses and implementation boundaries](HYBRID_ENERGY_MODEL_PLAN.md). |
| ENERGY-004 | Nonrelativistic particle, hybrid magnetic and algebraic electron energies lose finite complete integrals | Kinetic/field/CGL/algebraic/inertia repairs green; complete-budget latency gates remain open | VERIFIED: 16 independent rational witness assertions and 20 additional collection/boundary assertions pass on each Julia 1.12.7 and 1.13.2 against source byte-identical to `e339350`. Includes false Inf, zero-field NaN, NaN from individually overflowing populations whose exact total is one, and finite-looking true overflow. The kinetic repair passes 12,943 numerical/resource, 2,235 integration/concrete-compiler/Aqua and 715 threaded assertions per runtime; full compiler trees match baseline. [Exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39102304110) is green in all six jobs: 386,955 assertions on actual Julia 1.12.7 and 386,956 on 1.13.2, formatting and all MPI ranks; measured certificate latency remains an optimization task. A further 72 witness assertions per runtime confirm polytropic power/ratio, isothermal pressure and CGL magnitude range losses before integration. The CGL integration now passes 15,743 numerical, 1,487 quality and 2,247 threaded assertions per runtime with unchanged complete compiler trees; its [exact-SHA CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39113547976) is green in all six jobs, with 389,341/389,342 assertions on actual Julia 1.12.7/1.13.2. The stored-pressure correction does not repair these legacy owners. [Scope and acceptance plan](HYBRID_DIAGNOSTIC_RANGE_PLAN.md). |
| ENERGY-005 | Finite rounded hybrid and electromagnetic field sums conceal true output overflow | Pushed (`5df5c38`); all six CI jobs green | VERIFIED: 16 independent rational boundary assertions pass on each Julia 1.12.7/1.13.2 against field source byte-identical to `013a70b`. Hybrid magnetic, EMPIC1D and EMPIC diagnostics return finite values below `floatmax` although the exact integral exceeds the overflow midpoint. The first shared repair fails two zero-allocation controls; the revised traversal passes 880 focused, 126 resource and 542 threaded checks per native runtime. Its solver/restart/concrete-compiler/Aqua suites pass 30,668 assertions per runtime and full compiler trees match baseline. Combined integration passes 13,907 numerical, 1,271 quality and 1,257 threaded assertions per runtime; complete compiler trees also match baseline. [Exact-SHA GitHub CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/39110639668) is green in all six jobs: 387,505/387,506 assertions on actual Julia 1.12.7/1.13.2, package JET counts 23/22, formatting and all MPI ranks. [Evidence and scope](HYBRID_DIAGNOSTIC_RANGE_PLAN.md#field-overflow-boundary--energy-005). |
| ENERGY-006 | Isothermal energy loses accuracy for large weak waves and uniform states | Pushed (`6e7fb01`); historical CI failed in TEST-003; traversal `5323c4d` green; corrected-source native gates pass | VERIFIED: on each Julia 1.12.7/1.13.2, three independent exact-moment/remainder assertions establish more than 16.08% error in the public Float32 diagnostic at 4,194,304 cells: 0.6159884 versus a complete-input enclosure near 0.7340845405043187. Source is byte-identical to `850fe46`. A separate corrected uniform-state witness passes 22 assertions per runtime and establishes 1.38%–3.97% Float32 errors outside the near-unit box; the range-only candidate certifies those inaccurate values. The bounded prototype passes 5,991 focused and 34 accuracy/resource assertions per native runtime, with zero allocations in all six measured cases; public integration remains open. [Evidence and implementation contract](../handoff/history/ISOTHERMAL_ENERGY_ACCURACY_PLAN.md). |
| ENERGY-007 | Mixed-precision polytropic gamma selects the isothermal branch after narrowing | Pushed (`7104c61`); core, broad native and all six exact-SHA CI gates pass | VERIFIED: 40 witness assertions pass on each actual Julia 1.12.7 and 1.13.2 against the density-energy owner byte-identical to `63f2420`. Six unit-density 1D–3D cases return zero although the exact stored-gamma integrals are finite and nonzero; Float64-grid and exact-gamma controls pass. [Evidence and complete repair contract](../handoff/history/POLYTROPIC_ENERGY_RANGE_PLAN.md). |
| ENERGY-008 | Shock bulk, particle and enthalpy fluxes lose finite complete values | Pushed (`daea194`); native/compiler and all six exact-SHA CI gates pass | VERIFIED: 52 baseline scalar/nodal witness assertions per runtime establish the range failures. Canonical V2 passes 17,169 permanent, 1,044 resource/cost and 462 shock/Aqua assertions per runtime, plus migration/format checks. Complete compiler trees match baseline (22/21). Earlier prototype and migration failures are retained. Ordinary latency overhead remains an optimization task. [Evidence and repair contract](../handoff/history/SHOCK_ENERGY_FLUX_RANGE_PLAN.md). |
| ENERGY-009 | Complete shock total is lost by materializing components before combining | Pushed (`dd539da`); native/compiler and all six exact-SHA CI gates pass | VERIFIED: 36 witness assertions per runtime establish NaN for complete signed-one totals and zero for a two-subnormal total. The integrated repair passes 24,737 component/total assertions, 462 shock/Aqua and 414 cost assertions per runtime. Complete compiler trees match baseline (22/21); migration, formatting and four-thread checks pass. Ordinary latency and cold-storage costs are recorded. [Contract and evidence](../handoff/history/SHOCK_ENERGY_FLUX_RANGE_PLAN.md#complete-total--energy-009). |
| ENERGY-010 | Ordinary Float32 magnetic sums lose percent-level accuracy on large grids | Pushed (`5c2796b`); all six exact-SHA CI jobs green | Both runtimes pass 21,313 combined assertions, all 164 cost profiles and complete compiler comparisons (30/27 reports). The final nine Julia files match the validated composition. [Contract and evidence](../handoff/history/MAGNETIC_ENERGY_ACCURACY_PLAN.md). |
| GROWTH-001 | Append partially grows or corrupts particle storage on nonresizable/aliased inputs | Pushed (`16c9776`); all six exact-SHA jobs green | Both Julia versions pass revised focused/integration/compiler/resource gates; original baseline retains 48 append/ionization invariant failures. Cross-species backing-storage rejection is included. [Evidence and contract](PARTICLE_APPEND_PLAN.md). |
| GROWTH-002 | Migration changes aliased weights and partially publishes invalid replacement storage | Pushed (`7c6e1e4`); all six CI jobs green | V3 passes 8,495 focused and 99,191 combined assertions per runtime, all six real MPI 2/4/8-rank runs, complete compiler comparisons and resource/output gates. [Evidence and plan](MIGRATION_STORAGE_PLAN.md). |
| CLOSURE-001 | Polytropic pressure loses finite pointwise values and has large normal-output errors | Pushed (`0d8c8e8`); historical CI failed in TEST-002; corrected-source native gates and `15662e1` CI pass | VERIFIED: 44 witness assertions pass on each Julia 1.12.7/1.13.2 against `src/electrons/closures.jl` byte-identical to `63f2420`. Six cases return Inf or zero instead of finite nonzero pressures. Two finite cases return approximately 7.389 instead of a complete-input enclosure near 2.718. The public pressure owner feeds the Ohm-law pressure gradient. [Evidence and canonical repair plan](../handoff/history/POLYTROPIC_ENERGY_RANGE_PLAN.md#pointwise-pressure--closure-001). |
| CLOSURE-002 | Concrete pressure path accepts union element types it cannot evaluate | Pushed (`15662e1`); native gates and exact-SHA CI pass | VERIFIED: 69 observations per Julia 1.12.7/1.13.2 establish 15 failures among 27 storage/coefficient combinations against `0d8c8e8`. The final correction passes 57,165 focused assertions per runtime and complete compiler trees match baseline (22/21). Solver, shock and checkpoint lanes also pass on both runtimes; all six exact-SHA GitHub jobs pass; complete CI report comparison removes only the two targeted diagnostics. [Plan and evidence](../handoff/history/POLYTROPIC_ENERGY_RANGE_PLAN.md#algebraic-storage-dispatch--closure-002). |
| VALID-001 | Validation case 20 exceeds its charge-residual tolerance | Pushed (`e9c4fa7`); GitHub green | Final source passes the unchanged wave at 2.88e-12, 504 resource/oracle, 2,273 four-thread, 29,113 complete solver/restart and 13,268 numerical/compiler/quality assertions on each of 1.12.7/1.13.2. Exact GitHub CI passes 368,455/368,456 assertions plus formatting and all MPI ranks. Final capture intentionally changes ordinary bits; raw contracts remain tested. [Evidence, costs and production brief](../handoff/history/CHARGE_DEPOSITION_CONSERVATION_PLAN.md). |
| PERF-004 | Legacy EM continuity diagnostic constructs FFT plans on every call | Pushed (`0f5b205`) | Reuses existing grid plans with 19,980 runtime assertions and 33 clean concrete compiler calls on each Julia version. Package findings exactly match baseline. All 24 measured configurations allocate 544 fewer bytes/call; timing variation is retained without a portable speed claim. [Evidence and compatibility](../handoff/history/CONTINUITY_DIAGNOSTIC_RANGE_PLAN.md#legacy-diagnostic-plan-reuse--pre-edit-brief). |
| PERF-005 | Dyadic transform digit extraction constructs rationals per component/band | Pushed (`afc324f`); GitHub green | Each version passes 1,536 differential, 1,695 quality/state and 424 resource checks per snapshot. All outputs match; exceptional public diagnostics allocate 11.74–27.19% less across the two runtimes, with ordinary allocation totals unchanged. Full compiler report trees match baseline. [Contract, measurements and limits](../handoff/history/CONTINUITY_DIAGNOSTIC_RANGE_PLAN.md#dyadic-digit-extraction-allocation--perf-005). |
| JET-002 | Julia 1.12 full-suite compiler-report gate exceeds its ceiling | Pushed (`6341c4b`); both native full suites pass | Reuse the validated archive byte-vector binding through hashing and decoding. Final focused compiler gates pass at 22/21 package reports on native 1.12/1.13, with zero concrete String/SubString loader reports. Exactly the nine loader findings disappear from the 1.12 baseline; all other leaves remain. Each version passes 234 neighboring assertions and 20 additional metadata checks; frozen full suites now pass 352,287 assertions per version. [Cause, compatibility and evidence](../handoff/history/ARCHIVE_INFERENCE_PLAN.md). |
| CI-002 | Fresh latest-Julia resolution fails and MPI publication fixture races its readers | Pushed; both package jobs and 8-rank publication checks pass | At CI-002 verification, registry resolution required JET 0.12 on Julia 1.13. The delayed 8-rank replay reproduces the missing-file failure; a pre-rename barrier passes 48 publication assertions on every rank on both native Julia versions. JET 0.12.3 passes all 3 analysis assertions (22/21 reports), 9 Aqua checks and 80 archive assertions per version; the ceiling remains 30. [Plan and GitHub status](../handoff/history/CI_RELIABILITY_PLAN.md). |
| KDV-002 | Quadratic filtering allows excluded-input and cutoff aliases | Pushed (`c5d7e94`); both GitHub package jobs pass | VERIFIED: explicit cosine inputs change by 0.00150–0.00175 despite zero projected nonlinear RHS; Nyquist cross products also leak. Strict integer-mode operand/product projection passes 61 KdV checks, two concrete compiler analyses and eight downstream metrics on both versions. New mode tests fail 14 checks against the baseline; physical accuracy thresholds remain unchanged. [Evidence and plan](../handoff/history/CI_RELIABILITY_PLAN.md#kdv-filtering-repair--pre-edit-brief). |
| RAY-001 | Magnetic finite-difference derivatives amplify unit-roundtrip perturbations | Pushed (`6a6b316`); both GitHub package jobs pass | VERIFIED: one-ulp launch changes perturb focusing by up to 4.87e-7 with the stencil versus 3.76e-13 with analytic derivatives. Both versions pass 961 complete-suite assertions and the final 10-assertion rounding block (two overlap). Existing normalized/SI and MATLAB tolerances remain unchanged; both Linux package jobs at `55d996b` now pass. [CI status](../handoff/history/CI_RELIABILITY_PLAN.md). |
| THR-007 | Threaded deposition overwrites aliased values instead of rejecting them | Included in green `240f77c` | VERIFIED: one- and four-thread probes clear aliased inputs while serial deposition rejects them unchanged. Shared preflight passes 3,012 one-thread integration and 754 four-thread assertions per native version; 24 concrete analyses are clean, JET/Aqua pass. New tests fail 324 checks on the baseline. All 18 measured ordinary cases retain exact outputs and allocations. [Plan](../handoff/history/THREADED_DEPOSITION_PLAN.md). |
| CI-003 | Eight-rank MPI job is interrupted by its 20-minute step limit | Pushed; complete GitHub run passes at `240f77c` | VERIFIED: the previous explicit deadline is replaced by a bounded 40-minute eight-rank window, retaining every test and the 20-minute 2/4-rank limits. Run `38741178196` passes all three MPI jobs; its eight-rank smoke step completes in 19m53s. Both package jobs also pass, with 357,258/357,259 assertions on actual 1.12.7/1.13.2. [Plan](../handoff/history/CI_RELIABILITY_PLAN.md#eight-rank-execution-budget--ci-003). |
| MOMENT-001 | Per-species deposition, normalization and charge scaling lose finite first moments | Included in green `240f77c` | Final arithmetic passes 1,953 permanent assertions on both native versions; the final worker-state guard has separate preflight/threaded controls on 1.12 and the full permanent run on 1.13. Concrete and fixture-loaded package JET, Aqua and ordinary baseline/resource comparisons pass. Combined species/background expressions remain separate. [Contract, gates and limits](../handoff/history/MOMENT_NORMALIZATION_PLAN.md). |
| MOMENT-002 | EMPIC species/background combination loses finite total charge | Pushed (`4cd642c`); complete GitHub run green | Both package jobs pass on actual Julia 1.12.7/1.13.2, alongside formatting and all MPI ranks. Native focused charge, solver, concurrent, neighboring, compiler and resource gates pass; all 16 ordinary cases retain bitwise results and 0 B. [Plan and acceptance gates](../handoff/history/EMPIC_CHARGE_COMBINATION_PLAN.md). |
| MOMENT-003 | EMPIC current combination loses complete values; deposition errors retain temporary positions | Pushed (`6ad7276`); complete GitHub run green | Both native versions pass 4,805 checks on the final combined charge/current source, including 892 current assertions, public steps, 70 concrete analyses and unchanged package JET/Aqua. Each also passes 1,862 existing integration assertions. Ten ordinary cases preserve exact outputs/scratch and 0 B allocation. [Contract and gates](../handoff/history/EMPIC_CURRENT_COMBINATION_PLAN.md). |
| CI-004 | Required Aqua import errors become skipped-success quality gates | Included in green `240f77c` | VERIFIED: an actual missing-Aqua baseline exits 0 with one broken test. The repaired gate passes all nine checks on both native versions; missing-package and injected import-failure probes now exit 1. Existing checks/options are unchanged. [Contract and gates](../handoff/history/CI_RELIABILITY_PLAN.md#required-aqua-gate--ci-004). |
| CI-005 | New pushes cancel unfinished checks for earlier commits | Pushed (`4c03c87`); complete GitHub run green | The group now includes commit SHA; actionlint and parsed workflow/key checks pass. Older runs retained their package jobs across subsequent pushes, and `240f77c`/`4cd642c` have since finished green. All jobs, thresholds and matrices are unchanged. [Plan](../handoff/history/CI_RELIABILITY_PLAN.md#preserve-acceptance-for-every-revision--ci-005). |
| PERF-006 | Rank classification allocates indexed labels and pencil orientation intermediates | Pushed (`b3e2eb6`); all six GitHub jobs green | V2 passes 46,188 focused checks per runtime and reduces measured complete-migration allocation by 59.68–84.19% / 47.04–76.16%, with identical outputs. Complete compiler trees match baseline locally and in CI; actual GitHub Julia versions are 1.12.7/1.13.2. [Contract](../handoff/history/RANK_CLASSIFICATION_ALLOCATION_PLAN.md). |
| COLL-001 | Ionization loses threshold, cooling and probability accuracy at floating-point boundaries | Pushed (`b251cb7`); all six CI jobs green | Final native focused, endpoint, integration, compiler and ordinary-output gates pass on both runtimes. The local full run retains its separately repaired metadata harness error. [Contract and evidence](../handoff/history/IONIZATION_ARITHMETIC_PLAN.md). |

## Completeness roadmap

These are capability gaps and assessment tasks. Inspect implementation
contracts before choosing the design. Measure acceptance after the current
source sweep. The roadmap remains open to new findings.

| Priority | Capability / gap | Plan and completion evidence | State |
| --- | --- | --- | --- |
| 1 | Reliable variable-step evolution | Correct phase state in ES/EM, hybrid/CAM-CL and MPI; preserve it in checkpoints; verify analytic trajectories and convergence | Active |
| 1 | Restart across production solvers | Hybrid, CAM-CL, electrostatic/electromagnetic PIC and Hall-MHD share capture/validation/restore infrastructure; exact continuation includes EM species and Hall retained stage history | Existing solver families and serial hybrid collections verified; boundary validation follow-ups active |
| 1 | Reproducible archives and bounded field I/O | Fix checksum representation and malformed-file allocation; cross-process and corruption tests | Active |
| 2 | Multispecies hybrid evolution | Collection initialization/stepping absence reproduced; [implementation plan](../handoff/history/MULTISPECIES_HYBRID_PLAN.md) defines shared charge moments, independent species push, restart and conservation/dispersion acceptance | Serial core, collection restart and conservation diagnostics verified; MPI collection evolution and distributed collection restart verified |
| 2 | Multispecies conservation diagnostics | Canonical reductions and budgets support typed collections and empty populations; independent particle/field/closure sums and scalar regressions pass on both Julia versions | Verified |
| 2 | Local moment accuracy under strong weighted cancellation | A 48-check Float32/64 witness retains raw non-DC error despite a correct reconciled total. Compare compensated/binned accumulation with exact spatial oracles; define ordinary rounding compatibility and require threaded, coupled and measured cost gates. [Scope](../handoff/history/CHARGE_DEPOSITION_CONSERVATION_PLAN.md#remaining-local-accuracy-boundary) | Assessment |
| 2 | Exactly conservative coupled hybrid integration | Existing explicit predictor has second-order momentum error verified against a discrete Boris oracle. Assess a coupled midpoint field/current solve with convergence, conservation and nonlinear solve-residual acceptance | Assessment |
| 2 | Evolving electron pressure integrated into steppers | Ideal massless closure includes joint B/pressure stages, rollback, MPI, persistence and explicit-pressure budgets; both native Julia gates pass. [Contract and implementation checklist](HYBRID_ENERGY_MODEL_PLAN.md#evolving-pressure-implementation-tracker) | Implemented; all six exact-revision CI jobs green (`013a70b`) |
| 2 | Multidimensional EM electron subcycling | Common EM path extended; charge-continuity, Gauss-law, species phase, coupled convergence and Float32/64 checks pass | Verified |
| 2 | Nonperiodic EM-PIC boundaries | Bounded fields, longitudinal reflection and capture, and three-component bounded Yee with terminal or earliest-drift capture have source implementations. Exact-head acceptance and broader particle/field material models remain open | CAP-002B–D open |
| 3 | Production distributed stepping | Rank-owned periodic Maxwell, ES, EM and hybrid use actual pencils. Bare ES/EM support CIC or TSC and matching or repartitioned restart. Hybrid adds evolving and conducting scalar pressure. New modes and changed layouts still need exact-candidate runtime and scaling evidence | Broader composition and acceptance open |
| 3 | Complete GPU-resident stepping | CUDA D1 Float64 has resident isothermal hybrid, electrostatic and periodic Yee electromagnetic lifecycles. Metal D1 Float32 has a resident electrostatic solver. NVIDIA and Apple execution, additional geometry and measured resources remain open | Partially implemented |
| 2 | Spatially local, interspecies Coulomb collisions | CPU cell-local self/cross collection operator and fixed-step collisional hybrid/RNG restart are implemented; broader composition, MPI/device pairing and measured costs remain open | Implemented within the scoped CPU contract; see CAP-001 below |
| 2 | Integrated implicit field advancement | Linear reference and reduced shock CN retain their scope. Separate [synchronous coupled hybrid source](IMPLICIT_HYBRID.md) implements joint velocity/B solve, work-defect report and full persistence | Bounded CPU isothermal source implemented; runtime/method acceptance, broader pressure/orbit averaging, EM and backends remain open |
| 3 | Model/geometry completeness | Assess Hall-MHD, gyrokinetic, AMR and fusion building blocks for missing end-to-end coupling before planning extensions | Assessment |
| 2 | Guiding-centre position, public drift and ring cost | Position, drift and ring correctness repairs verified. Ordinary hardware paths remain allocation-free; paired local latency increases are recorded in GYRO-003/004/005. Profile complete point construction, streaming accumulation and cross-expansion work; require unchanged exact-range certificates plus measured improvement | Correctness and ordinary-ring optimization verified; further costs remain open |
| 3 | Published validation and external comparisons | Run local validation; inspect full Preisser profile replay and external solver cases; add reproducible accuracy/cost comparisons | Planned |
| 4 | Independent final audit | Revisit every matrix row from another entry point, resolve all confirmed defects, rerun final acceptance gates | Pending |

## Capability implementation queue

The [expanded implementation plan](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md)
records checked source, canonical owners, dependencies, model contracts and
acceptance gates for every slice below. This tracker owns accepted fixes and CI;
the expanded plan owns capability staging. Both remain active.

| Capability | Owner / current state | Next acceptance milestone |
| --- | --- | --- |
| CAP-001 Local multispecies collisions | CPU operator and normwise rate scheduling landed; fixed-step isothermal composition landed | Admitted cell-complete distributed ES and EM collision sources are implemented; actual-rank acceptance, broader MPI families, device pairing and costs remain open; [local progress](LOCAL_MULTISPECIES_COULOMB_PLAN.md) |
| CAP-002 Nonperiodic EM-PIC | Bounded vacuum/cavity fields landed; event-free longitudinal/1D3V cloud, one-cluster reflection and one isolated passive capture source candidates include diagnostics and distinct restart | Exact-head numerical/JET/CI and resource acceptance; general capture laws, multiple clusters/captures, transverse walls and broader 002B remain open. Separate scalar-conductivity and causal directional PML layers with full budgets/restart are source-implemented; measured absorbing behavior/stability and coupled sources/PIC (002C), general CPML and backends (002D) remain open |
| CAP-003 Domain-owned distributed stepping | Rank-owned Fourier operators, periodic vacuum Maxwell, coupled CIC ES/EM and isothermal hybrid source models are implemented | [ES source](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md), [field contract](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md), [operator plan](../handoff/history/DISTRIBUTED_OPERATOR_IMPLEMENTATION_PLAN.md) and [Maxwell checkpoint](DISTRIBUTED_MAXWELL_CHECKPOINT.md); [ES checkpoint source](DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md); [EM core source](DISTRIBUTED_EMPIC_IMPLEMENTATION.md); [complete EM checkpoint source](DISTRIBUTED_EMPIC_CHECKPOINT.md); [hybrid source](DISTRIBUTED_HYBRID_IMPLEMENTATION.md), [complete hybrid checkpoint](DISTRIBUTED_HYBRID_CHECKPOINT.md), exact-head acceptance, broader closures/EM families and scaling remain open |
| CAP-004 Complete GPU-resident stepping | Root auditing primitives; coupled solver planned | Gathered-push validation, remaining kernels, then one resident solver with measured transfers |
| CAP-005 Coupled implicit advancement | Shock/linear CN repairs landed; separate [synchronous CPU isothermal collection source](IMPLICIT_HYBRID.md) now implements joint velocity/B residual, bounded Newton–GMRES, work-defect report and complete persistence | Exact-revision numerical/residual/convergence/work/failure/restart/compiler/cost acceptance; evolving pressure, orbit averages, dissipative terms, EM and backends remain open |
| CAP-006 Geometry, gyrokinetics and adaptive evolution | Unassigned; standalone primitives exist | Separate coupled model contracts and manufactured solutions for each branch |
| CAP-007 External validation and comparisons | Root owns provenance and production wave-history implementation; broader comparisons remain planned | [Provenance acceptance](../handoff/history/EXTERNAL_REFERENCE_PROVENANCE_PLAN.md), production time-series dispersion, full profiles and matched cost/accuracy |
| CAP-008 Arbitrary ES/EM species | ES collections landed; CPU EMPIC with opt-in D1–3 dividing kicks and planar specialized EMPIC1D S1/S2 share schedule history with distinct tagged phase/restart. Source reviewed; runtime acceptance pending | [S1/S2 tracker](../handoff/history/EMPIC1D_SPECIES_IMPLEMENTATION_PLAN.md): exact-revision numerical/compiler/CI and resource acceptance; broader schedules and collision/boundary/partition/device integration remain open |
| CAP-009 Full-Hall multidimensional shocks | [Mixed operator/RHS/transpose/work/projector prerequisite](MIXED_HALL_OPERATORS.md) source implemented. Separate complete coupled-family design active | Runtime prerequisite acceptance, actual SBP-weighted coupling, physical boundary/SAT, reservoirs/newborn phase, pressure/free-energy ledgers, bounded time control and complete physical/RNG/controller restart remain open |
| CAP-010 Composed sources and RNG restart | Bounded generic [collisional ES](COLLISIONAL_ELECTROSTATIC.md) and [EMPIC source](COLLISIONAL_EMPIC.md) are implemented with deferred acceptance. Fixed-step first-order isothermal CPU `CollisionalHybridStepper` landed; ideal evolving, S1/S2 transport and S3b conduction pressure/force/RNG extensions implemented, exact-revision CI pending ([guide](COLLISIONAL_HYBRID.md)) | Variable/higher-order splitting, anisotropic/inertial composition, electron-ion heat exchange, other models/sources, broader MPI/device ownership and acceptance of actual-pencil [collisional ES](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) and [EM sources](DISTRIBUTED_COLLISIONAL_EMPIC.md) |
| CAP-011 Electron transport and energy | S1 constant Ohmic `TransportElectrons` landed; all six exact-SHA CI jobs and full compiler review pass. Fixed-step S1/S2 and S3b conduction collision composition implemented, CI pending | S2–S8 acceptance and broader collision/transport composition; [transport plan](EVOLVING_ELECTRONS.md#constant-ohmic-transport) |

Every slice requires physics/conservation, convergence, failure/rollback,
restart, compiler/quality, applicable hardware/parallel and fixed performance
evidence, then an independent audit and exact-SHA CI. Unsupported combinations
remain explicit. Existing green CPU CI does not close missing physics, GPU
residency or cluster-scaling gates. Held radiation changes remain separately
owned and excluded from current promotions.

## Verification commands

- The `HybridPlasmaPIC CI` workflow runs the package and quality suite on
  Julia 1.12 and latest stable. For a proposed revision, dispatch it on the
  published candidate ref with `gh workflow run HybridPlasmaPIC-CI.yml --ref
  <candidate-branch>`. Verify the run's commit and record both actual Julia
  versions from the job logs.
- Coupling: `julia +1.12 --project=. test/test_deposit.jl`.
- Kernel timing/allocation: `julia +1.12 --project=. benchmark/benchmarks.jl`.
- Validation: `julia +1.12 --project=validation validation/run_validation.jl --quick`
  followed by the complete case selection after inspecting runtime/dependencies.
- MPI: CI invokes `test/test_mpi_multirank.jl` at 2, 4 and 8 ranks using
  `MPI.mpiexec()`; record each observed result.
- Final diffs: `git diff --check`; format changed Julia files with the configured
  JuliaFormatter version; inspect the exact staged files before each commit.

No full-codebase, complete-physics, maximum-performance, GPU-production, or
cluster-scaling claim has been established by this run yet.
