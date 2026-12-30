# Defect tracker

This file lists the defects confirmed by the deep-debug audits. Open defects
have an owner and the work that remains. Closed defects are listed with the
commit that fixed them. Git history holds the full evidence for each finding.

Missing physics, backends and scaling work are capability gaps, not defects.
The [support matrix](OPENCODE_SUPPORT_MATRIX.md) and the
[package status](OPENCODE_PACKAGE_STATUS.md) track those.

A finding gets an ID (`AREA-NNN`) only after a reproducing witness confirms
it. That witness can be a failing test, an independent oracle or a standalone
probe. A defect is closed when its fix is on `main`.

## Numerical accuracy standard

The numerical contract is normwise. For finite inputs, each operation keeps
its documented range and nearest-overflow behaviour. Where native arithmetic
cannot be certified, it falls back to exact or bounded wider replay.
Cancellation is judged at the scale of the operation, not by relative error on
a component that is nearly zero. A certificate may keep the native result only
under its documented range and arithmetic premises. Each model guide owns its
own equations, centering and method-specific limits.

## Current progress

### NVIDIA workstation

Both standalone CUDA suites at `6b75cade` reached the RTX PRO 4000
Blackwell on Windows with Julia 1.13.5, driver 596.36 and MPI.jl 0.20.29.
CUDA.jl 6.4.1 and 6.6.0 each reported 2,476 passes, two failures and
12 errors. The host-only CI jobs passed on that revision. See CUDA-IR-001
and CUDA-HEAT-001 below. Both later physical suites at `9fd2d8aa`
passed 7,953 assertions each. The [alternating CUDA comparisons](CUDA_HYBRID_COST.md#four-profiles-against-the-historical-parent)
include the two failed historical trajectories, every timing sample
and a second run with matched motion checks.

The [pressure and restart revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51976657672)
passed all eleven hosted jobs at `7da6b5fc`. All jobs ran Julia 1.13.5,
including the minimum minor and current stable targets. The logs record
Aqua 0.8.19, JET 0.13.7, JuliaFormatter 1.0.62, MPI 0.20.29 and
SpectralOperators 0.1.10. The two CUDA jobs check the host interface.
Both [physical suites](CUDA_HYBRID.md#m028-acceptance-on-one-nvidia-device)
passed 10,147 assertions each on that revision.
The [matched device repeat](CUDA_HYBRID_COST.md#repeat-after-the-unprimed-restart-correction)
passed 36 timing screens and the D1 adjoint checks covered repeated grid
nodes, charged mixtures and empty populations.

Both later physical suites passed 11,774 checks at `f258814c`
([CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/f258814c-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/f258814c-6.txt)).
That [hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51981352231)
had ten successful jobs and a JET failure on the captured cyclotron
index. The Raycon correction at `fba120bc` then
[passed all eleven jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51983056622). An earlier hosted
[Boris allocation test](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51980469260/job/160716153380)
reported 5,080 bytes versus zero. It passed unchanged at `f258814c`, then
[failed again at `4ac99c12`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51999467269/job/160776508505).
The [allocator replay](../benchmark/measurements/boris_origin_2026_12_27/README.md)
reproduced the failure mechanism on fresh particles. The count constructor
now initializes positions at the origin. Neither hosted run recorded its
position arrays, so the exact inputs of those failures remain unknown.

The next complete physical suites ran on `39ba7cfb` outside MPI. Both
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/39ba7cfb-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/39ba7cfb-6.txt)
passed 12,828 checks. The integrated
[hosted run at `d0167288`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51986610184)
and the [device clock revision at `784ad0be`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51987951596)
each passed all eleven jobs. These runs predate subsequent changes.

At `3086ee84`, both complete standalone suites passed 14,157 checks
on one RTX PRO 4000 Blackwell. The logs for
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/3086ee84-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/3086ee84-6.txt)
include harmonic heat conduction and the multi-cell implicit mover.
These tests exercise slab kernels on resident arrays. The three-rank
host check and a device prefix assembled on one GPU do not demonstrate
a step on multiple physical GPUs. The preceding
[hosted run at `f30c3c6e`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51989355202)
passed all eleven jobs.

[All 11 hosted jobs on `3086ee84`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51990775113)
passed, including JET, formatting and the MPI tests. On this host the
[two-rank duplicate-GPU control](../benchmark/cuda_mpi_topology.jl)
passed 20 assertions per rank under each CUDA version. It refused
all four unsupported layouts without disturbing subsequent device
work. Positive multi-GPU and multi-node runs are still outstanding.

The [implicit history review](../benchmark/measurements/implicit_history_2026_12_27/README.md)
at `04cea84c` covered the serial cavity clock and unrepresented
coordinates. The four-to-two-rank implicit replay passed 487 checks per
rank. The [proper velocity solver](../benchmark/measurements/cuda_implicit_proper_2026_12_27/README.md)
at `f36c8551` adds a periodic device comparison and a cross-version
restart. The explicit cavity now [groups device checks](../benchmark/measurements/cuda_pec_relativistic_2026_12_27/subcycles/README.md#grouping-device-checks).
A separate [classical rotation check](CUDA_YEE_PEC_PARTICLES.md#choice-of-mover)
caught a finite velocity from a nonfinite intermediate in that cavity.

Further independent checks on this machine and the hosted runners include

- [Reconnection](../validation/32_magnetic_reconnection/README.md) at
  `f3ec92cf`. All 79 checks and 49 independent checks passed. Nine CSV
  histories retained identical bits over 17,609 points. Cumulative
  allocation fell from 430.58 to 13.96 GB. Summed worker time fell
  from 3,633.5 to 3,178.2 s on a shared host.
- [ENERGY-004](EVOLVING_ELECTRONS.md#energy-budget-measurements) at
  `7da6b5fc`. The five hosted matrices covered 614 profiles, 448 controls
  and 50,976 timing pairs. The verification read each pair from the logs.
- [PIC-005](EMPIC_SPECIES_IMPLEMENTATION.md) at `1fe636bd`. The historical
  schema 4–11 test replayed 32 raw and archived continuations in new
  processes. This does not settle the known Float64 FFT cancellation case.
- [Raycon feedback](RAYCON_ANNULUS_HEATING.md) at `c1dadfcb`. The short
  profiles passed 174 checks. The full trace exhausted 200,000 attempts
  at σ = 0.0045905152 before reaching 0.008. This was the historical
  failure. The [new full trial](../benchmark/measurements/raycon_2026_12_27/README.md)
  reaches 0.008 and retains the original budget.

Fresh independent reviews continued to uncover reachable physics and
checkpoint defects. The fixes below cover those individual failures.
The two consecutive clean repository reviews required for release
remain outstanding.

- Implementation and qualification status: [package status](OPENCODE_PACKAGE_STATUS.md).
- Model scopes and unsupported combinations: [support matrix](OPENCODE_SUPPORT_MATRIX.md).
- Hosted CI jobs and how a revision is qualified: [CI](CI.md).
- Continuation notes: [handoff](CLAUDE_HANDOFF.md).

At `efc898ae` both workstation suites had 16,638 passing checks and
two errors. The D3 primitive test invoked the Boris kernel without
its new position remainder argument. Passing `nothing` exercises
the original uncompensated motion in that test. The focused physical
suite passed 2,137 checks on CUDA.jl 6.4.1 and 6.6.0 after the repair.
The earlier [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/2962f46e-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/2962f46e-6.txt)
full runs passed 15,322 checks each at `2962f46e`.

At [`d1b7e931`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52044235428),
all eleven hosted jobs and both complete workstation suites passed.
The standalone runs used new Julia projects outside MPI, on a frozen
export with scalar indexing disabled. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/d1b7e931-6.4.1.txt)
passed 20,504 checks in 23 min 49 s. [CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/d1b7e931-6.txt)
passed 20,504 in 22 min 44 s. These include the multi-turn implicit
solve, the repaired D3 invocation and both electrostatic range paths.
Later changes require separate qualification.

At [`d6b56ab6`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52051749516),
all 11 hosted jobs and both full device suites passed. The two
standalone runs each passed 23,496 assertions on the RTX PRO 4000
Blackwell. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/d6b56ab6-6.4.1.txt)
took 27 min 09 s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/d6b56ab6-6.txt)
took 26 min 02 s. Both included the public deposition and gather
tests, periodic implicit residual checks and paired face conduction.
The [mixed-sign mesh test](../benchmark/measurements/cuda_paired_faces_2026_12_27/README.md)
runs separately and still has four failed assertions. The later
public Boris, slab source, temperature and projection changes need
their own full runs.

The [charge recovery revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52057766091)
failed four JET checks. The analyzer could not infer that the
cancellation buffer existed whenever the local flag was true.
`58d4e9f3` checks the buffer directly. Both [manual](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52059648497)
and [push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52059647812)
runs subsequently passed all eleven jobs at `4ca238b7`.

At `67e8d79f` the two complete standalone GPU suites passed
73,179 checks each. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/67e8d79f-6.4.1.txt)
took 31 min 06 s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/67e8d79f-6.txt)
took 28 min 48 s. The same revision failed the JET charge checks
described above. The physical results predate the JET repair, scaled
polytropic pressure, later source corrections and coefficient reuse.

Both [push](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52063811653)
and [manual](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52063854428)
checks at `7b3efdc9` failed in test group 1. The [test reference
for the collisional hybrid MPI comparison](../benchmark/measurements/collisional_hybrid_clock_2026_12_27/README.md#integrated-checks-of-rng-consumers)
lacked the storage method needed by the new rollback check. The same
failure occurred at [`3bbfae65`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52064987726).
The revised four-rank reference passed locally, including checks that
nested random state is independent.

The correction at `9ea72da1` passed [all eleven CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52065631139).
On the earlier `7b3efdc9` tree, both standalone physical CUDA suites
passed 74,052 checks. [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/7b3efdc9-6.4.1.txt)
took 30 min 06.6 s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/7b3efdc9-6.txt)
took 29 min 06.7 s. These tests include scaled polytropes and implicit
Yee coefficient reuse. They predate signed Cartesian deposition.

[Shock flight classification](../benchmark/measurements/shock_flight_2026_12_27/README.md)
in `2a8abf18` preserved 1,280 archived observations. Rounding a landing
could hide a reflection or the time available for reinjection. The
separate Table 1 overshoot discrepancy remains. A [shared velocity
backup](../benchmark/measurements/collisional_hybrid_opening_2026_12_27/rollback/README.md)
could overwrite one component during a failed collision update even
when both the clock and random stream recovered. `0544cd63` rejects
the alias before taking the snapshot.

[Test group 1 at `11fc3f4a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52065860146/job/160989956118)
reported a potential index into `nothing` in the adaptive electric CFL
comparison. [Both](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52067025299/job/160992924984)
[runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52066808552/job/160994040665)
at `4cd0d1ba` reproduced the JET finding. The generator guarded the
optional profile, but inference lost that distinction. Separate methods
now select vacuum or the material vector before indexing. On
`0544cd63` with this change, 225 adaptive vacuum tests passed,
including exact reassembly of the CFL weights. JET 0.13.7 on Julia
1.13.5 reported no package errors and 84 external reports under the
unchanged cap of 86.

All 11 [jobs at 7bd98536](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52069256012)
passed after the CFL dispatch change.

An independent review of the new periodic CUDA Boris certificate
found a finite last-binade value whose exact result rounds to infinity.
The particle path now requires that the entire forward error interval
lie strictly below the overflowing magnitude. Both signs and zero
and positive weights passed on both CUDA versions. A separate
[exact rotation comparison](../benchmark/measurements/cuda_implicit_equal_error_2026_12_27/README.md)
found no bound violations in the 13,257 admitted cases per runtime.

The [parent moment CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52069530961/job/161002445602)
found 88 JET reports at `caf61763`. The separate local run found
89, including five conversions through generated constructors for
unrelated arrays. Inner constructors now take only the exact vectors
and rational weights that the assembly creates. At `db6563e2` with
this change the multirate suite passed all 270 checks. JET reported
no package errors and 84 external reports. The limit remains 86.

A fresh physical CUDA review found two periodic Yee errors. One
interval could accept rounded coefficients beyond the Nyquist limit,
and both writers could publish a mismatched orbit that the reader
would refuse. [Independent controls](../benchmark/measurements/cuda_yee_replay_2026_12_27/README.md)
check the adjacent timestep and preservation of existing files
for both movers, with and without subcycles and correction. Each
runtime passed 1,022 step and 1,160 restart assertions.

An independent P18 check found that Newton could accept the raw
spectral field vectors while the projected fields violated Ampère
or Faraday. The [final check](IMPLICIT_EM.md) now requires both
sets of rows in serial and on physical CPU pencils. A unit-spacing
129 × 9 × 3 vacuum example had reported zero magnetic residual even
though projection changed the longitudinal mode by 64 tolerances.
The new charged and vacuum controls include Float32 and Float64,
failure after an earlier accepted step, rollback and retry.
The serial model and Krylov run passed 590 checks. Two-rank tests
passed, and a four-rank Microsoft MPI run with Julia 1.13.5 passed
408, 336, 312 and 320 checks at `c78cc29a` plus this change.

The follow-up [charge audit](../benchmark/measurements/cuda_yee_replay_2026_12_27/README.md#charge-replay)
found that moving population weight between neighboring nodes without
changing the total could pass the trajectory check. Both writers and
readers now check deposits in the order of the population launches
with an interval for the unknown order of atomic additions. CUDA.jl
6.4.1 and 6.6.0 each passed 2,309 step and restart assertions.
At `b44a7d56` the [11 CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52071581239)
passed, including JET with its original limit. That CI run predates
the charge change.

An independent review found that source wrappers could accept a step
slightly below twice the smallest normal number after conversion to
the solver precision. The affected collisional, photoionization, pair
and radiation paths now check the input interval as well as its rounded
value. The [boundary tests](../test/integrators/support/source_duration.jl)
include an unchanged-state check and retry at the representable limit.
Julia 1.13.5 with bounds checks passed 719 and 3,064 assertions in two
local groups at `370ef259` with this fix.

A second P18 device check found two ways for exact endpoint defects
to disappear in rounded arithmetic. The CUDA Yee solver now requires
[a separate bound](CUDA_IMPLICIT_YEE_EM.md) for the magnetic force
and both Maxwell equations. Four adversarial cases rejected under
both predictors. The [physical suites and continuation tests](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md#endpoint-cancellation)
include reading checkpoints written before either change.
The [11 jobs on `1291924a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52072352206)
all passed before these solver changes.

On `1291924a`, both full physical NVIDIA runs passed 79,681
assertions outside MPI. CUDA.jl [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/1291924a-6.4.1.txt)
took 33 min 17.1 s for the test group. CUDA.jl
[6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/1291924a-6.txt)
took 32 min 25.1 s. The runs overlapped and used Julia 1.13.5.
These results apply to that revision and one RTX PRO 4000 Blackwell.

The same duration audit reached persistent EMPIC schedules, planned
intervals, coupled controllers, planar localization and toroidal RK4.
With Julia 1.13.5 the nearest BigFloat below `2floatmin(Float64)`
was accepted as a full step by all four tested movers. It now rejects
before they change the state. The exactly represented interval still
passes. Three bounds-checked groups at `fa78ac16` plus the interval
checks passed 908, 2,193 and 224 assertions.

The P18 signed charge check reproduced a lost background at every
node on an eight-cell CUDA mesh. The solver now bounds the discarded
part across population launches. The [physical reproductions and
exact arithmetic checks](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md#charge-across-species)
include two runtime versions and both species orders.
The [CI run on `5dfa2309`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52074993495)
passed all 11 jobs before the charge change.

An independent P18 review found that adding a large periodic
displacement to the starting position could erase a subcell offset.
The [period-reduced option](IMPLICIT_EM.md#retaining-phase-across-periodic-turns)
passes the physical charge-current and ownership checks on two and
four ranks, including a new decomposition on restart. The
[measured comparison](../benchmark/measurements/implicit_em_turns_2026_12_27/README.md)
also records four high-occupancy line search failures, in both lift
policies at both precisions.

An independent source review found that empty transported Maxwellian
cells could prevent saving a valid state. Separate stored moment values
now pass both round trips. Earlier cold stock, removal and ionization
work, collisional EMPIC caps and antenna pulse clocks have additional
history checks. Julia 1.13.5 passed 4,193 bounds-checked assertions
in the six affected groups at `5ed25dc9` with the fixes.

The P18 CUDA charge check at `54e29700` rejected a valid alternating
background under six widely separated signed deposits. An exceptional
device pass now sums those nodes in signed bins. All 520 previously
unresolved arithmetic samples matched the high-precision reference,
and all 1,528 earlier certified samples kept their bits. The
[device tests and cost measurements](../benchmark/measurements/cuda_implicit_response_2026_12_27/README.md#retrying-unresolved-nodes)
cover both releases and include the initial incorrect overflow stimulus.
[CI at 54e29700](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52076998387)
passed all eleven jobs.

The [full 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/54e29700-6.4.1.txt)
and [full 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/54e29700-6.txt)
suites at `54e29700` each passed 80,260 checks on the RTX PRO 4000
outside MPI. Elapsed times were 35m01s and 27m07s.

[Tests 1/8 at 683c2dfb](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52078465562/job/161029715535)
and [3e7e4def](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52079547791/job/161033872064)
reported two possible mixed-precision calls through the keyword wrapper
for fixed-clock replay. The function now checks the clock type on
entry. The [clock and EMPIC tests](../benchmark/measurements/cuda_workstation_2026_12_27/jtcserial.txt)
passed 783 assertions under bounds checking. The [whole-package JET run](../benchmark/measurements/cuda_workstation_2026_12_27/jetclockrun.txt)
found no package reports and 84 in Base and dependencies.

A fresh P18 review reproduced a subcycle duration that rounded up
to the lower bound and impossible implied opening moments in spectral,
pencil and periodic Yee histories. The [regressions and independent mode checks](../benchmark/measurements/implicit_em_moments_2026_12_28/README.md)
cover both precisions and physical CPU pencils at two, four and eight
ranks. A rank-local velocity mutation now fails collectively.

Independent conducting-wall tests reproduced a one-third time split
on a symmetric crossing and missed magnetic, Ampère and Faraday terms.
The [physical GPU runs](../benchmark/measurements/cuda_pec_endpoint_2026_12_27/README.md)
passed 7,041 checks on each release, including the incoming momentum
at both plates, 48 ordinary files and refusal of 15 incompatible files.
The measured classical median rose on the shared GPU.

An independent P36 review reproduced ionization at half the supplied
binding energy and lost elastic momentum at extreme mass ratios.
The [direct tests](../benchmark/measurements/neutral_scattering_2026_12_28/README.md)
cover both precisions. The same review found 30 histories whose earlier
field and particle work could not explain the saved state. The
[replay checks](../benchmark/measurements/reaction_moments_2026_12_28/README.md)
now refuse all 60 raw and archive restores before publication.

The [clock fix at 0bf5ffe7](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52196434802)
passed all eleven CI jobs. Another reviewer reproduced two device
reservoir histories that exceeded their birth limits at step one
and passed validation at step three. The [rate and optical controls](../benchmark/measurements/device_source_history_2026_12_28/README.md)
exercise the physical single-GPU reader and the host part of MPI slab
remapping. Apple and multi-device runs are outstanding.

**Open Hall pressure, P26/P32.** Independent replay of two archived
campaigns reproduced all 36 decisions in cases 42 and 46. The central
11 of 41 points alone contribute 5.88% to the mesh error. Two separate
calculations found a nonzero curl of the discrete barotropic pressure
force. The [reproduction and paired trials](../benchmark/measurements/oblique_pressure_2026_12_28/README.md)
include 16 binary deposit checks, 3,368 model and operator checks and
three further seeds. The new serial enthalpy gradient removes the
opening source to roundoff on these inputs. It costs more per field
evaluation. Both published profile gates and mesh convergence remain open.

**P15 neighbor arrivals and schema 16.** One remote cell could receive
both exits in the same packet. The signed displacement now separates the
lanes. An independent half-period calculation also found a 16-ulp error
in the qualification worker. The [reproduction](../benchmark/measurements/slab_routes_2026_12_28/README.md)
records 332 slab and 30,980 routing checks on physical CUDA, plus 9,147
host clock checks per runtime. No MPI transport ran in those tests.

**P26/P32 whole-field underflow.** Six cases with a resolved enthalpy
but an unrepresentable derivative on x, y or z silently returned zero.
The serial operator now checks the gradient's constant and transverse
Nyquist modes before accepting an all-zero field for differentiation.
The six cases reject without publishing the result. [3,384 operator,
model and restart checks](../benchmark/measurements/oblique_pressure_2026_12_28/ent79suite.txt)
and [154 independent checks](../benchmark/measurements/oblique_pressure_2026_12_28/ent79ind.txt)
passed in Julia 1.13.5. An ideal initialization can store the rounded
field before the first attempted field step rejects it.

**Physical CUDA at `04188d21`.** Both complete suites ran outside MPI
on the RTX PRO 4000 Blackwell, Julia 1.13.5 and driver 596.36.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/04188d21-6.4.1.txt)
passed 80,499 checks in 31m52.3s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/04188d21-6.txt)
passed the same 80,499 in 30m34.3s. These runs precede the latest slab,
clock and implicit changes. All eleven core CI jobs and their steps passed
at [`0018bd6b`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52197736505)
and [`69c9c69b`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52198247564).

**P36 paired injection.** A nonzero velocity could round to zero when
converted to grid precision. In a Float32 example with two masses of
2⁵⁶ and weight 2⁹⁵, losing the specified 2⁻¹⁵¹ drift removed two units
of momentum. Admission now rejects a lost component. A representable
smallest subnormal and signed zero still pass. An independent reviewer
tested the controls and the neighboring reaction and EM source tests
on Julia 1.13.5.

**P18 signed currents, gather and interval history.** Opposing streams
erased two transverse impulses. Magnetic interpolation hid a Lorentz
residual of 0.1875. Earlier missing intervals could violate represented
coefficient or CFL bounds. [Focused physical tests and costs](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md)
cover both runtimes and preserve the first slow variable result.
Cancellation between gathered fields still requires a separate check.

**P36 single-event cooling and birth field work.** A matching position
and weight could conceal incompatible kinetic loss and recoil. The
latest field change could also be impossible. [Independent trials](../benchmark/measurements/reaction_replay_2026_12_28/README.md)
rejected the 62 raw or archived mutations and four in-memory cases
accepted earlier. Both alternate FFT continuations and 18 historical
model replays passed. The additional solve costs about 199 kB on save
and restore for a 4,096-particle-per-sign run with one birth.

**P36 charged ionization.** Independent one-dimensional CIC studies
tested a wave at two amplitudes, acceleration across threshold and the
first reaction in a self-consistent field. [The prospective contracts,
data and reproduction](../benchmark/measurements/charged_ionization_2026_12_28/README.md) cover 108 wave checks,
320 nonlinear observations and 8,192 first-reaction seeds. All seven
CSV files repeated byte for byte. The measured wave time and mesh
powers were 1.052 and 1.958. These controls supplement case 49.

**P36 identifier continuity and resources.** After serial reaction
steps, raw and archive restores, 2, 4 and 8 MPI ranks checked 147
conditions each, including exact ID, tag, weight and phase space after
ownership changes. [The evidence](../benchmark/measurements/ionization_history_2026_12_27/README.md#ionization-history-exact-replay-and-migration)
includes all elapsed ratios over 1.5× in the 18-case comparisons.
The longest repeats implicated recombination history and GC timing.
Core [CI at `5fbbaf52`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52200268009)
passed all eleven jobs and their required steps.

**P36 recombination arithmetic.** Exact sums over signed seed weights
and parent moments eliminate most of the per-event rational work.
[Six complete runs](../benchmark/measurements/recombination_moments_2026_12_28/README.md) retained identical saved values,
diagnostics and next steps. Step allocations fell in every case.
Four initial setup or diagnostic times exceeded the 1.5× screen.
All 31-sample repeat medians were within 1.133× of the parent.

**P18 coupled force and conducting clocks.** The product difference
can expose error left by individually acceptable magnetic gathers.
Retain their bounds through the Lorentz products and keep the scalar
check. Variable PEC admission also checks the fine interval before
halving. [Both physical suites for the affected solvers](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#product-cancellation-and-conducting-intervals)
passed 3,894 checks each.

**P18 normalized Gauss admission.** An interval could pass the local
absolute device check and fail the restart limit by one ulp. The solver
now checks both before publication. [Physical CUDA trials](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#gauss-receipt-at-a-rounding-boundary)
on both versions reject the lower bound and accept equality.

**P36 surviving parents.** A partial recombination could restore a
different ion velocity or ballistic origin despite retaining the same
parent. The new replay checks both surviving rows and matches any
later electron cooling to distinct births. The [focused suite](../benchmark/measurements/recombination_replay_2026_12_28/check83.txt)
passed 5,855 checks and all [18 historical cases](../benchmark/measurements/recombination_replay_2026_12_28/replay83.txt)
continued from raw files and archives. [Case 49](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52200288115/job/161428355147)
passed 64 of 64 on Julia 1.13.5 at the earlier `5fbbaf52`.

**P36 work when parents recombine.** Two parents with identical
positions and cancelling charges could be removed with nonzero field
work in the saved history. Ballistic products keep both positions.
Reconstructing the charge before removal in the original deposition
order [rejected the change in both precisions](../benchmark/measurements/recombination_replay_2026_12_28/README.md).
The 375 recombination checks passed. Histories without parent positions
still cannot reconstruct this field.

**P14 transverse heat.** For B = (1,1,1), κ⊥ = 3 and κ∥ = 0,
the first flux for (1,2⁶⁰,−2⁶⁰) was zero instead of two. Retaining both
determinants corrects the flux and the paired three-dimensional rate.
Policy 3 preserves earlier arithmetic for replay of older files.
All-cold anisotropic harmonic heat now rejects a magnetic null on a
trial even if the endpoint is regular. The [physical comparisons](../benchmark/measurements/cuda_transverse_heat_2026_12_28/README.md)
include rollback, continued historical states and transfer sizes.
Both CUDA versions passed 778 supplemental checks each.

**P36 inferred primary.** Changing a speed transition from 5 → 1 to
7 → 5 preserved the energy loss, but contradicted the parent recorded
at recombination. A separate history attributed a birth to zero
represented probability. [Both now fail](../benchmark/measurements/recombination_replay_2026_12_28/README.md#checking-a-single-primary)
in Float32 and Float64. The wider run passed 5,884 checks. Both
restart formats continued for all 18 historical workloads.

**P18 endpoint means and Gauss products.** The rounded magnetic
midpoint hid a Lorentz defect over 8,000 times the limit. The rounded
cell charge hid an excessive Gauss defect even at default tolerances.
Directed intervals now check the means before interpolation and both
sides of the local Gauss and continuity equations. [Both physical
suites](../benchmark/measurements/cuda_implicit_current_2026_12_28/README.md#force-from-endpoint-means)
passed 4,067 focused checks per CUDA version.

**P36 compiler regression.** After the exact sum optimization, JET
reported a possible call to the binary accumulator with a rational
argument. Checking the accumulator type at the branch removed the
report. [Local JET](../benchmark/measurements/recombination_moments_2026_12_28/README.md#compiler-analysis)
found no package reports and 84 external reports. The cap stays at 86.

**P37 collision storage and retry.** A collision stage could overwrite
the axial magnetic field, spectral metadata or a phase backup. A late
density failure could change all 432 remaining cached MersenneTwister
draws through an overlapping backup. The binding checks now refuse
these layouts. [Six historical continuations](../benchmark/measurements/source_moments_2026_12_28/README.md)
repeated the accepted trajectory after retry. The [expanded run](../benchmark/measurements/source_moments_2026_12_28/storage84run.txt)
passed 2,109 checks. Median allocations were unchanged in three cases.

**P14 Float32 coordinates.** Carrying the drift remainder into the
shape recovered the quarter-period density orders from 1.625 and 1.434
to 2.092 and 1.735 at eight steps per cell. Each runtime passed 108 wave
checks and 80 coordinate tests. [Changed-count histories](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/README.md)
agreed across both CUDA versions. D3 raw files grew by 393,333 bytes
for 16,384 markers. The original coarse orders remain open.

**P14 Float32 periodic seam.** A negative saved displacement of
2⁻⁶⁰ at a public position of zero gave a CIC gather of zero instead
of one when added to the full width. The stencil now works in the
local coordinate of the seam and accounts for L−n dx. The RTX PRO
returned one at all three probe depths on CUDA.jl 6.6.0 and passed
44 image and tie checks. CUDA.jl 6.4.1 also passed the seam, tie,
CIC and PCS deposition, gather and restart checks in a separate run.

**P14 axial pressure.** For a unit guide, C⊥ = 2⁶⁰ and C∥ = 1,
the stress difference discarded a finite parallel pressure. With
n = (1, 2, 1, 1) this erased both a force of 7π/4 and the first
velocity increment −7π/512 in D2 and D3. Directly differentiating
the principal pressures restored both precisions. Policy 1 intervals
still replay with the original arithmetic. The 6.6.0 device run passed
807 checks including changed-count CGL continuation. An independent
finite-inclination test at B = (1, 2⁻³⁰, 0) still produced zero
instead of 2π in D1. That case requires a separate correction.

**P14 positive parallel and perpendicular conductivity.** Adding
the weaker response to the projected contrast erased two opposite
heat rates at a slope of 2⁻⁶⁰. The correction keeps all seven terms
of the numerator through cancellation. It uses policy 4 and replays
earlier checkpoints under their stored policy. [Both physical runs](../benchmark/measurements/cuda_principal_pressure_2026_12_28/README.md)
passed 31,128 projection checks and 807 integration checks each.
Four one-step RK4 orders of 3.645 are below 3.7, as predicted by the
polynomial. The unchanged test passed for 2, 4 and 8 steps.

**P38 and implicit heat clocks.** In both precisions an RF history
could report an opening of 1.5 even when the exact sum of the first
two durations rounded to the next larger value. An implicit heat
history also accepted a nonbinary increment that changed the work.
Both now check the grid of representable durations, exact short sums
and the cumulative bound for longer histories. The independent
10-file run including the clock controls passed 15,582 checks.

**P38 stored ion heat.** Shifting both pending balances to an
unilluminated node cut the next kick from 3/32768 to 1/32768.
Each prescribed balance is now bounded by the supply to its own
site. A live map uses the common toroidal dose to bound each
receiver separately. This necessary condition cannot identify a
unique sequence of earlier maps. A changed balance is rejected
before publication. The combined suite passed 7,663 checks.

**P38 Hall-wave inversion.** The cold parallel root near
0.99999999 at k = 10,000 disappeared in the polynomial solve.
So did the inverse at ω = 10⁸ and two intermediate modes near
perpendicular incidence. Singular values give the frequencies
directly. A scaled direction and the small roots of the squared
phase speed equation recover the missing modes. The independent
sweep recovered 600 of 600 inverse targets, including separate
checks with direction scales 10⁻²⁰⁰ and 10²⁰⁰.

**P38 phase and calibration.** Two representation changes added
±π to the phase of the same wave front. Reversing the signature
on return reduces the difference at the second public sample to
less than 7×10⁻¹⁶. Earlier map histories can replay both phase
policies. Every recorded map and its accounting must match.
Calibrating a Float32 Solovev equilibrium in its stored parameter
precision also removed a normalization difference of 3.0614×10⁻⁹.
The independent SI suite passed all 34 checks.

**P13 and P14 specialized D1.** With a unit axial guide or a tilt
of 2⁻³⁰, the dedicated CGL force could lose the entire derivative
of the parallel stress. It now uses a direct derivative or a
transverse correction under policy 2. A stale CGL or thermal
opening could also replace a readable file. Writers now replay
the latest four stages and check the explicit opening clock.
The first CUDA.jl 6.6.0 comparison passed 686 D1 checks, 18 RK4
checks, 28 historical controls and 144 clock checks. A separate
temporal study missed six fits and requires independent follow-up.

**P14 CUDA CAM-CL publication.** A modified electric field or a
changed accepted weight could replace the last good file and fail
on the next load. Writers now check the accepted charge and the
carried force against the last published magnetic pair, retaining a
pending magnetic edit. The cyclic replay uses an existing candidate
bank. The integrated 6.4.1 controls passed 748 D1 checks, including
the writer, initial moments and the cyclic receipt.

**P14 inclined pressure.** At finite inclination the axial-only
policy still returned zero in 48 cases. A second projection of the
diagonal now preserves the transverse pressure and longitudinal
derivative separately. [Both physical runs](../benchmark/measurements/cuda_cgl_inclination_2026_12_28/README.md)
passed all 48 comparisons and 239 integration assertions. Four
fresh processes passed 204 continuation checks each. The earlier
writers could not advance the extreme Float32 history.

**Physical CUDA at `1900be94`.** Both full suites passed 81,282
assertions outside MPI with Julia 1.13.5 on the RTX PRO 4000.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/1900be94-6.4.1.txt)
took 36m44.6s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/1900be94-6.txt)
took 35m35.4s. Both processes shared the device. These runs
predate the seam, mixed conductivity and principal pressure fixes.
All eleven core jobs and their steps passed at
[`b4be6f98`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52207861777),
[`31ef65af`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52209801959)
and [`a62a6b9f`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52211102783).

**Serial gyrotropic pressure.** The D1 cancellation also affected every
spatial axis in the serial closure. On four nodes with density
`(1,2,1,1)`, `Cperp=2^60` and `Cpar=1`, the axial pressure force
vanished instead of giving 7π/4. Resolve the dominant diagonal from
parallel pressure and the transverse correction, with the original
expansion retained under an active field floor or a change of dominant
axis. All 240 extreme scale checks and 144 restoration checks passed
on the corrected source. Twelve previous collisional states retained
their fields and RNG on raw and archived restore. Future kicks can
differ from trajectories produced with the cancelled pressure.

**Specialized D1 tilt.** A single tiny transverse stress correction
could reject a representable sum on the new principal branch. Retry
only a failed product with the combined transverse radius. Both
physical CUDA builds passed 659 focused checks including zero loss
controls, old files and both orientations. The [measurement record](../benchmark/measurements/cuda_axial_closure_2026_12_28/README.md)
also covers `9357d12a`, historical stage replay, dispersion, heat,
charge drag, timing costs and the earlier reference failures.

**CUDA RK4 clock.** Without an explicit opening witness the last
step could leave too little time for the preceding RK4 weights.
A rounded minimum over the actual subcycle count now applies to
both live and saved boundaries. [Six physical trials](../benchmark/measurements/cuda_rk4_clocks_2026_12_28/README.md)
failed 36 checks before the change. Both CUDA versions passed
54 focused and 3,406 adjacent checks after correction. A host
fixture mismatch during development is retained with the results.

**P18 retained fields and final defects.** Positive normalized
Ampère defects of 2⁻¹⁵⁸ and 2⁻¹¹⁴⁰ rounded to zero. A Boris row just
above tolerance could round to a passing tie. Check final ties using
the represented inputs on both serial grids and pencils. Removing
transverse field energy or a current with nonzero work could also
survive the old boundaries. Check the inferred opening energy and
current projections, and compare conditioned live solutions for
subcycles and PEC. [Evidence](../benchmark/measurements/implicit_history_2026_12_28/README.md)
includes older continuations, 2,560 signed reductions, separate random
loading and wave refinement, and the 1.528× diagnostic flag with its
1.086× repeat. The integration run passed 3,351 serial assertions and
two, four and eight local ranks. [JET](../benchmark/measurements/implicit_history_2026_12_28/ledger90jet.txt)
reported zero package and 86 external findings.

**Dense neutral plasmas.** Opposite orderings of one large Float32
weight and 16,384 unit markers produced charge and current 16,384,
a field of 512 and a spurious birth in the associated electrostatic
control. Count stencil visits before deciding on exact replay.
[All four shapes and six ordinary histories](../benchmark/measurements/dense_reaction_2026_12_28/README.md)
passed. Float32 scratch rose by 2–4 KiB in these measurements.

**Scalar electromagnetic current.** The legacy scalar paths still
lost a signed unit or produced 16,384 false current after `9515a2dd`.
Use the shared signed midpoint path on built-in shapes and check
the planar mean. [Sixteen probes](../benchmark/measurements/dense_reaction_2026_12_28/README.md#scalar-electromagnetic-interfaces)
passed. Ordinary Float64 histories matched. Float32 changes reached
5.96 × 10⁻⁸ and scratch increased by up to 17,040 bytes per step.

**Cold relative speed.** Rounding a subnormal norm before multiplying
by exposure changed birth and scattering decisions. Form the optical
depth before rounding and scale the elastic impulse. [Both precisions](../benchmark/measurements/dense_reaction_2026_12_28/README.md#subnormal-relative-velocities)
passed the new event and RNG tests. The post-fix controls passed
10,898 assertions and all 64 reaction, 108 charged-wave and 12
first-passage checks. These measurements include dense accumulation
`9515a2dd` and scalar drift `531e0ca5`.

**Implicit CUDA Yee admission.** An alternating density ±2⁶⁰
could erase a unit prescribed Ex while Gauss and both persistence
paths accepted it. Compare the mean by signed integer reduction
during initialization and replay. Periodic and PEC Lorentz bounds
now use the lower representable tolerance when rounding upward
would admit an excess. The stationary 2⁻³⁷ counterexample and its
exact equality neighbor distinguish the decisions. A physical
CUDA.jl 6.6.0 probe rejected both erased biases and eight damaged
files. The 6.4.1 combined run with signed work passed 5,351 checks.

**Signed work in the periodic implicit CUDA solver.** Opposite
streams with weights 2⁶⁰ could erase the residual particle and path
work −0.0011642677684233977 inside one population. Five signed bin
reductions recover it in all three particle orders and retain resolved
previous receipts. The new scratch is 3,600 persistent device bytes.
A 65,536-marker run held 22,394,016 live bytes before and after.
Older CUDA.jl 6.6.0 states at steps zero, one and two replayed and
continued on corrected 6.4.1. Earlier intervals with inconsistent
saved work can fail the existing replay check.

**Public CUDA scatter and gather.** Translating a negative image by
the full period rounded `prevfloat(-0.5)` onto an NGP tie and
erased a CIC weight at `-eps(T)/8`. Preserve the primary coordinate
when the translation is exact. Otherwise use the reflected stencil
and retain the width residual. On physical CUDA.jl 6.6.0 all
1,888 coupling assertions passed including Float32 and Float64,
D1–3, small spline tails and exact odd-grid images.

**Electrostatic null modes on CUDA.** With uniform Float32 charge
1/eps on 71 nodes, FFT roundoff created a maximum field of
15.327673 and accelerated a resting weightless tracer to 0.022510136.
Remove large parity-class constants before the transform when the
within-class differences are small. Reuse the first electric array.
All 39 constant cases in D1–3 gave exact zero field and velocity
on CUDA.jl 6.4.1, and 48 historical cross-runtime checks passed.
An earlier file with inconsistent stored E can fail bitwise replay.
The 6.6.0 device selection passed 59,762 assertions before the
separate half-period guard in `49dcf672`.

**Coupled RF comparison through `aacbb617`.** The [paired histories](../benchmark/measurements/raycon_replay_2026_12_28/README.md)
passed both 1.5× screens across all 12 live feedback writers, with
fresh raw and archive continuation. The two scheduled timing flags
remain visible alongside the clean repeat. The separate 847 checks
covered independent rays, spatial and marker refinement and coupling
time. This run predates the next review of saved dose and ray power.

**Annular ion heat retained across steps.** Redistributing half
a previous dose within the same ring changed the next ideal work
from 3/32768 to 1/16384 without changing the total energy balance.
The reader now bounds the number of distinct unreleased balances
by the available intervals. Fixed maps also share release times
and check the time grid for constant envelopes. The first corrected
selection passed 1,454 assertions including unchanged raw and
archive continuation. This is a necessary history check.

**Raycon small optical depths.** Adding the log attenuation to a
nonzero log launch erased a finite dose. Integrate the relative log
and species fractions and restore the launch scale on output. The
[physical controls](../benchmark/measurements/raycon_power_2026_12_28/README.md) retain
the lost dose, the release check in `010dbf0c`, 1,490 focused tests,
30 historical restart checks and 188 mixed-receiver checks.

**Explicit CUDA Yee bias.** Two ion profiles with different
prescribed means could store the same alternating field. Both
checkpoint readers admitted changed biases at steps zero and one.
The explicit seed now shares the signed device sum from `42126acd`
and rejects an unresolved nonzero mean before publication.
[Physical CUDA 6.6.0](../benchmark/measurements/yee_prescribed_mean_2026_12_28/README.md)
failed 36 of 66 checks before correction and passed all 66 and
4,051 adjacent checks after it.

**P37 homogeneous source splitting.** With 4,096 independent seeds
per setting two of six fits missed the original limits. A separate
65,536-seed repeat on each of four settings passed all six at fixed
density. Equal and alternating anisotropy orders were 1.301 ± 0.043
and 1.265 ± 0.038. All 80 means agreed with the discrete reference.
The [study](../benchmark/measurements/source_moments_2026_12_28/README.md#fixed-density-refinement-and-independent-histories)
retains the earlier failed fits and raw hashes. Thirty-two independent
histories produced identical results in 2.320 seconds on one thread
and 0.714 on four.

**CPU integration and CI.** The [combined selection](../benchmark/measurements/dense_reaction_2026_12_28/README.md#integrated-cpu-results)
passed 17,523 assertions including the new regressions. Eighteen
older states continued exactly across both formats. JET reported
86 external findings and none in the package. All 11 jobs passed
at [`0f09d301`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52212679453)
and [`9357d12a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52214468728).
The formatting job at `531e0ca5` found a second-pass change in
the transverse probe. `de3d956b` applied it, and the
[formatter job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52217603746/job/161475982721)
passed at `010dbf0c`.

**Dense deposition cost.** Halving visit storage on Float32 grids
saved 16,384–16,400 bytes per charged deposit on 4,096 nodes.
Counters saturate only where the existing bound forces exact replay.
The [four-process comparison](../benchmark/measurements/visit_counts_2026_12_28/README.md)
retained bitwise results and all ten resource screens. The three-cell
stress charge time increased by 28%. The adjacent
[10,398 package checks](../benchmark/measurements/visit_counts_2026_12_28/visit97tests.txt)
passed with bounds enabled.

**Sub-tolerance prescribed field.** A mean of ±2⁻⁴⁵ on charge
±2²⁰ also disappeared, even with the absolute mean check in
`42126acd`. A nonzero prescribed bias must retain its sign.
The physical CUDA 6.6.0 repeat refused both erased signs and kept
the representable neighbor. The zero-bias rule is unchanged.

**Electric work near reversal.** An almost complete reversal lost
6.25–18.75% of the D1 proper solver's signed work. The sum of the
opposing proper velocities is exact before scaling in this range.
The [physical runs](../benchmark/measurements/cuda_null_modes_2026_12_28/README.md)
matched the high-precision reference to one ulp in ten cases.
Both CUDA.jl versions passed the 864 D1 tests, 50 reversal checks
and four ordinary historical comparisons. An affected historical
receipt can fail strict replay. The same study records the negative
periodic images in `49dcf672` and charge projection in `dd576ad8`.
Ordinary D3 solves transferred 8–16 additional bytes on 6.6.0.
Elapsed times increased under shared load.

**Physical and MPI repeats.** Both standalone device tests at
[`0c6d31f0`](NVIDIA_HANDOFF.md#december-26-workstation) passed 81,753
checks each. CUDA.jl 6.4.1 also passed the [66 explicit bias
and 4,051 neighboring checks](../benchmark/measurements/yee_prescribed_mean_2026_12_28/README.md).
Every rank in the [2, 4 and 8-rank repeats](../benchmark/measurements/dense_reaction_2026_12_28/README.md#integrated-cpu-results)
passed 147 checks on serial-source transport and ownership.

**Antenna and RF receipts.** A silent interval admitted a spurious
1/4 credit that changed the next Bz from 0.05758 to 0.03592.
`1ab4298d` checks each work entry against the energy increment
allowed by the cell volume and magnetic precision. The [serial
run](../benchmark/measurements/antenna_energy_2026_12_28/README.md) passed 4,653 checks and each
of 2, 4 and 8 ranks passed 12. The combined [ray and receiver
replay](../benchmark/measurements/raycon_power_2026_12_28/README.md#integration-and-historical-continuation)
passed 4,013 package checks, 847 coupled checks and 52 historical
comparisons. JET found no package reports and 86 external reports.

**Reproducibility of archived tables.** The global CSV ignore pattern
omitted eleven files at `a9498813`. The two Preisser verifiers and
the source-moment checker could not run from a clean checkout.
The restored [pressure](../benchmark/measurements/preisser_pressure_2026_12_27/README.md)
and [strip](../benchmark/measurements/preisser_strips_2026_12_27/README.md)
tables matched eight sources, 2,000 cells, 82 cuts, 19,200 strip errors
and 24 summary rows. The largest strip error difference was 8.33 × 10⁻¹⁷.
The [moment checks](../benchmark/measurements/source_moments_2026_12_28/check.py)
reproduced the archived output. The [motion](../benchmark/measurements/cuda_motion_2026_12_27/summary.csv)
and [projection](../benchmark/measurements/projection_2026_12_27/README.md)
medians matched their raw traces.

**Oblique shock at time 40.** All four [Case 42 histories](../benchmark/measurements/oblique_pressure_2026_12_28/README.md#full-four-run-comparison-with-the-enthalpy-gradient)
finished with the specific enthalpy gradient. All twelve internal
checks passed. The same six published checks missed their limits.
In both mixtures the region three or more ion inertial lengths
behind the front already exceeds the magnetic profile tolerance.
The independent calculation recovered all 60 decisions across
the earlier two cases and the new four histories.

**P18 periodic and reflecting controls.** The [independent CUDA
suite](../benchmark/measurements/implicit_polarization_2026_12_28/README.md)
reconstructed 18 periodic intervals from cardinal antiderivatives
and tested 240 reflecting substeps. The sign-corrected solver
passed 5,479 checks on CUDA.jl 6.6.0 and 495 follow-up checks
on 6.4.1. Both file formats continued across runtimes. The signed
work check adds 3,600 live bytes. At 65,536 markers the oscillator
median rose from 6.73 to 7.07 ms. The ordering of strongly opposed
increments still matters within individual rounded rows.
All 11 [CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52217603746)
passed at `010dbf0c` and the [Case 49 job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52216387657/job/161479945614)
passed 64 checks at `d6979877`.

**P18 overflow in historical work.** Sixteen finite rows of
magnitude 1.87 × 10³⁰⁷ overflowed the floating sum. Two independent
species sums could overflow even with zero net work. The solver now
uses the signed bins in those channels. The physical 6.6.0 repeat
passed the 13 regression assertions. The combined 6.4.1 repeat
also exercised both file formats and a one-unit change to the large
rational receipt.

**P18 work across CUDA versions.** At 4,096 cells and 65,536 particles
the original 6.6.0 reports failed strict replay under 6.4.1. Particle
and field values agreed. A tagged report now sums all represented rows
exactly. Untagged histories retain the original policy on replay and
continuation. [Bidirectional comparisons](../benchmark/measurements/implicit_work_2026_12_28/README.md#exact-work-across-cuda-releases)
passed at steps 77 and 78 for both file formats. The occupied-bin
transfer and the new rule cut the large wave download from 4,752 to
1,256 bytes per step. Two of eight writer timings increased.

At `a9498813`, [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/a9498813-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/a9498813-6.txt)
each passed 82,223 checks outside MPI on the RTX PRO 4000 Blackwell.
These runs preceded the latest work report changes.

**P14 D1 Coulomb checkpoint writers.** A change of 1/16 to one
active transverse velocity after an accepted step could replace a good
raw checkpoint or archive with data that failed immediate restore.
Writers now replay the source in disposable buffers before replacing
either file. All 2,093 checks in `device/cuda_collision_statistics`
and `device/cuda_electrostatic.jl` passed on the RTX PRO 4000 with
[6.4.1](../benchmark/measurements/cartesian_coulomb_2026_12_28/d1writer641.txt)
and [6.6.0](../benchmark/measurements/cartesian_coulomb_2026_12_28/d1new.txt).
The four modes rejected both writes, preserved the files and
continued after restoring the original velocities.

**P14 self collision underflow.** With normal relative speed
2⁻⁹⁰⁰, unit speed floor and coefficient 2⁻⁵¹², the half-speed product
rounded nonzero components to zero. The old kernel could publish a
collision with no update. The new test includes loss of just one
component at 2⁻⁶⁷⁵, loss at the smallest normal speed, a resting
pair and a unit-speed control. All eight regression assertions and
six reproducer checks passed on CUDA.jl 6.6.0.

**P36 recoil with a light neutral.** The comoving case at
`40e2aa35` used a small relative speed to select the direct impulse.
With a small neutral mass fraction the impulse can be tiny even at a
larger speed. An error of one unit in the last place caused a false
ionization in both precisions. Screening the scattering radius
instead kept the incident energy below threshold and preserved the
stock, IDs and ionization RNG. The [two runs](../benchmark/measurements/reaction_growth_2026_12_28/README.md#mass-ratio-and-ionization)
and all 5,966 focused checks passed.

**P36 cold elastic history.** At zero incident velocity spread, a
nonzero elastic receipt must permit a collision with the prescribed
gas. The old readers admitted records implying exactly comoving
particles. The next step then created false births. [The two readers](../benchmark/measurements/reaction_growth_2026_12_28/README.md#cold-scattering-on-restart)
now reject those records. Nonzero spread remains admissible.

**P14 collision counts across intervals.** A fresh audit at `c3713548`
found two impossible cross histories that survived both readers. Self
events now constrain the number of occupied cells, and reuse on two
cells has a separate lower bound. [Enumeration and device regressions](../benchmark/measurements/cartesian_coulomb_2026_12_28/README.md#historical-cell-counts)
passed on CPU and both CUDA versions. The shared Metal path still
requires hardware testing.

**Integrated NVIDIA repeat through `0dcc425c`.** The Julia 1.13.5
standalone CUDA suites ran on the RTX PRO 4000 outside MPI.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/0dcc425c-6.4.1.txt)
passed 84,298 checks in 34m07s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/0dcc425c-6.txt)
passed the same count in 34m22s. The later implicit wave study at
[`ea983b5a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52227971078)
passed all 11 CI jobs. The two CI CUDA jobs check host loading.

**P38 radiation chronology.** The previous reader admitted
two impossible source phases in schemas 4 and 10. The reader now
checks the first macro quotient and the single addition of two
unsplit intervals. [The confirmation runs](../benchmark/measurements/radiation_history_2026_12_28/README.md)
also reproduce growing exact momentum denominators when cooling
keeps freeing a fraction of the receiver capacity.

**P14 earlier D1 CUDA rotation.** After the kick underflow guard,
a `d37f5607` archive failed velocity replay even on the same GPU and
CUDA version. An explicit longitudinal FMA order recovers the old
trajectory with underflow protection intact. Both CUDA.jl versions
[replayed the raw and archive files](../benchmark/measurements/cartesian_coulomb_2026_12_28/README.md#earlier-d1-rotation)
through the next step for both sizes. The default order also passed
the newer cross-version checks.

**P38 Raycon launch and deposition.** The eigenvalue closest to
zero switched branches without a root. A C-Mod example assigned
69.58% to electrons with an apparently closed power balance. After
checking the residual and solving for an inward determinant root
when needed, the dose is 0.775%. [The 1,584-launch comparison](../benchmark/measurements/ray_launch_2026_12_28/README.md)
also distinguishes corrected and unbracketed waves. The reader
requires one complete historical map and energy partition. The
companion checks cover passive neutral rows and reflected radii.

**P38 distributed antenna opening.** Rounding of a large final
interval could conceal a previous clock too short to hold all
accepted steps. A single unit pulse could then appear in the
latest receipt a second time. After checking the earliest possible
opening, the [MPI tests](../benchmark/measurements/radiation_history_2026_12_28/README.md#distributed-antenna-pulse)
passed on two, four and eight local ranks.

**Cases 42 and 46.** All 45 independent magnetic profile
calculations reproduced the [history and strip comparisons](../benchmark/measurements/oblique_history_2026_12_28/README.md).
For the recorded full-width reference profiles, even arbitrary
nonnegative time weighting cannot meet the magnetic criterion.
The independent dense, sparse, nonlinear and production rate
calculations agree for a frozen wall problem. That result alone
cannot establish the cause of the discrepancy in the live shock.

**P18 implicit and conducting plate clocks.** A forged opening
after more than 2⁵³ steps could require a stall at the minimum
admissible duration. The two restore paths replaced live states for
periodic implicit, explicit plate and implicit plate runs. A
[strict lower clock](../benchmark/measurements/implicit_history_2026_12_28/README.md)
now rules out all six histories while preserving legal neighbors.
Both physical CUDA versions passed 6,469 targeted checks.

**P14 and P39 Cartesian finite sources.** During development the
D3 Float64 photoionization continuation differed after either restore
with atomic deposition. Signed bins now apply to both growth models.
A separate [corruption test](../benchmark/measurements/cartesian_growth_2026_12_28/prototypes.txt)
changed the live ID origin before the first batch. This allowed duplicate
or skipped IDs. The stepper now checks the admitted maximum separately
before moving any particles. [Physical checks](../benchmark/measurements/cartesian_growth_2026_12_28/README.md)
include legal first births after a changed-prefix restart.

**Integrated NVIDIA repeat through [`a4a4c8cb`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52229503025).**
On the Windows RTX PRO 4000 Blackwell with Julia 1.13.5 outside
MPI, [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/a4a4c8cb-6.4.1.txt)
passed 84,816 checks in 40m39s. [CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/a4a4c8cb-6.txt)
passed the same count in 38m58s. All 11 hosted jobs passed at this
revision and again at [`a51ef5fe`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52232469073).
The hosted jobs check CUDA extension loading on the CPU.

**D1 source ID origin.** The original CUDA solver also admitted an
altered ID origin before the first birth, including on a zero step.
The Metal implementation had the same missing check. Both now keep
the original maximum separately. [The shared regression](../benchmark/measurements/cartesian_growth_2026_12_28/README.md#d1-source-namespace-follow-up)
passed on both CUDA releases. The [hosted Metal run](../benchmark/measurements/cartesian_growth_2026_12_28/metal115.txt)
passed 3,679 checks on a virtualized Apple GPU at `81962ad2`. Physical
Metal qualification remains open.

**P18 spectral current and field projection.** Matching the two current
works against separate opening energy bounds missed impossible pairs.
The [common midpoint test](../benchmark/measurements/implicit_common_work_2026_12_28/README.md)
rejects all 48 reproduced inconsistencies. A separate [sampling study](../benchmark/measurements/pencil_independent_2026_12_28/README.md)
found a step that stopped too early with both GMRES forcing rules.
The line search now counts the projected rows before stopping. All
288 steps per layout passed on two, four and eight ranks. Eight ranks
used less local allocation with no overall time improvement.

**P36 ionization rates and elastic recoil.** Rounding a subnormal
density times area early reversed 16 of 24 seeded event decisions.
The elastic path could also create a spurious ionization when only
the radius was subnormal. [The independent checks](../benchmark/measurements/subnormal_reaction_2026_12_28/README.md)
now agree on all 24 decisions and 2,048 velocities. Earlier impact
records retain their original sampling rule for replay. Case 49
matched the earlier CSV in each tested bounds mode. A subsequent
pass recovered eight old single-birth restarts, two lost ionizations
at symmetric scattering directions and twelve impossible elastic
exchanges. All 5,636 combined CPU checks passed.

**P15 particle identity before growth.** The slab checks accepted a
higher initial maximum ID or an edited population count on an empty
device. The stepper now checks both against the accepted source phase.
[The physical local test](../benchmark/measurements/cuda_slab_phase_2026_12_28/README.md)
passed 40 assertions per CUDA version. The duplicate-GPU rejection
passed 20 per rank. Collective growth still needs separate GPUs.

**P26 oblique shock at two lengths.** The [paired seed 1 experiment](../benchmark/measurements/oblique_history_2026_12_28/README.md#longitudinal-box-control)
copied the initial overlap, matched every recorded injection and
recomputed both sets of 127 outputs independently. All six differences
between the runs were within the original limits. Each run still
missed the published magnetic peak, magnetic profile and proton
profile. M046 remains open.

**P26 composition in Cases 42 and 46.** A [reduced run](../benchmark/measurements/oblique_history_2026_12_28/mixture/README.md)
gave three passing self-comparisons between different helium fractions.
The driver now checks the base, published labels and all refinement
fractions before reading data. All 98 Preisser checks passed. Standard
campaign compositions already matched, so this defect cannot account
for their profile errors.

**P26 scalar reduction and mesh run.** The [enthalpy job](../benchmark/measurements/oblique_pressure_2026_12_28/README.md#full-enthalpy-mesh-comparison)
missed three scientific limits. All 72 archived decisions were
reproduced, with one last-bit mismatch between two job summaries.
Identical live inputs [changed 80 of 162 means](../benchmark/measurements/oblique_history_2026_12_28/reduction/README.md)
between CPU targets. The corrected reduction matched 162 independent
fraction means on all three targets. It preserved all 36 archived
profile verdicts. Allowing [independent shifts and length scales](../benchmark/measurements/oblique_history_2026_12_28/README.md#length-and-registration-of-the-published-profiles)
still leaves every magnetic error over 5%.

**P38 branches and absorption.** [The launch and trajectory controls](../benchmark/measurements/ray_branch_2026_12_28/README.md)
found outward and spurious roots, conversion underflow, missed narrow
resonances and a singular Hessian on a finite branch. The repair
also checks supplied traces and accepted exposure. All 7,008 focused
tests and 29 Case 33 metrics passed. The record keeps the failed
historical comparisons and coarse RK4 check. The next review found
a separate transmitted-side defect.

**P36 double rounding at the first subnormal midpoint.** [The independent
control](../benchmark/measurements/subnormal_reaction_2026_12_28/midpoint/README.md) found 542 differences in
1,722 boundary cases. The correction retained the required birth,
identifiers and random streams. It passed all 1,722 comparisons,
3,823 focused assertions and the 64 Case 49 thresholds. Timings on
subnormal inputs increased. Ordinary allocations stayed at 448 bytes.

**P14 proper velocity and full physical rerun.** The [direct Fourier
study](../benchmark/measurements/cuda_proper_harmonics_2026_12_28/README.md) reproduced 14 missed coarse orders on both
releases. Same-version snapshot and continuation tests passed all
72 checks per reader. All 24 literal cross-version comparisons failed
per direction on the two version strings. Separate checks of both
versions and all remaining data passed 96 each way. At `81962ad2`
the full physical [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/81962ad2-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/81962ad2-6.txt)
suites passed 85,718 checks each in 49m49s and 51m29s. The focused
coarse studies are separate and remain failed.

**P18 spectral vacuum inverse.** A packed FFT could lose an electric
mode or produce nonfinite search directions at zero source. A
rounded wave parameter could also erase a cross term. The [split
inverse and extreme-mode checks](../benchmark/measurements/pencil_independent_2026_12_28/vacuum/README.md) reduced a
unit error to below 2.63 × 10⁻¹⁹. The 882 serial and 1,216, 2,230
and 4,258 distributed assertions passed, as did [homogeneous
two-species checks](../benchmark/measurements/pencil_independent_2026_12_28/homogeneous/README.md), finite plane and wave controls.
The extra transforms and exact arithmetic cost more on extreme cases.

**P38 transmission and receiver validation.** [Four of fourteen
C-Mod splits](../benchmark/measurements/ray_branch_2026_12_28/transmission/README.md)
returned to the incident side of the saddle. Independent polynomial
checks excluded a transmitted intersection through factor 12 on each
line. New traces reject these roots. Exact prior maps still replay
under their own policies. Zero-density poles, negative temperatures,
incomplete child geometry, invalid amplitude flags, decreasing absorption
in another species and impossible elapsed sums have regression controls.
The corrected source passed 7,077 package, 2,075 scientific and 72
prior-writer checks. Tighter caustic failures remain excluded.

**P26 longitudinal domain.** With [two prospective repeats](../benchmark/measurements/oblique_history_2026_12_28/README.md#matched-length-replications),
all 18 inter-box comparisons passed. Each of six completed histories
still missed the published peak field, magnetic profile and proton
profile. The maximum shift in magnetic profile error was 0.805
percentage points. The three seeds do not resolve the discrepancy.

**P18 distributed force gather.** [Direct residuals](../benchmark/measurements/pencil_independent_2026_12_28/forces/README.md)
write into mobile force rows and reduce three independent maxima in
one collective. The routed path keeps per-population return by ID.
All 18 paired wave samples used fewer bytes. Reported physics values
agreed and peak memory increased. Time and strong scaling remain open.

**P14 matched Coulomb histories.** Two impossible cross counts
survived restore, checkpoint replacement and another physical step.
Full matching forces identical occupancies in the two self stages.
The [validator and independent enumeration](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/README.md)
now check feasible parities for every other active population.
Both NVIDIA environments passed 5,122 checks. The charged-cell
study uses a stationary field and an active speed floor.

**P18 normalized charge increments.** [369,201 independent
rounding decisions](../benchmark/measurements/pencil_independent_2026_12_28/forces/normalization/README.md) cover both
precisions, zero, range loss and overflow. Unit scales now use
nearest subtraction under gradual underflow. Exact deposition reuses
a wide multiplier. On the 9³ charged wave the median paired allocation
reduction was 17.9–27.2% and time fell by 12.5–32.9%. Four ranks gave
the best median. Larger distributed cases remain open.

**P38 transmission poles and mass units.** [The varied launch scan](../benchmark/measurements/ray_branch_2026_12_28/poles/README.md)
found six sign changes at poles among 700 accepted transmissions.
The existing Case 33 bound retained 694 finite roots. Explicit SI
constants now preserve the supplied reference-ion mass, including
the D and He cases. All 12 mass, 30 pole, 29 Case 33 and 1,314
package checks passed. Long failed caustic traces remain ineligible.

**P36 nearly axial kicks and first nonzero depth.** [Prior and
corrected replays](../benchmark/measurements/subnormal_reaction_2026_12_28/polar/README.md) resolve false births
and both signs of depth misclassification. All 64 reaction rows
agreed with earlier local results. Eight ordinary batch equality
comparisons failed. Replay localized the differences to five
near-pole vectors in each precision, each closer to a 256-bit
reference. Tiny-speed batches improved by 18.1–20.9× in this run.

**P14 charged transport.** [A translating mode](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/README.md#transport-through-a-translating-charge-mode)
moves two cells while each colliding population moves one. Four
phases, four steps and six moments matched the independent response
within 2.798 standard errors. Both physical runtimes passed 1,002
checks, including raw and archive continuation. The cohorts stay
together and the relative-speed floor remains active.

**P38 normalized Maslov thresholds.** [The two switch limits](../benchmark/measurements/ray_branch_2026_12_28/poles/normalized/README.md)
have reciprocal dimensions. Passing normalized values directly to SI
stopped one ray early and lost a switch on another. The corrected
units passed 120 robustness checks. Four prior raw and archive pairs
also resumed with positive heating after rejection of the false pole.

**P38 feedback cost after the pole and mass repairs.** All 34 resource comparisons passed the 1.5 screen on 128-step electron and ion histories. The worst ratio was 1.071, and both readers passed 26 continuation and history checks. [Writer and reader evidence](../benchmark/measurements/ray_branch_2026_12_28/poles/README.md#resource-comparison-after-the-pole-and-reference-mass-fixes) predates the separate Maslov threshold correction.

**P36 oblique cancellation and relative depth.** The elastic sampler lost 106 of 1,024 small residual vectors, changed four downstream birth decisions and misclassified 105 of 1,350 near-threshold draws. A high-precision fallback and a separate relative-depth policy corrected the samples while preserving replay of both earlier laws. [Tests and history evidence](../benchmark/measurements/subnormal_reaction_2026_12_28/relative/README.md) include 116 checkpoint checks, 3,959 package checks and the unchanged 64-row Case 49 record.

**P38 normalized masses and Maslov histories.** Two proton references now recover an exact mass-3 receiver. Conversion inputs are checked at solver precision before products. Heating rejects invalid representation changes while permitting a position-space reset on conversion. [Independent checks](../benchmark/measurements/ray_branch_2026_12_28/poles/representation/README.md) passed 1,473 package assertions, 559 controls, 12 restoration checks and all 29 Case 33 comparisons.

**P18 lost uniform current.** A periodic projection erased the mean and accepted a zero residual on 24 of 36 large-contrast currents. Summing the represented inputs before projection and restoring lost means passed 108 current and 108 field controls, a prior two-rank history, 7,184 serial checks and the 2/4/8-rank suites. [Evidence and costs](../benchmark/measurements/implicit_dc_2026_12_28/README.md) include the failed unconditional replacement. Finite-mass convergence and nonuniform transverse fields remain under investigation.

**P36 elastic velocity relative to a moving target.** The independent axial and oblique controls found 20 wrong birth decisions in 30 coupled cases. Joint rounding now also handles one small velocity component. [The repeated sweeps](../benchmark/measurements/subnormal_reaction_2026_12_28/moving/README.md) resolved all 3,638 axial and 3,072 oblique trials, 6,244 package checks and all 64 Case 49 criteria. A warm Float32 control now invokes the fallback and allocates 82,008 bytes. [Hosted Case 49](../benchmark/measurements/subnormal_reaction_2026_12_28/relative/README.md#hosted-case-49-repeats) also passed on the two earlier samplers.

**P14 cyclic cross-species histories.** Both species now have to supply their additional visits from the same self-pair and triplet budget. The old path accepted seven visits in a six-visit history. [Independent controls](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/reuse_angles.md) include 3,891,972 valid count comparisons, 356 CPU assertions and 1,825 checks on each physical CUDA version. The angle and moving-wave rows agreed. Metal remains unverified.

**P14 resident bath followed by Coulomb collisions.** Cartesian CUDA schemas 10 and 11 retain both openings, replay the two velocity maps and publish after both succeed. [Physical results](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/README.md) per release include 818 public and 10,145 science and resource checks, with 36 numerical rows matching. The largest moment residual was 4.035 standard errors. Both releases used zero uploads and six additional small downloads. The next review found a two-cell cyclic visit inconsistency.

**Physical CUDA regression at `fb7d0429`.** On the RTX PRO 4000 outside MPI,
the complete [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/fb7d0429-6.4.1.txt)
and [CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/fb7d0429-6.txt)
suites passed 85,797 checks each on Julia 1.13.5, taking 41m47s and
40m49s in the test harness. These results predate the ordered bath
and Coulomb source.

**P36 cost of oblique scattering.** [All 8,192 outgoing velocities](../benchmark/measurements/subnormal_reaction_2026_12_28/moving/bounded/README.md)
matched the prior high-precision calculation. The new bound resolved
6,352 without that fallback. Float32 warm allocation for 65,536 ordinary
markers with a supplied workspace dropped from 82,008 bytes to zero.
The Float64 near-cancellation stress test still needed 1,023 fallbacks
in 1,024 attempts. A separate drifted subnormal kick remained under review.

**P18 transverse structure.** [Nearly planar seeds](../benchmark/measurements/implicit_dc_2026_12_28/planes/README.md)
lost a field amplitude of 2/3 and changed normalized unit work to zero
or −21.33. The correction passed 480 earlier-history checks, 256
projection and work controls, 7,210 package assertions and 1,303,
2,403 and 4,603 rank-local checks on two, four and eight ranks. The
scale of a removed gradient can still affect a separate subnormal wave.

**P18 finite marker mass at CIC knots.** A [three-plane calculation](../benchmark/measurements/implicit_dc_2026_12_28/finite/README.md)
showed that the midpoint acceleration changes the projected current.
One budgeted Maxwell correction and a fresh full action recovered all 18
formerly rejected Float64 cases across serial and two-rank runs. The
36 primary solves passed the original gates. Weights 128 and 256 still
have refusals in the wider sweep.

**P14 whole self groups in cyclic visits.** [The new bounds](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/groups/README.md)
exclude another 2,104 impossible counts and admitted all 370,343
valid cases tested. On both physical CUDA versions 1,409 checks passed.
A separate 4,096-cell angular control distinguished the source order.
The isolated bounds still admitted 8,479 impossible counts.

**P18 scale after gradient removal.** [A 5 × 5 × 3 transverse wave](../benchmark/measurements/implicit_dc_2026_12_28/planes/scale/README.md)
previously lost up to 1,619 subnormal units. All 40 seeded and unseeded
cases now give the exact inputs on that component. The 384 additional
projection checks, 7,226 serial assertions and 1,347, 2,491 and 4,779
rank-local assertions on two, four and eight ranks passed.

**P36 translated impulses.** [A normal drift](../benchmark/measurements/subnormal_reaction_2026_12_28/moving/translated/README.md)
exposed four missed and four extra births. The adopted rounding agrees
on all 3,456 targeted vectors and 16,384 deliberately ambiguous batch
outputs. Package checks passed 6,314 and Case 49 passed 64. The stress
beam cost rose by factors of 9.28 and 10.16. Both warm allocations
stayed at zero with the supplied workspace.

**P38 prescribed ion releases.** [Two impossible clocks](../benchmark/measurements/ray_branch_2026_12_28/thermal_release/README.md)
had preserved the total waiting heat while changing the next release.
Exact inversion of the scheduled exposure and a two-duration check
passed 6,874 independent comparisons, 24 restart assertions and 160
package checks.

**P14 joint histories.** [Enumeration of cell occupancies](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/joint/README.md)
excluded 137,572 impossible small histories that had passed the earlier
bounds. The physical tests passed 1,565 assertions per CUDA version.
The table adds 330,848 bytes per extension and no measured allocation
per warmed call. Longer histories still use necessary bounds.

**P38 equatorial conversion and basis independence.** Six previously
missed saddles in the 62–64 MHz scan now converge when vertical coordinates
remain exactly zero. The first symmetry test then exposed a 3 by 3
transmission error under eigenvector basis changes. The reduced Hermitian
solve brings the maximum difference from the midplane below 1.14 × 10⁻¹⁴.
[The checks](../benchmark/measurements/ray_branch_2026_12_28/poles/midplane/README.md) include all 29
Case 33 gates and 3,473 Raycon and annulus tests. A longer trace can
still fail at a caustic. The work on P38 remains open.

**P18 finite-weight streaming.** Resolving weak Boris corrections
and rechecking field-only directions within the existing budgets recovered
34 previously declined cubic cases in each of serial and two-rank runs.
All 90 now pass in both. [The study](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/README.md)
also covers 216 rectangular cases, independent velocity and field checks,
3,626 package assertions and two, four and eight ranks. Four of 18
serial trials at W = 4096 stopped without publication before the
[bounded correction](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/weighted/README.md).

**P14 long collision histories.** The resident count checks now use the
per-cell capacity of the two populations and the parity of matched visits
for two rows on each side in two cells. [Exhaustive controls](../benchmark/measurements/cartesian_coulomb_2026_12_28/charged/ordered/joint/overlap/README.md)
excluded 11,310 previously admitted impossible totals through 24 intervals.
Both CUDA versions passed 5,045 combined host and physical checks.

**Physical CUDA regression at `144434c8`.** Both suites ran outside
MPI on Julia 1.13.5 and the RTX PRO 4000. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/144434c8-6.4.1.txt)
passed 86,685 checks in 41m22.5s and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/144434c8-6.txt)
passed the same 86,685 in 39m37.7s. Later changes require a new full run.
[Hosted reaction statistics](../benchmark/measurements/subnormal_reaction_2026_12_28/relative/README.md#repeats-with-translated-impulses)
passed all 64 checks on both c383debe and 916c16b1, reproducing both
previous numerical variants with identical decisions. All 11 [main
CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52269468888)
also passed at 916c16b1.

**P38 successive sector releases.** A steady and a scheduled launch
could pass every energy check with incompatible durations across three
earlier intervals. The new [clock controls](../benchmark/measurements/ray_branch_2026_12_28/thermal_release/sequence/README.md)
cover 18,000 genuine sequences, 256 kicks and 182 package assertions.
A partial set of release times cannot determine every earlier step.

**P38 circular phase and exact zero derivatives.** A one-spacing
change could rotate the polarization phase by a quarter turn. A dense
symmetric plasma also produced two nonfinite determinant variations.
[Independent checks](../benchmark/measurements/ray_branch_2026_12_28/poles/midplane/phase/README.md) cover 500 unitary rotations,
the 1 MHz Hessian and the 62 MHz transmitted root. All 29 Case 33 checks
pass. Conversion timing and amplitude convergence still need work.

**P38 feedback policy replay.** Old traces that failed a Hessian
or amplitude check could interrupt replay of other policies or mask the
expected mismatch. [Three fresh-process comparisons](../benchmark/measurements/ray_branch_2026_12_28/poles/midplane/retrace/README.md)
checked zero and oblique launch angles, changed partitions and rejection
of mixed maps. A historical split continued after both restore formats.

**P14 D1 CAM-CL.** The Boris fallback, rounded opening-clock
lower bound and magnetic cancellation guard passed [40 physical
checks per runtime](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#original-d1-solver). The clock
case includes two minimum steps and a later change in subdivision.

**P14 Cartesian CAM-CL.** Both CUDA.jl environments passed
[2,935 checks](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#cartesian-qualification) on the
RTX PRO 4000, including signed dispersive modes in D1–3, the oblique
ion sound mode and a separate D2 matrix solution. The original line
dispatch and restart families remain available. The five-row chart is
unchanged because closure and source combinations remain open.

**P14 Cartesian CAM-CL workspace.** A cyclic step requires only the
current magnetic rate. Initial checkpoint validation still needs four
scratch vectors in Float64. Reusing the idle trial and force arrays
preserves that check. On both CUDA versions the [revised solver](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#storage-and-copies-per-step)
passed 2,935 checks. The storage inventory decreased by nine arrays.
Reading the opening moments directly also removed four device copies
per step on all four measured grids.

**P38 conversion basis and JET.** [CI after the saddle revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52272010551/job/161651643918)
reported two uses of a potentially undefined local basis. The
two-dimensional tensor now returns its original coefficients and an
explicit absent basis. The three-dimensional reduction returns its
projected tensor, gradients and basis together. [JET 0.13.7](../benchmark/measurements/raycon_subspace_2026_12_28/jt181exact.txt)
passed all 16 checks with zero package reports and 86 others on
Julia 1.13.5. [Raycon](../benchmark/measurements/raycon_subspace_2026_12_28/jt181ray.txt) passed 675 checks,
559 independent controls and 29 Case 33 metrics. The [feedback run](../benchmark/measurements/raycon_subspace_2026_12_28/jt181feedback.txt)
passed 334 checks. The local run used the same Raycon source with
an earlier, unloaded device collision extension.

**P26 density coordinates.** The [exact registration bounds](../benchmark/measurements/oblique_density_2026_12_28/README.md)
place all six paired length runs above the 10% proton limit for shifts
and mixtures within two ion inertial lengths. A separate minimizer
checked all 16 bounds, 96 offset errors and 24 archived decisions.
The physical grid registration in the source archive remains unknown.

**P26 interpolation between grid points.** [CIC loop integrals](../benchmark/measurements/oblique_cic_2026_12_28/README.md)
showed nonzero circulation of a conservative pressure field and
nonzero flux of a solenoidal magnetic field. The opening and short
history tests passed 250 and 195 assertions. An independent
calculation matched 160 measurements to within 3.5 × 10⁻¹⁶. Closing
these loops in the shock ramp would require changing the measured edge
integrals. No score or interpolation rule changed.

**P18 finite residuals and backtracks.** A finite probe or rejected
line trial left stale infinities in the convergence error. Exhausting
the line budget counted an unused halving. [Reevaluation](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/weighted/README.md#rejected-trials-and-the-larger-sweep)
now recovers the reported components. All 42 limited-budget decisions
per execution mode matched the bounded-probe revision. Independent
solver checks covered 648 serial cases and 384 two-rank cases.
Large weights can still amplify midpoint rounding, especially in Float32.

**P14 Cartesian CAM-CL process boundaries.** [Both CUDA version orders](../benchmark/measurements/cuda_camcl_2026_12_28/README.md#restart-across-cuda-versions)
passed 72 restores each at `9a30e0d0`. The initial whole-snapshot
comparison identified the two version strings that a new runtime
updates. The final comparison checks those tags against each process
and requires exact agreement on all remaining state and metadata.
[CI at `18f291de`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52278171523)
also passed all 11 jobs, including JET.

**P14 persistent pair times.** A negative zero at initialization
could leave an accepted step that the checkpoint writer rejected.
A persistent receipt could also claim a preceding substep incompatible
with its opening clock. Both CUDA solvers now require the positive-zero
origin and check the represented interval before admitting a pair.

**P14 lower endpoint for a cyclic default interval.** The original
line solver checked an RK4 sixth step during construction and a cyclic
half step during updates. It now applies the same cyclic check to both.
[The two CUDA suites for these changes](../benchmark/measurements/cuda_camcl_2026_12_28/clock/README.md)
passed 1,672 checks apiece with the RK4 control unchanged.

**P38 perpendicular conversion and focusing.** The 15-sample
warmup could skip the inward crossing. An anisotropic wavefront could
also exceed both Maslov thresholds and switch repeatedly. [Independent
radial and tangent calculations](../benchmark/measurements/ray_monitor_2026_12_28/README.md)
checked the localized minimum and passage through four parent and one
child focus. Cylindrical field derivatives removed a Hessian symmetry
failure close to the axis. All 29 Case 33 criteria and both sets of
eight prior maps passed. The axis itself remains singular. The new
perpendicular predictions and extra cost are documented separately.

**P26 pressure gather.** A second checkout reproduced the four
[Hermite probe tables](../benchmark/measurements/oblique_cic_2026_12_28/hermite/README.md)
byte for byte and an independent polynomial evaluation agreed to
3.11e−15 at 2,080 sampled positions. Closing the pressure loops by
changing only the gather increased self force and opening noise and
lost the CIC work identity. The production method, campaign thresholds
and package status remain unchanged.

**Physical CUDA regression at `9a30e0d0`.** On Julia 1.13.5 outside
MPI on the RTX PRO 4000, [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/9a30e0d0-6.4.1.txt)
passed 88,114 checks in 39m29.0s and [CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/9a30e0d0-6.txt)
passed 88,114 in 38m10.4s. These runs precede the CAM-CL clock
changes and the second ordering of the two velocity sources.
[All 11 main CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52279912496)
also passed on `2178f73e`.

**P18 pencil moment exchange.** Exact integers and powers of two now
reach the owner before normalization. The [wave comparison](../benchmark/measurements/pencil_exact_moments_2026_12_28/README.md)
matched 112 rank states and all orders at 2, 4 and 8 ranks. Combined
with the continuity filter, the largest allocation per step decreased
17.5–26.9%. Independent tensor and retry probes passed 192 and 36
rank-local checks. The distributed suite passed 1,651, 3,099 and
5,995 on the same three layouts. These are single-node results.

**P14 scattering before thermal relaxation.** The reverse order
uses Cartesian schemas 12 and 13. Each opening survives a failed
proposal and replays on the GPU. [Two CUDA releases](../benchmark/measurements/cuda_endpoint_order_2026_12_28/README.md)
each passed 3,396 solver, 5,925 independent, 2,028 relaxation and
348 transfer checks. Both restart directions passed 72 restores
apiece. Increasing from 1,792 to 32,512 markers kept downloads at
872–888 bytes per step and uploads at zero in the measured cases.
Other source combinations and hardware remain open.

**P38 power at a late split.** The earlier two-component ray
stopped with combined power 1.2382409853. Two three-component rays
missed their split. [The same eight rays](../benchmark/measurements/ray_monitor_2026_12_28/intervals/README.md)
passed 34 checks after the fixes, including final time and unit power.
The ray and feedback suites passed 877 and 344 checks. All 29 case 33
metrics passed and the seven result tables matched byte for byte.
[Main CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52282298669)
passed all 11 jobs on the preceding monitor implementation at `3213e206`.
Oblique first-minimum selection remains open.

**P18 weak streaming impulses.** Eight shifted Float32 controls
had a representable kick with the wrong sign. A budgeted Boris
retry corrected all eight while retaining the [same 1,366
acceptances and 74 refusals](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/README.md).
Both two-rank layouts passed 28 direct sign checks in total.
Fourteen controls still had stationary axial velocities with residuals
of two to six epsilons. At W = 4,096 the Float32 kinetic energy change
can have the wrong sign even when the velocities respond correctly.

**P26–27 and P38 hosted checks at `c383debe`.** The firehose,
ion cyclotron, Weibel, reconnection and Raycon runs passed
81, 81, 4, 79 and 29 metrics. All [274 recorded decisions](../benchmark/measurements/hosted_instabilities_2026_12_28/README.md)
matched their individual job logs. These runs exclude the two
oblique shock campaigns.

**P18 CUDA spectral Maxwell solve.** The [prescribed-current test](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md)
passed 126 assertions on each physical CUDA stack. It covers a
longitudinal correction, a transverse wave and a uniform current in
one to three dimensions, Float32 and Float64. A fresh forward transform
checks the stored fields. This isolates the field block from the
coupled particle solve.

**P18 sparse exact moments.** Independent rational CIC, TSC and
PCS controls passed 160 checks per rank on two and four local ranks.
Lazy integer rows and one signed weight per marker reduced the
[largest rank allocation](../benchmark/measurements/pencil_exact_moments_2026_12_28/current/moments.md)
from 59.70 to 19.55 MB for sparse full replay on 65³ cells and
from 20.83 to 13.72 MB for 8,192 pairs per rank on 33³. These are
deposit measurements. Multi-node scaling remains open.

**Physical CUDA regression at `ca6fb380`.** Both complete suites ran
outside MPI with Julia 1.13.5 on the RTX PRO 4000 Blackwell.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/ca6fb380-6.4.1.txt)
passed 88,737 checks in 35m17.3s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/ca6fb380-6.txt)
passed 88,737 in 33m58.1s. These runs include the two bath and
collision orders. They precede the new Cartesian implicit EM solver.
[All 11 hosted checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52287713282)
passed at `0a625c80`.

**P18 CUDA spectral current.** A changing pair with local rate ±1
beside stationary charges returned zero current at all nine nodes.
Transforming the pointwise increment preserves the weak signal. Exact
axis symmetries also prevent off-axis forces in the coupled uniform
drift. The [field tests](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#separated-charge-scales-and-spatial-symmetries)
passed all 132 checks on each CUDA version, both precisions, on the
physical RTX PRO 4000 outside MPI.

**P15 neighbor drift.** Single rounding at the periodic seam repaired
145 wrong destinations per shape among the negative cases and two lost
positive residues per shape. A separate 512-bit calculation exposed
663 rounded-sum reference errors. After correction the
[route tests](../benchmark/measurements/slab_routes_2026_12_28/seams/README.md)
passed 30,980 checks and 3,996 targeted crossings per CUDA runtime.
Inter-device transport is still unverified.

**P15 reaction checkpoint writer.** The writer now replays the
latest products and original optical depths before creating a
generation. [Device replay](../benchmark/measurements/slab_routes_2026_12_28/seams/sources.md)
rejected ten altered records on each CUDA runtime. A local replay
of 524,288 product rows allocated 22.55 MB, down from 265.74 MB.
The collective rejection and manifest preservation test needs
multiple physical devices.

**P18 distributed charge rates.** A small integrated continuity
error hid a current error of 34.14% of the represented density rate.
[Scaling the step and the charge increment together](../benchmark/measurements/pencil_exact_moments_2026_12_28/current/README.md)
reduced that fraction to 6.82 × 10⁻⁸. Forty explicit and implicit
cases with stationary and transverse controls passed current and
restart checks. The implicit suite passed 1,727, 3,251 and 6,299
assertions on two, four and eight local ranks. The four-rank
explicit suite passed 1,309.

**P26 oblique repeat.** [Both repeated jobs](../benchmark/measurements/oblique_pressure_2026_12_28/repeat2104/README.md)
now give the same downstream base field, 2.835711942216044. The
original exact equality test and all 72 decimal decision checks
passed. The physical thresholds still failed in six of 24 Case 42
and three of 12 Case 46 comparisons. The peak, profile and mesh
discrepancies remain open.

**P18 single-GPU spectral midpoint solver.** An independent review found
that cyclic shifts of a signed three-cell stream could erase the raw
current mean, two half-kicks could erase a whole representable axial
impulse, and rounded differences could hide an Ampère defect of 2⁻⁵⁴.
Signed DC reductions, a single axial electric kick and directed bounds
on the represented Lorentz and Maxwell equations now cover these cases.
A 20-step oscillation also exposed density drift from rounding absolute
positions. Both storage precisions carry coordinate remainders.
[Physical tests](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#coupled-spectral-midpoint-pic-on-one-nvidia-device) passed 1,904 checks per
CUDA version and 72 raw or archive restorations between versions. The
17³ Float32 timing regressed. Scaling, wider boundary support and final
independent review remain open.

**P15 periodic crossings at the Float64 range limits.** The neighbor
kernel had rejected motions with a supported displacement and a valid
wrapped coordinate when the unwrapped sum overflowed or became negative
subnormal. Both shapes now agree with direct routing and exact rational
reduction. [Physical checks](../benchmark/measurements/slab_routes_2026_12_28/seams/README.md#large-and-small-periodic-crossings)
on both CUDA versions include an invalid final coordinate that must leave
the candidate unchanged. Multi-device routing remains open.

**P18 opening state and checkpoint integrity.** A fresh NVIDIA audit
reproduced invalid longitudinal fields that advanced and then failed
save, altered wave numbers and tracer inventories, nonfinite currents
and aliased records. Device checks bind marker metadata and wave
numbers, recompute the field residuals and check the previous report.
The reader checks all arrays at both endpoints. [Reproduction and cost](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#validation-before-a-step)
cover 2,052 checks on each CUDA version. The extra transform pair and
inventory copies increase the resource cost.

**P14 Cartesian electrostatic FFT scaling.** Profiling a finite source
with a velocity bath found temporary GPU allocations on all eight paths
after the reservoir was exhausted. The generic magnitude and parity
reduction also copied its result to the host. The Cartesian solver now
uses the FFT workspaces for partial maxima and keeps the two final
scalars on the device. [The input tests](../test/device/cuda_cartesian_extent.jl)
passed 520 assertions on each of CUDA.jl 6.4.1 and 6.6.0, including
a three-pass reduction, range failures and successful reuse. The
paired resource checks passed 136 assertions per version with no new
GPU allocation on any of the 15 fixed-size steps in each case. The
Float32 times on 6.6.0 increased in the warm bath controls.

**P14 Cartesian bath and finite pair sources.** A fresh independent
review of the proposed composition reproduced a changed bath epoch
that could advance and then fail on save. It also reproduced nonzero
previous work and momentum before the first eligible interval. The
live epoch check and two-boundary test now reject both histories.
The [physical runs](../benchmark/measurements/cuda_bath_birth_2026_12_28/README.md#bath-history-at-the-first-eligible-boundary)
passed 21,206 assertions per CUDA version across the composition,
independent cohort and cost studies. The review covers the new order
on a single NVIDIA device. Earlier active intervals cannot be replayed
from the one stored opening.

**P18 implicit GPU trials.** A subnormal midpoint during a valid full
drift verifies that deferring the status read still rejects the step
and preserves the previous state. The drift writes bounded coordinates
on failure and the following deposition keeps its error. [Both versions](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#one-status-read-per-nonlinear-trial)
passed the 2,060 focused checks and 72 restores across the two runtime
directions. Transfers and kernel launches fell. Elapsed time increased
in some cases, including the 33³ Float32 case on CUDA.jl 6.6.0.

**Physical CUDA regression at `3adfe480`.** Both suites ran outside
MPI on the RTX PRO 4000 Blackwell with Julia 1.13.5 and driver 596.36.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/3adfe480-6.4.1.txt)
passed 90,671 checks in 38m37.8s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/3adfe480-6.txt)
passed 90,671 in 38m07.9s. The same revision passed
[all 11 CI jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52297737044).
The suites include the first coupled spectral implicit EM tests
and the slab endpoint controls. The subsequent opening checks, FFT
reductions, new source order and shared status read postdate these runs.

**P26 independent oblique shock controls.** The [packet study](../benchmark/measurements/oblique_stress_2026_12_28/README.md)
reproduced the negative force of a carrier above half Nyquist. Its sign
recovered on finer grids at fixed wavelength. Two independent long runs
and four pairs of short histories reproduced all 16 common output files
byte for byte. The narrow run still misses the published magnetic,
peak and proton criteria. The pressure operator, published profiles,
selection of fronts and gates are unchanged.

**P14 live bath transfers.** A second independent audit changed both
last and cumulative work before any active weight had been exposed.
Later intervals could carry that amount beyond the replay window.
A staged eligibility flag now guards live steps and is reconstructed
on load. [Both physical suites for the change](../benchmark/measurements/cuda_bath_birth_2026_12_28/README.md#validate-live-transfers-before-advancing)
passed 22,116 checks each. All 192 restores across CUDA versions
passed and the reference states stayed byte identical.

**P18 small streaming impulses.** Independent controls found a full
kick hidden by the normwise line test and a rounded longitudinal
projection that rejected previously successful continuations.
An alternate direction now passes the original linear, nonlinear,
projected and constraint checks before it can replace a trial.
Direct rounding of the exact zero mode also removed a dependency
on ambient BigFloat precision. [The comparison](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/README.md)
kept all 318 earlier completions and added 62. The 116 remaining
refusals and the high-contrast Float32 energy discrepancy remain
visible. Caching the transforms reduced whole-step allocations at
four measured sizes. Serial and 2, 4 and 8 rank tests passed.

**P18 CUDA endpoint impulse.** In a uniform field the rounded
midpoint dropped half a spacing. For a light tracer the stored
velocity missed the integrated Lorentz row by eight times the
default tolerance. Two independent reviews identified this case.
The [endpoint check](../benchmark/measurements/cuda_implicit_em_2026_12_28/README.md#a-half-spacing-in-the-lorentz-equation)
now gathers enclosures from both endpoints before publication.
It adds one kernel per charged mobile population on the final
trial. Each CUDA version passed 2,104 focused assertions and
the paired runs passed 72 restorations. This scope covers the
force check on one physical GPU.

**P18 serial trial overflow.** An unrepresentable trial deposit could
escape through an argument error and bypass the solver's probe retry.
[The range test](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/README.md#charge-and-current-outside-the-representable-range)
reproduces a full-length overflow and a finite half-length action in
both precisions. It also verifies the two initial refusal reasons,
rollback and a subsequent valid step. Serial and 2, 4 and 8 rank tests
passed. The 1,440-row scan and both auxiliary sweeps remained identical.

**P30, A167, simultaneous NGP crossings.** With two opposite flights
reaching their cuts together, removing the second row of the plan left
its owner at node 1 instead of node 4. The remaining jump still passed
its own Gauss test. The [localizer](EMPIC_COUPLED_ERROR_CONTROL.md#d1-longitudinal-charge-jump-operator)
now checks the size and root membership of the entire group. Regressions
also remove a matching root, duplicate a row and reorder a valid group.
The [controller tests](../test/models/coupled_empic.jl) integrate the
force across CIC, TSC and PCS support cuts and check the near-light-speed
trajectory against the analytic uniform-field solution. On a symmetric
CIC crossing, zero estimated error coexists with a true error twice
the requested tolerance. Neither the estimator nor its bounds changed.
The NGP and coupled step tests passed 1,072 checks before the relativistic
control was added. With that control and the accompanying checkpoint
changes, the local run including restart and I/O passed 2,090 checks
on Julia 1.13.5.

**P18, A166, spectral response and field endpoints.** The independent
checks exposed a species-splitting dependence, loss of a one-spacing
uniform electric increment and a missed curl on a strong guide field.
The first combined candidate also failed to reproduce 16 valid one-step
schema 1 files across two precisions. The [versioned solver](../benchmark/measurements/cuda_implicit_em_2026_12_28/response/README.md)
retains exact historical replay and continuation, with the stronger
endpoint checks. Each physical CUDA version passed 2,396 focused and
1,026 supplementary checks, including 60 valid historical restores
and 12 transactional refusals. Each version read 36 wave files per
schema from the other runtime and reproduced the next step.

**P18, serial midpoint curls.** An axial gradient produced a spurious
magnetic update on prime transverse axes. Across the [75 FFTW cases](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/planes/README.md),
six linear and six line search refusals disappeared after exact removal
of the axial part before the transform. The original 63 successes
needed 2,488 residual calls in place of 2,900. Independent gradient
and perturbation checks cover all axes in both precisions. The Linux
failure at `85839656` had a different symptom in the same stream test.

**P14, A170, velocity bath and finite births.** The [physical variance check](../benchmark/measurements/cuda_bath_birth_2026_12_28/README.md#thermal-variance-marker-precision-and-published-transfers)
failed all 12 assertions before the correction and passed all 12 after
it. The audit also showed that rounding a marker through Float64 could
mask a subnormal and that advancing a modified live receipt could
publish fictitious work. Direct marker conversion and a bound copy of
the last scalar receipt cover these cases. Each CUDA version passed
24,874 focused checks. Both directions of cross-version restart passed
with 192 raw or archive restorations in total.

**Physical CUDA regression at `7788efed`.** On Julia 1.13.5 with
driver 596.36, both suites ran outside MPI on the RTX PRO 4000
Blackwell. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/7788efed-6.4.1.txt)
passed 92,813 assertions in 46m39.2s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/7788efed-6.txt)
passed 92,813 in 46m23.3s. These concurrent runs establish regression
coverage at the named commit. Timing includes compilation.

**P18, A169, line acceptance, streaming work and separated modes.**
[The independent tests](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/acceptance/README.md) passed
402 of 402 checks, up from 389. Exact comparison rejects a line trial
just above the Armijo bound. Extreme Fourier coefficients now retain
eight representable responses. The default-budget Float32 control
now has a kinetic change of −0.005859375 instead of +0.023437503.
Budgets one and two still allow the wrong sign. The serial group passed
3,962 assertions and the two- and four-rank pencil tests passed
1,759 and 3,315. Three previously successful shifted streams fail the
linear gate after the axial curl change. They also fail without A169.

**P18, A173, local axial subtraction.** A separate 7 × 11 × 3
reproducer reached the earlier missed impulse and zero charge
symptom. The [local check](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/planes/local/README.md)
preserved all 360 shifted and FFT plan controls while reducing
allocations per curl from 1,904 and 2,080 bytes to zero. The wider
stream sweep still has 19 linear refusals. The earlier curl repair
at `71893a2c` passed [all 11 jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52315726585).

**P18, stalled linear reduction.** The [fixed-velocity retry](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/fixed/README.md)
recovered all 19 linear failures on the three-plane sweep, including
the three regressions from changing the midpoint curl. All other
1,421 rows matched. Three-step completions increased from 380 to
408 out of 496. The extra field direction spends a linear iteration
and still needs the full coupled reduction. The 88 incomplete
histories fail the line search at their second interval.

**P30, A167 and A172.** The coupled writer and restore now check the
original storage layout and replay one detached macro per operation.
Replays reject an impossible opening charge, current, trial or FFT count.
Persistent NGP checks geometric ownership and the prior clock before
replacement. [Earlier files, live histories and resource measurements](../benchmark/measurements/coupled_empic_history_2026_12_28/README.md)
cover 3,527 focused assertions and 200 previous-file checks. Median
allocations fell by 45.6–46.6% on saves and 18.1–19.1% on restores.
Raw restore elapsed medians rose by 2.3–23.9% in the final comparison.

**P38, A177.** A missing or duplicated transmitted branch changed
a calibrated launch even when ray and amplitude array lengths agreed.
The annulus reader now checks the recorded split, matching launches,
parent and extinction history. [Converted rays and two-channel continuation](../benchmark/measurements/raycon_feedback_2026_12_28/conversion/README.md)
include 21 previously missed refusals, 108 independent launch checks,
1,150 ray and heating assertions and 416 simultaneous-channel checks
across both precisions. The resource and full workflow checks are separate.

**P30, A176.** The [physical-space Case 50 implementation](../benchmark/measurements/coupled_empic_history_2026_12_28/orders/README.md)
reproduced all 32 fit decisions. The largest component difference at
40 fixed-proposal endpoints was 1.67 × 10⁻¹⁴. The original three
plane orders and the line NGP order remain outside [1.75, 2.25].
Six fresh continuations and six mismatched policies behaved as required
on the historical source. The new calculation ran again with the same
160 rows.

**P36, A178.** Both recombination readers admitted 32 impossible histories
at probabilities that round to zero or one. They now bound partner
inventory and distinguish the combined donor rate from the individual
draws. All [32 refusals](../benchmark/measurements/reaction_growth_2026_12_28/probability/README.md)
preserved the destination. The focused, lifecycle and paired runs passed
6,360, 960 and 3,788 assertions, and Case 49 passed all 64 criteria.
Two timing flags in the paired resource study remain open.

**P12–P14, A174.** A ratio next to a clock boundary exposed early
births, lost recoil and inconsistent hybrid and Yee coefficients.
Direct rounding corrected all six [bracket failures](../benchmark/measurements/cuda_bath_birth_2026_12_28/rounding/README.md).
On each CUDA release 18,256 input and device assertions, 10,216 physics,
resource and writer assertions, and both fresh readers passed on the
physical GPU. The separate cross-version checks verify the provenance
of both endpoints.

**P12–P14, A179 follow-up.** A first area outside normal range
distorted the density of a uniform lattice by changing the volume.
After repairing construction, six Float64 neutral lattices still
failed because a weak Poisson multiplier vanished before acting on
the charge. [The combined repair](../benchmark/measurements/cuda_cartesian_volume_2026_12_29/README.md)
passed 264/264 checks on each CUDA release, including preserved errors
for nonzero fields outside the admitted range.

**P38, A180.** Three heating readers accepted a clipped amplitude
on a completed geometric ray. In an unsplit case the in-mesh electron
fraction rose from 0.299742 to one. [Span, restart, power and absorption
checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/README.md)
now reject the 15 malformed inputs across all readers. The 1,856
package and 108 standalone checks passed. A separate three-population
history passed 109 writer and 154 fresh reader checks.

**P38, live endpoint work.** Writers now check the original storage
and accepted phase before detaching, then reconstruct the endpoint once
under the same lock. All 930 [focused checks](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/README.md)
passed. The two fresh readers passed 120 checks each. All 68 pooled
resource comparisons were within 1.5. Three individual timing flags
and the missed ion allocation target are retained.

**P38, A182.** A geometric branch and its amplitude could both end
early. An undeserved absorption stop or a finite power gain could
also pass. [Common endpoints and per-segment power checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/branches/README.md)
recovered 36 missing refusals. The probe, package heating, standalone
conversion and Case 33 checks passed 517 assertions. The paired pulsed
receivers passed 202 writer and 280 fresh reader assertions.

**P38, exact ion kick.** The second writer study exposed substantial
time and allocation in replay of the thermal kick. Integer square roots
now give the lower IEEE significand directly. The exact midpoint
comparison is unchanged. [Both searches and a 4,096-bit reference](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/radical/README.md)
agreed in 30,000 comparisons. Allocations per 4,096 inputs fell from
88.3 to 13.3 MB in Float32 and from 178.3 to 13.8 MB in Float64.

**P18, A181.** After two currents miss the nearest representable
axial field, a proposal on the opposite side of the full kick recovered
8 of 88 refusals and 62 more in a [wider sweep](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/fixed/opposite/README.md).
All 1,440 shifted rows matched. Kinetic sensitivity, 80 unresolved
histories and 3,984 stationary markers that would move under a
once-rounded kick remain visible. The serial group passed 4,186
assertions and fresh continuation passed 208.

**P18, A171, A175 and A179.** The spectral CUDA stepper now accepts
prescribed durations and binds each closing clock to its actual
opening. New fixed and variable records divide exact mean sums
before rounding. Separate charge-change tails, direction masks and
local transverse impulses preserve weak fields and currents. A
representable cell no longer depends on a normal first area. On
[each CUDA release](../benchmark/measurements/cuda_implicit_em_2026_12_28/intervals/README.md)
3,710 coupled and wave assertions, 761 independent and storage
checks and cross-version readers for all four schemas passed.
Time orders were 1.938–1.984 on unequal steps. Transfers stayed at
4,040 bytes in the two-trial study. Host allocation and several
elapsed costs rose. This covers a single device outside MPI.

**A185, Raycon conversion and replay.** In the [62 MHz controls](../benchmark/measurements/raycon_feedback_2026_12_28/transport/split/README.md)
a one-spacing difference between two representations of the same
event rejected two valid trajectories carrying positive ion heat.
The aligned time passed 256 launches and 216 additional checks.
A previous resolved map still replays exactly, including four nodes
whose newly computed values change. A second [older writer](../benchmark/measurements/raycon_feedback_2026_12_28/transport/split/r349old.txt)
from `c12fad74` and [combined reader](../benchmark/measurements/raycon_feedback_2026_12_28/transport/split/r349reload.txt)
passed 15 read checks. The combined local tree with the A183
restart checks and `1feb9596` passed [8,200 assertions](../benchmark/measurements/raycon_feedback_2026_12_28/transport/split/jet346test.txt)
and [whole-package JET](../benchmark/measurements/raycon_feedback_2026_12_28/transport/split/jet346.txt) with zero package
reports and 86 external reports. These serial results leave the
remaining standalone history checks and CI open.

**A183, P36 recombination and product reuse.** [Both readers](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/README.md)
now refuse 48 records whose removals or survivors were impossible
given the available ions, products or interval durations. Independent
hazard checks covered 1,920 records. Case 49 matched the control's
64 rows exactly. The two failed timing controls, 17 rows differing
from an older archive, backend scope and remaining G7–G10 checks
are recorded separately.

**A186, stored weights, neutral scattering and exact arithmetic.**
[The independent audit](../benchmark/measurements/affine_receipts_2026_12_29/README.md) passed 155,218
IEEE root checks. Flushing subnormals could hide a half-unit charge
from periodic neutrality. Scripted collision draws reversed a
transverse sign or changed the next ionization decision. The corrected
kernels passed the independent and package controls. Narrow MPFR
ranges and directed BigFloat rounding are covered separately.
At the largest tested exponent limit the internal 90-bit root sum
went from 7,424,984 to 63,680 allocated bytes.

**A187, P38 supplied Raycon histories.** [Independent solves](../benchmark/measurements/raycon_feedback_2026_12_28/transport/standalone/README.md)
that both balanced power to one gave different deposited fractions
when a short amplitude solve was paired with a longer geometric ray.
Both receivers now refuse that pairing. Tests for missing parent
and conversion fields went from 12 missed refusals to 279 passes.
Prescribed unequal-step budgets and restart passed 256 writer and
304 reader checks. The fresh physics calculation passed 1,620.
The [larger live cases](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/radical/README.md) met the 20%
allocation target in both formats for both receivers at both sizes.
The eight-cell ion archive missed its time target. M063 remains open.

**Physical CUDA regression at `2858d3e9`.** The full Julia 1.13.5
commands ran outside MPI on the RTX PRO 4000 Blackwell with driver
596.36. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/2858d3e9-6.4.1.txt)
passed 94,647 checks in 46m05.5s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/2858d3e9-6.txt)
passed 94,647 in 45m16.4s. The processes shared one GPU and include
compilation. [Hosted CI on that revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52338445612)
failed the Julia static analysis check, corrected by `1feb9596`.
All eight test groups and both extension jobs passed at
[`b9aacc41`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52343320512).
The independent formatting job failed there. `0572a5b8` applies its patch.

**Combined CPU verification at `b9aacc41`.**
[8,598 assertions](../benchmark/measurements/raycon_feedback_2026_12_28/transport/standalone/jet351test.txt), both
[standalone receivers](../benchmark/measurements/raycon_feedback_2026_12_28/transport/standalone/README.md) and the
[exact arithmetic drivers](../benchmark/measurements/affine_receipts_2026_12_29/r353exact.txt)
passed. The [separate live study](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/both/README.md)
passed all 34 long-history resource screens and 62 of 68 pooled
larger-grid screens. All six remaining flags were times.

**P38 supplied conversion histories.** A fresh audit reproduced a
threefold incident power at the parent restart that passed validation
when the child omitted its log powers. The
[reproducer](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/README.md)
went from 14/17 to 17/17 across three receivers. The parent now keeps
its split check independently of the child's record. The combined
tree passed 1,037 receiver, 1,620 science and 120 continuation checks.
This closes that input defect. M063 still needs the broader review.

**P30 periodic reference.** The [independent audit and repeat](../benchmark/measurements/coupled_empic_history_2026_12_28/orders/wrapping/README.md)
reproduced 306 inaccurate or nonfinite weight rows. Wrapping first
reduced the maximum absolute error to 1.28 × 10⁻¹⁵. Reusing the
one-dimensional weights reduced median thread cycles by 5–34% on
the four multidimensional profiles in the first study. Line costs
were mixed. All 113 bounds-checked tests passed. The four original
order misses remain after reprocessing the production snapshots.

**P14 finite sources followed by an immediate bath.** The new
[Cartesian composition](../benchmark/measurements/cuda_birth_bath_2026_12_29/README.md)
passed 2,308 package and 42,576 exposure checks per physical CUDA
release. All 384 cross-version restores matched across the two orders.
Growth downloaded 304 bytes. Fixed counts downloaded 256 bytes with
zero device allocation. The largest delayed Float32 cold control
missed both time screens on 6.6.0. A fresh review found that the
delayed order could retire a changed birth witness on a live step.

**A192 · P14, latest delayed pair velocities.** On both physical
releases a changed pre-bath value survived diagnostics and a zero
step, then disappeared on the next drift. Saving refused it. The
existing birth kernel now verifies both copies for active species.
[Independent three-node field, restart and transfer checks](../benchmark/measurements/cuda_birth_bath_2026_12_29/prefix/README.md)
passed 6,176 + 2,356 + 272 assertions on each release outside MPI.
Two of 32 timing comparisons exceeded 1.5. Older jointly edited
work totals remain outside the last-step replay.

**A190 follow-up · P38, two receivers at one opening.** A 10% change
to only one pressure survived exact replay when both rays stayed
outside the blend. The [shared pressure test](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/common/README.md)
uses the two rounding intervals at identical quadrature rows.
All four bad records were refused after repair and all 276
reader controls passed. For the in-blend malformed Float32 record,
refusal fell from 93–95 s and 67.27 GB to 19–24 ms and 12.62 MB.
[Independent multispecies controls](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/README.md)
confirmed pending D work on the first Float32 pulse. Both high
total velocity rate misses remain in the original study.

**A191 · P38, supplied Raycon branches.** After 4,043 original
checks passed, [34 of 74 independent challenges](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/README.md)
exposed missing checks of conversion power, extinct descendants
and parent indices without event lists. All 74 passed after repair,
alongside 18,019 coefficient checks, 1,247 + 729 package checks,
1,620 science checks and 276 reader controls. The magnitude rule
preserves historical gamma replay. The independent G9 assessment
remains open.

**A188 · P18, counterstreaming axial currents.** The
[serial recovery and independent reference](../benchmark/measurements/implicit_dc_2026_12_28/beams/README.md)
retained all previous completions and gained 25/496 histories and
221/5,400 second intervals. The bounded three-node Float64
projection changed ten earlier step digests. The largest relative
kinetic error among wider gains reached 18.42%. Allocation rose.
The parent repeated 4,490 serial checks, the 11,128-assertion
sweep and the implicit pencil regressions on 2, 4 and 8 CPU
ranks. The direction search remains serial only.

**P38 affinity repeat.** The [24-process repeat](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/affinity/README.md)
on logical processor 4 met all eight larger writer allocation and
time targets. The pooled screens passed 34/34 for 128 intervals
and 66/68 on the larger meshes. Electron construction and archive
reading at sixteen cells still flagged. The comparison used
`0572a5b8`. Later [CI at d2e475b4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52432605389)
passed all 11 jobs. The [next geometry comparison](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/geometry/plan.md)
retains both earlier timing records.

**A193 · P18, forecast the projected field.** A first-update
[projection check](../benchmark/measurements/implicit_dc_2026_12_28/beam_projection/README.md) reduced the
maximum relative kinetic error among the 221 gains from 18.42%
to 11.02%. It kept 4,476 wider successes and saved 76 residual
evaluations. The 256-bit comparison identified 66 sign reversals
and 2,004 zero kinetic changes in the original 4,255 rows. The
parent repeated 8,069 focused and 112 physics checks, 4,618
related serial tests and 1,440 unchanged 3D controls.

**A195 · P38, Raycon geometry and ion grouping.**
[Paired warm writers](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/geometry/writers/README.md)
used concrete third derivatives and exact distance comparisons.
Eight-cell ion raw and archive allocations fell by 42.8% and
42.2%. Median times fell from 202.9/212.6 to 105.9/106.0 ms.
Peak process memory rose about 10%. Independent checks passed
96,050 choices, 460 writer assertions, 280 continuation and
refusal checks and 2,672 package checks. The parent passed 4,139
package and 1,620 science checks. Review 197 below covers inconsistent
shared density and omitted-lineage cases. G9 across longer
histories remains open.

**P14, review 194.** An independent binomial deposition and sheet
calculation reproduced the earlier mesh failures and exposed an incorrect
lower-weight exponent in the derivation. The implementation used D − r.
The [new NVIDIA measurements](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/README.md) retain the two
additional D1 TSC failures per version and two CPU Float32 discrepancies.
Node-loaded proper TSC and all signed pairs passed in D1–3.

**P18, Linux counterstreaming regression.** The opening velocity
difference changed which axial fields were representable on the
next step. The [full-kick trial](../benchmark/measurements/implicit_dc_2026_12_28/beams/opening/README.md) passed 436
targeted checks on Linux and 436 on Windows with Julia 1.13.6.
All 16 Float64 histories completed on Windows and 54 Float32
histories still refused an update. The independent linear bound
and endpoint checks remain in force.

**Physical CUDA regression at `1b69fcf3`.** Both Julia 1.13.5
drivers ran outside MPI on the same RTX PRO 4000 Blackwell under Windows
with driver 596.36. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/1b69fcf3-6.4.1.txt)
passed 95,501 assertions in 51m25.1s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/1b69fcf3-6.txt) passed 95,501
in 49m41.8s. The two processes overlapped and the totals include
compilation. Multi-GPU and multi-node runs remain open.

**P38, review 197.** The [shared-density and power checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/limits/README.md)
rejected eight contradictory opening records and closed gaps in birth
order and available power when optional ray histories were missing.
The independent total-velocity bounds exceed the 1.3 ceiling on both
ion species. The original study remains at 38/40.

**P18, wider periodic support.** The [shape extension](../benchmark/measurements/implicit_clouds_2026_12_29/README.md)
passed 264 serial checks and 3,539, 6,235 and 11,627 rank-local checks
on two, four and eight ranks. A separate reader passed 3,246 checks
on each rank in a two-to-four-to-two restart. Review 198 identified
subnormal gather and range-retry edge cases for separate verification.

**A198 · P18 · Wide clouds at the floating-point limits.** Eight
one-quantum electric impulses disappeared at a knot. A separate MPI
deposit could throw on one pencil during a finite difference probe.
[Regression and wave data](../benchmark/measurements/implicit_clouds_2026_12_29/range/README.md)
cover the selective gather replay and collective rejection, half-length
retry, 2→4→2 restart and independent shifted Fourier waves at 1–8
ranks. Final CPU checks passed 3,160 and 2,200 assertions and JET
reported zero package errors. The single-node evidence leaves
distributed hardware scaling and the device solve open.

**P14 · Specialized line projection.** [Eight physical GPU processes](../benchmark/measurements/cuda_line_poisson_2026_12_29/README.md)
measured the device reduction and shared failure latch. The 16
release and trajectory combinations matched the control endpoint
digests, and the two focused suites passed 9,760 assertions each.
Median step times were 1.86–40.63% lower. CUDA.jl 6.6.0 still
allocated 8,400,896 device bytes per step on the longest line.

**A195 · P38 · Geometry costs.** [24 fresh processes](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/geometry/README.md)
passed all history and compatibility checks. All eight larger writer
medians fell, with 36.70–58.77% fewer allocated bytes. The long
histories passed 34/34 pooled screens. The larger grids passed
67/68. The eight-cell electron diagnostic missed both pair screens
and the pooled time screen. Peak resident size grew 11.2–21.1%.

**A199 · CPU collection drifts.** A Float32 displacement of 2⁻²⁴
repeated at 4 never moves the native marker. The optional compensated
policy keeps accepted remainders and writes schema 3. The
[CPU comparison](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/cpu/README.md) reproduced the two native misses
and passed 120/120 with compensation. All 2,650 nearby checks passed,
with zero JET package reports. The archive and raw readers crossed
four shapes in both directions. Warm alternating steps used about 48
extra resident bytes per marker and took 4.964 versus 4.011 ms.

**P38 · Exact receiver integrals.** Reusing sections and summing
products by ring preserved the complete [four-step diagnostic](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/integrals/README.md)
in four receiver cases and reduced allocated bytes by 41.68–70.20%.
All 5,506 neighboring assertions passed with no package JET reports.
The separate full history comparison retains both original thresholds.

**A201 · P38 · Child launch span.** An attenuated child could
start beyond the last parent sample without violating its power
limit. The [history challenges](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/history.md) now reject those
launches on both deposition paths across all three preparations,
including an amplitude ending before its geometric trajectory.

**A201 · P38 · Common opening density.** The earlier two marginal
tests admitted different densities for the pressure and charge
constraints. Four impossible raw and archive histories overwrote
the step-two destination in the baseline run. The reader now
intersects all three intervals and verifies the rounding of singleton
intersections. The [single and double precision probes](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/history.md#one-projected-electron-density)
passed 26 checks on the integrated candidate. Full opening fields
are unavailable for replay.

**A202 · P36 · Forced ionization.** Both readers published 48
impossible cold-target histories and 12 product histories. A
certain hit now needs its own ordered birth at the correct site
and weight. The [repeat](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/forced/README.md)
passed 120 reader checks, 68 late-exhaustion checks and 7,081
package assertions. A further test at repeated sites exposed a
remaining ambiguity when the full and forced sequences use different
primary assignments.

**P14 · Float32 drift and checkpoint rounding.** The
[device reproducer](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/midpoints/README.md)
failed 24 of 66 checks on each CUDA.jl version. The drift lost
the perturbation deciding a tie or the whole displacement, and
restore rounded a corrupt low word back to the tie. Selective
recomputation and an exact directional spacing test passed all 66,
400,000 device translations and 10,741 focused checks on each
version. Both recovered and continued all 48 historical files.
The CPU tests passed 63 checks. The combined candidate passed
26 JET checks with no package reports.

**A201 · P38 · Pressure impulse from a live ramp.** The opening
map held at the mean gain gave excess pressure integral A Δg h²/12
on a linear ramp. Updating the two midpoint pressures using actual
first-half exposure passed the original [40 time checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/README.md)
including both former misses, 95 extended controls and 2,032
neighboring assertions. All 552 checks of new and earlier reader
histories passed. Three timing pairs met the existing 1.5 limit.
The depletion and material-wall policies remain unchanged.

**P36 · Joint assignment for coincident sites.** A forced primary
could use a birth already needed by an earlier primary in every
ordered explanation of the full batch. The [joint check](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/forced/ordered/README.md)
rejected 12 such histories and passed 159,631 comparisons with
enumeration. A private integration initially changed the product
replay type. Separating the mask restored all three positive cases.
The final run passed 7,086 package and 188 adjacent assertions.
The ambiguous path can take quadratic time.

**A204 · P18 · Field and kinetic precision.** The independent
[Float32 study](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/README.md)
enumerated small kinetic examples and bounded the scalar Ampère
row across binades in 13,559 checks. Two runs produced identical
four-file datasets. On the stored openings 24 of 54 history
refusals and 261 of 876 wider continuation refusals have relative
field error floors above 39.5%. The other refusals and kinetic signs
require separate investigation. No solver criterion changed.

**Physical CUDA regression at `6f1ed9a2`.** All 44 device test
files ran outside MPI under Julia 1.13.5 on one RTX PRO 4000
Blackwell, Windows driver 596.36.
[CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/6f1ed9a2-6.4.1.txt)
passed 95,537 assertions in 58m23.9s and
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/6f1ed9a2-6.txt)
passed 95,537 in 56m43.8s. Both processes overlapped and the
totals include compilation. This run predates the Float32 midpoint
repair. Multi-GPU and multi-node qualification remains open.

**A203 · P38 · Linked branches without conversion records.**
One truncated child lost its transmitted dose. A second child was
treated as dark before its parent lost power. The [30 failing checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/spans/README.md)
now pass with complete or missing geometric samples. The candidate
passed 5,117 package assertions and 564 history checks. All 40
smooth temporal checks passed again. The preceding [physics
repeat](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/r395science.txt)
passed 1,620 checks of damping, feedback, heating and marker noise.

**P36 and M061 on CPU ranks.** The [paired transport measurements](../benchmark/measurements/reaction_growth_2026_12_28/transport/README.md)
compare `e3eb3195` with `037db446` after serial growth and deletion
and under both pair ID policies. All 52 processes passed 4,135 checks
each. Three four-rank time comparisons crossed 1.5, including two
in the predeclared follow-up. The pooled maxima were 1.1782 and 1.0912.
No allocation flag appeared. The migration code is unchanged.
Distributed reaction evolution and exclusive scaling remain open.

**P38 receiver costs before the ramp and ancestry changes.**
[All 24 processes](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/integrals/README.md#full-receiver-and-continuation-costs) passed 1,747 assertions comparing
`c12fad74` with `c56fec97`. The 68 larger and 34 longer pooled
screens passed. The second pair exceeded the 1.5 time threshold
for eight- and 16-cell electron archive reads. All eight larger
writers became faster and used less memory. The
[repeat plan](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/integrals/linked/plan.md) retains both thresholds
on `b9ddb6db`.

**P36 and M062, independent product inventory review.**
[Replaying the stock on each turn](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/forced/ordered/stock/README.md) excludes 28 more
impossible records. A private cursor tracks the exact donor debits.
A second change keeps spent atoms in the speed bound only for
the step that used them. Both changes passed 1,726,012 graph
comparisons, 936 lifecycle checks, 54 fast-donor checks, 7,104
Julia 1.13.5 neighbor assertions and 2,705 on Julia 1.13.6.
The two fourfold size increases now cost 4.62× and 4.25×.
One double-work timing control failed. The four-call follow-up
passed all six comparisons. Wider resource qualification remains open.

**P18 and M034, axial recovery experiment.** Two independent
[runs of the stalled axial update](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/recovery/README.md) matched all 14 output
files byte for byte. The trial preserved 27,171 accepted steps
and admitted 699 more openings and 697 continuations without
enlarging any solver budget. Four openings and 119 continuations
reversed the sign of kinetic energy change. The total change also
reversed in 132 continuations. Work agreed in sign throughout.
The 256-bit references and discrete endpoint bounds explain the
limitation. The package solver remains unchanged.

**P14 and M029 numerical audit.** The [order bounds](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/knots/orders/README.md)
use the unmodified particle, face and RK4 tolerances. Several
original continuum checks cannot pass simultaneously with their
discrete controls on the fixed inputs. All historical failures stay
open. The 518 historical checks passed. Two additional comparisons
missed the 10⁻⁹ threshold by about 1.16 × 10⁻¹⁰. Advancing each
absolute plane translate reproduced both archived D2 orders exactly.

**P18 distributed midpoint curls, A208.** [Independent differentiations](../benchmark/measurements/implicit_clouds_2026_12_29/curl/README.md) found that uniform fields evolved on prime transverse grids. Share the plane extrema and remove a curl-free offset in scratch. Two, four and eight local ranks preserve the fields exactly and retain a unit transverse jump. The charged wave retains second order with one more collective per residual. Distributed Gauss checks and device qualification are separate.

**P38 supplied Raycon energy, A209.** [Direct budget tests](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/README.md) exposed undamped and premature deposits. Check all channels before calibrating either map. Two earlier synthetic controls also exceeded their budgets. Preserve them as rejection cases alongside physically consistent positive controls. The bound requires a conversion list and logged powers. The timing of short pulses and reservoir exhaustion needs separate study.

**P36 nearly cancelling Maxwellian drift, A210.** [An exact velocity control](../benchmark/measurements/reaction_growth_2026_12_28/thermal/README.md) exposed four missed ionizations and four spurious ones with altered RNG and IDs. Fused sampling and versioned batch replay pass the original controls, the 6,663 nearby assertions and repeated ID exhaustion. Rare donor choice and the support of stored residence draws need their own checks.

**P18 serial and pencil constraints, A208.** [Cardinal derivatives](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/README.md) distinguish a physical five-spacing pulse from FFT noise. Use the same global component offsets in all pencils. Raw and archive checks preserve valid fields and failed saves leave prior bytes intact. Device checks require a separate batched transform change.

**P36 and P38 resource controls.** [Six survivor workloads](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/calibration/README.md) passed all 36 additional four-call screens across two revisions. [Live receiver checks through b9ddb6db](../benchmark/measurements/raycon_feedback_2026_12_28/refresh/integrals/linked/README.md) passed 102 pooled comparisons with 36.7–58.8% lower writer allocation. Individual electron read and save times exceeded 1.5. Peak RSS rose 20.7–22.7% in long histories. Earlier one-call and per-process flags remain on record.

**P14 and P18 compensated shapes, A206 and A211.** [Rational knots and nonbinary cell spacing](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/knots/README.md) exposed lost weights and incorrect drift across a nearest-node tie. Use signed distances and keep midpoint and endpoint rounding errors. A shared chart change initially broke implicit spectral replay. Preserve the earlier quotient for schemas 1–4. Both physical CUDA builds restored 72 older raw and archive files with 48 exact continuations each. Historical hybrid density loss can still trigger a refusal.

**P18 CUDA constraint checks, A208.** [Direct spectral differentiation](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/README.md) found false Gauss admissions at initialization and during evolution. Center nearly constant E and B in spare inputs and repeat the endpoint check only for variation on the component axis. Both CUDA.jl versions matched the two independent sweeps. Original valid receipts remain intact on the matched histories. The extra check costs one transform pair and a status read when triggered.

**P36 neutral product draws, A210.** [Donor and residence checks](../benchmark/measurements/reaction_growth_2026_12_28/thermal/donors/README.md) caught a positive-probability donor that no scalar Xoshiro draw could select and recorded samples outside the generator's range. The indexed reader passed 252 file assertions and 2,041 neighboring checks after resolving a branch flagged by JET. A fresh review of cold streams and unequal ion weights has found further gaps in selection replay.

**P38 live Raycon histories, A212.** [Opening inventory checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/README.md) exposed 28 impossible raw and archive restores even though the two receivers agreed and the ray map replayed exactly. The new bounds account for ring volume, particle weight and rounding at both projections. All 28 refusals preserved the previous solution. The two neighboring suites passed 881 checks. Missing power histories at later splits are under separate review.

**P38 missing branch histories, A212.** [Transmitted power](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/splits/README.md) was spent twice at a descendant split in three configurations. A fourth ray claimed 0.6940 after inheriting 0.5552. All four are refused. Earlier complete histories and 1,620 scientific checks passed. Large absolute log powers and separately rounded species have additional range cases under investigation.

**P36 ion partners and cold streams, A213.** [Partner selection](../benchmark/measurements/reaction_growth_2026_12_28/thermal/donors/partners/README.md) exposed twelve impossible raw and archive admissions. The corrected reader handles the different sampler precisions and swap order. After a compiler report on a one-element tuple, survivors and selected primaries share one exact hazard loop. JET passed with zero package and 86 total reports. The follow-up A216 identified additional multi-birth constraints.

**P38 recorded ray losses, A217.** [Absolute ray losses](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/splits/range/README.md) exceeded the recorded loss on two large launches and on a weak converted branch. Three physical tests failed on the earlier reader. Each case affected six preparation paths. All 18 extra overclaims are now rejected. The 320-bit controls, 951 neighboring assertions and 1,620 physical checks passed.

**P38 power schedules, A209 and A212.** [Power knots and depletion](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/knots/README.md) showed that equal work can give an eightfold impulse error when a ramp occupies the last sixteenth of an interval. The optional step limiter preserves the original single-step policy. It reduced all eight wall-free velocity errors to less than 0.000009 of the steady response. Eight subdivisions per smooth segment kept the split-wall error below 0.00521.

**P18 uniform currents, A214.** [Current centering](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/README.md) excluded four further states on CUDA.jl 6.6.0. Two independent high-precision calculations confirmed the original violation. Each CUDA version passed 5,550 assertions with this and the accompanying electrostatic changes. A218 has reproduced valid states that the first transform incorrectly rejects.

**P14 implicit electrostatic sources, A214.** [Signed impulse controls](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/README.md#electrostatic-cancellation) reproduced cancellation across integer-node TSC populations. Residual buffers now carry the low word and its enclosure between species. The initial signed mean check also runs on first-opening replay. Three of 20 initial timings exceeded 1.5×. The 13-pair repeat stayed below 1.5× in every case, with the worst ratio 1.475 at initialization. A218 identified an additional error in the Gauss spacing product.

**P36 cold ionization, A216.** [Cold multi-birth replay](../benchmark/measurements/reaction_growth_2026_12_28/thermal/cold/README.md) exposed 24 and 60 invalid admissions in successive probes. The reader now verifies nonzero hazard when incident velocities are fixed, and survivor recoil and lab loss when all changes are known. The two signed populations each had 65,536 markers in the timing trials. The worst ratio of medians was 1.209 on the changed validator. The new A219 probes found an independent error in elastic scattering.

**Q31 standalone NVIDIA regression at `536097f4`.** On the RTX PRO 4000 Blackwell with driver 596.36 and Julia 1.13.5, all 44 device files ran outside MPI. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/536097f4-6.4.1.txt) passed 95,600 assertions in 48m43.2s. [CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/536097f4-6.txt) passed 95,600 in 46m46.3s. Both processes overlapped and include compilation. These suites cover the centered E and B changes and precede the additional current check, signed TSC sums and explicit Float32 Yee extension. The 44 files are independent of the package count.

**P14 classical single-precision Yee PIC, A215.** [Float32 Yee tests](../benchmark/measurements/cuda_yee_float32_2026_12_29/initial/README.md) include an independent path integral, the exact rotation, transverse dispersion and temporal refinement, file damage and late rejection. Each physical runtime passed 4,304 explicit, 1,787 implicit and 33 resource assertions. The earlier CUDA.jl 6.4.1 allocation report failed on the field name and was corrected. These runs precede the fix for replacing a bound particle object with one sharing its leaves.

**P36 migration after A216.** [Two, four and eight local ranks](../benchmark/measurements/reaction_growth_2026_12_28/thermal/cold/README.md#post-reaction-migration) passed 57,890 migration and population assertions with the cold reader. The largest process peak was 1,309,020,160 bytes. Reaction advancement in these tests is serial.

**P18 constant current and valid continuations, A218.** [Independent divergence checks](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/interval/README.md) gave 117.047 ε where the original uncentered transform exceeded 310 ε. Both physical CUDA versions now admit that step and still reject the 469 ε violation. The first comparison misclassified the reason for 120 rejections. All 120 failed the independent physical gate as well as the additional rounded Maxwell test.

**P14 electrostatic Gauss check, A218.** [Electrostatic Gauss product](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/interval/README.md#electrostatic-spacing-product) showed a zero receipt after a rounded multiplication concealed a 1.11 × 10⁻¹⁶ defect. The shared electrostatic kernel now applies the implicit Yee directed bounds. The 6.6.0 focused run passed all 61 origin checks and 1,928 neighboring Yee work assertions. The integrated 6.4.1 reproducer refused the over-limit case and replayed the legal control.

**P14 resident Yee bindings, A215.** [Two-way restart](../benchmark/measurements/cuda_yee_float32_2026_12_29/README.md) retained caller ownership across replacement of arrays at load. Replacing an entire particle object with a second wrapper over the same leaves previously redirected writes into caller storage. Both CUDA builds passed 4,462 explicit checks. The first cross-version comparison incorrectly expected the live CUDA version to be the writer's. All subsequent states and step results matched with independent writer and reader provenance checks. The largest batch restore ratio against Float64 was 4.72.

**P18 transverse vacuum fields, A218.** [Reduced curl](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/transverse/README.md) removed a false electric field of 0.000339505 in a uniform magnetic vacuum. The generic 11-cell implementation reached 1.88 times the previous cost. Direct selection of the two active components brought the maximum ratio down to 1.053 under Julia 1.13.5 and 1.260 under 1.13.6.

**P18 and P14 integrated implicit CUDA checks.** The [repeat runs](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/current/interval/README.md) covered all 8,032 assertions under the implicit device prefix on each physical runtime through `ca71292d`. The 1,305 independent decisions agreed on both. Each 2,880-case scan retained all 1,746 refusals and admitted 1,134 steps. These checks leave distributed/device equivalence and release qualification open.

**P14 checkpoint costs.** [Fixed-width exact node sums](../benchmark/measurements/cuda_yee_float32_2026_12_29/bounds/README.md) with local promotion preserved all 40,000 independent interval comparisons and reduced host allocation in all 80 measured operations. Four small Float64 batch writes were up to 6.0% slower. Float32 batch restore still checks an additional deposit. Both physical runtimes passed the 4,852-assertion periodic Yee selection.

**P36 elastic scattering, audit 219.** The [independent rerun](../benchmark/measurements/reaction_growth_2026_12_28/thermal/cold/elastic/README.md) reproduced 138 changes of a shared component, eight incorrect birth decisions and 60 false range refusals. Joint rounding matched 630 axis and 4,320 nearby angle controls, with all 7,171 registered assertions and 64 Case 49 metrics passing. Eight median cost ratios were at most 1.064. The separate ballistic residence finding remains open.

**P14 and P18 publication, audit 221.** A replacement object sharing the same particle arrays could receive the accepted step while the caller retained stale storage. The [owner tests](../test/device/cuda_resident_owners.jl) exercise PEC, implicit Yee, implicit electrostatics and spectral EM. Removing an ES population or aliasing its candidate impulse with the accepted field now fails before a write. Both implicit ES writers replay the stored interval. CUDA.jl 6.4.1 and 6.6.0 each passed 1,409 assertions including these checks and all 1,392 PEC assertions on the physical card. Replay adds cost to checkpoint writes.

**P14 writer replay, audit 221.** [Regression and cost](../benchmark/measurements/cuda_yee_float32_2026_12_29/ownership/README.md) cover a neutral PCS chart, an unsupported periodic curl, modified implicit ES velocity and both signs of an interior field with the same conductive layer energy. On each runtime the three physical selections passed 10,917 assertions and the additional lifecycle driver passed 288. Two ES write medians at 64 cells exceeded the 1.5 ratio. Layer writers allocated about 466 kB more host memory per call.

**P14 conductive layer reduction.** The [paired comparison](../benchmark/measurements/cuda_yee_float32_2026_12_29/ownership/bins/README.md) measured 99.2% lower allocation for ten exact sums and lower median step time at both sizes on each CUDA version. Per version, 1,393 field and receipt assertions, 58 paired checks and 288 lifecycle checks passed. Separate file tests still include a 1.573 archive-save ratio on 64 cells.

**P38 radiation, audit 220.** Paired release edits changed stored energy from 13/16 to 37/48 of capacity and survived the last transfer. The [revised reader](../benchmark/measurements/radiation_receiver_2026_12_29/README.md) uses earlier durations, forced single deposits and kick calendars. All 4,731 related checks passed. Cooled history still grew from 4,616 to 127,632 bytes in the 16 to 512 step study.

**P38 annulus, audit 220.** An unlogged child could claim absorption at launch and lower mapped power from 0.287349 to 0.272293. [The new checks](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/ramp/knots/replay/README.md) also require splittable material intervals, feasible total exposure and compatible earlier ion kinetic work and impulse. The 4,436-check selection passed. Conversion validator time ratios were 0.920–1.046 and allocations matched.

**P14 periodic Yee, audit 223.** [Static charge and geometry](../benchmark/measurements/cuda_yee_float32_2026_12_29/geometry/README.md) cover a constant background on odd meshes, an unresolved side of a CIC face and neutral PCS replay at each internal opening. All 5,262 assertions passed per physical runtime. Earlier affected files can require recomputation. The 144 cross-version cases in each direction replayed exactly.

#### P18 CUDA divergence on parallel lines

[Transverse offsets](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/README.md) with a four-spacing perturbation at level 91 hid a
seven-point Gauss violation. Independent odd-grid differentiation
found 286 discrepancies in the original CUDA path. The packer now
subtracts each line's own level when every difference in a component
is exact under the proximity tests. Both CUDA versions agreed on
9,984 decisions and passed 560 checks including positive steps,
rejected writes and state reuse. The curl calculation keeps its
original inputs. The transfer budget is checked separately.

#### P18 implicit work publication and synchronization

[Measured transfers](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/transfers/README.md) on three binary64 grids exceeded the existing budget after
the extra divergence checks. The opening and work kernels now share
status reads with their respective certificates. The unchanged driver
went from 87/90 to 90/90 on CUDA.jl 6.6.0. CUDA.jl 6.4.1 also passed
90/90. Each version passed 144 focused rejection and reuse assertions
and the inclusive 3,803-check spectral selection.

#### P14 loss of a positive coordinate before deposition

[Unresolved Yee coordinates](../benchmark/measurements/cuda_yee_float32_2026_12_29/geometry/range/README.md) caused the neighboring CIC charge to vanish even when the
result was a normal binary64 value. The periodic device and replay
paths and the plate chart now reject a positive position that becomes
zero on division. The exact origin and minimum normal quotient remain
valid. Independent plate rollback, wave, work and cross-version
restart checks passed on both runtimes.

#### P18 divergence of a transverse seed on CPU ranks

[Line extrema on CPU pencils](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/README.md) exposed 273 classification errors. All owners now use the same
shift on each split derivative line. Exact transverse seeds skip an
identity projection at initialization. The corrected two-rank run
passed 3,024 decisions and twelve initializations. Repartition and
damaged-file rollback passed on both layouts. The trial projection
on tiny positive intervals remains under examination.

#### P36 compressed product residence and source activation

[Ballistic residence](../benchmark/measurements/reaction_growth_2026_12_28/residence/README.md) exposed twelve incorrect restores. The first repair still
admitted four histories where simultaneous crossings exhausted a
later step. The final reader counts every active donor and treats
an edge or corner on one path as one crossing. It agreed with
531,302 independently computed totals. The generic partial sort
produced 87 external JET reports. A direct two-interval scan restored
the existing limit of 86. Both Julia releases passed 7,210 tests.

#### P18 common particle and Maxwell substeps

[Common implicit substeps](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/substeps/README.md) advance a checked clock, move private populations and solve
again on the receiving ranks. A failure during a later substep
preserves the previous published boundary. The signed wave and
rational rotation controls passed on two ranks. All twelve prior
schemas continued with the same results. The registered test passed
4,430, 7,742 and 14,366 assertions on two, four and eight local ranks.

#### P13 explicit CUDA particle ownership

[Immutable population bindings](../benchmark/measurements/cuda_yee_float32_2026_12_29/ownership/explicit/README.md) reject a substitute ParticleSet sharing every original array.
In the failing example the substitute advanced to 1/32 while the
caller remained at zero. Both standalone CUDA runs passed 264
owner checks and 2,135 nearby hybrid, electrostatic and CAM-CL
checks. Rejected writes left both files intact and the true
population advanced after restoration.

### A224 continued, December 29, 2026. Implicit trial projections

[Twenty-four trial probes](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/trial/README.md) reproduced eight
false electric refusals and eight pencil changes to transverse B or J.
The first correction failed all 24 cross-version continuation
comparisons. Recording the projection policy and retaining the old
order for resolved legacy changes restored those checks. The 27,224
distributed assertions include rank seams, damaged manifests,
unchanged destinations and second-generation checks. Wider M034 and
fresh independent review remain open.

### A226, December 29, 2026. Radiation receiver histories

[Calendar and full-time replay](../benchmark/measurements/radiation_receiver_2026_12_29/refills/README.md) exposed false
refills, empty emitters and impossible variable duration splits.
A separate coordinated energy edit survived the first wrapper fix.
The coupled reader now checks the weighted emitter inventory.
Both Julia releases passed 18,223 checks and both checkpoint
formats retained clean continuation. Cooled rational histories
still grow with run length. P38 remains open.

### December 29, 2026. Reaction history costs

The [window selection comparison](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/README.md)
checks eighteen complete source lifecycles. It retains the six
individual time misses in four models. In 13 alternating pairs per
model, both processes passed all 180 state, diagnostic and next-step
comparisons. The largest ratio of median times was 1.311. Peak RSS
rose 5.4%. The earlier tree already includes the exact residence
reader. This comparison isolates the mandatory-window selection
rewrite. It does not close G9.

### December 29, 2026. Q32 NVIDIA and four-rank regression

At `89b9bb11` the [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/89b9bb11-6.4.1.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/89b9bb11-6.txt)
standalone CUDA suites each passed 99,475 checks across 54 files.
Both used Julia 1.13.5 on the RTX PRO 4000 Blackwell outside MPI.
Later changes require another run. The [Julia 1.13.6 MPICH selection](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/trial/README.md)
passed 10,015 checks on four local ranks. GitHub [passed all 11 jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52491352799)
on the implicit projection revision `58438b26`.

### A227, December 29, 2026. Cold multibirth histories

The [independent controls](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/beam/README.md) identified 92
impossible raw or archived histories. Reconstructing the incident
moments and checking the equality case passed 508 independent and
7,246 registered assertions. Positive spread, exhaust and resource
checks are tracked separately.

### A226 continued, December 29, 2026. Ion RF site counts

[Physical release bounds](../benchmark/measurements/raycon_feedback_2026_12_28/receivers/README.md)
eliminated eight false admissions with unchanged total dose.
The checks cover ordered exposure, zero-power plateaus, depletion
and split material steps. Both readers restored all eight controls.
Full dose and multiphysics acceptance remains open.

### A227 continued, December 29, 2026. Maxwellian exhaust

[Earlier heat and mass controls](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/exhaust/README.md)
found 96 inconsistent records. The reader now subtracts common
drift energy before bounding heat and exposure. The same checks
protect both writers. All 4,482 independent checks and 7,286
registered checks passed.

### A226 continued, December 29, 2026. Live RF normalization

[The shared opening](../benchmark/measurements/raycon_feedback_2026_12_28/receivers/units/README.md) previously yielded
10.00142 and 2.50036 keV with the same geometry. The constructor
now checks common units when both traces are live. Both launches
agree with matching units and the state loads successfully. The Julia 1.13.6 annular
selection passed all 2,891 checks.

### A227 continued, December 29, 2026. Direction of primary recoil

The [positive-variance replay](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/direction/README.md)
previously admitted all 168 edited files. With the sign and energy
tests, both readers and writers rejected each change. The sweep
passed 1,260 checks, including the file and destination invariants.
A valid two-stream equality remains readable.

### A225 and A229, December 29, 2026. Hybrid Fourier derivatives

[Constant backgrounds](../benchmark/measurements/cuda_hybrid_null_2026_12_29/README.md)
obscured a unit pressure pulse by up to 1.84 in Float32 and 3.19
in Float64. A first centering correction left spurious principal
and oblique CGL forces and broke exact replay on all 18 old files
per CUDA version. The revised derivative classes gave zero in the
twelve CGL equilibria. The persisted Fourier policy restored exact
continuation. Both CUDA versions passed 144 compatibility checks,
1,232 focused checks and 1,278 registered checks apiece.

### A228, December 29, 2026. Transverse implicit Maxwell residuals

[Direct differentiation](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/README.md)
found both false admissions and false refusals on a 3 × 3 grid.
Each partial derivative now gets a separate reference when needed.
The new classifications agreed on every comparable proposal.
Both physical versions passed 4,079 registered assertions each.

### A229 continued, December 29, 2026. Lost CIC coordinates

[Six resident examples and four public examples](../benchmark/measurements/cuda_explicit_cic_2026_12_29/README.md)
per version returned zero for normal weighted contributions. Both
device coupling paths now guard the quotient, including finite-source
replay. The 6,221 passing assertions per CUDA version include exact
discrete replay of all 1,547 position and velocity pairs. Two initial
unrounded displacement misses are recorded separately.

### A228 continued, December 29, 2026. Coupled CUDA substeps

[Three complete midpoint solves](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/README.md)
reproduced separate calls exactly, including charged multi-turn
paths. The last of three solves could fail without altering the
prior publication. Both runtimes passed 6,275 registered checks,
744 dense checks and 432 wave checks apiece. Each reported zero
device allocation on 180 warm advances. The work record still
crosses the host boundary once per solve. A232 separately found a
longitudinal issue where lines at very different levels share an FFT.

### A227 follow-up, December 29, 2026. Primary matching cost

[Eleven alternating pairs](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/direction/cost/README.md)
per case confirmed the scalar allocation penalty and its removal.
The solver and checkpoint schema are unchanged. The cold and
exhaust checks passed all controls against the earlier readers,
including the deliberate double-work controls.

### A230, December 29, 2026. Earlier impact energy

[The incident and outgoing covariances](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/impact/README.md)
rule out 7/48 of available energy when the impact requires 7/24.
The review also found missing checks on lab momentum, Jacobi
rounding, energy table support and recoil. Both precision paths
now reject all 52 edited raw files and pass the physical and
continuation controls.

#### Review 232, CUDA implicit divergence

The [independent line study](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/divergence/README.md) reproduces a component-wide veto on offset subtraction. Both physical CUDA releases misclassified 2,592 of 15,360 stored fields and admitted six public initializations outside the original tolerance. Voting separately on each line corrected the stored decisions. All 1,492 accepted public seeds per release passed direct 256-bit differentiation and all 30 balanced-current checks agreed. The separate CPU pencil review continues.

#### P18 work reporting after review 232

[Both physical GPU projects](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/transfers/README.md) measured one closing work download per accepted outer step. Four substeps saved 10,800 transfer bytes and 40,133–43,637 median host allocation bytes. All 720 warm samples reported zero GPU allocations. Elapsed times varied in both directions on the shared device. Raw and archive continuation matched the earlier writer on both opposite-release readers.

#### Review 230, cold stock on stationary coordinates

[Line and plane balances](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/README.md) reject eight wrong-row restarts that generated an extra pair on the next step. Both Julia patches reproduced the earlier failure and passed 750 valid controls after correction. The broader 1.13.5 run passed 7,354 registered assertions. This accounts for all feed, reaction and exhaust through the previous interval in each region. Earlier translations inside the same region remain only partly observable.

#### Review 234, persistent radiation calendars

[Two populations with different periods](../benchmark/measurements/radiation_receiver_2026_12_29/tracers/README.md) separated a scheduled kick from the ability to deliver radiation. The previous reader accepted eight fictitious energy transfers and four incorrect receiver inventories. All twelve are now refused with destination preservation, valid reload and next-step identity. The related CPU selection passed 5,483 assertions.

#### Review 236, reproducible Case 41 evidence

The [archived comparison](../validation/41_open_hall_shock/run_51974675496/README.md) could not run from a clean archive because two retained text files were ignored. Both are now included, and the reduced validation suite runs the independent replay. Julia 1.13.5 and 1.13.6 each passed 4,233 assertions including all 593 consistency checks. The original between-model density, magnetic field and pressure failures remain open.

#### Review 234, local Raycon absorption

[Checking each chord](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/chords/README.md) prevents moving a deposit to an undamped or weakly damped location. The first trial rejected 20 legitimate native switches. Accounting for subtraction of cumulative doses, conditional on earlier loss closure, retained all 144 switches and correctly classified the independent 4,674-case sweep. Six measured temporal orders and 276 fresh RF restart assertions passed. The separate exact cooled radiation history continues growing.

#### Review 232, serial and pencil Maxwell publication

The [independent endpoint test](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/README.md) found 866 incorrect acceptances. Shifting each rounded midpoint line removed 862. Restoring its discarded sum remainder resolved the other four. The final check left 130 earlier nonlinear exits outside that comparison. [Two rotating branches](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/magnetized/README.md) tested unequal substeps, moving charged species, energy, work and continuation separately on both CUDA versions and CPU pencils. These runs cover a single node.

#### Receiver inventory follow-up to review 237

Private work from an unfinished review suggested checking which fractions a staggered receiver could accumulate. The [four-step reproduction](../benchmark/measurements/radiation_receiver_2026_12_29/tracers/totals/README.md) confirmed 16 false acceptances through checkpoint and archive readers across timing policies. Both now reject all 16. The full-time solver and momentum share may introduce other factors and are excluded. The reproduction and regression runs count as local verification. The independent review remains incomplete.

#### Complete physical CUDA selections at a4704b93

The [6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/a4704b93-6.4.1.txt) and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/a4704b93-6.txt) standalone suites each passed 102,169 assertions across the same 58 device files on the RTX PRO 4000 Blackwell. Both used Julia 1.13.5 outside MPI. Wall times in the test harness were 51m30s and 49m27s while the runs overlapped. This revision includes implicit common substeps. Later divergence, transfer and gather work requires separate runs.

#### Radiation observation costs

[Reusing the verified receiver increment](../benchmark/measurements/radiation_receiver_2026_12_29/tracers/totals/increments/README.md) saved 455 allocations for a ledger query at step 4,096. The median time fell from 4.603 to 1.715 ms in that comparison. Each step incurred one additional allocation. The exact history continued growing, and no integration speedup is claimed. Both readers and all nine continuations matched the original state. The initial test command referenced a nonexistent calendar selector. The corrected scheduling, radiation and restart selection passed 4,296 assertions.

#### P18 eight-rank pulse and rotating-wave checks

The first eight-rank development run exposed an invalid MPI test shape. A three-cell axis could not span the four partitions after transpose. Repeating the pulse at the same spacing retains its exact derivative and both threshold decisions. With the corrected fixture and endpoint sum remainder the [eight-rank run](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/magnetized/r558r8.txt) passed 17,062 assertions on one host.

#### Local reproduction after the incomplete review 235

The [cold transport comparison](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/README.md) confirmed 16 false acceptances across raw and archive restore. Restricting concentration to the extrema of each moving region stopped those extra births and preserved valid continuation. This evidence verifies the specific repair. Another independent review found a different rearrangement inside the same extrema.

#### P36 full comparisons and performance controls

Both [integrated readers](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/controls/README.md) reproduced all 18 original model histories. On the stationary-axis revision, two, four and eight MS-MPI ranks passed 57,890 migration and batch assertions. Two one-call controls missed on that revision and four on the cold mixing revision. All 36 four-call comparisons passed. The timing gate remains open.

#### Review 236, controlled shock comparisons

The [Case 25 timing replay and Case 41 flux tests](../benchmark/measurements/shock_controls_2026_12_29/README.md) hold the input stream or the unaffected boundary fixed. The eight-seed timing comparison moved the Mach 10 potential and reflection in opposite directions. The four-seed reference matrix localized most of the squared difference to the wall. Independent reductions repeated the results from the exported histories and rejected 12 altered variants. Neither study changes an acceptance limit.

#### Raycon type propagation

[Tests 7/8](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52505384483/job/162442855964) detected a potential Boolean index in the final dose check. The final segment now takes its length from the validated Float64 amplitude vector. Julia 1.13.6 passed 521 annulus assertions and the complete JET test file at 15ead5f9's Raycon source. The targeted conversion report was empty.

#### Reproduction after the interrupted review 238

A [second 256-bit comparison](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/amplified/README.md) confirmed the amplification of missing endpoint remainders and subnormal derivatives. The earlier CPU solver accepted 126 cases outside tolerance. Extending exact subtraction and scaling tiny terms before the FFT removed those misses. All 548 remaining published cases passed the independent rows tested. The review itself did not finish.

#### Review 241, pencil planning

A [large-axis sweep](../benchmark/measurements/pencil_owners_2026_12_29/README.md) reproduced 8,708 incorrect bounds and owner results. Checked rank counts and exact intermediate products eliminated them with zero heap bytes for the ordinary lookup loop. This comparison uses logical ranks.

#### Review 233, CAM-CL divergence

The earlier D1 [uniform guide field](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#cam-cl-guide-field) produced nonzero divergence before and after a device step. Removing the constant line before the host transform restored the exact zero at all five prime lengths. The registered and independent checks passed on both NVIDIA environments. Review 233 was interrupted, so the reruns cover only the cases recorded here.

#### Review 233, open Hall coupling

The [axial test](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#open-axial-hall-coordinates) showed half the required second-node density after initialization and restart. Device and checkpoint checks now reject the unresolved displacement, including when the other markers still keep the node populated. Both NVIDIA builds passed the new case and adjacent tests.

#### Review 241, CUDA slab ownership

[Two device witnesses](../benchmark/measurements/cuda_slab_routing_2026_12_27/coordinates/README.md#unresolved-first-cell-displacement) showed exact charge and current terms lost at the first cell. The shared floor coordinate and the host restart check now reject the unsupported displacement. Both releases passed the 29 new local checks. Transport to another device remains unmeasured.

#### Review 241, slab velocity bath

The [epoch and transfer controls](../benchmark/measurements/cuda_slab_routing_2026_12_27/coordinates/README.md#accepted-bath-state) reproduced two accepted edits on each CUDA build. The solver now binds the accepted bath state at creation, initialization and commit, including restore. The 32 local controls passed on each release. Identical edits during distributed execution remain in the physical qualification driver.

#### Review 241, slab optical clocks

A [sorted optical edit](../benchmark/measurements/cuda_slab_routing_2026_12_27/coordinates/README.md#optical-stock-before-the-first-draw) advanced a birth. The solver checks ordinal, owner, depth and order on the GPU before the stock can affect another step. Both builds rejected the edits and recovered the original counts.

#### Review 241, direct slab transfers

The [packet measurements](../benchmark/measurements/cuda_slab_routing_2026_12_27/coordinates/README.md#transfers-and-verification-cost) separate temporary destinations from wire records, preserving the old payload result. All 19,070 checks passed per release. For 1,048,576 optical clocks the new stock check added 121.3 and 131.8 microseconds to the respective median field checks. No multi-device result follows from these single-device kernels.

#### Review 240, cold cell order

The [plateau permutation](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/README.md) revealed an earlier cold history capable of changing the next reaction and ID despite matching the extrema. A periodic variation bound prevented all 48 affected reader cases per Julia release. Nonuniform stock validation cost rose to 1.85–4.38 MB per 1,024 cells. Review 242 reproduced a different, variation-preserving edit, so G7 remains open. An independent charged wave run at `-O1` also missed two strict output hashes. The documented default command passed all seven.

#### Reviews 233 and 239, charged and neutral field samples

The [weighted-sample tests](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#weighted-samples-and-neutral-markers) show why a charged marker needs the lost-product check even when its own weight is zero. Neutral markers need the zero kick and no particle work. Two historical reads exposed a sign change in an early implicit candidate. Both builds loaded all four earlier files with the corrected predictor. The [first measurements](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#waves-and-cost-of-the-guard) also show the cost of checking each term.

#### Float32 gather cost

[Paired kernel comparisons](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#float32-field-and-weights) on 65,537 markers reproduced the physics observations from the first guard. Both CUDA releases used eight fewer registers in D3 when each input and shape factor was Float32. The Float64 and residual-coordinate cases retain the wider product checks.

#### Case 41 fine-grid boundary isolation

[Two four-seed treatments](../benchmark/measurements/shock_controls_2026_12_29/fine/README.md) repeated the reference experiment at 1,536 cells. With zero exterior resistive flux just at the wall the density and magnetic gaps fell to 2.152% and 1.662%. With only the inlet matched they remained 7.870% and 6.683%. Independent reduction recovered all 22 archived comparisons and rejected 20 malformed variants.

#### Coupled implicit EM after 05f53841

[MS-MPI on two, four and eight ranks](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/amplified/README.md#distributed-repetition) passed 29,240 registered and 2,352 rotating-wave assertions on the amplified-curl source. The separate reference agreed on 1,692 acceptances and 866 final refusals. The 130 earlier refusals remain outside this comparison.

#### Charged-wave output hashes

[Independent observations of the same field trace](../benchmark/measurements/charged_ionization_2026_12_28/reductions/README.md) reproduced both versions of the field amplitude and energy. The default run matched all seven historical digests. The `-O1` run failed the two wave-table digests despite identical observed fields and all 108 unchanged gate decisions. The strict verifier still reports this distinction.

#### Review 239, runtime provenance and signed zeros

[Both updated readers](../benchmark/measurements/cuda_explicit_cic_2026_12_29/weighted/README.md#historical-neutral-marker-continuations) continued all earlier cases from both releases. The initial driver exposed a fixed interval refusal and a cross-version metadata mismatch. The final driver retains both controls and verifies the two expected version strings explicitly. The complete local states and histories then agreed.

#### Review 242, cold translation and the elapsed clock

The independent [rotation experiment](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/README.md) confirmed a false birth despite correct variation. Comparing the squared mass loss to the distance from a whole-cell shift detected the change. Both formats retained the destination and recovered valid state. The fresh review itself was interrupted. The reruns establish this finding only.

#### Review 242, exact stock totals and velocity frames

[Six model comparisons](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/README.md#common-drift-and-binary-weights) reproduced the earlier state, diagnostics and continuation. Shared drift and integer sums cut moving-cell diagnostic allocations from 51.96 to 3.81 MB. The warm and stream controls include small allocation increases, and the sustained resource gate is still open.

#### Review 244, decoupled axial fields

[The one-dimensional control](../benchmark/measurements/implicit_clouds_2026_12_29/axial/README.md) reproduced guide errors up to 2.71e35 times the input. Both axial rows now bypass the transform. The candidate retained all eight guides exactly and the joint CPU selection passed 8,108 assertions.

#### Review 243, cooling after saturation

[Enumerating the demand pairs](../benchmark/measurements/radiation_receiver_2026_12_29/refills/dry/README.md) exposed three impossible tank readings after a dry interval. Both readers now reject all three and leave the receiver and clock unchanged.

#### Review 242 follow-up, fractional transport

[Both limits on mixing](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/contrast/README.md) were needed to protect the next birth. The first and second moments of the random shift restrict the lost contrast even when all extrema, budgets, variation and the last remap agree.

#### Package analysis on Julia 1.13.6

[The full local JET run](../benchmark/measurements/jet_contracts_2026_12_29/README.md) reproduced the 87-report failure. Preserving the bath type and the dimensions of the slab, vector and shock operations left zero package reports and 84 external reports. The limit remains 86. The associated CPU selection passed 5,978 assertions.

#### Review 244, Cartesian gradients

[The serial multidimensional experiment](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/README.md) found changes in all ten weak guides. When every field component depends only on its own coordinate the solver now copies those rows exactly. A transverse control still excites the coupled component.

#### Review 243, ray conversions and weak launches

[The independent power calculation](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/chords/README.md#subnormal-launches) passed twice across nine subnormal launch levels. The reader now compares the absorbed power in units of the least positive Float64 and validates converted and transmitted geometry. The registered suite retains a valid single-unit deposit and a failing 32-unit control.

#### Review 243, one-step ion dose histories

[Six live receiver controls](../benchmark/measurements/raycon_feedback_2026_12_28/receivers/suffixes/README.md) account for the number of distinct positive balances that a ring can retain. If they exhaust the deposit history, its peak already includes every dose. Both file formats refused changes to the unspent heat and the work. The independent finite enumeration reproduced the limit on the number of marker pairs.

#### Review 243, historical RF impulse

[Six impulse changes](../benchmark/measurements/raycon_feedback_2026_12_28/receivers/suffixes/README.md#momentum-carried-by-an-earlier-ion-release) passed the previous parity check despite exceeding the squared momentum budget by a factor of 3.11 million. Both readers now reject all three directions. Independent cold-pair controls approach equality in both precisions.

#### Review 243, static analysis follow-up

[The Raycon conversion check](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/chords/README.md#type-of-the-launch-power) reproduced both reports in the new weak-power path. Specifying the two Float64 inputs of the exponent scaling helper cleared both. The test still calls the complete tree reader with three abstract vectors and requires zero reports.

#### Review 243, angular marker noise

[The SI calculation](../benchmark/measurements/raycon_noise_2026_12_29/README.md) and three coupled runs reproduced the 72 seeds. Only 18 of 2,048 synthetic density ensembles reached the measured slope of 0.669. This leaves the predicted inverse square root behavior intact. The four-interval absorbed fraction is a held-out observable and the separate SI reference checks the first interval.

#### Complete physical CUDA selections at 2c799854

Both standalone runs passed 102,575 assertions in the same 58 device files on
one RTX PRO 4000 Blackwell. Julia 1.13.5 ran outside MPI with driver 596.36.
The [6.4.1 run](../benchmark/measurements/cuda_workstation_2026_12_27/2c799854-6.4.1.txt)
took 51m40.6s and the [6.6.0 run](../benchmark/measurements/cuda_workstation_2026_12_27/2c799854-6.txt)
took 50m12.6s. These qualify the device tests at this revision only. The
later cubic weight changes require new runs on both CUDA.jl versions.

#### Individual cubic weights at the CUDA seam

[Reproduction, checks and timing](../benchmark/measurements/cuda_pcs_2026_12_29/range/README.md) show the same lost outer node in
gather and scatter. At a Float32 offset of 2⁻⁵⁰ cells and input 2¹⁰⁰,
the expected 1.4802974 × 10⁻¹⁶ became zero. At twice the distance it
was 50% high. A lost Float64 charge survived restart. Widening the
affected Float32 cubes restores the samples. Active unresolved Float64
tails now reject publication, including in the compensated chart.
The two versions passed 6,373 checks each on one physical GPU. A separate
failure in the initial Landau study remains recorded. These tests do
not establish kinetic convergence or multiple-device behavior.

#### Mixed longitudinal and transverse fields on serial and MPI grids

[The mixed-wave study](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/mixed/README.md) found relative axial errors above 10¹⁴
in serial and 9.88 × 10¹³ on two ranks. Omitting only the inverse
transform reproduced eight prior results that differed from the
two-transform bypass. The 192-bit reference showed that forward-transform
noise contaminated 160 of 256 responses. Bypassing both transforms
eliminated that dependence. Serial model tests passed 2,789 checks.
The registered MPI file passed 29,800 rank-local assertions across
three rank counts. A weak Float32 timing outlier and coupling between
the two transverse polarizations prompted the paired correction below.

#### Cartesian Landau damping and spatial loading

[Both CUDA releases](../benchmark/measurements/cuda_pcs_2026_12_29/README.md) failed 28 controls in 12 of 14 cases with
one centered position per speed in each cell. A finer timestep and
doubling the velocity sample count did not recover the missing control.
Four diagonal offsets per speed passed all 272 checks on each release
in D1–D3 across both precisions. The 24³ cases used 7,077,888 markers.
A separate plane calculation reproduced the extra maxima. Re-fitting
1,036 peak windows across 74 pilot and final runs retained the failures.
The maximum Float64 fit discrepancy from the reduction was 3.118 × 10⁻¹².
The independent mesh orders describe the reduced calculation only.

#### Nonlinear cold sheets in periodic spectral implicit EMPIC

[Matched serial, CUDA and MPI calculations](../benchmark/measurements/implicit_clouds_2026_12_29/sheets/README.md) separate time,
space and particle errors. The first trial failed 117 exact-zero
checks. The early 3D reference omitted two transverse derivatives
and failed ten Gauss checks. Including them gives at most 3.054 ×
10⁻¹⁶ residual with the same 256 epsilon limit. Serial and standalone
NVIDIA runs passed 5,103 checks each. The matched 3D serial and
pencil runs passed 1,119 checks per rank. The scope is Float64,
nonrelativistic dynamics to time one, with an extra restart step.

#### Separate transverse polarizations on repeated lines

[Eight vacuum steps and two MPI ranks](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/mixed/polarization/README.md) reproduced interference
between independent transverse modes. The initial MPI driver failed
112 of 576 checks per rank. Pairing E and B by their physical polarization
kept the other response exactly unchanged across 192 dense and 480
distributed comparisons. All 84 primary serial timings stayed below
1.125 times the original cost, with zero warmed allocation. The
pencil implementation uses replicated line scratch for these cases.
Multi-node performance and distributed allocation remain separate gates.

#### Float32 MPI/CUDA slab evolution, routing and restore

[Single-GPU experiments and three-reader controls](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md) reproduced
rejection of 16 Float32 configurations and admission of a cloned
particle owner. The revised paths check precision and object identity,
pack five Float32 values, the full tag and ID in 32 bytes, and keep
all 20 Float64 reader schemas. Both CUDA versions passed 5,685 local
checks and 736 oracle controls with Julia 1.13.5. With Julia 1.13.6,
CUDA.jl 6.4.1 failed a CUDA-only floor kernel in several compilation
modes. The [1.13.6 application repeats](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md#integration-repeats)
passed the same checks with both CUDA releases and default compilation.
All eight later compiler combinations passed both isolated floor and
ownership kernels. The cause of the earlier errors remains open.
MPI reader and duplicate-device refusal checks do not establish transport,
failure recovery, restart or performance across physical devices.

#### Physical-volume correction on ToroidalGrid

[Volume and wave experiments](../benchmark/measurements/toroidal_grid_weights_2026_12_29/README.md) found a persistent 13/12 charge
ratio on the first ring. Correcting radial mass alone reduced the bias
but gave position order 0.77. A symmetric angular adjustment restored
orders above 1.84 on both tracer trajectories. The final map uses the
same weights in both directions. All 43,200 support samples passed.
Both Julia patch releases passed 10,147 neighboring assertions each.
Schema 2 used its original writer. Schema 1 used the historical replay
operator in that writer. Both continued in schema 3 after an accepted
step. Full M037 boundary and backend qualification remains separate.

#### Preserving the sign of cold transport across restart

[Reversed fractional travel](../benchmark/measurements/reaction_drift_2026_12_29/README.md) created eight extra and eight
missing pairs while preserving the previous mass and contrast controls.
The revised necessary bound uses the neighboring integer shifts,
clock uncertainty and a variance allowance. Independent arithmetic
covered 23,148 shift distributions. Both Julia patch releases passed
the 16 rejection and recovery cases and 26,496 supporting checks.
One further 1.13.5 run passed all 18 timing screens. The measured
allocation reduction applies to the compressed history validator.

#### D1 TSC peak errors on the expanding sheet

[Independent quadrature and oscillator response](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/sampling/README.md) separated the sampling, deposition, gather and time
errors at the markers with the largest deviations. At 256 cells the
one-marker sampling error contributes −136.711 to a velocity error
of −135.270 in millionths of the amplitude. Quarter-point TSC loading
with 256 steps passed every original order interval in both precisions
on both CUDA releases. The three unmodified CUDA.jl 6.6.0 controls
reproduced four heat, fourteen proper-velocity and six CIC misses.
A second CPU run repeated the 52 trajectory and 68 decomposition checks.
The original convergence failures remain open.

#### Float32 atomic addition in the slab solver

[Direct device comparisons](../benchmark/measurements/cuda_slab_float32_2026_12_29/atomic/README.md) found 1,896 deviations
from 384-bit reference sums with unconditional native atomic addition.
Using it only where the smallest adjacent gap is at least twice the
normal threshold preserved all 40,636 cases on both CUDA releases.
The four long CIC and TSC comparisons used 62 alternating pairs each.
Device timing including halo clear fell to 2.3–4.6% of the original
paired cost. The branch for tiny terms and the Float64 control each
remained within 5% of the original median paired device time. This
measurement excludes MPI and whole-step costs.

#### P19 reopened after independent review

At `930d6356` [mapped-grid checks](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/README.md)
rejected an exact axial constant on seven lengths per precision.
Six admissions corrupted shear grid storage through tracer coordinates.
Four raw loads accepted an altered annular divergence and propagated it
to an archive. A second process reproduced these results. M035 and M036
were already open. The five-row chart now counts P19 among the packages
with scoped scientific results pending further qualification.

#### Two-spacing corrections for a balanced Float32 pair

[Search over represented velocities](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/paired/README.md)
identified two admissible histories among 54 earlier refusals.
Equal corrections of both opposite predictions preserve the leading
kinetic terms. The 16-proposal cap, nonlinear tolerances and all
field and work checks are unchanged. Each of the 27,206 successful
stress steps survived with its state and report. Eleven more passed,
with material errors in weak energy changes. Of the remaining
52 refusals, 24 have a field accuracy floor and the other 28 exclusions
depend on the tested velocity interval and projection.

#### Standalone CUDA selections at 023ce48c

Both full runs passed 102,690 assertions across 58 distinct device
files on Julia 1.13.5 with a single RTX PRO 4000 Blackwell outside MPI.
The [CUDA.jl 6.4.1 suite](../benchmark/measurements/cuda_workstation_2026_12_27/023ce48c-6.4.1.txt)
took 58m10.3s and the [6.6.0 suite](../benchmark/measurements/cuda_workstation_2026_12_27/023ce48c-6.txt)
took 55m47.8s. This revision includes the cubic-tail correction.
It predates Float32 MPI/CUDA slabs and the later Maxwell changes.

A251, P19. The [annulus replay](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/README.md#annular-endpoint-verification)
on `a7732c4a` with the endpoint change rejected altered measurements at
steps zero and one. Both replay formats, live use, existing files and
recovery passed 60 checks. The two registered restart groups passed
312 checks on Julia 1.13.6. Exact divergence needs a compatible FFT
environment. Shear, threaded continuation and whole-operation costs
still need qualification.

A248, P36. The [model study](../benchmark/measurements/reaction_models_2026_12_29/README.md) used
the cold transport change integrated at `930d6356`. The two source
manifests matched all 27 entries. The independent reduction reproduced
the full summary including 84 exact comparisons, 64 Case 49 checks per
thread count, 18 continuation pairs and seven charged-study digests.
Two invalid observer trials remain alongside corrected comparisons.
Moving warm cell diagnostics took 152.57 ms against 91.72 ms in the
last follow-up. The memory allocation ratio was 1.0. G9, other possible
cold histories and the shared M061 and M062 gates remain open.

A251, P19. The [centered derivative check](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/README.md#uniform-magnetic-fields-on-the-shear-grid)
tests a uniform axial field, an actual step under three guide directions
and an invalid one-spacing variation. With the shear change alone on
`6ac2efb9`, 240 checks of the numerical method and migration and 1,637
registered assertions passed on Julia 1.13.6. The earlier writer supplied
raw and archived schema 2 states. The reader verifies the original
report before computing the schema 3 fields.

A252, P36. The [sixth-step ID comparison](../benchmark/measurements/reaction_models_2026_12_29/counts/README.md)
confirmed that the old benchmark label counted retired electrons.
The unequal-pair and atom cases each give 722 recombinations, 285
retired electrons and 440 retired ions. The revised output preserves
the original count and distinguishes all three quantities. There
were 51 passing checks and eight raw and archive continuations on
Julia 1.13.6. The benchmark change leaves the model unchanged.
The broader review was interrupted and does not count as a clean pass.

A251, P19. The [ownership checks](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/README.md#shear-grid-ownership-and-combined-tests)
refuse all six reproduced metric and wave-vector overlaps. The combined
sources passed 2,993 registered checks on Julia 1.13.5, then 340 focused
and 10,199 neighboring checks on 1.13.6. Circular restore and shear save
each exceeded the 1.5 timing screen in one five-sample run. Each stayed
within it in a separate 25-sample run. Neither observation supersedes
the other. The original crosswalk assigns M035 and M036 to P19 alone.
The deployment and equilibrium work in M037 remains with P20.

P19 static analysis. [Tests 7/8 at `60ea68f2`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52545172944/job/162573145662)
and [at `9efa5b4c`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52545791810/job/162580464766)
reported 87 findings in dependencies. The limit is 86. JET followed
the shear field calculation into the one-dimensional Maxwell curl
and mixed Cartesian and linear indices. The grid constructor only
admits three dimensions. Both shear curls now pass the grid and all
three dense vector components through the same typed method. The
pressure input also retains its three-dimensional array type.
All 1,661 shear tests passed on Julia 1.13.6. The hosted JET test
and its cap are unchanged.

A254, P36. [Alternating cell mass](../benchmark/measurements/reaction_drift_2026_12_29/modes/README.md)
changed in unforced cold transport even though the edited state
retained its mass histogram, jumps, contrast and displacement checks.
Julia 1.13.5 and 1.13.6 each reproduced 32 extra and 32 missing
births. The readers now refuse those changes before publication.
The new sums increased validator allocations by 0.24–0.54% across
six cases. A separate problem remains when a schedule is inactive
or the earlier input or drain occurred on a disconnected row.

After the shear correction, [Tests 7/8](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52550155219/job/162590078907)
reported 83 findings in other packages at `8daaab52`. The local
Julia 1.13.6 run of the JET file reported 84. Both passed the
unchanged cap of 86 with no reports from this package.

A254, P36. A [delayed feed](../benchmark/measurements/reaction_drift_2026_12_29/modes/sources/README.md)
or an actual transfer on a disconnected row exempted unforced
regions from the mixing tests. The first change at `f01b69c6`
still admitted 20 extra and 20 missing births through this path.
Checking actual earlier transfers per region removed all 40.
Both Julia versions matched the rate oracle in 29,400 decisions
and passed 1,512 registered checks. Histories with earlier local
withdrawals still need bounds for reactive transport.

P19. [Profiling Case 44](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/contacts/README.md)
identified repeated integer allocations during contact refinement.
Reusing private integers and updating one endpoint gave time ratios
of 0.297–0.339 in paired searches on Julia 1.13.5 and 1.13.6.
Two attempts to sample the revised gas step stopped in Windows
stack unwinding. With stack sampling disabled the four-step run
and the continuation from the earlier serial file agreed on one,
two and four threads. The 320-step scientific check remains open.

The [alternating sums](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52552842042)
at `f01b69c6` and [regional comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52554128340)
at `71fcbbbb` passed all eleven hosted jobs each.

A257, P36. An interrupted independent review identified a
[restart after local consumption](../benchmark/measurements/reaction_drift_2026_12_29/modes/sources/reactive/README.md)
that created a new maximum with no feed. Reproduction on Julia
1.13.5 and 1.13.6 also found a transfer into an empty disconnected
row. All six altered files lost a later birth before correction.
Accounting for additions and removals separately rejected them
and preserved the original trajectories. On each version, 1,704
registered checks, 1,186 independent 3D checks and all 18 paired
timing screens passed. These checks leave histories outside the
common cold drift and full reconstruction of earlier steps open.

P18, A256. [Separate line derivatives](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/README.md)
resolved all 84 Float32 storage refusals and both precisions'
Maxwell failures in the weak pulse sweep. An interrupted independent
review found a stronger isolated pulse that still failed Faraday's law.
The two CUDA releases each reproduced 101 false admissions per
iteration budget. With one conjugate pair per axis, the direct
derivative on this vacuum branch accepted 96 valid cases and
refused the other 84. All accepted states met the independent
384-bit bounds. Both installations passed 6,829 neighboring checks.
A259 subsequently identified separate failures at other length
ratios, with neutral markers, at magnetic initialization and in
the three-point charge constraints. Those remain under review.

The [contact search revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52558006244)
at `e33b08e4` passed all eleven hosted jobs.

P15, A258. [Independent nonlinear waves](../benchmark/measurements/cuda_slab_float32_2026_12_29/wave/README.md)
tested both CIC and TSC. The serial calculation checked 144 reference
snapshots. Physical tests on CUDA.jl 6.4.1 and 6.6.0 independently
reproduced the phase and energy convergence and translated records
across 2, 4 and 8 unequal segments. All 4,608 departures per run
preserved their IDs, tags, weights and passive velocities. This
study uses one device and no MPI. Communication, recovery and
scaling across physical GPUs still require additional hardware.

Both standalone suites at `930d6356` on Julia 1.13.6 encountered
one `ptxas` allocation failure each. [CUDA.jl 6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/930d6356-6.4.1-ptxas.txt)
recorded 105,483 passes and one error in the bath and growth file.
[CUDA.jl 6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/930d6356-6-ptxas.txt)
recorded 105,580 passes and one error in the bath and Coulomb file.
Both files then passed together on the same revision and device
in separate processes with 3,755 checks on
[6.4.1](../benchmark/measurements/cuda_workstation_2026_12_27/r639bath641.txt)
and [6.6.0](../benchmark/measurements/cuda_workstation_2026_12_27/r639bath6.txt).
The full runs remain failed.

P18, A259. A [transverse magnetic component](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/projection/README.md)
lost a small pulse when the initialization added the rounded
mean back to its Fourier fluctuation. Both CUDA releases lost
three impulses at `c7240790`. Keeping the original component
when its entire longitudinal correction vanishes restored all
three on both versions. Both passed 923 device tests. The
independent review was interrupted after reporting the numerical
findings and does not count as a clean pass.

P18, A259 follow-up. [Endpoint differences](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/rounding/constraints/README.md)
on three-point axes exposed 68 accepted electric pulses beyond
the Maxwell bounds in a 108-case sweep. An independent charge
exchange also exposed 27 initial Gauss and 19 continuity
violations. Direct device checks removed all 114 on each CUDA
version. The same nine valid charge exchanges survived. Valid
diagonal magnetic openings increased from 22 to 43 out of 180.
All 72 registered checks passed per release. A larger odd
mesh still needs separate qualification.

P18, A265. [Neutral tracers](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/curl/magnetic/rounding/constraints/README.md#neutral-tracers)
changed the vacuum proposal order. With the inverse first,
eight cases refused and 16 lost a weak magnetic impulse per
release. Giving neutral tracers the same proposal order as
empty boxes and initializing screened midpoint slots restored
all 32 comparisons. Each release passed 552 checks including
the preceding 72. This verifies a 3 × 3 and 5 × 3 pulse family.

P14, A260. A [warm waterbag](../benchmark/measurements/cuda_waterbag_2026_12_30/README.md)
on the physical device missed two projected Gauss checks with
direct sums. The same host measurement failed twice on an
independently constructed plane. Retaining the low part of the
Fourier sums restored all 108 controls at 64ε. Each CUDA release
passed 688 checks in 36 trajectories and 12 checks in 384
stochastic trajectories. All measured time and mesh orders
of the fundamental were strictly between 1.7 and 2.2. The D1
proper speed noise exponents were 0.495 and 0.533. This study
uses cubic clouds. A separate nearest-node failure remains open.

P38, A253. [Several flux surfaces](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/README.md)
could each pass a separate opening check while requiring 149.95%
of the particles together. Summing the weights before taking
the maximum rejected 32 histories previously accepted by raw
and archive readers. Both continued the original trajectories
in the six configurations. The revised code passed 4,676
registered, 324 sparse and 62 schedule checks on Julia 1.13.6.
One raw restore missed the time limit. The sum does not test
the signed differences between neighboring surfaces.

P15, A263. [A physical scatter control](../benchmark/measurements/cuda_slab_float32_2026_12_29/neutral/README.md)
found that the original Float32 weight allowed ordinary TSC
scatters of opposite sign to cancel. With weight 2¹²¹ both signs
separately triggered the range check in all three logical widths.
Each release passed 58 checks on one GPU. The independent review
also reproduced the recorded wave reduction. P15 has scoped
single-device evidence. Multi-rank science and scaling remain open.

P12 and P14, A260 and A266. [Native NGP](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/README.md)
could put two opposite charges at one node, erasing the electric
field. The physical comparison removed 28 pair failures per CUDA
release. A second CPU review found a missing integer above 2²⁴.
The CPU group passed 2,918 checks after widening large quotients.
Both device suites for coupling, midpoints, drift and primitives
passed 4,453 checks each. Historical native CUDA records passed
196 replay checks per release. Standalone Metal and negative
spline images require separate follow-up.

P38, A262. [Signed surface differences](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/contrast/README.md)
rejected all 30 edits accepted by the shared-sum reader. The six
configurations retained 12 correct continuations. Registered, sparse
and schedule checks passed 4,687, 324 and 62 assertions respectively.
A268 found additional cases involving individual ion pressures
and the ratio of two small surface values.

P18, A265. [Population identity](../benchmark/measurements/implicit_clouds_2026_12_29/owners/README.md)
was compared with the same mutable vector at both ends. The original
object stayed at zero when a substitute received the new position.
The independent tuple rejected eight substitutions while preserving
all eight controls. The 2, 4 and 8 rank CPU suites passed 4,980,
8,842 and 16,566 checks across their respective ranks.

P14, A267. [Physical replay controls](../benchmark/measurements/cuda_hybrid_replay_2026_12_30/README.md)
found 12 lost signed fluxes and six subnormal drag numerators
per release that initialization refused but restore accepted.
Replaying the product range and checking the drag numerator
preserved the smallest normal and exact cancellation controls.
The two drivers passed 174 assertions per release.

P19 and P20, A255, A261 and A264. [Integrated geometry checks](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/precision/README.md)
passed 6,533 registered checks, 52 fresh reader assertions and
1,296 unequal-rate RK stage comparisons. Force-free whole turns
retained the initial phase. The original material reader admitted
six unreachable clocks. Schema 4 resolves small major offsets and
retains older cloud replay. Two restore medians exceeded the time
screen in seven samples. Both passed on 25-sample repeats.

P38, A268. [Ion pressures and overlapping rows](../benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/shared/contrast/species/README.md)
exposed six further false acceptances. One redistribution needed
120.34% of the opening energy while the total stayed unchanged.
The revision rejected all six and passed 4,695 registered, 324
sparse, 62 schedule and 640 manufactured checks.

P12, A266. [Translated splines](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/images/README.md)
lost unit contributions on all six CPU controls. Retaining the
signed distance recovered all six. The timing harness initially
missed its work bound for NGP. At 256-bit measurement precision
the same workload gave zero discrepancy. Hardware Metal checks
remain open.

P12, A266. The Metal NGP path now counts binary half cells
before periodic subtraction and stores integer node indices.
CIC and TSC retain small signed seam distances. [Host arithmetic](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/images/r717host.txt)
passed 1,746 comparisons. The Apple device tests are registered
but remain physically unverified.

P19 and P20, A270. [Mapped model controls](../benchmark/measurements/mapped_replay_2026_12_30/README.md)
reproduced 38 failed assertions and two errors on seven test files.
All 3,584 assertions passed with accepted clocks, the solid opening
count, RF exposure bounds and a finite toroidal RK4 recovery. The
four-bit exposure experiment still admits some impossible histories.
The independent wall calculation confirms reduced axial induction
order at the boundary.

P38, A271. [RF restart probes](../benchmark/measurements/raycon_admission_2026_12_30/README.md)
showed that compensating a spurious first kick with an RK defect could
preserve the energy equation. A separate temperature edit met signed
and ratio limits while exceeding the joint ring inventory. Raw and
archive readers now reject all eight bad files. Registered tests passed
4,718 assertions, with 324 sparse checks and 62 schedule assertions.

P19 and P20, A273. [Energy and RF checks](../benchmark/measurements/mapped_replay_2026_12_30/energy/README.md)
reproduced underflow and overflow of marker energy, edits to
initial energy shares and impossible RF exposure. The serial tests
passed 810 assertions after correcting a fixture that retained live
work storage. Each of four MS-MPI ranks passed 139 assertions. The
solid CUDA opening clock now rejects a changed time at each entry,
with 186 checks passing on each version.

P18, A274. [Periodic Yee admission](../benchmark/measurements/implicit_yee_endpoint_2026_12_30/README.md)
reproduced 24 failed endpoint checks and five history failures.
`fbf5ebd2` applied the nonlinear tolerance to the represented field
and `ac5f96dd` bound the current after a zero-update solve.
The line and plate tests passed 1,842 assertions and the separate
two-preconditioner study passed 448 checks.

### December 30. Implicit EM clock and planar NGP restart

An independent [IEEE clock calculation](../benchmark/measurements/implicit_clock_2026_12_30/README.md)
found an unreachable time between adjacent inputs for a three-way split.
The former device implementation failed ten assertions in the focused
test. The distributed run also failed on the edited boundary. The revised
first-interval check passed the serial suite, both physical CUDA files and
a four-rank pencil run. Longer arbitrary histories remain only partly constrained.

A separate [planar NGP audit](../benchmark/measurements/planar_ngp_replay_2026_12_30/README.md)
found that an edited owner at a tie can reverse a tracer force without
changing charge. Pending deadlines could move and advanced checkpoint
operations exceeded the transform budget by 26 calls. The same three
files went from 792 passes and 54 failures to 846 passes. Independent
reductions retained the four original Case 50 order failures.

### December 30. Reference for the rotating annulus

The [locally repeated trajectory](../benchmark/measurements/annulus_gas_2026_12_30/README.md) matched the
19 original gas rows. The original midpoint reference assigned a fraction of
about 0.00026 to the wrong side of the central bin edge. Two independent
integrations resolve that edge. The 29 annulus assertions and 98 comparisons
passed with unchanged criteria. The new observations and the hosted rows
come from the same seed.

### December 30. Single-ion Cartesian Ohmic heating

The [paired device tests](../benchmark/measurements/cuda_transport_2026_12_30/README.md) exposed loss of small
pressure increments, weak Hall and resistive fields, and incomplete
arithmetic tags. Both runtimes passed 579 registered checks after
the changes. The independent lattice solution predicts the negative
branch heat-order miss on 8 to 16 cells. The six original failures
per release are retained. Weak mixed-species friction and the
specialized D1 recoil path need additional work.

### December 30. Recovery of subdivided source clocks

At `31a26636`, a [clock skipped by adjacent requests](../benchmark/measurements/source_clocks_2026_12_30/README.md)
could admit a fifth pair. A separate exact calendar could admit a
first interval longer than its cap. Both archive and checkpoint
readers now reject all 24 edits, including the synchronous and
species-stride cases. Independent enumeration matched 5,650 replay
decisions. The two registered test files passed 536 and 460 checks.

### December 30. Source ownership, work and physical restart limits

[Before and after runs](../benchmark/measurements/restart_boundaries_2026_12_30/README.md) cover open Hall
streams (`f5fdf7d7`), paid controller trials and implied initial energy
(`93dd9e17`, `78b55ff8`), the ordered species roster and publication
(`c0e29772`, `8c878042`), current components and mean Ampère residual
(`8c3f83c4`, `cb4ef10a`) and cumulative pressure work (`a483781b`).
The last four-rank directional check passed 8,972 assertions across
the four ranks. Each comparison records its own file and fixture scope.

### December 30. Intermediate annulus pressure contacts

A third-stage exchange could leave total power unchanged while an
insulated face reported nonzero relaxation. The [16 controls](../benchmark/measurements/mapped_loading_2026_12_30/README.md#intermediate-pressure-contacts)
also cover power with no inflow or no supply and an exchange larger
than the volume-weighted capacity. The readers, writers, diagnostics
and next step now check the retained wall rates and powers in each
RK stage. The 304 focused checks and 905 registered checks passed.

The [implicit restart review](../benchmark/measurements/restart_boundaries_2026_12_30/transverse/README.md) reproduced missing
zero-update constraints and passed 128 focused checks after correcting
the serial spectral and Yee paths and a captured test variable.
The [paired midpoint comparison](../benchmark/measurements/implicit_em_sheet3d_2026_12_30/README.md#exact-zero-midpoints)
checked signed zero and subnormal arithmetic, all 16 step histories,
raw and archived restarts and continuation. Serial CIC and TSC solve
allocations fell by over 98% on the 3D cold sheet. PCS fell by 3.24%.
Distributed and device measurements for this change remain separate.

The [first ion impulse review](../benchmark/measurements/raycon_admission_2026_12_30/README.md#first-impulse-for-each-ion-population)
reproduced four impossible two-receiver restarts with intact global
accounting. Each release now charges its own mass and a shared
kinetic budget. Raw and archive continuation and atomic failure
passed in both precisions. The registered ion and Raycon suites
passed 820 checks.

The [adaptive checks](../benchmark/measurements/restart_boundaries_2026_12_30/adaptive/README.md) reproduced altered
first-step and first-regrid ledgers, a cold solve with a false
iteration count and live multirate material profiles escaping through
diagnostics. All 17 focused checks and 918 checks across the four
registered files passed after the changes.

A [wall-contact experiment](../benchmark/measurements/raycon_admission_2026_12_30/contact/README.md) under a rising
electron pulse agreed with an independent half-kick calculation
within 2.89 × 10⁻⁷ for five normalized quantities. The 16-step
velocity still differed from the leading continuous response by
3.70%. A separate reader reproduced the full endpoint on either
side of the strike. The original and repeated processes each passed
765 writer and 92 reader checks.

After one physical step on a regridded mesh, changing both receipt
energies by the same constant concealed two impossible histories.
The [adaptive regression](../benchmark/measurements/restart_boundaries_2026_12_30/adaptive/README.md#first-advance-after-regridding)
now compares the exact field and kinetic energies across that
boundary. The registered geometry and adaptation run passed 1,658 checks.

The [periodic Yee probe](../benchmark/measurements/restart_boundaries_2026_12_30/ampere/README.md) exposed
an alternating transverse current that passed the mean, continuity
and energy checks on a moving neutral pair. The local Ampère bound
uses the exact electric and magnetic defects. Both kinematic laws,
two precisions and one or two subcycles passed 328 checks, with
3,696 in the combined implicit suites.

For [distributed collisions](../benchmark/measurements/restart_boundaries_2026_12_30/collisions/README.md),
the input value must meet the duration floor before conversion. Hybrid
and EMPIC clocks also obey bounds from rounded addition at the cap.
A separate calculation checked 24,576 histories and the three Julia
files passed 4,764 assertions on four ranks after correcting the new
fixed-step fixture on unaffected ranks.

In [spectral implicit EM](../benchmark/measurements/restart_boundaries_2026_12_30/ampere/README.md#spectral-fields-and-pencils),
initial iterates with zero endpoint fields now reproduce the reported
electric residual from the corrected current. The four-rank regression
edits a single empty pencil. The test file passed 9,008 checks in
aggregate and both serial suites passed 3,707.

The [coupled cost study](../benchmark/measurements/coupled_cost_2026_12_30/README.md)
checked eight profiles against independent RK4 endpoints, work counts
and raw and archive continuations. The second Maxwell correction halved
the number of intervals needed for the additional CIC and TSC screen.
Both PCS policies used 16. All four original order misses remain.

The [direct CUDA force and signed pressure checks](../benchmark/measurements/cuda_transport_2026_12_30/recoil/README.md)
reproduced weak kicks lost in the specialized line and mixtures,
a directional pressure imbalance and false induction with equal
occupied charges. Both CUDA releases passed 108 final equal-charge
checks each. Unequal-charge mixtures require further work.

On the [moving adaptive pair](../benchmark/measurements/transverse_cloud_2026_12_30/cost/README.md),
corner reuse and logical leaf ordering reduced median step allocations
from 167.56 to 65.36 MB. The registered geometry and adaptation run
passed 1,658 assertions and the earlier checkpoint and diagnostic
matched across all ten trials.

After a regrid, [immutable dimensions and refinement addresses](../benchmark/measurements/transverse_cloud_2026_12_30/cost/README.md#retaining-the-previous-mesh-dimensions)
avoid constructing the preceding hierarchy on each call. A first
same-clock remesh must name the preceding physical tree even if
another tree has the same counts. A public test went from eight
failures to 17 passes. The two adaptive suites passed 471 checks.

Flipping a saved velocity used to reverse a force-free particle on
the next step without changing the energy. [Repeating the final
electric kick](../benchmark/measurements/transverse_cloud_2026_12_30/cost/README.md#endpoint-velocity-after-a-remesh-or-physical-step)
detects this in both precisions. Seven adaptive suites passed 1,971 checks.

The [adaptive coarsening probe](../benchmark/measurements/transverse_cloud_2026_12_30/cost/README.md#receipts-after-coarsening)
now refuses an impossible cold-solve count, a level limit excluding
the opening tree and a gauge residual outside the recorded norm.
The seven suites passed 1,976 assertions. The matched step still
used 28.26 MB against the original 167.56 MB.

The [three-dimensional implicit trajectory study](../benchmark/measurements/implicit_em_mixed_2026_12_30/README.md)
resolved the raw and corrected currents separately, including work
and restart across migrating pencil owners. Each CUDA build passed
409 assertions at the two coarser resolutions and 409 more at the
two finer resolutions. The coarse field orders remain below 1.8.

At zero field energy on both ends of an interval, a [work record](../benchmark/measurements/restart_boundaries_2026_12_30/ampere/README.md#electric-work-at-two-zero-energy-boundaries)
with opposite unit defects still contradicts the vanishing midpoint.
The new regression went from 12 failures to 21 passes. The serial
and four-rank suites passed 2,676 and 9,032 checks respectively.

The [earlier adaptive CG writer](../benchmark/measurements/transverse_cloud_2026_12_30/krylov/README.md)
produced two valid schema 19 files that the package solver could
not read. Reconstructing the historical stopping reason preserves
the original messages and numerical comparisons. Seven cases
across five schemas passed 140 writer and 472 reader assertions,
including resaves and continuation. Seven adaptive suites passed 2,035.

A [large transverse velocity](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md)
could overflow its initial midpoint on CUDA. Halving first in that
case preserves the finite velocity and also supports a finite
nonzero kinetic change. Both physical CUDA versions went from
six category 8 errors to 3,150 passes per release in the two files.

Both explicit Metal steppers kept the ordered particle objects only
in a mutable vector. Replacing a member by another object sharing all
seven arrays passed the old identity check. Validation and publication
now use immutable owner tuples. The [device regression](../test/device/metal_explicit_owners.jl)
covers default and explicit populations, restore and file preservation.
Julia 1.13.6 parsed the changed files and JuliaFormatter converged.
The required Apple GPU run remains open.

For a standalone Metal CIC gather, a displacement of ±2⁻¹²⁰
over a width of 2⁴⁰ rounds to a zero coordinate. A neighboring value
of 2¹⁰⁰ would contribute 2⁻⁶⁰. The device preflight now signals loss
of the coordinate before writing any component. The [shared arithmetic](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/images/r861chart.txt)
passed 1,756 Julia host checks. The [physical Metal test](../test/device/metal_particles.jl)
remains open.

The [closing work buffer](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md#closing-work-transfers)
now transfers only occupied digit pairs and the intervening span.
Measured total host traffic fell by 68.5% to 90.7% without more
kernel launches. Both CUDA releases passed 220 baseline and 260
comparison assertions plus 2,083 in the three device files each.
The timing changes went in both directions.

The [stationary charge case](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md#stationary-charge-and-free-drift)
accepted changed raw current and work. Both releases reproduced 72
failed checks, then passed 92/92 and 132/132 resource and restart
checks each. Reusing charge cut 11–20 kernel launches per measured
step. Some shared-device timings regressed.

A grounded single-vertex problem exposed [impossible iteration
counts](../benchmark/measurements/transverse_cloud_2026_12_30/krylov/README.md#active-solution-at-the-checkpoint-boundary)
in the active solve even with correct fields and residuals. Checking
the cold solve restored 9/9, 472 historical checks and 2,048 adaptive
checks. The extra checkpoint allocations were 3.2–3.4% on a 160-leaf
mesh. Simulated reduction differences can affect the iteration count.

The [Ampère residual](../benchmark/measurements/cuda_implicit_precision_2026_12_30/README.md#squaring-the-represented-light-speed)
accepted a vacuum pulse at 2.83 times the tolerance and a current
balance at 2.14 times the tolerance. Accounting for the product
error in the squared speed rejected both on CUDA.jl 6.4.1 and 6.6.0.
The smaller pulse passed and the three registered device files
passed 371 assertions per release.

### Current audit coverage

The [December 26 review](DECEMBER_26_AUDIT.md) maps the 44 packages and
the solver families to the current tests, new failures and measured costs.
Earlier evidence below remains specific to its revision.

| Path | Numerical or state invariant | Robustness and cost | Evidence and open work |
| --- | --- | --- | --- |
| Joint face heat | Variable-field tensor source, entropy rate and saturated donor demand | Constant and Spitzer mobility, cold cells, strict transport bound and restart | [P40 tensor campaign](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md#joint-tensor-reference) passed for both mobility laws |
| Yee absorbers | Extended vacuum subtraction, bare PEC return and exact layer budgets | Frequency, resolution, depth, angle and overlap | [P06 packet campaign](../benchmark/yee_layer_characterization/README.md) requires smaller returns and records late signals. The [long open plasma](YEE_TERMINAL_CAPTURE.md#long-open-plasma) passed with and without a layer. |
| Neutral Maxwellian draws | Both elastic and ionizing calls use the stored temperature and mass | Variance underflow, overflow and drift cancellation | At `7b829601` the Float64 pair `2^-1022, 2^1022` lost the speed `2^-1022` and the reverse pair overflowed. The fallback now takes a scaled square root. IEEE and compact MPFR cases are in the ionization suite. |
| Open Hall pressure | Finite gas and wall capacities, warm entropy and cold singularity | Coupled ion kick, rejected refinement and checkpoint replay | [P33 finite baths passed](OPEN_HALL_EVOLVING_PRESSURE.md#finite-bath-reference) in both layouts |
| Implicit Yee | Discrete and continuous phases of a charged 2D/3D mode | Unequal widths, two subcycles, signed seam crossings and restart | [P18 mode campaign passed](IMPLICIT_YEE_EM.md#charged-transverse-mode) in both dimensions |
| Radiation attenuation | Match serial MPFR for stored inputs | Fixed precision and rounding per parallel batch, separate destinations | [Group 3 passed on two workers](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49434627153/job/152168260735). The external runtime issue remains open. |
| EMPIC correction and residual | Modal continuity, DC charge and null modes | Cancellation, extreme scales, FFT work and bounded scratch | [PIC-005 oracle and resource results](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback) |
| Hybrid energy | Round after composing all reservoirs | Finite totals, unchanged ordinary allocations and paired timing | [ENERGY-004 matrices](EVOLVING_ELECTRONS.md#energy-budget-measurements) |
| Cell collisions | Seeded workspace and default calls agree | Independent rates, imbalance and full-call latency on the present code | [All P02 gates passed](LOCAL_COULOMB.md#package-gates) |
| Collision storage | Particle axes agree before unchecked loops and writes are independent | Shortened components, overlapping velocities and repeated scratch indices | At `753a67cd`, velocity reads used the weight length after a velocity was shortened, and two writes could target one component. [Storage checks](PARTICLE_STORAGE_CONTRACTS.md#collision-storage) and regressions added. |
| Ionization IDs | A shared cursor reserves both members of each pair before cooling | Deletion, stale counters, exhaustion, checkpoint replay | At `65c604df` one birth after electron 100 with no ions wrote 102 then 2 to the same cursor. [P36](IONIZING_ELECTROSTATIC.md) now uses a single reservation and publication. IZ-003 covers removal and retry. |
| Full-f slab | Ring transfer, modified electron response, phase and energy | Late solve failure, raw and archive continuation, separate sampling limits | [Nonlinear wave and four refinements passed](SLAB_GYROKINETIC.md#nonlinear-slab-wave). The [heat flux of a growing mode](SLAB_GYROKINETIC.md#growing-temperature-gradient-mode) agrees with linear theory within 3%. |
| Implicit hybrid | Coupled thermal mode and oblique Nyquist heat | Pressure positivity, work, restart and order | [P17 thermal modes](IMPLICIT_HYBRID.md#coupled-thermal-damping) |
| Periodic shear | Coupled cold Hall wave | Independent grid and time refinements, nonzero work | [P19 circular mode](SHEARED_PERIODIC_HYBRID.md#circular-hall-mode) |
| Toroidal annulus | Cartesian frame, Jacobian and weighted work | Five shapes in each precision | [P19 radial refinement](TOROIDAL_ANNULUS_HYBRID.md#manufactured-annulus-geometry-and-face-work) |
| Toroidal guiding centres | Trapped and passing orbits by invariant quadrature | Mirror time, unwrapped transit, energy rollback, raw and archive replay | [P22 bounce campaign](TOROIDAL_GUIDING_CENTRE.md#independent-mirror-and-transit-reference) passed at 256–1024 steps per period. |
| Composite electrostatics | Triangular charge across a dielectric step | Field energy, plate, material and mesh work, temporal order | [P23 charged interface](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#charged-dielectric-interface) |
| Open Hall | Manufactured D2 and D3 induction | Face work, divergence and projection | [P32 mesh sweep](OPEN_HALL_HYBRID.md#manufactured-hall-induction) |
| Distributed mixed Hall PIC | Transform symbols, SBP norm, work ledgers and shared retry decisions | Order of collective calls after a failure on one rank, reuse of a rejected half step, heat halos, birth ownership, repartitioned restart | A complete reading of the ten `ext/pencil_mixed_hall*.jl` files at `40f4c2ae` on December 23 found no new defect. HALL-RETRY-001 and HALL-MESSAGE-001 came from earlier passes. |
| Remaining model families | [Model contracts](OPENCODE_SUPPORT_MATRIX.md) | [G1–G10](OPENCODE_IMPLEMENTATION_HANDOFF.md) | [Per-package open gates](OPENCODE_PACKAGE_STATUS.md#packages) |

[The ionizing suite at `16062804`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457012788/job/152244458227)
passed 51,543 assertions on Julia 1.13.5 including 10 shared-counter,
32 collision-storage and 45 thermal-range checks. The square-root suite
runs compact MPFR exponent limits in a separate process.

[The first packet job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457879084/job/152247360558)
reported a runner shutdown and exit 143 during `normal-cpml-deep` after
seven completed cases. [Three separate jobs](../benchmark/yee_layer_characterization/README.md#normal-incidence-results)
passed all eight normal cases, with 104 resolved bins and 32 closed budget
checks. The oblique and corner cases passed later, and so did the
[long open plasma](YEE_TERMINAL_CAPTURE.md#long-open-plasma) of M020.

## Completeness roadmap

The [support matrix](OPENCODE_SUPPORT_MATRIX.md) tracks the remaining
capability work and the [package status](OPENCODE_PACKAGE_STATUS.md) tracks
its order. This tracker does not.

## Open defects

| ID | Area | Symptom | Owner | Status |
| --- | --- | --- | --- | --- |
| NUM-001 | BigFloat runtime | When several threads call BigFloat transcendental functions (`exp`, `log`, π) at once, the stock Julia 1.12 and 1.13 runtimes can return wrong values. The cause is the shared constant caches in MPFR 4.2.2. | [MPFR upstream report](../handoff/history/MPFR_UPSTREAM_REPORT.md) | Open upstream. The standalone C reproducer and the prepared report cover the shared cache. On `main`, `BigFloat` radiation attenuation uses an integer enclosure in `src/particles/radiation_reaction.jl`. [Group 3 at `e4b44dd0`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49434627153/job/152168260735) passed the five rounding modes and parallel comparisons against serial MPFR. The log records worker IDs 2 and 3. This covers the radiation workaround only. |
| PIC-005 | EMPIC continuity | Density subtraction, FFT materialization and residual arithmetic lose finite results near the floating-point range limits, in both the continuity diagnostic and the current correction. | [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md); `_empic_correct_current!` in `src/models/full_pic.jl` | Unmetered range recovery on non-Gaussian grids now uses [fixed-point transforms](../src/models/empic_integer_fft.jl) and exact density projection in the continuity diagnostic. [Julia 1.13.5 on `0a8fb5b4`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49436600556/job/152175072733) passed 313 checks, including 123 transform and 78 current checks. Coupled schemas 12–15 opt into the same recovery with transform caps and continuity receipts. [Metered current checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438507942/job/152181629888). [48 ordinary samples and 18 extreme cases passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439618504/job/152185389390). [Controller restart passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439761776/job/152185881011). [The first allocation comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49441228278/job/152190884054) stopped on compilation during baseline correction. [The warmed comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442334545/job/152194662609) preserved all 18 results and reduced bytes and allocation counts in both operations. [Plan reuse passed 18 cases against each of three baselines](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49457448279/job/152245923609). All eight mixed-mode comparisons passed. The first [coupled range run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50441737532) passed every accuracy, replay and path check in 34 scaled calls, with errors at most 0.21% of the gate. It failed overall because five large-scale calls on the smallest grids stayed in the native range, so they did not exercise recovery. The driver now derives the exponent from each grid's native limit, and [all 34 calls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145) at `0132ba74`, 24 through recovery, with errors at most 0.21% of the gate. Earlier schemas preserve FFTW replay and its cancellation limit. |
| YEE-IMPACT-001 | Longitudinal Yee walls | A step was refused when a particle reached a wall early in it: the default of `precision(T)` bisections cannot resolve such a contact time to 4 ulp. A contact was also accepted while its time bracket was still wide, which left later contacts of the step unresolved. An exact replay of 600 random runs refused 116 of them. | [Impact longitudinal Yee](YEE_IMPACT_LONGITUDINAL.md); `_yee_longitudinal_cluster_candidate` in `src/models/yee_impact_longitudinal_pic.jl` | Fixed. The default is `2precision(T)`, and a contact needs a narrow bracket. The replay then refuses none. `test/models/yee_impact_longitudinal_pic.jl` covers both cases. |
| YEE-IMPACT-002 | Longitudinal Yee walls | Every step was refused in which the field returned a marker to the left wall it had left. The mean speed of such a flight is near zero, so the scale `\|x\| + \|s·u\|` of the snap test vanished together with the snap and no refinement could pass it. | [Impact longitudinal Yee](YEE_IMPACT_LONGITUDINAL.md); `_yee_longitudinal_cluster_candidate` in `src/models/yee_impact_longitudinal_pic.jl` | Fixed in `04a19a04`. The scale counts the start velocity and the kick separately, and the error bounds still carry the actual snap. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51266922359/job/158362174521) compare two such contacts at each wall with the exact flight. |
| YEE-OPEN-001 | Open bounded Yee | A birth that survives its first drift lies at `dt*vx` from its plate. The next step applied the event-free exit tube to it, which needs `dt*abs(v)` below that distance, so every such run stopped after one step. | [Yee particle boundaries](YEE_TERMINAL_CAPTURE.md); `_ye_exclude_exit` in `src/models/yee_electromagnetic_pic.jl` | Capture and open policies now rely on the exact linear drift and strictly interior endpoints, as reflecting and relativistic capture already did. The event-free policy keeps the tube. `test/models/yee_electromagnetic_open.jl` takes the next step and compares it with an independent exact map. Closed. |
| YEE-OPEN-002 | Open bounded Yee | A step was refused when one arrival brought a plate negative energy, that is less kinetic energy than the field work of moving the rest of its cloud into the plate. This rule fits a passive plate, but the faces of an open plasma are reservoirs whose births already exchange signed energy. A warm plasma of 1024 markers [stopped after time 300](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250004560/job/158306812111). | [Yee particle faces](YEE_TERMINAL_CAPTURE.md) | Open faces now accept and record the signed energy. Passive plates still refuse it. Both [long runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51266927237) passed. |
| YEE-WAVE-001 | Open and capturing bounded Yee | Transverse waves grew without limit in a long open plasma without absorbing layers. Their energy rose from 0.55 at time 400 to 10,000 at time 1400 in the [bare run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51253535918/job/158318420679), a rate of 0.0098, and then drove the particles out. Every capture divided the Maxwell step, so its length changed at random, and leapfrog bounds the wave energy only for a fixed length. In vacuum, a port with the same random cuts gives the shortest waves the rate 0.010 to 0.011, and none without cuts. A plasma port reaches 14.2 and 7.8 at time 800 with cuts and 0.24 without. | [Yee particle faces](YEE_TERMINAL_CAPTURE.md); `_ye_drift_waves!` in `src/models/yee_electromagnetic_pic.jl` | The waves now take one step with the current of the complete flights. Captures divide only the longitudinal field, which has no curl. Checkpoints name the new integrator and older ones are refused. `test/models/yee_electromagnetic_open.jl` compares waves under neutral arrivals with those of an empty line. The adaptive Yee model never had this defect: `_aep_substep!` in `src/models/adaptive_yee_empic.jl` advances its fields once per step, whatever is captured. [All tests passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51263021976) at `d1ca1689`. In [runs to time 400](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51261721590) the mean wave energy at the end is 0.12 without a layer, where it was 0.55 before the fix, and 0.01 with one. With 4,096 markers a step takes [49 instead of 86 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51261725951/job/158345181157). Both [runs to time 3200](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51266927237) [passed their limits](YEE_TERMINAL_CAPTURE.md#long-open-plasma). Without a layer the wave energy levels off near 0.3 after time 1000. |
| SHOCK-HEAT-001 | Hybrid shock model with an electron energy equation | The electron pressure was advected with central differences. The ramp is a few cells wide and little heat diffuses across a cell, so the pressure oscillated down to its floor. [Runs of case 25](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51294518455) at the Mach number 6 were distorted, and the runs at 8 grew without limit until they had used 14 GB. | `_pe_energy_rhs!` in `src/initial_conditions/reflecting_wall_shock.jl` | An upwind flux with van Leer's slope replaces the central differences. A Python port reproduced the growth with the old form. With the new one no pressure reached the floor, and runs at 6 and 8 stayed bounded. At 10 single runs still grow with a step of 0.01, so the case uses 0.005. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51302410830) move a steep ramp and compare a step with separately written equations. [Case 25](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311197109) passes. |
| SHOCK-ARRIVALS-001 | Cold inflow with one reflecting wall | A marker injected after the wall sweep could occupy a negative position, and rejection through RNG storage aliases could change the next injection. | [Arrival, cost and Case 41 flux checks](../benchmark/measurements/shock_arrivals_2026_12_27/README.md) | At `d6a6fb6c`, 9 of 20 arrivals reflect, 3 more leave again and all 20 consume their IDs in both precisions. Rejection preserves both generators. The Case 41 seed-1 replay recovers both magnetic flux balances within 6.4 × 10⁻¹³. Three original profile failures remain. |
| SHOCK-DIFFUSION-001 | Hybrid shock models with the RK4 field step | A substep that is too long for resistive diffusion was accepted, and the shortest wave grew until the fields were no longer finite. In the [second run of case 41](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466198266) all four `PerpShock` runs ended this way: with η = 0.5, 1536 cells and substeps of 0.0025 the damping per substep is 2.88, beyond the limit 2.785 of RK4, and RK4 then multiplies the shortest wave by 1.15. | `_require_stable_shock_diffusion` in `src/initial_conditions/reflecting_wall_shock.jl` | All four explicit steppers refuse such a substep before anything changes, also for the heat diffusion `κe`. The tests accept 0.999 and refuse 1.001 of the longest substep. [Case 41](../validation/41_open_hall_shock/run_51974675496/README.md) repeated with 400 fine steps per gyrofrequency. The instability did not recur. Three profile gaps persist. |
| ION-RECOIL-001 | Hybrid steppers with an algebraic electron closure and `η` or `ηH` | The ions were pushed with the whole electric field. Its resistive part `R = ηJ − ηH∇²J` is friction between electrons and ions, and the recoil cancels it in the ion force. The extra force `nR` changed the total momentum wherever the density varies, and its work `∫J_i·R` belonged to no reservoir. | `_particle_electric_field` in `src/integrators/extrapolated_leapfrog.jl` for `HybridStepper`, its replicated MPI form and `CAMCLStepper`; `_ch_ion_electric!` and `_mhy_ion_electric!` in the CUDA and Metal extensions | The ions are pushed with `E − R`. With electron inertia `E` is the filtered field, as in the axial open Hall model. The transport closures, the adaptive Yee hybrid, the open Hall model, Hall-MHD and the shock models already did this. The reduced wave equations of `test/models/hybrid_pic.jl` check it with two ion species, inertia and hyperresistivity. The [Metal steps and restarts](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51339558313) agree with the serial model on a virtual Apple GPU. The [NVIDIA recoil and two-beam controls](CUDA_CARTESIAN_HYBRID.md#resistive-induction-and-ion-recoil) now cover both CUDA versions. |
| ION-FRICTION-001 | Resistive hybrid models with several ion species | One field `ηJ` was the friction of all species. Species that drift against each other then felt no friction although the electrons slip through both, and the electrons missed its heat. | `src/electrons/species_friction.jl` and its callers in the serial, replicated MPI, CAM-CL, collisional, distributed and implicit steppers; `_mhy_mix_friction!` and `_ch_mix_friction!` in the Metal and CUDA extensions; `src/models/open_hall_current_inertia.jl` | Species `s` has the force density `−κ q_s² n_s (u_s − u_e)`, its reaction enters Ohm's law, and the heat enters the pressure. The total momentum and the energy close in every cell, checked with a varying density against separate equations in `test/models/support/electron_equations.jl`. `coulomb_log = :resistivity` adds the heat exchange of the same collisions. The adaptive Yee hybrid takes the species from `AdaptiveYeePathIonDensity` and exchanges the momentum in each leaf (`src/fields/adaptive_yee_ion_friction.jl`). [Its tests and JET passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51335379230), and so did the [Metal steps and restarts](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51339558313) on a virtual Apple GPU. The [NVIDIA recoil and two-beam controls](CUDA_CARTESIAN_HYBRID.md#resistive-induction-and-ion-recoil) now cover both CUDA versions. |
| ION-FRICTION-002 | Collisional hybrid with `split = :coulomb_field_coulomb` and a resistive transport closure | After a refused step the friction of each species was that of the ions after the opening collisions, although all other fields had returned to the start of the step. The hybrid step inside saved its own state over the only copy. A retry then moved the velocities with the wrong friction. | `_save_collisional_transaction!` in `src/integrators/collisional_hybrid.jl` | Fixed. The outer step keeps its own copy. A fault run found that no test noticed a missing copy. `test/integrators/collisional_hybrid.jl` now refuses such a step in the middle and compares the whole state. The distributed form copies its trial fields from the accepted ones and was never affected. |
| ION-HEAT-001 | Heat exchange of electrons and ions near equilibrium | A step was refused when the entropy of one pair fell. The exact exchange gains entropy with the square of the temperature difference, while the rounding of the stored numbers has a first-order effect. Correct steps close to equilibrium were therefore refused. A [benchmark](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51483500315) ended this way within three steps in Float32. In a Python model with exact fractions, the old rule refused 188 of 400 Float32 pairs whose temperatures differ by 1e-4, and 25 of 400 Float64 pairs that differ by 1e-7. | `_electron_ion_entropy` in `src/electrons/thermal_exchange.jl` | Fixed. The step is refused only when the entropy falls by more than the proven effect of rounding, `sum C (1 - T*/T')` with the exact target `T*` and the stored `T'`. The bound held for all 4000 pairs of the Python model. `test/electrons/thermal_exchange.jl` exchanges heat at nearly equal temperatures. |
| ION-HEAT-002 | Heat exchange of electrons and ions | The exchange scaled the velocities of the ions to their new temperature. This keeps the shape of their distribution, but collisions with electrons also bring it towards a Maxwellian. In [case 47](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51483568875) He++ stayed up to 3.9% hotter than in the kinetic solution, and its fourth moment was up to 7.8% too large. A separate C program with the same scaling gave a mean error of 2.7% in the temperature and 5% in the fourth moment at the steps 0.2, 0.1, 0.05 and 0.025, so the error does not vanish with the step. | `_electron_ion_publish!` in `src/electrons/thermal_exchange.jl`; [guide](ELECTRON_ION_THERMAL_EXCHANGE.md#publication-and-rejection) | Fixed. Each ion now gets drag and a random kick, and a common scale and shift keep the exact target energy and mean velocity. In the C program this law removes the errors up to the noise. The tests repeat the law independently. Checkpoints with the old law are refused. The [repeated case 47](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488137821) meets all 44 limits; He++ is within 1.5% and its fourth moment within 1.8%. |
| SPLIT-ORDER-001 | Collisional hybrid with `split = :coulomb_field_coulomb`, serial and distributed | The two-sided split was only of first order in the time step, although its stages are symmetric. The ions feel the field `-u_e×B`, which changes when they collide. The scattered velocities were mapped back to the half level with the field before the collisions, but the next kick used the field after them. The difference acted for half a step. A Python emulation of the step for a linear wave with friction gave orders of 0.9 to 1.0 between the steps 0.125 and 0.0625, and 2.0 for the same wave without collisions. | `_collisional_hybrid_half!` in `src/integrators/collisional_hybrid.jl`; `_pencil_chy_half!` in `ext/pencil_collisional_hybrid_split.jl` | Fixed. The electric field is formed from the scattered velocities before they are mapped back, and all ions of the population are mapped with it. The emulation then gives orders of 1.96 to 2.04 between the same steps, also for unequal steps. [Case 48](../validation/48_collision_split_order/README.md#results) measured serial unequal-step order 2.056 ± 0.006. Its 2.050% error missed the 1.5% limit. The direct Boris split passed all ten serial checks. The [distributed comparison](DISTRIBUTED_COLLISIONAL_HYBRID.md) tracks the layouts separately. |
| OPEN-HALL-SAT-001 | Open Hall hybrid with ion sources and default `sat_speeds`, serial and distributed | The default penalty was zero. At a face where plasma enters with the speed `V`, a field disturbance `b` gains the energy `V b²/2`, and the penalty `s` removes `s b²`. Below `s = V/2` waves grew at the face, at `V = 1.5` with the rate 0.351 per inverse gyrofrequency. | `_open_hall_face_penalty` in `src/models/open_hall_hybrid.jl`, also used by `distributed_mixed_hall_pic` | The default is the mean inward drift of the sources, twice the limit. An inflow into a supplied field without `targets` is refused. [The model agrees with a separate linear solution](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311440653) in 28 settings. A test checks the energy balance at `s = V/2`. |
| OPEN-HALL-SAT-002 | Serial open Hall hybrid with `η` or `de2` | The model refused every magnetic penalty, so nothing pulled the field at an inflow back to its value outside. A uniform disturbance of the upstream field stayed for ever, and others gained energy at the face before resistivity removed them. | `_open_hall_inertia_filter!` and `_open_hall_inertia_response!` in `src/models/open_hall_current_inertia.jl`; `_open_hall_rate!` in `src/models/open_hall_hybrid.jl` | The penalty works as in the ideal model and has the same default. Its current also enters the electron inertia, so it takes exactly the power `s b²` out of the field energy. `test/models/open_hall_current_inertia.jl` [compares fields, pushes and all works with separate equations](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51338530678), and the [other open Hall tests and JET](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51337976816) pass. |
| SHOCK-FORCE-001 | Hybrid shock models | The 1D, 2D and 3D shock models pushed the ions with the resistive field ηJ. Friction with the electrons cancels that force in the equations of Leroy et al. (1982, eq. 1), and Hybrid-VPIC removes the resistive terms before its push. The ions therefore took energy that belongs to the electrons. | `compute_E!`, `compute_E2d!` and `compute_E3d!` in `src/initial_conditions/reflecting_wall_shock*.jl`; `boundary_energy_flux` in `src/diagnostics/shock_surface.jl` | Fixed in `f15a5ada`. The stored field is the force on the ions, and ηJ acts on the magnetic field alone. The energy flux through a boundary adds the resistive part itself. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51274311514) compare fields, fluxes and steps with separately written equations. The periodic hybrid followed with ION-RECOIL-001. |
| ION-STOCK-001 | Ionizing electrostatics | Neutral stock with residence exhaust or ballistic transport is an exact rational that gains up to about 220 bits per step, so cost, memory and checkpoints grow without limit. A Python transcription reached 91,202 bits for one value at step 400. The physics is unaffected. | [Ionizing electrostatics](IONIZING_ELECTROSTATIC.md); `src/integrators/ionizing_es_cell_reservoir.jl` | Transfers round to 128 bits and donors keep the exact difference. [Bound and fallback](IONIZING_ELECTROSTATIC.md#bounded-exact-stock). Affected checkpoints use `_v2` policies. `test/integrators/ionizing_es_cell_stock.jl` and `ionizing_es_maxwellian_target.jl` cover all four options. The [focused suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50444539748) passed all 51,753 checks at `4efba508`. |
| YEE-FLUID-001 | Cold Yee electron fluid | The donor side of each face comes from the velocity of each adjacent node. Where `u_x` changes sign, a converging node gains density at twice the exact rate and a diverging node loses none, so the local density does not converge. In a Python port the largest density error stayed between 0.257 and 0.295 from 32 to 512 cells while the mean error was first order. | [Cold electron fluid](YEE_COLD_ELECTRON_FLUID.md); `_cold_transport!` in `src/models/yee_cold_electron_fluid.jl` | Each face now uses one velocity for its donor number flux, plus an equal-mass swap that removes the kink in velocity diffusion. The same Python port converges at first order at every node (0.0095 to 0.0006). Pressureless files use schema 18 and older ones are rejected. [The hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351) passed `yee_electron_fluid_reference.jl`, and `test/models/yee_cold_electron_fluid.jl` compares each step with an exact map: peak density error 0.0048 to 0.00062 from 64 to 512 cells. Closed. |
| TEST-COVER-001 | Tests | Many exported names, at first 166 and including whole production models, never appeared in `test/`. EXACT-ROOT-001 stayed hidden in paths of this kind. | `test/` | Closed for host code, open for accelerators. At `e447f6ec`, the tests that need no accelerator do not name 79 of the 666 exports. Host names among them are result types, model types that the tests build through their constructor functions, MPI staging helpers that the tests reach through `prepare_mpi_buffer`, and names passed on from SpectralOperators.jl. All other names are entry points for CUDA, Metal and MPI with CUDA. `test/device` runs the Metal steppers and the CUDA hybrid, and `test/device/cuda_host.jl` checks the parts of the CUDA models that need no GPU. The steppers of the other CUDA models have no test and need an NVIDIA device. Two restart tests had compared a model with itself because a nested builder reassigned outer variables; both are fixed. |
| HYB-TRACER-001 | Adaptive Yee hybrid | The adiabatic electron tracer used exact quotients `S/N` and leaf heat diffusion used exact products, and neither stored state was rounded. Each step lengthened every value. In a Python port the tracer grew from 546 to 5,510 bits in six steps on eight nodes, and Spitzer heat from 1,168 to 20,920 bits in four steps on 27 leaves. The physics is unaffected. | [Adaptive Yee hybrid](ADAPTIVE_YEE_HYBRID_PIC.md); `_ayhy_pressure_exchange`, `_ayhym_shorten_heat!` | Each tracer transfer rounds once to twice the mesh precision and sets the pressure field of its edge. Leaf energies and remapped tracers are shortened with the exact remainder kept in one entry. Totals and work balances remain exact, and affected checkpoints use `_v2` policies. `test/models/adaptive_yee_hybrid_pic.jl` checks totals and value lengths. An earlier form [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453339617) at `61a17464`. |
| HYB-HEAT-001 | Adaptive Yee hybrid | The adiabatic heater and conduction stored the new tracer at mesh precision, so a steady source below that resolution was almost entirely lost. For one Float32 vertex heated by 2^-27 or 2^-24 of its energy per step, a Python port stored at most 0.8% of the heat over 1,000 steps. The receipt reported the loss as storage rounding. | [Adaptive Yee hybrid](ADAPTIVE_YEE_HYBRID_PIC.md); `_ayhym_adiabatic_heating`, `_ayhym_conduct_adiabatic` | Both now round the root to twice the mesh precision with `_rational_sqrt`. The same port stores the heat to within 3e-9. The same file heats a conducting tracer below mesh precision and checks both receipts. An earlier form [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453717646) at `fc343556`. |
| RAY-POWER-001 | Raycon heating | Deposition was weighted by the local `E²`, which also follows focusing and the Maslov transform, so the ledger was not a share of the launched power. In a Python port a fully absorbed ray recorded 1.10 of its launch without a caustic and 8.2e-6 after one. Feedback heating then lost the power or rejected a valid trace. Rays already absorbed at the eighth Maslov switch were also rejected as caustic failures. | [Annulus heating](RAYCON_ANNULUS_HEATING.md); `src/raycon/raycon_amplitude.jl` | The trace carries the tube's log-power `lnP`, which only damping changes, and books each step's loss to the species. An absorbed ray ends with status `:absorbed`. A `deposition_scale` calibrated to the old ledger must be set again. `test/raycon/raycon.jl` checks total absorption with and without a caustic. The [Raycon suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50453335860) passed all 788 checks at `61a17464`. |
| RAY-STEP-001 | Raycon ray tracing | Both ray integrators ended a ray with `:left_domain` as soon as one stage of a trial step lay outside the plasma, although a shorter step could stay inside. A ray with a long first step then ended at its launch. | [Ray tracing](RAY_TRACING.md); `integrate_ray` in `src/raycon/raycon_trace.jl`, `integrate_ray_amplitude` in `src/raycon/raycon_amplitude.jl` | Fixed in `714b2900`. Such a step is divided by five until it fits or until it moves the ray by less than the tolerance, which ends the ray at the edge. `test/raycon/raycon.jl` compares rays with a long and a short first step and a ray that leaves a smaller plasma. The [test passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207075096) at `a7803da0`, and a [trace](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51206513074) shows that it runs the new branch. |
| ACE-REPLAY-001 | Adaptive composite electrostatics | Archive replay of a dielectric or corner-voltage history rebuilt the mesh for each state, while the material work requires both states to share one mesh object. Every such archive failed to load. | [Composite electrostatics](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md); `_ace_replay_material_series` | Replay reuses the prepared mesh. The [composite suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452712419) passed at `40b4f41a`. |
| EXACT-CG-001 | Adaptive Maxwell | Exact rational conjugate gradients solved the mass and Gauss systems with integers that grow at each iteration. One 58-unknown block took 84 s of CPU and reached 29,363 bits. The adaptive Maxwell test file ran past 28 minutes. | [Adaptive Maxwell](ADAPTIVE_MAXWELL_VACUUM.md); `src/utils/exact_linear_solve.jl` | p-adic lifting returns the same exact solution in 0.02 s and checks the original rows. The [solver tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452708054) and the [adaptive Maxwell suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50452710133) passed at `40b4f41a`. The adaptive Yee wall tests [ran out of their one-hour limit](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50451723043) at `e84ea1c3`, before this change, and [took 112 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50458365529) at `e9394ae4`. Three other source commits lie between those revisions, so the gain is not attributed to this change alone. |
| PUSH-COST-001 | Particle kicks | One bound from the slowest particle and the largest fields admits or rejects a whole population. It rejects most thermal ones, and then every particle took an interval or rational check. Complete 3-D shock steps took [2.8 to 3.4 times as long](SHOCK_CN.md#regression-coverage) as at `ce52836` for the same bits. | [CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md); `_BorisFirstOrder` in `src/particles/boris_accuracy.jl` | Each particle is first checked with its own first-order rounding error. Python ports against exact references admitted at least 99% of Boris, Euler and relativistic kicks outside near-cancellation. At `438544a3` shock steps took [0.86 to 1.09 times the baseline time](SHOCK_CN.md#regression-coverage) with the same bits. At `fcc9c30c` [all 9473 kick tests passed and the kick benchmark finished](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485018790): a thermal Boris kick fell from 1026 to 117 ns, a relativistic one from 3548 to 347 ns and a hybrid step from 2409 to 1440 ns per particle in Float64. |
| VALID-037 | Validation case 37 | The [first hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50670289886/job/156362071118) at `1e30f5e7` failed 113 of 246 checks. Every ion-acoustic fit and most `m = 5` Langmuir fits were unavailable because the phase jumped by more than pi/2 between samples. The Hammersley load is quiet only at first: under free streaming its density mode rises from 1e-16 at t = 0 to the random-marker level 7.8e-3 by t = 160–480, and the hosted histories with half the amplitude reach the same floor (5.77e-3 against 5.79e-3 at t = 128). In a numpy port of the case, Maxwellian-weighted velocity beams on one shared lattice stay at round-off. With the drift chosen to cancel the backward residue, `m = 4` passed every gate in all 14 profiles. `m = 5` still exceeded the coarse phase step in 6 of 14, and its late-window signal differed between amplitudes 1e-4 and 1e-5. No ion-acoustic variant passed: beams, TSC, kinetic or pole-projected starts, 4 to 16 times the beams, or 128 cells. Slow modes growing at +0.003 to +0.01 and a Langmuir line at 1.17 overtook the decaying wave. | [`history.jl`](../validation/37_production_electrostatic_kinetic_damping/history.jl) load and profiles | Closed. Beams on one uniform velocity lattice per species, each with its own random place in a cell, cubic markers and smaller ion-acoustic amplitudes keep the noise below the waves. The gates are unchanged, and [all 964 checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51239939802/job/158282255332) at `012ae13b`. |
| EXACT-SPLIT-001 | Exact product sums | `_add_product!` split a product into its rounded value and an FMA remainder whenever the rounded value was at most `floatmax`. Rounding toward zero or downward turns an overflowing product into `floatmax`, and its remainder is then inexact: an exact-rational emulation of `(2^512 (1 + 2^-52))^2` gives a 54-bit remainder. The triple sum avoided this only by reading the control register for every product. | `src/utils/exact_arithmetic.jl` | Fixed at `ae3ef768`: the split takes only products below `floatmax`, which the same emulation found exact in all 66848 fast splits in every rounding mode. The triple sum no longer asks for the mode, and passes its stored third factor on, so a flushed subnormal takes the exact path. A test sums the edge products in all four rounding modes, with and without flushing. |
| EXACT-DIFF-001 | Exact largest differences | `_note_difference` skipped a pair when its operands compared equal or its rounded difference was below the largest so far. With subnormals flushed, Julia lets operations read subnormal operands as zero, which "can break identities such as `(x-y==0) == (x==y)`" (`base/rounding.jl:299-305`), so a pair of subnormals could be skipped and its exact difference lost. | `src/utils/exact_arithmetic.jl`, `src/fields/mixed_hall_projection.jl` | Fixed at `f201b3de`: the filter runs only in the default mode, and elsewhere every pair is compared exactly. In the default mode the scan of two arrays orders two-sum pairs and forms one rational. A test compares random pairs with ties, signed zeros and subnormals against every exact difference in each rounding mode, flushing or not. |
| HALL-COST-001 | Open Hall ions | Every ion step summed kick work, totals and moments, advanced each ion and rounded each gather in integer or rational arithmetic, also for ions far from a wall. Field stages, work ledgers and projection checks did the same for each cell. | [Open Hall hybrid](OPEN_HALL_HYBRID.md); `_open_hall_advance_ion!`, `_gather_vector_stencil_certified`, `_foreach_certified_deposit`, `_rk4_affine_certified` | Fixed-limb sums, one FMA per coordinate and certified double-double gathers, moments and RK stages return the same bits. A symmetric load whose momentum cancels exactly still takes the integer sums. On a 33×16 grid in Float64 the [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50663072145) with `438544a3` gave 5.43 → 0.107 µs per ion for a gather, 3.15 → 0.105 for the totals, 1.27 → 0.81 for the moments and 560 → 331 for a whole step. A Float32 step took 247 → 55 µs per ion. Both revisions ended in the same state. The double-double deposit then ran 1.04 to 1.6 times slower than the exact baseline in five jobs: its weight product was reassigned in a loop and read by a closure, so Julia boxed it and every node visit dispatched and allocated. One binding fixed it at `dbc878ad`, and the [comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50682622465/job/156391436328) gave 1.12 → 0.495 µs per ion for the 33×16 Float64 moments, 1.99 → 0.62 on 17×8×8 and 532 → 3.02 for a whole step. The isothermal energy certificate then took about a third of each step. A step now reuses the previous endpoint's terms and logarithm bounds when the opening densities are identical (`ac6024b7`). Exact product splits no longer ask for the floating-point mode per product (`ae3ef768`, see EXACT-SPLIT-001), and a stored float becomes a rational without a greatest common divisor (`e1b59702`). Each density's terms are summed as dyadic integers (`e2580582`). Against the same-job baseline, the [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50691866650/job/156420806151) gave 520 → 2.08 µs per ion on 33×16 in Float64, or 0.40% of the baseline instead of 0.57% at `dbc878ad`; the other three grids and types fell by 23–32% in the same measure. Allocation fell from 1628 to 1070 bytes per ion. The energy change is now formed with in-place integer sums (`b0ec7d64`), and the ion advance returns one concrete type, so an interior flight's result is no longer boxed (`7609114a`). The [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50698991180/job/156443262719) at `7609114a` gave 0.34% of the baseline on 33×16 Float64 and 673 bytes per ion, and 634–674 bytes per ion on the other three grids and types. Workspace-owned exact product sums are reused by the mixed Hall projection, rate checks and open Hall field ledgers (`c52eb616`), and the particle-ID uniqueness check reuses a workspace set (`c38832b6`). The [same-job comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50714136128/job/156491224771) at `c52eb616` allocated 569 bytes per ion on 33×16 Float64 instead of 676 at `71b68983`, and 533–589 bytes per ion on the other three grids and types instead of 636–675; step times were 0.31–0.81% of their same-job exact baselines. The distributed step finds the nodes that its ions reach from the ranges of their owners, without a pass over the ions (`186702ea`). On 4 ranks it took 2 to 11% less time in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51206396585) than in the [run before](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51204521447). These two runs had different machines. `3bc5083f` forms each exact energy of a field stage once. In a [same-job comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51381804883) with `b46cd152` both revisions reached the same bits, and a step took 2.27 → 2.07 µs per ion on 33×16 and 2.72 → 2.61 on 17×8×8 in Float64, and 2.07 → 1.94 and 2.51 → 2.45 in Float32. |
| HALL-PROJ-001 | Mixed Hall projection | The constrained field was found by an iterative solve. The 8-rank controller test never finished within its job, and a Python port of the default solve did not converge on 65×16 nodes. | [Mixed Hall operators](MIXED_HALL_OPERATORS.md); `src/fields/mixed_mode_projection.jl` | `5b151662` solves each transverse Fourier mode directly and keeps every acceptance test. Its 2, 4 and 8-rank tests [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145), and it is [9 to 31 times faster](DISTRIBUTED_MIXED_HALL_OPERATORS.md#perpendicular-field-and-rate-projection) on 4 ranks where the old solver passed. The old 8-rank controller test ran 38 minutes [without finishing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50476081399/job/155747685671) and left no stack dump. Its cost alone can explain that: one Float64 projection on the same 9×8 grid took [48.6 s on 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145/job/155753284021) with the old solver and 0.40 s now, and one advance needs eight. |
| ENERGY-COST-001 | Kinetic energy, momentum and work reports | The exact kinetic energy and momentum sums shared by most particle models reduced a growing rational for every marker. The implicit EM, implicit hybrid and sheared hybrid work reports did the same for every marker or grid value. | `_kinetic_energy_rational`, `_momentum_rational`, `_implicit_em_report`, `_implicit_hybrid_pressure_work`, `sheared_hybrid_diagnostics` | Finite IEEE values now use fixed 32-bit limbs, and other values keep the rational sums. `test/utils/exact_arithmetic.jl` compares both routes with independent rational sums. It [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481318060) at `4d06c588`, as did the [sheared hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481322137) and [implicit EM](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481325924) suites. So did the [implicit hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50481330012) suite at the same commit. A timing is pending. |
| HALL-HEAT-001 | Open Hall electron conduction | Heat and entropy receipts added exact quotients with a different denominator in every cell. A Python port of one entropy sum grew by 84 bits per cell and took four times as long for twice the cells. The serial cumulative receipt also grew with every step and entered checkpoints. | `_open_hall_heat_edges!` and `_open_hall_bath_stage_power` in `src/models/` | Each term was first rounded once to 128 bits and then summed exactly. The [conduction tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485015426) and the [quasineutral](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484057213) and [adaptive Yee](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484060779) suites passed. The quasineutral, adaptive Yee and capped pencil conduction entropies had the same growth and round their terms too. The multidimensional donor now truncates each interior and bath heat term to 128 bits before the candidate update and receipts, so its conduction and entropy sums stay short. Rounding to nearest, as it was done first, ended a step with an error when a cell gave all of its energy to cold neighbors and the rounded parts added up to more ([failing test](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50987207525)). Rational arithmetic still made a conducting 65×16×16 advance take [4105 ms against 201 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786) without conduction. The serial and distributed models now share one kernel that stores each transfer as a double-double, and cells with conduction, a thermostat or an x face without a bath no longer need fractions. A Python port agreed with exact arithmetic in every certified case. `test/models/open_hall_pressure_stage.jl` checks both edge laws with exact rationals. The first distributed conduction test passed in the 2-, 4- and 8-rank physical-pencil lifecycles at `3ff3aebe` ([2-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585038), [4-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585123), [8-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400584885)). The multidimensional donor now advances each cell in double-double: on 33×16 nodes a stage took 59.7 µs per node at `5126f9bf` and [2.2 µs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50674507445/job/156365873137) at `7e47a910`. With conduction it took 76.4 and 17.6 µs when its energies and transfers were still exact fractions. The truncated terms enter the conduction receipt as short dyadic values. The rates of wall cells with a bath are certified in double-double as well, and their receipts are sums of integers (`254740bf`). On one rank a bath advance then took 0.55 to 0.75 of its former time and allocated 5.4 MB instead of 13.3 on 17×8×8 nodes ([before](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51206391680), [after](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207775345); both are relative to the unchanged RK4 advance). The planar donor keeps exact stage integrals by contract and took 9.3 µs per node-stage without heat and 12.2 with it. |
| CKPT-COST-001 | Pencil checkpoints | Saving copied every particle before writing it. The first rank then read and hashed the files of all ranks, once for the old generation and once for the new one, while the others waited. | `save_mpi_checkpoint` in the seven `ext/pencil_*_checkpoint.jl` files | All seven models share `_pencil_checkpoint_publish`. Each rank writes its particles without a copy and hashes its own file, and the first rank compares the gathered digests. `test/mpi/pencil_checkpoint.jl` also damages the old generation, which must block a replacement on every rank, and checks that a replacement leaves one generation. |
| CUDA-CKPT-001 | CUDA implicit electrostatics | Saving or restoring a checkpoint called the shared storage check without its context argument, so both raised a `MethodError`. | `_cie_host_state` in `ext/cuda_implicit_electrostatic/checkpoint.jl`; `_mixed_noalias` has one method with two arguments | The call names its context. A comparison of every package call in `src` and `ext` with the argument counts of its methods found no other mismatch. Execution on a CUDA device is pending. |
| HALL-RATE-001 | Open Hall evolving pressure | Every cell and stage formed the pressure flux, the rate and two work sums from exact fractions. | `_open_hall_pressure_rate!` and `_mixed_pencil_thermal_rate!` | Double-double values with an error bound settle ordinary cells with the same rounding, and fixed limbs hold the sums. Faces, cells that receive heat and unsettled cells keep the exact path. A Python port agreed with exact arithmetic in every accepted case, including the ends of the number range. The hosted tests passed on [1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485015426) and [2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786). On one rank a 65×16×16 pressure advance fell [from 2734 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50484053842) [to 201 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786) in Float64. |
| ANNULUS-COST-001 | Toroidal annulus hybrid | Every RK stage rebuilt the metric and formed each nodal field, wall power and position rate from exact fractions, although nearly all of them round without doubt from a short bounded value. | [Toroidal annulus](TOROIDAL_ANNULUS_HYBRID.md); `_tah_settle` and `_tah_metric` in `src/meshes/toroidal_annulus_mesh.jl`, `src/fields/toroidal_annulus_hybrid_operators.jl` | `8ae6ead1` makes the metric once per step. Each formula is evaluated in double-doubles with an error bound, and in exact fractions only if the rounding is uncertain. Wall powers are sums of integers. The [annulus tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211052558) passed at `ba96dcb7`. The [step comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211047441) with `982ed8d5` reached the same bits and took 125 → 14.8 µs per ion with a circular section and 795 → 25.6 with a shaped one in Float64, and 103 → 14.2 and 529 → 21.7 in Float32. A step allocates 10 to 11 kB per ion instead of 82 to 333. |
| ANNULUS-WALL-001 | Toroidal annulus hybrid | The walls set the tangential electric field at their nodes to zero after Ohm's law. The current work at these nodes was then missing in the energy balance, and small waves grew without a source. | [Conducting walls](TOROIDAL_ANNULUS_HYBRID.md#conducting-walls); `_tah_walls` in `src/fields/toroidal_annulus_hybrid_operators.jl` | In four [runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51401262404) at `c86e2ddf` the wave energy grew by factors of 11 to 15200, with rates of 0.08 to 0.64 inverse gyrofrequencies. `fe9b13d1` imposes both wall conditions on the faces of the half cells, which balances the energy exactly. In the [same four runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51403441883) the energy fell by 3 to 6%. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51405292426) passed, among them the independent rates, the order of a step and its energy balance. |
| AYH-ORBIT-001 | Adaptive Yee hybrid | The midpoint equation of an ion was iterated by substitution. Where the electric field jumps between two cells the iteration could alternate between them, and the step was refused although a solution exists. | [Orbit equation](ADAPTIVE_MAXWELL_SOURCED.md); `src/coupling/adaptive_yee_ion_orbit.jl` | `b67332ee` uses a guarded Broyden iteration with the same acceptance test. An ion that turns back at a jump, solved by hand, [failed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211621150) before the change and [passes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51211697300) after it. |
| AYH-COST-001 | Adaptive Yee hybrid | Mass matrices, the Hall form, path clipping and the exact linear solver added and multiplied fractions, and each operation reduced its result by a greatest common divisor. | `_common_integers` in `src/utils/exact_arithmetic.jl`, `src/utils/exact_linear_solve.jl`, `src/fields/adaptive_yee_hodge.jl`, `src/fields/adaptive_yee_hall_induction.jl`, `src/coupling/adaptive_yee_current.jl` | `71e9c94b`, `bcaa5335`, `a496729a`, `3ec241be` and `32cfb77f` form these sums from integers over one denominator. The results are still exact, and the state digests before and after each of these commits agree. A barotropic step took [2.30, 17.8 and 72.9 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51207945366) on 8 cells, with a refined corner and on 64 cells, and takes [0.26, 0.59 and 3.9 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214232383). A change of the mesh fell from 2.4 to 1.3 s. The [field, coupling, hybrid and sourced Maxwell tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214237374) passed at `32cfb77f`. |
| IMPLICIT-COST-001 | Implicit hybrid and electromagnetic models | Every residual of a Newton iteration was formed from exact fractions, for each velocity and each grid value. | `_round_each_once` in `src/utils/bounded_double.jl`, `src/integrators/implicit_pic_nonlinear.jl`, `implicit_hybrid.jl`, `implicit_hybrid_heating.jl`, `implicit_em.jl` | `7b1ee4b5` evaluates each formula in double-doubles with an error bound and uses fractions only where the rounding is uncertain. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216067227) passed. An implicit hybrid step fell from [2696 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215991613) to [110 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216061526) with the same state. |
| SLAB-GATHER-001 | Slab gyrokinetics | The gather chose its transverse axes in a way whose result type the compiler could not infer, so each marker allocated memory. | `_sg_other_axes` in `src/models/slab_gyrokinetic_pic.jl` | `7b1ee4b5` gives the axes a fixed type. The same two benchmark runs show [1630 ms and 2704 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215991613) before and [282 ms and 30 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216061526) after, with the same state. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51216067227) passed. |
| PENCIL-COST-001 | Distributed hybrid with evolving pressure | The pressure rate, the heat flux and the strain of gyrotropic electrons were formed from exact fractions in every cell and stage. The strain work also added quotients with a different divisor in every cell, so the receipt grew with each step and entered the checkpoints, in the serial model too. | [Distributed hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md); `ext/pencil_hybrid_pressure.jl`, `ext/pencil_hybrid_aligned_heat.jl`, `ext/pencil_hybrid_capped_heat.jl`, `src/electrons/evolving_gyrotropic.jl` | `90e0baed`, `b3aa113a` and `a20fa1fd` round certified double-doubles and add each cell of a work or entropy sum as two Float64 numbers. On 16³ cells and 4 ranks a step fell from [206, 642, 245, 1273, 2492 and 3598 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215297105) (adiabatic, resistive, conducting, field-aligned, limited, gyrotropic) to [52, 22, 24, 37, 46 and 90 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51218149536) with the same states. The tests passed on [one and four ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217255927), and those of the limited flux in a [later run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51218144431). Two tests bound the length of the strain receipt. |
| SOLID-COST-001 | Hybrid model of the solid torus | The mass matrix of the electric field was multiplied with vectors of exact fractions in every iteration of its solver. | `_TSHMassOperator` in `src/models/toroidal_solid_hall.jl` | `dd66d6ca` rounds certified sums, with fractions as the fallback. A field step fell from [63.3 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214934485) to [2.7 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217516486) and a step with 1000 ions from [120.8 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51214934485) to [32.0 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217516486). The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51217511955) passed. The loads and energies still added quotients with a different divisor for every ion. `1848f9e1` rounds every geometric factor and quotient once to 128 bits, so the sums stay short. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234119433) of both models passed. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234124492) a step with 1000 ions fell from 40.7 to 1.27 s and a field step from 3.48 to 0.74 s, with the same state bit for bit. Checkpoints of both models from earlier commits are refused, because their energies have other last digits. |
| SERIAL-HEAT-COST-001 | Spectral heat conduction of the serial hybrid models | The transforms, the heat flux and the pressure rate ran in exact fractions in every cell and stage. In the distributed model the rounded heat flux could exceed its cap at extreme conductivities, which ended the step with an error. | [Evolving electrons](EVOLVING_ELECTRONS.md#constant-isotropic-conduction), [limited conduction](FLUX_LIMITED_ELECTRON_CONDUCTION.md); `src/electrons/spectral_conduction.jl` | `062f760c` rounds each cell formula once from certified double-doubles and shares the formulas with the distributed model. The limited flux gets a margin of two units in the last place, so it always stays below its cap. On 16³ cells a serial step fell from [4,169, 16,015 and 18,748 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51215292377) (isotropic, field-aligned, capped) to [57, 76 and 100 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220643465) on a slower machine. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220638902) and the [entropy reference](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220652534) passed, and six of seven distributed digests are [unchanged](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51220648457). The capped one changed by the margin. |
| QNI-COST-001 | Quasineutral inertial hybrid | Every stage formed the rates of each ion from exact fractions, and the update of each ion added four of them. | [Quasineutral inertial hybrid](QUASINEUTRAL_INERTIAL_HYBRID.md); `_QuasineutralIonRates` in `src/electrons/quasineutral_inertia.jl`, `_qni_advance` in `src/models/quasineutral_inertial_hybrid.jl` | `50c60688` keeps the nodal fields of each stage and forms each new position and velocity once from certified double-doubles, with fractions as the fallback. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232861700) passed. With 1024 ions on 32 cells a step fell from 1610 to 260 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232866043), with the same state bit for bit. |
| GC-COST-001 | Toroidal guiding centre | Each of the five rates per step, each coordinate and the test for turning points were formed from exact fractions. | [Toroidal guiding centre](TOROIDAL_GUIDING_CENTRE.md); `src/models/toroidal_guiding_centre.jl` | `6596fd4a` rounds certified double-doubles. A path whose parallel velocity certainly keeps its sign needs no exact polynomial. Fractions decide where a rounding, the wall or a sign is uncertain. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232861700) passed. With 1000 markers a step fell from 458 to 48 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232866043), with the same state bit for bit. |
| SOLID-COST-002 | Electrostatic solid torus | The path, deposit and energy of every marker were formed from exact fractions, whose sums over all markers grew with each term. | `src/models/toroidal_solid_electrostatic.jl`, `toroidal_solid_electrostatic_orbits.jl` | `3155edfc` certifies flights and gathers in double-doubles and rounds each factor once. `71f63a4f` keeps exact sums and products exact, so ties are decided without fractions. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234750784) passed. With 2000 markers a step fell from 6660 to 480 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51233503801), with the same state bit for bit. Checkpoints from earlier commits are refused, because their energies have other last digits. |
| HALL-AXIAL-COST-001 | Open Hall model with resistivity or electron inertia | Every field stage solved the electric equation and checked its defect with fractions at each node. This took more than half of a step of the resistive shock in case 41. | [Open Hall hybrid](OPEN_HALL_HYBRID.md#axial-electron-current-inertia); `_open_hall_inertia_filter!` and `_open_hall_ohm_defect` in `src/models/open_hall_current_inertia.jl` | `532bd4aa` solves with double-doubles. The largest defect stays exact, because an error bound selects the few nodes that can have it, and `81622f79` skips nodes without a field. A step with 800 cells fell from [0.45 s and 239 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51338903962) to [0.097 s and 41 MB](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51344081892). The second runner was about 1.6 times as fast, as the unchanged runs in the plane show, so the code itself is about 2.9 times as fast. The created energies agree in all printed digits. The [557 axial tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51344075274) pass. Fields within a factor `de2/dx²` of the largest number are now refused. |
| HALL-COST-002 | Heat in the multidimensional donor of the open Hall model | Each heat transfer was a quotient of exact numbers with its own divisor, and every stage added such quotients in reduced fractions. A step with limited tensor conduction took 2 s on 33×16 nodes. | [Evolving electron pressure](OPEN_HALL_EVOLVING_PRESSURE.md); `src/models/open_hall_donor_heat.jl`, `open_hall_cold_tensor_diffusion.jl` | `1e07fb0a` truncates each transfer once to 128 bits, which keeps every bound, and adds integers from there on. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51468325749) compare all three laws with separate exact fractions. A step fell from [153, 473, 1053 and 1999 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51409266235) (constant, limited, tensor, limited tensor) to [29, 34, 52 and 60 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51467905110). Without heat it took 21 ms in both runs. |
| IMPLICIT-COST-002 | Implicit electromagnetic Yee model | Every trial point of the Newton solver was evaluated in exact fractions. | [Implicit Yee](IMPLICIT_YEE_EM.md); `_PyeeTrialNumbers` in `src/integrators/implicit_yee_em.jl` | `490ef84a` evaluates trial points in double-doubles. The accepted point is still evaluated and checked in exact fractions. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51234750784) passed. With 2048 particles a step fell from 179.9 to 5.8 s in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51232866043), with the same state bit for bit. Between plates, `f97b2ecd` and `26305b8b` keep 128 bits of the reciprocal path length of a marker, which deposit and gather share, and decide the pieces of a cloud by signs. A step with 2048 particles fell from [1300](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51408476598) to [421 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51471564550) with the same state. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51471559991) passed. |
| IMPLICIT-COST-003 | Implicit hybrid and electromagnetic models | Every linear solution had to be accurate to a fixed small part of the residual, also when the linear model itself was far less accurate. The spectral electromagnetic model had no preconditioner, so light that crosses many cells took hundreds of iterations. | `_implicit_pic_linear_target` in `src/integrators/implicit_pic_nonlinear.jl`, `src/integrators/implicit_em.jl` | `3b4abd57` adapts the linear tolerance to the last linearization and inverts the vacuum exactly. The tests of the [electromagnetic](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397418697/job/158807579010) and the [hybrid model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51398086181) passed, the second after a change of one assertion: `test/models/implicit_hybrid.jl` had required that the Hall preconditioner saves a factor of 8 in linear iterations. With 20 against 121 iterations it now saves 6.05, and with [24 against 159](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51406885163) at twice the step 6.6. `27ee1224` lowered the required factor to 6 and added a limit of 24 iterations. IMPLICIT-COST-004 meets the factor of 8 again, and the test requires it. The counts before `3b4abd57` were not recorded. The times to the errors 0.1, 0.01 and 0.001 fell from 0.45, 1.75 and 3.33 to [0.23, 0.82 and 1.49 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51395581843) for hybrid waves and from 11.3, 11.3 and 12.5 to 0.087, 0.31 and 0.63 s for the electromagnetic model. |
| IMPLICIT-COST-004 | Implicit hybrid with `:hall` or `:hall_advection` | The preconditioners knew only the means of the field and the density. In waves and fronts of finite size a step then needed up to 109 linear products, each of which moves every particle. `:hall_advection` also formed its coefficients from fractions at every Newton iterate, with 162 to 203 MB in a step. | [Preconditioners](IMPLICIT_HYBRID.md); `src/integrators/implicit_hybrid_preconditioner.jl`, `src/utils/krylov_solvers.jl` | `1ee40548` solves the magnetic rows with the fields of every cell in an inner iteration, and `e698777a` rounds the coefficients once from certified double-doubles. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51503454285) passed. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51502015284) the first change cut the products of a long step of waves from 109 to 27 and its time from 1599 to 507 ms with `:hall`. In [another](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51503458591) the second one cut a step with `:hall_advection` from 1098 to 619 ms and from 203 to 6 MB, with the same number of iterations. The times to the errors 0.1, 0.01 and 0.001 of the hybrid waves fell to [0.15, 0.35 and 0.65 s](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51504468637), on a machine where the explicit runs took a fifth longer than before. |
| ADAPT-COST-001 | Adaptive Yee particles | Mass matrices and incidence sums were formed in fractions, and so were the gathered fields and kicks of every particle. | `src/fields/adaptive_yee_hodge.jl`, `adaptive_yee_transfer.jl`, `src/coupling/adaptive_yee_current.jl`, `src/models/adaptive_yee_empic.jl` | `674897c9` uses integers over one denominator and `7ad1af7f` certified numbers, with fractions as the fallback. The [field tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235029372) and the [particle tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235572743) passed. With 200 particles a step fell from 190 to 70 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235577561), with the same state bit for bit. |
| COMPOSITE-COST-001 | Static composite electrostatic model | The gather of each particle also computed the cloud integrals that only the deposit needs. | `src/coupling/composite_cloud.jl` | `7b06a25d` computes only the integrals in use. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235711546) passed. With 2000 particles a step fell from 386 to 200 ms in [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235716170), with the same state bit for bit. |
| COMPOSITE-COST-002 | Adaptive composite electrostatic model | Cloud integrals and the field operator used exact fractions. Each check of a mesh or an operator then built it again to compare. | `src/coupling/composite_cloud.jl`, [adaptive composite](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) | `3e855186` uses integers over one denominator, and `0677ce13` compares with a stored copy. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397418697) passed. A step fell from 6401 to [657](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51393334260) and then to [106 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397425032), or 52 µs per particle, and its memory from 4878 to 52 MB. A regrid fell from 14.6 to 1.47 s. All states agree bit for bit. |
| FACE-COST-001 | Conduction through faces | Temperatures and limited fluxes are quotients whose divisors differ from cell to cell, so exact pressures and energies grew with every face and stage. | [Heat laws](../src/electrons/face_flux_limited_conduction.jl) and `joint_face_flux_conduction.jl` | `6d1bf4b0` rounds each quotient once to 128 bits toward zero, which keeps every bound, and stays exact from there on. A step on 16×16 cells fell from [88.3 s to 141 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51235850530) with separate conductivities along and across the field ([after](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51238972995)) and from 296 to 49 ms with one conductivity. The runs used different machines, and the states agree bit for bit. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51238967689) passed, among them one that limits the length of the numbers. That change also cut the reported cap ratio, which the [reference benchmark](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51238972995/job/158270482944) refused. `f751d363` and `dc293a0e` report the exact ratio of both laws again, and the [benchmark passes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51246069938/job/158293849518) unchanged. |
| SPECIES-COST-001 | Species collections | Every field interval deposited its opening charge again. With persistent intervals the largest sampled field and the work of the current were summed as fractions over every marker and node. | [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md); `src/models/empic_collection.jl` | `05f142ac` keeps the charge that the interval before left, forms fractions only for the markers that can hold the largest field, and sums the work in one long integer. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51349445204) with 32768 markers a step with persistent intervals fell from 614 to 56 ms and from 285 to 38 MB. Common and dividing intervals took 28 and 25 ms, against 30 and 26 ms before. `8fc8721e` wraps the nodes of every periodic gather by comparison. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51374506378) a step with common intervals fell from 28.8 to 26.8 ms, and an electrostatic step from 6.1 to 5.6 ms. All final states are the same bit for bit. |
| SLAB-COST-001 | Slab gyrokinetics | Each product of a ring sample and of a deposit had its own range check, which took more than half of a step. | [Slab gyrokinetics](SLAB_GYROKINETIC.md); `src/models/slab_gyrokinetic_pic.jl` | `6ab58c91` bounds all products of a ring point once. If the bound fails or a sum cancels exactly, exact fractions decide as before. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51360821264) passed. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51360827912) a step with 2048 markers fell from 308 to 124 ms with the same bits. `d3ab0baa` adds the ring samples in plain numbers as long as every sum is exact, and wraps each position once. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51373527697) a step fell from 95 to 70 ms with the same bits. `8457922c` forms the exact field report only for the modes that can hold its extremes. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51380149689) a step fell from 101 to 76 ms with the same bits, and allocates 4 instead of 29 MB. |
| YEE-COST-001 | Particles between Yee plates | Every kick, every piece of a path and every charge deposit of a cloud was formed from exact fractions. The sums of the transverse current also grew with every marker. | [Bounded particle coupling](BOUNDED_PARTICLE_COUPLING_PLAN.md); `src/coupling/yee_transverse.jl`, `yee_charge.jl`, `src/models/yee_electromagnetic_pic.jl`, `yee_longitudinal_pic.jl` | `62a30348` keeps the current sums short, `32705fb1` and `cdb34ccc` round kicks from certified double-doubles, and `dc293a0e` deposits clouds in integers over one denominator. Fractions remain the fallback. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51246493521) passed. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51247784869) a step fell from 1129 to 55 ms with 4096 markers between reflecting plates, from 62 to 4.2 ms with 512 markers between open plates, and from 38 to 5.8 ms with 1024 markers in the longitudinal model, with the same states bit for bit. Between open plates each captured marker still split the flights of all others. `ba0dc67e` deposits a straight flight once. The [step](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51251419293) with 4096 markers between open plates fell from 285 to 99 ms and from 156 to 73 MB, with the same states. |
| YEE-COST-002 | Longitudinal model with plates that reflect or absorb | Fields, kicks and error bounds of every marker were formed from exact fractions, and markers far from the plates were tested for contacts too. | [Longitudinal impacts](YEE_IMPACT_LONGITUDINAL.md); `src/models/yee_impact_longitudinal_pic.jl`, `yee_absorbing_longitudinal_pic.jl` | `750ed7a5` gathers fields in integers over one denominator and rounds kicks from certified double-doubles. `2fed4236` skips the plate tests of markers that cannot arrive within the step. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51269717304) with 1,024 markers a step fell from 101 to 29 ms with absorbing plates and from 89 to 24 ms with reflecting ones, or from 190 to 86 ms if a marker reaches a plate. `3e6de49a` also skips distant markers after a contact, and [such a step](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51271747922) fell again from 67 to 53 ms. The states are the same bit for bit, and the [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51269711032) passed. |
| MATERIAL-COST-001 | Material Yee walls | Fields and kicks of every particle were formed from exact fractions. Grid crossings and contacts brought a divisor of their own for every particle into the current and into the charge and energy of the walls, which stay in the state. In a Python port the denominator of one wall charge grew from 1,749 to 6,785 bits between 50 and 200 particles. | [Material Yee PIC](MATERIAL_YEE_PIC.md); `src/coupling/material_yee_current.jl`, `src/models/material_yee_pic.jl`, `material_yee_contacts.jl` | `1218df10` and `b17b0a94` kick with certified numbers and round crossings and contacts to 128 bits, which keeps the balance of charge exact. A test limits the length of the numbers. In a [paired run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51297250602) a step fell from 71 to 32 ms with 512 particles, from 262 to 118 ms with 2048, from 100 to 57 ms in 3D and from 90 to 62 ms with relativistic motion, with the same states bit for bit. |
| PML-COST-001 | Absorbing Yee layers | Each stage formed the rows of the layer from exact fractions when its fields were faint or its results lay halfway between two numbers, and it formed the exact multipliers of all cells again. | [Yee PML](YEE_PML.md); `src/models/yee_pml.jl` | `fc8c71e8` and `35ba07f1` settle both kinds of rows without fractions, and `f94fae97` keeps the multipliers in the model. The step of the benchmark `layer_yee` fell from [107.6 to 50.9 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250000668/job/158306799129) with the second change and, on another runner, from [39.3 to 26.3 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51251726707) with the third one. Its allocations fell from 87.9 to 20.6 MB, and the states are the same bit for bit. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51251722714) passed. |
| LAYER-COST-001 | Conducting Yee layers | Every damped sample was formed from exact fractions, and so were the rates of the samples outside the layers. Where layers overlap, the exact losses of the faces needed one denominator for all cells of the corner. | [Conductive layer](YEE_CONDUCTIVE_LAYER.md); `src/models/yee_conductive_layer.jl` | `942b103a` rounds samples from certified double-doubles and gives each axis a stored share of the loss that lies just below its exact fraction. The last axis takes the rest, so the losses still add up exactly. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51272586491) a step of 8,192 cells fell from 117 to 3.6 ms and from 175 to 1.2 MB, with the same fields bit for bit. The [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51272580860) passed. Checkpoints with face losses from earlier versions are refused. |
| SGK-RING-001 | Ring collisions of the electromagnetic slab | A pair was refused unless its new velocities kept the exact momentum and led back bit for bit. Weights with many digits rarely allow such velocities. In the weighted test with a field all drawn pairs were refused, so the collisions had no effect. | [Slab gyrokinetics](SLAB_GYROKINETIC.md); `src/models/slab_gyrokinetic_em_coupled_pairs.jl`, `slab_gyrokinetic_pairs.jl` | Both velocities are now rounded once. The receipt holds the rounded momentum, and the bound of the energy change includes it. `test/models/slab_gyrokinetic_em.jl` requires that every drawn pair is exchanged and [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51253958077) at `cc2ca8a3`. Checkpoints use schemas 30 to 34, and older ones of these laws are refused. |
| HEAP-COUNT-001 | Memory of long runs | A [run of the open Yee plasma](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250004560/job/158306811524) used 14 GB after 12,000 steps and was stopped. Its collections became rarer and longer in proportion to the time. | `jl_gc_counted_malloc` and `jl_gc_counted_free_with_size` in [`gc-stock.c` of Julia 1.13.5](https://github.com/JuliaLang/julia/blob/v1.13.5/src/gc-stock.c) | Julia adds the usable size of each block of a `BigInt` and subtracts only the requested size. The development version of Julia counts both the same way. A [run with `--heap-size-hint=6G`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51262998156/job/158349325687) was stopped at 14 GB after 47,000 steps, while its live Julia objects stayed at 34 to 38 MB, because Julia compares the limit with the same number. [Long runs](../README.md#long-runs) now collect after a fixed amount of new memory. With these options [both runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51266927237) finished. Their live objects stayed below 38 MB and the process below about 3 GB. |
| LOAD-COST-001 | Memory of a loaded package | Krylov.jl alone added 32 MB and 0.26 s to every process that loads the package, although the models use two of its methods. | [Solvers](../src/utils/krylov_solvers.jl) | `cdcd4568` adds conjugate gradients and restarted GMRES with the same order of operations. The [peak while loading](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51248482240) fell from 367.0 to 339.2 MB, below the 364.7 MB of the P02 baseline, although the image of the package itself grew from 45.7 to 48.0 MB since then. Six models that solve linear systems give [the same bits](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51248477769) in the same time, and their [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51248472966) passed. |
| HALL-RETRY-001 | Distributed mixed Hall controller | A trial that failed a projection gate, pressure positivity or the grid range stopped the run, while the serial controller refined the step. | `_mixed_pencil_controlled_advance!` in `ext/pencil_mixed_hall_step.jl` | All ranks now vote on the failure and refine together. `test/mpi/pencil_mixed_hall_step.jl` covers the vote and a step that only level 1 can take. An earlier form of this test passed on [2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786). |
| HALL-MESSAGE-001 | Distributed mixed Hall derivatives | When one rank refused its input, it still took part in the transform with the old contents of its buffer, which start uninitialized. The other ranks could then report a derivative outside the finite range instead of the failure of that rank. No result was wrong. | `ext/pencil_mixed_hall.jl`, `_mixed_pencil_transverse!` | `57cb3ba6` gives zeros to the transform. `test/mpi/pencil_mixed_hall.jl` fills the buffer with `NaN` first and [passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51090541916) at `743f6973`. |
| HALL-TEST-001 | Axial open Hall | No test, benchmark or validation case set `de2` or `η` on an open Hall model, so current inertia, Ohmic induction and their restart records had no coverage. | [Open Hall hybrid](OPEN_HALL_HYBRID.md#axial-electron-current-inertia); `src/models/open_hall_current_inertia.jl` | `test/models/open_hall_current_inertia.jl` compares the field, the push and the energies with Ohm's law, solves the same field with a dense matrix and replays both restart formats. |
| HALL-TEST-002 | Open Hall walls and heat | No test used reflecting, partly absorbing or sheathed ion faces, the electron thermostat, Robin, relaxing or finite baths, or a donor pressure step inside the model. The distributed solver shares most of this code. | `src/boundaries/open_hall_ion_wall.jl`, `open_hall_ion_sheath.jl`, `src/models/open_hall_thermostat.jl`, `open_hall_multidim_donor.jl` | `test/boundaries/open_hall_ion_wall.jl` compares every wall law with the sum over its single contacts. `test/models/open_hall_centered_pressure.jl` and `test/models/open_hall_donor_pressure.jl` compare steps with a sheath, the thermostat and each kind of bath with the written-out equations and replay a restart. `test/mpi/pencil_mixed_hall_pic.jl` tests the walls, the sheath, the thermostat and the bath laws on pencils. No defect was found. Distributed ion injection, D3 and restart on another rank count are covered by `test/mpi/pencil_mixed_hall_reservoir.jl` and `pencil_mixed_hall_state.jl`. An earlier form passed in the 2-rank extended physical-pencil lifecycle at `3ff3aebe` ([job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50683006981/job/156400585038)). |
| EMPIC-TEST-001 | Pencil EMPIC tests | A marker meant to fail its second kick was deflected by its own charge, so the expected rejection depended on the fields. | `test/mpi/pencil_empic.jl` | `14309937` lowered its weight to `2^-30`, so that its own field no longer matters. The present test of a failed second substep uses `2^-60`. |
| JET-003 | Exact block solver | Untyped constructors and helpers in the new solver raised the package total from 79 to 89 JET reports, above the cap of 86. The change came with `40b4f41a`. | `src/utils/exact_linear_solve.jl`; `src/fields/adaptive_yee_hodge.jl` | `92d898f9` types them. [Group 11](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50458560552/job/155693314776) passed with 79 reports at `0edde19e`. |
| EXACT-ROOT-001 | Exact rounding | `_inverse_root_sum_sign` multiplied by `cmp` of two exact rationals as if it were ±1. Base returns the raw GMP value, so a sum `a + b/sqrt(c)` with opposed signs could round to a wrong value or to zero. Warm [cell drag](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132) had ion velocity errors of 0.858. Relativistic Yee capture [rejected valid arrivals](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50444539705) because their kinetic energy rounded to zero. Annulus thermal walls and ion RF call the same function. | [Cell drag](ELECTRON_ION_CELL_DRAG.md); [Yee capture](YEE_TERMINAL_CAPTURE.md); `src/utils/exact_arithmetic.jl` | The comparison is reduced to its sign. An exact Python port gives the logged cell drag error with the raw value and rounding error with the sign. `test/utils/exact_arithmetic.jl` checks five opposed-sign sums. [Capture passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445613580) all 516 checks, including the two that had errored. [Cell drag passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351) with one-species errors at most 5.6e-17. [Annulus walls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50447291397) all 10,166 suite checks. |
| COLL-COST-001 | Heat exchange of electrons and ions, two-sided collision split | The exchange formed its sums, targets and overlaps from exact fractions for every marker and node, about 95% of a collisional step. The two-sided split added the exact work of each scattered marker as a fraction. In a profile, 8591 of 9330 samples fell into this sum. | [Heat exchange](ELECTRON_ION_THERMAL_EXCHANGE.md); `src/electrons/thermal_exchange.jl`, `src/integrators/collisional_hybrid.jl` | `3f9d8b79`, `a1d432b4` and `2445c210` sum in fixed storage and round certified double-doubles, with fractions as the fallback. A [comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488020586) of the old and new code found the same bits in all states and receipts. On 16×16 cells a two-sided step fell from [649](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51478799607) to [48 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51485951268), and a step with NGP, linear or cubic heat exchange from 1234, 6170 and 23598 to 64, 233 and 1608 ms. With the drag and diffusion of ION-HEAT-002 the last three take [67, 279 and 1842 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488865509). The correction SPLIT-ORDER-001 added one gather and one map of all ions to each half. In a [later run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498165090) steps without collisions, with the one-sided and with the two-sided split took 15, 18 and 62 ms and allocated 0.06, 0.14 and 0.26 MB. The three steps with heat exchange allocated 44, 193 and 755 MB. |
| COLL-COST-002 | Collisions on several ranks | Each random number of the seeded streams came from a SHA-256 digest, which took more than half of an electrostatic step. | [Choice of the generator](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#choice-of-the-generator); `ext/pencil_collisional_pic.jl` | The Philox generator is now the default, and SHA-256 stays available for runs beyond its counters. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498169529) on one rank a one-sided step fell from 68 to 27 ms (electrostatic), from 90 to 49 ms (electromagnetic) and from 103 to 59 ms (hybrid). The guide lists the [times on 1, 2 and 4 ranks](DISTRIBUTED_COLLISIONAL_HYBRID.md#cost-of-a-step). |

PIC-005 passed [both allocation comparisons](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
at `2ff996c7`. All 18 cases retained the stored outputs of each baseline.
The largest measured correction allocated 488,412,536 bytes.
At `16062804` the axis loop built the same roots three times per cubic
transform and replaced two completed Bluestein coefficients with integer
sums on every even line. The [plan comparison](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
passed all 18 profiles against that revision. The largest correction at
`c57ddeb6` allocated 440,141,776 bytes.
The [mixed-mode run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433920738/job/155613830267)
passed all eight comparisons on unequal axes. Warmup set each process peak.
The complete coupled controller [passed all 34 calls](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145)
near both ends of the exponent range. Its [recovery cost](EMPIC_COUPLED_ERROR_CONTROL.md#cost-of-range-recovery)
is measured on grids up to 6×5×5.

[Group 11 at `e61cb75a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442319611/job/152196382171)
reported one package finding. JET inferred that the polytropic metadata
merge at `src/diagnostics/conservation.jl:97` could receive a scalar. The
budget now binds the grid to the density type and dimension and requires
the requested interval record at this boundary. [The focused rerun](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49443959388/job/152200172080)
passed 185 checks at `c5541b0d`, including Aqua and JET with zero package
reports and 77 total. No runtime scalar return was observed.

### Clock and Poisson qualification

- `models/electrostatic.jl` compares the periodic field with sums of exact
  waves, also with a background of `2^80`.
- **VERIFIED by the same test.** A density whose mean exceeds its variation used
  to lose digits, because the rounding error of a transform is relative to the
  whole input. In `Float32` the error reached about 500 rounding units of the
  field. The solver now subtracts one of the densities before the transform.
- `integrators/abstract_integrator.jl` refuses a step at `time = 1` with
  `dt = eps(1.0)/4`, and a second fast addition that stalls at a power of two.
- **VERIFIED by control flow.** On [the original scalar path](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/0a8fb5b4b3c22b732199a200012ecaa520af8517/src/parallel/mpi.jl#L794-L812),
  valid but different local timesteps passed the collective status check.
  A [zero-step rank returned](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/0a8fb5b4b3c22b732199a200012ecaa520af8517/src/parallel/mpi.jl#L1056-L1069)
  while positive-step peers proceeded to a reduction. The shared preflight
  now compares values before returning. `mpi/replicated_hybrid.jl` checks that
  ranks with different intervals, subcycles, migration settings or populations
  refuse the call and stay unchanged.

On `1dc9babc`, [Poisson](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617853),
[clock](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181618151)
and MPI smoke jobs at [2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617345),
[4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181618032)
and [8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49438493506/job/152181617803) passed.

**VERIFIED by data flow.** At [`e61cb75a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e61cb75af0b2f9dd6c118a4abdf59a1b9d1d41f3/src/parallel/mpi.jl#L861-L883)
the first moment agreement reduced `T[nf, 0]` before comparing precision.
The array reduction then used the local grid size. Neither boundary checked
that every rank supplied the same MPI datatype and count. The new preflight
compares the lengths and bytes of grid and configuration records before any
typed physics reduction. Moment deposition also reports rank-local failures
before the reduction. Multirank cases now vary precision, cell counts, box
lengths, shape and model and check checkpoint rejection before publication.

**VERIFIED in [MPI pressure rollback](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49447619449/job/152213029935).**
The [zero-duration call](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/test/test_evolving_pressure_mpi.jl#L228-L257)
rejected a rank-local invalid resistivity after the full model was added
to agreement. The zero-step record now compares the pressure mode without
serializing unused physics. Positive steps still compare the entire model
and shape. Both paths use the same collective sequence, so mixed zero and
positive requests still reject.

### Periodic shear coordinates

**VERIFIED by arithmetic.** The [old map](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/2b581134c66b127c20f29bc63f330aa99ac8b615/src/meshes/periodic_shear_mesh.jl#L85-L101)
rounded the sum before taking its remainder. At unit period, x = 1/4 and
a shift of 2^53, the stored Float64 sum equals the shift. A shift of one
period at `floatmax` can overflow. The map now reduces the exact stored
operands at a wrap. Tests exercise the forward and inverse maps in both
precisions.

### Persistent planar NGP

**VERIFIED by constructor dispatch.** The [NGP constructor](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_ngp_persistent.jl#L131-L142)
used the [public collection's default strides](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_collection.jl#L972-L988).
Its own [binding check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/b18a9648d2ce599e3d828697cea8f8dc7578be59/src/models/empic_ngp_persistent.jl#L202-L217)
requires an absent leapfrog schedule. Private planar construction now leaves
the full-time controller in sole control. Ordinary EMPIC1D retains its
default strides. Regression coverage includes fixed and mobile markers
at ties, including the periodic seam. The [jump and calendar campaign](EMPIC_COUPLED_ERROR_CONTROL.md#planar-jump-and-calendar-campaign)
adds nonzero impulse work, simultaneous crossings and continuation after
both retiming and sampled proposals.

### Dividing EMPIC schedule

**VERIFIED by arithmetic.** The [species planner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/c8afe1b111ee906b649f425a56d5cea9ade5dc1e/src/models/empic_schedule_planning.jl#L129-L148)
checked only the rounded opening kick. With `h = 1/32`, a previous interval
of `nextfloat(h)` and a new interval of `h`, the exact half sum exceeds
`h` by half an ulp but rounds down to `h`. Planning and application now
check both durations. The divisor search retains its best trial without
recomputing it. The regression enumerates a weighted schedule and checks
carried phases on both electromagnetic owners and in both precisions.

### Cartesian communicator creation

**VERIFIED by control flow.** With two ranks and layouts `(1,)` and
`(2,)`, [the local size check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/11f5972e932137fa8aeb8b4c29722d6efb4a5755/src/parallel/mpi.jl#L119-L139)
threw on only the first rank while the other entered `MPI.Cart_create`.
Creation now compares the dimension count and reorder flag before the
shape and periods. Every layout constructor validates the rank product,
and `mpi_dims_create` checks both MPI integer limits before allocation.
Regression cases vary one argument at a time before creating a valid grid.
[Both ranks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49454087667/job/152234592370)
all five agreement and recovery checks at `3a1774d8`.

### Migration at rank faces

**VERIFIED by control flow.** [The append fast path](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/86bc1d0020636adf915f5b6af3380954c685178d/src/particles/migration.jl#L62-L69)
read only the weight count before accepting empty input. Clearing just
the weights of a one-marker source left a populated ID and position but
silently skipped the source. Append now checks every source axis first.
Valid empty views still need no destination growth.

**VERIFIED by arithmetic.** The [previous bounds and owner calculations](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/bb44e91d291a55e84364d73a6684629e634b0548/src/parallel/domain_decomposition.jl#L94-L129)
multiplied a box length or particle position by the rank count before
division. At two ranks and `L = floatmax(T)`, the last upper bound used
`(2L)/2`, which overflows. Ownership also recomputed the index independently
of the rounded bounds. Both paths now use the same stored cuts. Tests
exercise neighbors of the 29/100 face, extreme box lengths and both edge
policies in each precision.

**VERIFIED by data flow.** [Outbound packing](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/89657ff2f604ac49aa7a466cff69df1c862a4a21/src/particles/migration.jl#L7-L19)
allocated a fresh set, then copied an indexed temporary into each array.
Dense sends now retain those independent gathers directly. The destination
list is created once per peer. MPI decodes each bounded receive slice
in place. [All four two-rank comparisons passed](PARTICLE_STORAGE_CONTRACTS.md#migration)
with fewer allocations for the complete call including classification and assembly.

### Slab exchange

**VERIFIED by control flow.** At [`e0cdbd2a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e0cdbd2ae87c82e2bed4715a981c27bcc30af49a/src/parallel/mpi.jl#L1222-L1238)
one short slab threw locally before its peers exchanged counts. The
[count exchange](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/e0cdbd2ae87c82e2bed4715a981c27bcc30af49a/src/parallel/mpi.jl#L1275-L1311)
also admitted equal counts with different datatypes or shapes. The new
protocol checks the entire component tuple collectively and packs both
faces before communication. Local and MPI sizing use `halo ≤ size ÷ 3`
to avoid overflow in `3halo`. The multirank regressions cover incompatible
messages, an invalid second component and subsequent valid exchange.

**VERIFIED by control flow.** The [local field](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/domain_decomposition.jl#L237-L252)
and [moment](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/domain_decomposition.jl#L327-L342)
loops committed one component before validating the next. The local reference
now checks all face shapes and storage first. It reads disjoint faces directly,
including unequal slab lengths, and adds the lower contribution first when
both neighbors feed one owned cell. The MPI path also rejects aliased
components collectively. Regression cases cover unchanged data on rejection
and rank-dependent slab lengths.

### Replicated diagnostic reductions

**VERIFIED by control flow.** On [`469ed1ca`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/469ed1ca8b0fd637d3bf4c5f36a91e3cf1f7e876/src/parallel/mpi.jl#L663-L715)
each rank traversed local names in its own order. For `(n=2,e=3)` and
`(e=3,n=2)` the first sum paired 2 with 3, despite different keys.
The new preflight stages the leaves and compares the complete ordered
layout and operation before reducing. The multirank suite exercises
key order, shape, precision, invalid leaves, conflicting operations
and successful reuse. Hybrid moments already have a checked common grid.
They use in-place host reductions to avoid four grid copies per deposition.

**VERIFIED by type and storage rules.** In [the original plan](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/919f6ccca071a34376a0504753a98e22860041eb/src/parallel/mpi.jl#L669-L687)
the send and receive elements both had the input type. Julia 1.13
(`base/bool.jl:169,191`) makes `true + true` the integer 2 and rejects
its conversion to Bool. Both the serial array assignment and MPI.jl's
custom operator store (`src/operators.jl:89–99`) required that conversion.
Both paths now count in `Int`, including singleton and packed inputs.
MPI uses logical AND and OR for Boolean extrema and checks the original
input type across ranks before reducing.

[The Boolean regression run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49451864147/job/152227039548)
passed 456 single-process assertions and 17 diagnostic checks per rank.

**VERIFIED by dispatch.** MPI.jl 0.20.29 (`src/operators.jl:58–67,82–117`)
uses native operators for machine integers through 64 bits, Float32/64
and complex sums. The [earlier leaf](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/67d0aaa099df6f16592a029c83f68b1918b32c59/src/parallel/mpi.jl#L687-L709)
also requested an MPI operator for fixed-width rationals. That selects
a C callback on x86 Linux, where Julia's checked addition can throw
(`base/rational.jl:356–362`). Non-native numbers now use a rank-ordered
host fold. The overflow regression adds one to `typemax(Int)//1`,
then reuses the communicator for exact sums, extrema and empty data.

**VERIFIED by dispatch.** [The old staging decision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/deef6c8974d62cec1f37ba2f38dff0f95e89d672/src/parallel/mpi.jl#L572-L596)
searched the printed type, including parameters of wrappers. For a
three-row parent, a view of rows one and two has strides (1,3).
MPI.jl 0.20.29 (`src/buffers.jl:388–393`) checks only the first stride
and sends a contiguous count. Direct device buffers now require the
array type supported by the loaded MPI extension. Host regressions
cover CUDA type selection and copying a strided view back without
touching the excluded row. Direct GPU transport still needs hardware.

### Checkpoint migration follow-up

**VERIFIED in [two-rank MPI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49447878515/job/152213661158).**
The [fault injector](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/test/test_mpi_checkpoint_collections.jl#L240-L260)
looked for an unpublished directory while the agreement buffer was being
serialized. [Generation setup follows agreement](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/8d07a1aea98b3440235c7d96b6597987859f184a/src/parallel/mpi.jl#L416-L457),
so the search found no directory. The fixture now injects independent
agreement and rank-file serializer failures. The cleanup fault runs only
on the file stream. Both captured exceptions, the obstruction contents
and the previous generation must still survive.

[The repaired two-rank run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49449315819/job/152218528396)
passed 429 single-process checks. Each MPI rank passed 31 slab assertions,
52 publication assertions and 100 pressure rejection and rollback assertions.

Source comparison with published `454b7df2` shows that `c3994702` removed
accepted legacy readers for EMPIC collections, adaptive open Yee EMPIC,
implicit Yee EMPIC, CUDA hybrid, MPI/CUDA electrostatics and Metal hybrid.
`f889ef28` restored these readers. The hosted `checkpoint-migrations` suite
exercises raw and archive restores for both serial EMPIC forms, adaptive
open Yee schemas 9/10 and periodic implicit Yee schema 1.
[All 578 checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49440629354/job/152188857454)
with reconstructed fixtures. The [MPI/CUDA host checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49442319611/job/152196382094)
passed all 32 migration assertions for legacy manifests and shards,
including changed slab cuts. Device entry points and live redistribution
still need qualification.

## Workstation repairs on main

| ID and fix | Area | Symptom | Owner | Verification |
| --- | --- | --- | --- | --- |
| EMPIC-MIDPOINT-001 `6ff77d1d` | Serial collections and implicit EM | Equal moving distributions gave a transverse current of 2 or stopped the nonlinear solve | `_empic_signed_current!` | [Moving populations and previous checkpoints](../benchmark/measurements/midpoint_current_2026_12_27/README.md) |
| EMPIC-CONTROL-001 `2d88539b` | Coupled EM controller | A discarded mode left a field of 32 and accelerated a tracer | `source_projection=:stable_v1` | [Projection and replay](../benchmark/measurements/coupled_projection_2026_12_27/README.md) for schemas 36–67. Earlier policies retain historical arithmetic. |
| STEP-RANGE-001 | Mixed-precision intervals | Nonzero input rounded to a zero-step shortcut or up to the first admissible half step | `_represented_nonnegative_dt`, `_require_original_dt` | [Both precisions, source and model checks and device motion](../benchmark/measurements/interval_conversion_2026_12_27/README.md) |
| CUDA-REPLAY-002 `e93b395a` | Electrostatic charge replay | A positive marker with subnormal charge increment survived restore and resave under a large background. The next step rejected it. | [Intermediate arithmetic](CUDA_ELECTROSTATIC.md) | The [physical regression](../test/device/cuda_electrostatic_replay.jl) passed 192 checks each on CUDA.jl 6.4.1 and 6.6.0. It checks density, both charge signs, sequential partial sums and preservation of valid near-boundary states. |
| PARTICLE-START-001 `4c384be1` | Particle construction | Uninitialized positions could force Boris range completion or leave reference elements unassigned. | [Position replay](../benchmark/measurements/boris_origin_2026_12_27/README.md) | The count constructor now starts at zero. The unchanged push checks allocated zero bytes on 200,000 fresh populations. |
| CUDA-PLATE-001 `a875bf78` | Charged conducting plates | An incorrect left field could survive the first restart. | [Trace replay](../benchmark/measurements/cuda_pec_origin_2026_12_27/README.md) | Recheck the first Gauss field in all eight schemas. |
| CUDA-MEAN-001 `9587b74b`, `2962f46e` | Periodic implicit Yee | A changed initial mean survived step one. A normal first interval with unusable coefficients survived step two. | [First two intervals](../benchmark/measurements/cuda_implicit_origin_2026_12_27/README.md) | Replay the complete seed field at step one and validate the first duration at step two. |
| CUDA-MEAN-002 `2c0a36a6` | Implicit electrostatics | Gauss differences alone missed a changed initial longitudinal mean. | [Seed check](../benchmark/measurements/cuda_implicit_electrostatic_origin_2026_12_27/README.md) | Reconstruct the first opening field from the initial marker positions. |
| CUDA-MEAN-003 `8c06d7b3` | Periodic explicit Yee | A first-step uniform shift survived reload. Several seed readers also accepted it. | [All 24 schemas](../benchmark/measurements/cuda_yee_origin_2026_12_27/README.md) | Replay the first opening from its saved charge and the prescribed mean. |
| TOR-GRID-001 `c426b8a8` | Cold toroidal ion flights | Rounded major-radius subtraction could put a point across the material wall. Mutated clocks were accepted. Velocity and density products lost range. | [Containment and moment checks](TOROIDAL_GRID_HYBRID.md) | Both bounds modes passed 4,122 independent checks, 9,515 neighboring tests passed, and the earlier files replayed. A sparse exact repair avoided the 1.20 GB whole-grid fallback. The later [wall transfer study](../benchmark/measurements/toroidal_grid_pec_2026_12_27/README.md) improved all-cell current orders to 1.75 and 1.87. The first-ring peak at 16 rings and some induction errors increased. |
| EMPIC-ENDPOINT-001 `bcd783c8` | Schema 3 | A changed particle position could introduce a jump between two locally conservative segments, with unchanged fields. | [Persistent charge probes](../benchmark/measurements/empic_schedule_2026_12_27/endpoint.md) | The reader reconstructs charge before binding the loaded population. All 52 original corruptions are rejected. Earlier valid histories survived both formats. |
| COUL-DRAW-001 `1a4c8331` | Unequal-weight CPU recoil | For a 2⁻³² ratio with a Float32 Xoshiro uniform, the chance of moving the heavy marker was 256 times the prescribed probability. | [Local scattering](LOCAL_COULOMB.md) and [serial tests](../test/particles/coulomb_scattering.jl) | Compare successive random digits to the exact ratio. Prior ES and EM records keep their original replay rule. Passed 24,009 rational comparisons, 1,562 particle tests, 1,019 integrator checks, 414 two-rank assertions and 38 restart policy checks. |
| CUDA-HEAT-001 `9161eeb8` | Anisotropic heat flux | Rounding the parallel projection before subtracting it erased the small transverse response. A second cancellation could lose a term below a product residual. | [Harmonic tests](CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux) | A compensated projection retained both terms. Both NVIDIA runtimes passed 112 contrast checks at ratios through 2¹¹¹ against 256-bit arithmetic. |
| DEVICE-CLOCK-001 `2050b64f`, `784ad0be`, `c9e444f4` | Fixed electrostatic, Yee, Hall and vacuum clocks and Metal hybrid | One step of 0.25 could report time 1 and keep evolving. A variable Metal hybrid opening could precede its first resolvable interval. | [CUDA phase checks](../test/device/cuda_host.jl) and [Metal hybrid](../test/device/metal_hybrid.jl) | Live and restored clocks share replay. Both physical CUDA versions passed 4,820 focused checks each. The 110 portable Metal hybrid controls do not establish hardware coverage. |
| DEVICE-COUL-001 `f30c3c6e` | Electrostatic device collision history | A single marker could claim a self pair in the current or a previous interval and continue. | [Ledger tests](../test/device/support/coulomb_history.jl) | The owners check current and past count bounds before advance, publication and restore. Both NVIDIA suites passed 2,017 focused checks each. Host enumeration matched 3,087 cases. Warm two-species validation fell from 1,712 allocated bytes to zero and from 96.72 to 3.92 ms per 100,000 checks. Metal hardware remains open. |
| EMPIC-PLAN-001 `33f1caa1` | Dividing EMPIC schedule | Double counting a reused endpoint charge could select a higher-cost schedule. | [Planner measurements](../benchmark/measurements/empic_planning_2026_12_27/README.md) | The predicted work now follows actual endpoint reuse. |
| EMPIC-TIME-001 `39707827` | Dividing EMPIC restart | Perfectly dividing prior intervals could fail to advance from any representable opening to the supplied endpoint. | [History witness](../benchmark/measurements/empic_planning_2026_12_27/history.jl) | Test the monotone rounded map including ties. Enumeration agreed at 18,816 points, 17,453 nonzero-origin histories survived and 7,240 package checks passed, including rejection at both 2⁵³ and 2⁶⁰ for distinct reasons. |
| PEN-PIC-CLOCK-001 `17e52282` | Pencil electrostatic and electromagnetic PIC | Modified times could be saved, loaded and advanced, changing the next EM velocity by 0.0155. | [Pencil particle checks](../test/support/pencil_particles.jl) | Enforce the zero-origin clock and the subcycled map while retaining the variable collision wrapper's exact cumulative sum. Four ranks passed 1,348 checks. [Two-rank fresh-process replay](../benchmark/measurements/pencil_pic_clocks_2026_12_27/README.md) matched six trajectories. Initial step and load timing flags remained in the record. The added guard alone had a median difference of zero in 909 alternating pairs. |
| SHOCK-RH-001 `4b705d2f` | Coplanar jumps | The compression scan missed the cold limit and two nearby Alfvén roots. At the pole it could return a nonfinite downstream state. | [Jump experiments](../benchmark/measurements/shock_branches_2026_12_27/README.md) | The analytic aligned limit, reduced energy equation and monotone cubic brackets passed 1,075 focused and 98 independent checks. The perpendicular comparison slowed about 10%. |
| SHOCK-WINDOW-001 `f46c43f3` | Leroy Table 4 | The comparison stopped at 9.6 instead of 10.2, hiding a failing Mach 10 potential. | [Case 25 profiles](../benchmark/measurements/leroy_2026_12_27/README.md) | Corrected the measurement and retained the earlier prefix. The two sets of boundary conditions still fail different published checks. |
| PEN-HYB-CLOCK-001 `e12dc49b` | Pencil hybrid | The first step of 0.25 could claim time 1.0, persist and continue to 1.125. | [Checkpoint checks](DISTRIBUTED_HYBRID_CHECKPOINT.md) | Enforce a resolved zero-origin interval on every live publication and load. All 240 state checks passed on four ranks. |
| PEN-HYB-CLOCK-002 `3de598ee` | Collisional pencil hybrid | Both fixed clocks could use 6 × 0.1 in place of six successive additions and keep advancing, although the writer rejected them. | [Collision schedules](DISTRIBUTED_COLLISIONAL_HYBRID.md) | Replay the fixed clock and verify the source count before publication. The combined four-rank suite passed 1,446 checks including the [dense moment changes](../benchmark/measurements/pencil_hybrid_order_2026_12_27/README.md) in `31d55364`. |
| EM-STRIDE-001 `b4f92edc` | EMPIC dividing schedules | A forged preceding species kick could advance the next ion with a velocity error of 0.00732708. | [History witnesses](../benchmark/measurements/empic_schedule_2026_12_27/README.md) | Check the possible preceding subcycle counts, kick divisors and elapsed time even after a schedule replacement. Both precisions reject the witnesses. |
| EM-SEGMENT-001 `b4f92edc` | EMPIC persistent schedules | A wrong segment continuity report survived restore and appeared in diagnostics. | [Independent campaign](../benchmark/measurements/empic_schedule_2026_12_27/README.md) | Recompute the report from the segment operands before writing, adopting or reporting it. Exact replay requires matching Fourier arithmetic. Across the two repairs 9,824 assertions passed, 98 profiles continued in each format and a schema-1 migration passed 56 checks. Persistent diagnostics allocated about 6 KB more. |
| REF-SPLINE-001 | Case 50 | Keeping only the nearest image gave a false error floor of 0.00170 on 4×3×3 periodic PCS. | [Independent reference and evidence](../benchmark/measurements/coupled_2026_12_27/README.md) | Both new runs passed all 16 checks locally and on [hosted Linux](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51981260175) at `d738850e`. All 140 previous sweep errors were unchanged. All 32 restored states agreed. Four original orders still failed. Compiling the reference separately reduced a paired diagnostic run from 310.45 to 47.57 seconds and 32.65 to 11.47 GB allocated, with peak memory up from 1.33 to 1.52 GB. |
| RF-TRACE-001 `53e9e133` | Annulus feedback | Reordered surface samples could redirect heating and edited live temperatures produced unreadable raw files and archives. Some exact older receipts hit the current launch limit before historical replay. | [Projection and historical reads](../benchmark/measurements/raycon_m063_2026_12_27/README.md#restart-and-surface-binding) | Bind the actual geometry, compare a detached accepted electron history and allow replay only on exact historical agreement. New launches keep the original limit. |
| RF-ION-001 `fc046108` | Ion reservoirs | Moving 0.0019309 between nodes left global sums intact yet changed the next velocity by 6.95 × 10⁻⁵. | [Pending energy](../benchmark/measurements/raycon_m063_2026_12_27/README.md#restart-and-surface-binding) | Keep and compare the accepted receiver receipts before further use. The focused bounds checks passed 1,297 assertions. |
| RAY-POLE-001 `55fac640` | Raycon amplitude | Subtraction of singular dispersion terms corrupted the finite eigenvalue derivatives near a cyclotron resonance. | [Circular basis and evidence](../benchmark/measurements/raycon_2026_12_27/README.md) | Both full and short feedback runs passed 174 checks each. The Raycon suite passed 717, the independent figure checks 29 and legacy and current continuation 27. Older receipts replay their original arithmetic. An exactly singular evaluation remains outside this qualification. [Hosted JET](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51980469260/job/160716153354) also flagged the mutable pole captured in the derivative closure. Binding the final index once passed all 16 local JET checks, with no package reports, and 4,790 Raycon and Boris assertions. |
| IMPLICIT-EM-001 `08fab647` | Serial and distributed spectral Maxwell | The field scale could shrink enough for the next step and diagnostics to reject the published endpoint. | [Constraints](IMPLICIT_EM.md) | Pre-fix closing defects 9.69 × 10⁻¹⁶ and 8.51 × 10⁻¹⁶ exceeded the serial and pencil limits. Both now reject and accept a smaller retry. The regression runs passed 365 serial checks and 402 on MPI rank zero. All 546 common benchmark records agreed at two, four and eight ranks. |
| HYB-HEAT-002 `a757fbd5` | CPU friction heat | Squaring the slip before density and resistivity scaling lost a finite pressure increment. | [Species friction](EVOLVING_ELECTRONS.md) | The two-beam pressure and the four Coulomb stages passed in both precisions, with 2,470 regression checks, 818 direct probes and 36 raw/archive restart checks. Ordinary mixing remained allocation-free and took 6–14% longer. Four 16-step runs retained identical bits across 30 arrays. |
| CUDA-IO-003 `2514ad4a` | Unprimed CUDA moments | A payload could pair new velocities with stale carried moments before the first kick. | [D1](CUDA_HYBRID.md), [Cartesian](CUDA_CARTESIAN_HYBRID.md), CAM-CL | Recompute initial fluxes and bound signed atomic sums. Historical schema 3 and 4 writers gave eight exact restores apart from provenance. The next physical states differed by at most 6.94 × 10⁻¹⁸. |
| HYB-RECOIL-002 `6e8d7e20` | Growth after restart | The first kick of an appended population could omit the accepted friction field. | [Hybrid transport](EVOLVING_ELECTRONS.md) | The missing velocity contribution was −4.069 × 10⁻⁵. The repaired paths passed 2,664 bounds checks and 48 continuation comparisons. On 64 cells, the record grew by 3,190 bytes, rollback storage by 1,680 bytes and the warm step stayed at 18,800 host bytes. Older layouts can continue directly. Before appending, take a nonzero step or reinitialize. |
| CUDA-SLOPE-001 `22e8860c` | Fourier gradient | A nonzero slope could underflow and freeze a pressure wave with a normal advective rate. | D1 and Cartesian CUDA hybrid | Nine range checks and [transport in two and three dimensions](CUDA_CARTESIAN_HYBRID.md#evolving-adiabatic-pressure). A nonzero product outside the admitted range now rejects before publication. |
| COULOMB-IO-002 `d505da1a` | Saved recoil | A viscosity-only restart could apply a fictitious first impulse. | `src/io/checkpoint.jl` | 2,166 suite checks plus 616 direct probes including active hyperresistivity. |
| HYB-IO-003 `d92e128e` | Hybrid checkpoint | A particle vector bound to solver storage could overwrite accepted particle positions during field restoration. | `src/io/checkpoint.jl` | 574 checks including raw and archive restore, changed counts, spectral arrays, gathered fields and recoil. The extra checks used about 18.5 kB per direction with three populations on 64 cells. |
| HYB-RECOIL-001 `9f93228e` | Ion drag | An unsuccessful layout change truncated the recoil used by the next kick. | `src/electrons/species_friction.jl`, `src/integrators/extrapolated_leapfrog.jl` | Eight rejection and continuation probes at both precisions and 25 regression checks. The original three-species case changed total momentum by 0.001464. The repaired continuation matched the uninterrupted run. |
| COULOMB-TE-002 `f1980eec` | Temperature | Rounding a subnormal reference temperature before rescaling reduced the field by 35.05%. | `src/models/hybrid_pic.jl`, `src/electrons/species_friction.jl` | RK4, CAM-CL and four ranks recovered the analytical values in Float32 and Float64. Eight ordinary workloads retained the same bits with zero warm allocations. |
| COULOMB-TE-001 `8e25dd1f` | Resistivity | An exceptional intermediate could lose a finite Coulomb coefficient. | `src/electrons/species_friction.jl` | Extreme temperatures, including finite results from the original factors. See [electron models](EVOLVING_ELECTRONS.md). |
| COULOMB-IO-001 `d4554a97`, `11023927` | Hybrid reuse | Viscosity work could retain a different model and an inactive resistivity could survive a restart. | `src/electrons/species_friction.jl`, `src/io/checkpoint.jl` | Nine model transitions, four ranks and 400 zero-coefficient probes including signed zero and the least subnormal. |
| HYB-COEFF-001 `20eedec4` | Algebraic Ohm | Reuse could bypass coefficient validation. | RK4 and CAM-CL | 1,128 checks and four workloads with unchanged state and allocation counts. |
| IMPLICIT-YEE-002 `e3484a7a` | Coupled Maxwell state | A large discarded seed or opening scale masked a bad endpoint. Finite velocity edits could survive until save. | `src/integrators/implicit_yee_em.jl`, `src/diagnostics/implicit_yee_em.jl` | 2,010 model, 208 edge, 36 replay and 16 JET checks. Charged orders 1.946–1.986. [Limits of stored history](IMPLICIT_YEE_EM.md). |
| IMPLICIT-HISTORY-001 `56f21dbc`, `6e7ffe31`, `bd0c8c5f` | Implicit PIC | Clocks, nonlinear work and current without mobile charge could disagree with a completed interval. | Implicit ES, EM and checkpoint validation | 2,658 history checks, 2,442 interval checks, and 2,015 EM checks with 398 and 366 more on MPI. |
| CLOCK-001 `7c9b51ad`, `8595883a`, `8afe400d` | Electromagnetic restart | Stored clocks could describe an unreachable sequence of field intervals. | Yee layers, closed domains, composites and adaptive Maxwell | Focused runs of 3,503, 4,335 and 616 checks. |
| CLOCK-002 `23abf6a0`, `324f070b`, `c80edf00` | Stochastic restart | Fixed or variable intervals could be inconsistent with the clock. A union split in JET exposed a missing mixed-precision predicate. | Collision checkpoints and `src/integrators/abstract_integrator.jl` | MPI and serial collision checks, 354 slab checks and a clean package JET report. The cap remains 86. |
| MPI-TEST-001 `dcba4b9a` | Manifest fault control | Rewriting a manifest could race a peer reading it. | MPI test driver | Barriers cover corruption and recovery while participating ranks run their original checks. |
| CUDA-DRAG-001 `1429063b` | Species recoil | Multiplication by a small share could erase a finite force before density or resistivity rescaled it. | `ext/cuda_hybrid/kernels.jl` | Both precisions reject the lost factor. The independent uniform case has field −3. Separate uniform beams test the sign of the physical impulse. |
| CUDA-REPLAY-001 `9fd2d8aa`, `e60f0315`, `05fbd9ea` | Device restart | A saved force, charge, clock or friction share could be inconsistent with its source. | CUDA ES and hybrid checkpoints | 88 ES checks across CUDA versions, plus 652 D1 and 2,367 Cartesian checks after adding hybrid charge and force replay. |
| CUDA-COLL-003 `dbd935ad`, `b44d3c30` | Collision and bath records | Histories exceeded species capacity or assigned work to an identity operation. | Device source and checkpoint checks | 951 collision checks and 763 CUDA bath checks. Physical Metal remains open. |
| TEST-PORT-001 `464f3ce5`, `b867096c`, `27b7bf53`, `dbabb5b3` | Portability | The MPFR exponent range, path spelling, native links and low-optimization allocations varied by host. | Test fixtures, coverage tooling and reconnection buffers | The MPFR fixtures follow the active range. Native Windows symlinks remain privilege-dependent. Linux exercised the original link tests. |
| PIC-BOX-001 `01ae98bd` | Loading and walls | Finite intervals and normalized weights could overflow during construction. Invalid writable storage could fail after mutation. | `src/particles/loading.jl` and `src/boundaries/` | 1,374 bounds-checked assertions and 7,972 exact rational periodic images. Both velocity loaders went from 1,152 to zero allocated bytes in the steady state. |
| CUDA-COLL-002 `bbd707cc` | Collision and bath work | An unchanged velocity of magnitude 2⁶⁰⁰ erased the energy change on another axis. | `ext/cuda_electrostatic/velocity_bath.jl` | Scale from changed magnitudes. All four [device controls](CUDA_COLLISION_STATISTICS.md) recovered nonzero work. Old histories with incorrect work can fail replay. |
| CUDA-COLL-001 `0ac06cbc` | Collision restart | Zero prior events could carry work, momentum or triplet counts. The last interval could mask a prior capacity violation. | `ext/device_es_cross_reuse.jl` and the CUDA and Metal ES checkpoint owners | Five reproducing corruptions. CUDA passed 704 assertions on both versions plus matching and cross-version restart. Physical Metal remains untested. |
| HYB-SEED-001 `9c095f90` | Reconnection | Sampling the continuum derivative left a magnetic divergence preserved by the discrete curl. | `src/verification/instability_sweep.jl` | The Fourier derivative reduced maximum initial divergence on the [64 × 128 sheet](../validation/32_magnetic_reconnection/README.md#discrete-curl-of-the-seed) from 9.23e−6 to 1.47e−15. All 171 nearby checks and six full growth checks passed. |
| PIC-GATHER-001 `f2521d75` | Tensor interpolation and scatter | Small PCS factors rounded to zero before multiplication by a large field and gather could overwrite its own input. | `src/coupling/gather.jl` and `ext/cuda_hybrid/kernels.jl` | 2,076 CPU and 801 physical CUDA assertions. The [corner case](CUDA_CARTESIAN_HYBRID.md#tensor-weights-close-to-underflow) recovered nonzero work and preserved the range checks. |
| PIC-SORT-001 `1f3d27dc` | Particle sorting | A short or aliased particle component could throw after partial permutation or silently shuffle velocities twice. | `src/particles/sorting.jl` | Validate lengths, aliases and writable, stable indices before any permutation. Bounds-checked sorting and adjacent suites passed 2,962 assertions. The 4,096-marker median sort took 264.3 μs against 256.5 μs with unchanged allocation. |
| PIC-LOAD-001 `1f3d27dc` | Tile balance | Integer sums overflowed in minimax partitioning. The load ratio could be zero or infinite for finite loads. | `src/particles/sorting.jl` | Widen the cap when needed, check returned counts and rescale before dividing extreme loads. The paired 5,000-count partition measured 52.90 μs and 40,967 bytes against 51.54 μs and 40,951 bytes. |
| CUDA-GATHER-001, CUDA-RK4-001 `eaf62533` | Cartesian hybrid | PCS tensor products lost range and RK4 partial cancellations could halt a wave. | `ext/cuda_hybrid` | See the numerical checks below. |
| CUDA-CI-001 `c76daf43` | Host checkpoint validation | The thermal schema lookup required a resident object. Both hosted CUDA jobs failed on the detached model used to validate files. | `ext/cuda_hybrid/types.jl` | Read the destination policy. The existing host suite plus four policy checks passed 2,478 assertions on 6.4.1. |
| CUDA-HALL-001 `af7c9b4c` | Open Hall absorption | The generic D1 particle validator rejected the typed Int32 side, mask and prefix work arrays before any absorbing trajectory could run. | `ext/cuda_axial_open_hall/types.jl` | Use the bound device-vector check under the fixed work types. Terminal absorption, emission, guide induction and restart now run on the physical device. |
| REF-NGP-001 `62330957` | Case 50 continuous reference | A stationary tracer at a half node used ties to even. A cut reached exactly at the final time retained the incoming density, changing the longitudinal field. | `validation/50_coupled_error_control/reference.jl` | Start on the upper node, then use the departing direction at contacts. All 69 bounds-checked assertions and six independent continuation checks passed. The two full NGP profiles passed seven of eight limits. The original 1.67016 order miss persists. |
| SHOCK-001 `39f6d2db` | F24 reflecting wall and injected flux | Particle exits or random draws could survive a failed 1D field update. An injected ID could duplicate a live one. Mismatched storage reached unchecked particle loops. | `reflecting_wall_shock*.jl` and `particle_reservoir.jl` | Stage 1D state and stock RNGs. Validate ownership, dimensions and ID span. Bounds-checked F24 suites passed 1,315 assertions and independent retries passed 216 on both precisions. Six 16,384-marker workloads kept their original state and RNG digests and warm allocation counts. One trial population and seven grid arrays persist in 1D. Explicit 2D/3D field steps still update in place. |
| SHOCK-IO-001 `39f6d2db` | F24 3D checkpoint | Invalid particle precision, lengths, values or aliases could overwrite a good file and pass restore. Signed zeros compared equal in the bitwise check. | `src/verification/shock_campaign.jl` | Validate both directions and atomically publish the original tuple format. Six direct legacy restart checks passed. No change to measured shock profile discrepancies. |
| PIC-IO-001 `47567c2a` | Scalar ES and EM restart | A particle position bound to the destination electric field or density was overwritten on restore. A shorter record could resize the field before failing. Nonfinite velocities passed through both writers. | `src/io/checkpoint.jl` | Check the particle, field, gather, Fourier and rollback storage before resizing. Validate finite physical values before publication. Julia 1.13.5 with bounds checking passed 413 checkpoint assertions including both file formats, four constructors, matching and changed lengths and reuse after rejection. |
| CUDA-ES-001 `7fa39421` | Relativistic electrostatics | Both particle shapes failed to compile in `_cesr_velocity`. The scalar inside a map and its output tuple shared a captured binding. | `ext/cuda_electrostatic/relativistic_kernels.jl` | Name the tuple separately to remove the boxed binding. The expanded device suite passed 196 assertions on each of CUDA.jl 6.4.1 and 6.6.0 with scalar indexing disabled. |
| CUDA-IR-001 `aa867f5c` | Resident hybrid deposition | All six trajectories failed compilation. Indexing density and momentum factor tuples by a runtime integer required `ijl_get_nth_field_checked` on the GPU. | `_ch_deposit!` in `ext/cuda_hybrid/kernels.jl` | Compute the four range checks by mapping over the heterogeneous tuple. Only the homogeneous results use dynamic indexing. On 6.4.1 the device suite then ran all six trajectories with 492 passes, 20 thermal comparison failures and zero errors. |
| CUDA-HEAT-001 `86fb3287` | Resident hybrid pressure | At eight nodes the conducting trajectory missed the unchanged CPU pressure and force checks, followed by velocity and density differences. | `ext/cuda_hybrid/thermal.jl` | The two methods used different stencils. Matching the spectral reference removed all 20 failures on CUDA.jl 6.4.1. CUDA.jl 6.6.0 passed 544 device checks including independent Nyquist decay for both heat operators and rejection of mixed schemas. |

### Cartesian CUDA range checks

- **CUDA-GATHER-001** — Three Float32 PCS tails multiplied to zero
  before a large field could rescale them. The independent witness at
  x = 2⁻¹⁶ on all axes gave zero particle work against grid work
  1.18518529. Accumulating the stored factors and field in Float64
  gives particle work 1.18518531. The final conversion rejects zero
  loss or subnormal outputs. All 787 primitive checks passed on both
  CUDA versions with scalar indexing off.
- **CUDA-RK4-001** — A Float32 ion wave stopped when two intermediate
  rates cancelled. The [certified retry](CUDA_CARTESIAN_HYBRID.md#coupled-ion-and-whistler-dispersion)
  kept the remaining terms. Both branches passed the original order
  and absolute phase limits.

## Closed defects

| Area | IDs and fix commits | Resolution |
| --- | --- | --- |
| Case 45 archives | VALID-045 `5451a2c8`, `a34fc618` | The reader accepted extra observations, numeric flags and impossible density or pressure. Assembly could clear the shared report before discovering a missing seed. Each setting now publishes separately after a round trip. Assembly checks the inputs first and defaults to its own directory. The [validation tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51934330444/job/160570317569) include malformed inputs and preservation of the previous report. |
| Hybrid energy total | ENERGY-004 kinetic `850fe46`, field `5df5c38`, CGL `63f2420`, inertia `ffdb522`, complete sum and certificate `d4ca0854`, hosted comparison `a1dc4db7` | Compose all reservoirs before rounding the total. [All 132 large-field profiles passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50434439698), including requested and charged byte parity for 48 inertia profiles. [All five matrices](EVOLVING_ELECTRONS.md#energy-budget-measurements) have passing results across two revisions. [All 614 profiles and 448 controls](../benchmark/measurements/energy_2026_12_27/README.md) passed again on `8afe400d`. |
| Julia 1.13 CI | CI-006, CI-008–017 `c713dc7f`, `fbe0a0b5`, `5e09c77e`, `41c995d3` | Fixed MPI configuration, fixed-source diagnostics, formatting, Yee capture, clock and restore dispatch. [Four remaining reports](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49069529047/job/150941340643) concerned multirate wall replay. Pairing thermal work with its velocity storage and dispatching on event type brought [JET](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49071554623/job/150947035480) to zero package reports and 77 total (limit 86). [All 28 jobs passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49071554623). |
| Time stepping and restart | TIME-001 `def6548` `66ae6f3`, TIME-002 `236d5d9`, TIME-003 `f437600`, CFL-001 `27b4c8d`, SUBCYCLE-001 `c5fef77`, RESTART-001 `1138317`, RESTART-002 `b200c76`, RESTART-003 `9856971`, RESTART-004 `5c47d75`, RESTART-005 `ecb8c86` | Correct half-step and kick intervals after `dt` changes. No clock overflow and no step-counter wrap. Timestep recommendations keep their range. General EMPIC has electron subcycling. CAM-CL, ES, EM, Hall-MHD and multispecies hybrid all have checkpoint and archive support. |
| Checkpoint and I/O | IO-001 `d1db13d`, IO-002 `236d5d9`, IO-003 `c7b1c6f`, IO-004 `b228b3f`, IO-005 `236d5d9`, IO-006 `9397d9b`, IO-007 `5af7a73`, IO-008 `ba7da29`, IO-009, IO-010 `876baf7`, IO-011 `fe519e9`, IO-012 `f3790118`, MPI-001 `230fd58`, MPI-002 `aba03a9` | `save_run` reads back its own output. Restore rejects changed model parameters, aliased or overlapping storage, detached configuration links and invalid clocks. Field reads are bounded and HDF5 handles strided views. A failed serial or MPI save leaves the previous checkpoint intact, and a validation failure on one rank restores no rank. Implicit Yee cavities with unequal cells can be saved; every attempt had [raised a method error](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50448149315). |
| Particle storage and moments | PERF-001 `58fa769`, MOM-001 `d2c3da7`, GROWTH-001 `16c9776`, GROWTH-002 `7c6e1e4`, MOMENT-001 `240f77c`, MOMENT-002 `4cd642c`, MOMENT-003 `6ad7276`, THR-007 `240f77c` | Vector gather evaluates the stencil once. Particle weights are no longer used as scratch. Append and migration reject non-resizable or aliased storage and publish nothing on failure. Per-species and combined charge and current moments keep their finite values. Threaded deposition rejects aliased outputs. |
| Multispecies hybrid | MSPEC-001 `b57d11e`, MSPEC-002 `67f01b7`, MSPEC-003 `ac88424` | Hybrid, CAM-CL and MPI steppers evolve ordered ion collections. Collection energy and momentum budgets handle empty populations. |
| ES/EM PIC fields | PIC-001 `43b6587`, PIC-002 `0f53361`, PIC-003 `8e7d5be`, PIC-004 `4f4fec4`, PIC-006 `b73abfe`, PIC-007 `7b50b51`, VALID-001 `e9c4fa7` | The continuity diagnostic reports changes in total charge. Maxwell curl, Poisson/Gauss projection and the legacy Nyquist and longitudinal current paths keep representable results. Validation case 20 meets its charge-residual tolerance. |
| Energy and closures | ENERGY-001 `bef9802`, ENERGY-002 `240f77c`, ENERGY-003 `2330379`, ENERGY-005 `5df5c38`, ENERGY-006 `6e7fb01`, ENERGY-007 `7104c61`, ENERGY-008 `daea194`, ENERGY-009 `dd539da`, ENERGY-010 `5c2796b`, CLOSURE-001 `0d8c8e8`, CLOSURE-002 `15662e1` | EM, relativistic, isothermal, polytropic, magnetic and shock-flux energies keep finite complete values. True overflow is reported rather than hidden. The energy documentation no longer equates the Ohmic quadratic form with total loss. Polytropic pressure is accurate, and the pressure path rejects union element types. |
| Hall-MHD | HALL-001 `f1f946e`, HALL-002 `d950dde`, HALL-003 `f96502c`, PERF-002 `870b544` | The final projection and Ohm evaluation no longer throw. Density exactly at the floor is accepted, and infinite electric fields are rejected. Forward transforms are reused across gradient axes. |
| Guiding centre | GYRO-001 `2eeecd6`, GYRO-002 `e9991e9`, GYRO-003 `109fe7a`, GYRO-004 `3dd9f24`, GYRO-005 `de6151d`, PERF-003 `bc7e209` | Drift, parallel velocity, position, public drift helpers and ring averages keep finite results. Ordinary ring points avoid repeated expansion work. |
| AMR | AMR-001 `d23dec5`, AMR-002 `06b637a`, AMR-003 `c083043`, AMR-004 `ffb23ae`, AMR-005 `e5b082a` | Affine profiles stay exact, and cell centres, reconstructed children, restriction and output conversion keep their precision. |
| Radiation and relativity | RR-001 `fdca823`, RR-002 `6d9b0b74`, RR-003 `6d9b0b74`, REL-001 `43881de` | Radiation inputs are validated after conversion. For `Float16`, `Float32` and `Float64` particles, drag scales the velocity by a factor in [0, 1], so it stays finite and never heats. Concurrent `BigFloat` use is tracked under NUM-001. Superluminal stored components are rejected. |
| Other models and MPI | KDV-002 `c5d7e94`, RAY-001 `6a6b316`, COLL-001 `b251cb7`, PERF-004 `0f5b205`, PERF-005 `afc324f`, PERF-006 `b3e2eb6` | The KdV filter removes excluded-input and cutoff aliases. Ray-tracing magnetic derivatives are stable. Ionization stays accurate at floating-point boundaries. FFT plans, dyadic digit extraction and rank classification avoid repeated allocation. |
| Whistler allocation | CI-007, [31ee848d](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/48983836361/job/150662626393) | Group 1 passed the whistler packet checks with the original allocation limit. |
| CI, tests and packaging | PKG-001 `4b5611d`, CI-001 `68b854d`, CI-002, CI-003 `240f77c`, CI-004 `240f77c`, CI-005 `4c03c87`, FORMAT-001 `cf53bc4`, JET-001 `c76e39c`, JET-002 `6341c4b`, TEST-001 `44f749f`, TEST-002 `15662e1`, TEST-003 `15662e1` | Aqua import errors fail the job. Active automatic runs finish while the latest revision waits. The 8-rank job fits its time limit, and the MPI publication fixture no longer races. Test fixtures are fully initialized, and the prior JET baseline passed. |

## Verification commands

- Hosted CI: `gh workflow run HybridPlasmaPIC-CI.yml --ref <branch>`. It runs
  the package suite on the latest stable Julia 1.x release, with the tests in
  `test/mpi` on 4 ranks. See [CI](CI.md).
- Kernel timing and allocation: `julia --project=. benchmark/benchmarks.jl`.
- Validation: `julia --project=validation validation/run_validation.jl --quick`.
- Before committing: `git diff --check`, and format with JuliaFormatter
  using `.JuliaFormatter.toml`.
