# Reaction probabilities and scattering at small scales

## Two independent range failures

1. With inventory 11/8 or 13/8 and an area of one subnormal unit in
   a unit box, a large speed and interval give physical probabilities
   0.49716842 or 0.55625269. Rounding density times area before
   completing the optical depth gives 0.39346934 or 0.63212056.
   On `a4a4c8cb`, [16 of 24 seeded decisions](rate-before.txt)
   differed from the independent reference. The draw was selected
   between the two probabilities in each case. Constant tables and
   zero-temperature Maxwellians served as controls.
2. At a scattering radius near 9/16 of a subnormal unit,
   [403 of 512 velocities](scatter-before.txt) disagreed with the
   high-precision reference in each precision and mass combination.
   In 137 the three components should all round to zero. Seed 5
   gave an additional ionization in every variant.

For a single cold target and recoiling elastic inventory the new
sampler keeps the inexact subnormal product through the depth
calculation. The existing rejection of rates outside the representable
positive range still applies. Scaling the relative velocity and mass
fraction together recovers the impulse before the addition and final
rounding. The [physics rerun](s116physics.txt) matched all 24 decisions
and all 2,048 velocities. It includes 1,026 extreme mass and drift
checks, 158 thermal and finite-mass impact checks and 98 checks of
the sampled recombination law.

For the two-pair recombination experiment take q = exp(−h) and
D = exp(−1/2) − exp(−2). The continuous one-pair probability is 4D/3.
The first hypothesis of a linear bias in both representations failed.
The equal-weight discrete probability differs from the continuous one
by −D(1−q)²/[3(1+q+q²)]. For a double-weight electron the bias is
D(1−q)(3+2q+q²)/[3q(1+q+q²)]. [The check](recombine.jl) evaluates
the transition recurrence, both identities and sampling in 8,192
cells for each of four resolutions. The cancellation of the linear
term applies to this equal-weight control.

## Continuation and compatibility

The [earlier process](s110base.txt) used `a4a4c8cb`. Both raw and
archive records reproduce the earlier zero-event decision when loaded.
The [new reader](s116reader.txt) passed 40 checks including zero
duration, an immediate rewrite, continuation and a second rewrite.
Four ordinary cases kept their earlier next states. The alternate
source policies cover a scalar impact batch in schema 15 and a
single cold birth in schemas 1 and 2 whenever the rate was kept
exact. Earlier readers cannot interpret those policies.

## Independent cold gas controls

The original subnormal change broke a different historical case.
For inventory 3/4 in a unit box and cross section one minimum
subnormal, the old rate rounds up to one such unit. With relative
speed 5/8 over one unit of time that rate gives a positive optical
depth. A zero random draw triggers a birth. The new rate gives
15/32 units, which rounds to zero. Checking the old birth against
the new law rejected [eight good files](cold/history-before.txt).
Choosing the law using the saved policy [restored all eight](cold/history-after.txt)
and continued exactly. These are stationary and moving cold baths
in both precisions, raw and archived, written at `e8053169`.
Untagged files use the historical rounded law. An untagged file
from the unpublished intermediate experiment might be ambiguous.

With equal masses, collision along a coordinate axis can exactly
exchange two velocities. Rounding the centre and radius separately
[erased a unit speed](cold/probe-before.txt) when the other velocity
was much larger. This also suppressed ionization. For polar and
equatorial eighth-turn directions the new path rounds the complete
component using an exact squared radial contribution. The [retest](cold/probe-after.txt)
recovered both births. [Further trials](cold/stress.txt) passed
124 beam and rollback assertions, 162 independent 256-bit velocity
comparisons and 32 exact single-primary restart checks.

A unit-speed electron incident on stationary particles of twice
its mass must stay on the sphere of radius 2/3 about a centre at
1/3. Its final speed cannot be zero. The reader previously accepted
eight such exchanges, covering fixed and recoiling baths and one
and eight markers. The new moment test rejects them. For equal
masses a stop is possible but requires a positive probability.
All [four zero-probability stops](cold/rate-before.txt) in an
initially cold recoiling bath [now fail](cold/rate-after.txt).
The older bath record has no sampler tag. For subnormal rates the
validator admits a positive probability under either represented law.

The [paired timing](cold/timing.txt) compares the symmetric direction
fix with the intermediate implementation on 65,536 ordinary markers
in 51 repetitions. Velocities and subsequent RNG states agreed
exactly. Both hot loops measured zero allocation. Median time ratios
were 1.024 for Float32 and 1.080 for Float64 on a shared machine.
Exact arithmetic on rare symmetric draws incurs allocation. These
measurements do not establish a speedup.

## Reproduction and Case 49

The initial changes over `e8053169` and the combined run over
`5a802ff0` used Julia 1.13.5, one thread
each for Julia, BLAS and FFTW. With `--startup-file=no --check-bounds=yes
-O1`, run `comparison.jl write DIR` with the earlier project and
`legacy.jl read DIR` with the new one. Run the same Julia options with
`test/runtests.jl particles/collisions particles/ionization_bounds
integrators/ionizing_electrostatic integrators/ionizing_es` for the
[initial 5,418](s110v.txt) and [combined 5,636](s116v.txt) checks.
For the cold controls copy the scripts in `cold` into a writable
scratch directory. Run them from the corresponding checkout. Run
`history.jl write` on `e8053169` and `history.jl read strict`,
`probe.jl strict`, `rate.jl strict` and `stress.jl strict` with the
fix. Use the same scratch location for the two history processes.

Run `science.jl DIR` with bounds checks and the default optimization
level in a new scratch directory. All 64 unchanged Case 49 thresholds
passed. The [candidate](rc110case.tsv) is byte-identical in CSV form
to [the parent](rc110case0.tsv) under the same options. Running
`case.jl DIR` with default bounds handling reproduced
[the previous CSV](../dense_reaction_2026_12_28/README.md)
with SHA-256 `86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`.
Between bounds modes 17 rows differ, with maximum absolute difference
1.12e−15 in the measured value. The two versions agree within each
mode. The [forced](s110bound0.txt) and [default](s110normal.txt)
logs record the file hashes. The [combined forced](s116physics.txt) and
[default](s116normal.txt) runs reproduced each hash. The tables here
replace CSV commas with tabs.

The [hosted Case 49 job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52229093214/job/161518695517)
passed all 64 earlier metrics at `f6d04293`. The new local run is
separate. The [independent repeat](cold/case49.txt) on the final
reaction code [matched all rows](cold/case49-compare.txt) after
normalizing line endings. [Independent references](cold/case49-cross.txt)
covered every row and all sixteen Bernoulli deviations. [Angular
quadrature](cold/compound.py) recovered the [primary probabilities](cold/compound-fresh.txt)
within 2.23e−16. The [charged injection experiment](cold/science.txt)
also passed its 18 mixed-threshold and 170 paired injection checks.
The range studies concern the serial CPU model only.

[Case 49 on `b7234019`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52240751997/job/161556881102)
also passed all 64 checks. The [recorded values](cold/host49.tsv)
restore to CSV with SHA-256
`38d63ed5615c0959d01b067845e3b03c2ea81455c5e8c8533788c6543edf4736`
on replacing tabs with commas and using LF. The two hosted CSVs
from artifacts 18024162372 and 18028962826 match exactly.
Against [the workstation](rc110case.tsv), 16 rows differ in their
numbers. The maximum absolute differences were 6.67 × 10⁻¹⁶ in
measurements, 3.34 × 10⁻¹⁶ in expectations and 2.06 × 10⁻¹³ in
reported error. The tolerances and decisions agree throughout.

The [repeat at 04d6362c](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52247320756/job/161580982964)
passed 64/64 on Julia 1.13.5. Artifact 18032470910 contained
[these rows](cold/host49-04d6362c.tsv). Restoring commas and LF gives
SHA-256 `86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`.
The validation summary and case CSV agreed on all numerical values,
including numbers displayed with different decimal formatting.
Compared with b7234019, eleven rows changed numerically. The maximum
absolute differences in measured, expected and error values were
1.11 × 10⁻¹⁵, 2.78 × 10⁻¹⁷ and 6.19 × 10⁻¹⁴. Seventeen rows
differed from the workstation. All three records agreed on every
metric name, error convention, tolerance and decision.
