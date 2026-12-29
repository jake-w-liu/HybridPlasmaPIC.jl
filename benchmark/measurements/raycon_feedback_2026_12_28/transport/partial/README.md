# Conversion with a deposition-only transmitted ray

[The split test](partial.jl) uses a normalized C-Mod launch with a
single conversion. The incident tube power is 0.99254059. The split
coefficient requires 0.43733873 at the parent restart. Set just
that sample to 2.97762178. Each leg by itself still has nonincreasing
power. The integrated deposition in this test is unchanged.

When the transmitted child omitted its optional log powers, the
electron, ion and shared ion preparations all accepted this
inconsistent parent at `b9aacc41`. The [first run](partial-red.txt)
passed 14 of 17 assertions. Each preparation rejected the same parent
with the child's powers present. The [repaired run](partial-green.txt)
passed all 17. It checks the parent when available, and both legs
when possible. The fully prescribed deposition control without
any log powers still works.

## Reproduction and checks

Use Julia 1.13.5 at the checkout root with the CPU test environment,
one Julia and one BLAS thread, startup disabled and optimization level
one. Run `partial.jl` and [science.jl](science.jl) as separate processes.
The split reproducer used a 1,500 MB heap hint. File paths in the
logs are abbreviated. Source line numbers are from before formatting.

The verification tree used `0572a5b8` plus the parent check and test.
The [four test groups](r357core.txt) passed 1,037 checks with bounds
checking. Run `test/runtests.jl electrons/annulus_rf_heating
models/toroidal_annulus_ion_rf raycon/annulus_feedback raycon/annulus_heating`.
The [fresh reader](r357cross.txt) passed 120 checks using the
[larger receiver driver](../../scale.jl) in read mode.

The [scientific checks](r357science.txt) passed 1,620 assertions.
An independent SI calculation differed from the measured electron
share by 7.14 × 10⁻¹¹ or less. Reversing a polarization sign, dropping
the Landau contribution and halving the rate changed the result by
0.157, 0.138 and 0.235. Live time orders for pressure, electron
absorption, ion dose and ion velocity were 1.000, 1.000, 0.930 and
0.997. The mesh and quiet loading orders were 1.843 and 2.000.
Random radial sampling gave orders 0.482 for density and 0.477 for
power. These checks use the existing cold model and damping law.

## Simultaneous electron and ion reception

The independent [SI integrator](reference.jl) treats He4, electrons
and deuterium in that order at 60.5 MHz. The ion markers use the
opposite population order. The two ion poles coincide and their
thermal widths differ. [Four refinements](ref.txt) for each cold
tensor give the integrated shares. The [writer](dual.jl) compares
these with a standalone ray and its first live trace. The largest
absorption errors were 9.53 × 10⁻¹¹ and 9.11 × 10⁻¹¹, respectively.
There were two inner-wall crossings. The maximum error in assigned
power was 0.004243 of launch using segment midpoints and less than
0.00000116 using resolved chords.

The [first run](dual.txt) passed 353 checks and failed its assumption
that every warm ion reservoir would store positive kinetic work
immediately. For that original control, replace the call to
`validate_group` in `endpoint` with `@test work.ideal > 0 && work.stored > 0`.
The [independent reconstruction](groups.jl) instead computes all
site memberships and velocity updates at 256 bits, rounds to
particle precision and checks the exact work and pending grid. On
the first small Float32 pulse all 18 D sites retained 1.32305 × 10⁻⁷
in total. Three He sites released energy. They stored 7.08% more
than the ideal released dose, a signed residual in the ledger.
The [revised writer](dual2.txt) passed 366 checks before its
separate time study. The [focused package run](tests.txt) also
passed. [Fresh-process restore and pressure consistency](common/README.md)
cover both binary formats.

## Joint time refinement

The [predeclared study](joint_plan.md) ran [2, 4, 8 and 16 steps](joint.jl)
over the same interval. The observed ion dose rates were 0.949.
Electron absorption and pressure gave 0.921. The full He and D
velocity rates of 1.855 and 2.001 missed the required 0.7–1.3
band. The original result stays at 38/40. The
[matched controls](followup.jl) added 32 steps and ran the same
initial states without one or both sources. The
[95 checks](followup.txt) isolate the ion response by subtracting
the electron-only solution. Both species gave rates near 0.949
and late rates near 0.981. For D the first full velocity difference
was 1.398 × 10⁻⁸ against an isolated response of 4.534 × 10⁻¹¹.
The larger electron-driven response determines the measured rate
of the total. This decomposition leaves both original misses visible.

In the [ramp study](ramp/README.md), integrating the electron
exposure up to the RK midpoints gave velocity orders of 0.949
and 0.936. All 40 time checks passed on that revision.

## Reproduction

Run in the package root at `d2e475b4`, using this directory's
drivers from a separate checkout. Use Julia 1.13.5, one Julia
and one BLAS thread, `--startup-file=no --threads=1,0 -O1
--check-bounds=yes` and an environment pointing to the package
under test. Set `RAYCON_STUDY` to a new writable directory. In
fresh processes run `reference.jl`, `dual.jl write` (exit 1 for
the two rate misses after writing), `dual.jl read` and
`followup.jl follow`. Preserve the writer directory for the
pressure tests below.
