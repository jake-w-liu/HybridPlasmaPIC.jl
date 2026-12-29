# Cold inventory and the accumulated displacement

A cyclic rotation can preserve the mass, histogram, extrema and total
variation of a cold row while disagreeing with its clock.
[probe.jl](probe.jl) rotates just one line in a four-by-two box and
replays the last shift. The unmodified next step has no births and
keeps ID 3. On the earlier reader, both file formats produced a pair
and advanced to ID 5 for both precisions and both cold transport models.
The corrected reader rejected all eight edits, preserved each destination
and reproduced the valid next step.

## Transport bound

Write X for one region of the initial masses and Y for the exact
unrounded result. Periodic overlap transport is a weighted average
of integer translations. Let K be the sum of those random translations
and S the cyclic shift. Then Y = E[Sᴷ X]. The reduction
B = ‖X‖² − ‖Y‖² equals E[‖Sᴷ X − Y‖²]. A fractional sweep with
fraction f dissipates f(1 − f) times the squared adjacent differences
in that direction. Later sweeps cannot increase those differences.

Take an integer shift m within two thirds of the mean displacement
on each moving axis. Integer support gives E[(Kᵢ − mᵢ)²] ≤ 3 Var(Kᵢ).
Writing a for the number of moving axes, telescoping and Cauchy's inequality bound the
mean squared distance of Sᵐ⁻ᴷ Y from Y by 3a B. The triangle inequality
in mean square then gives ‖Sᵐ X − Y‖² ≤ (1 + √(3a))² B ≤ 4(1 + a) B.

The check includes rounding allowances on both sides. Mass totals,
jumps and squares use exact integer multiples of a shared binary unit.
Cold stock carries exact elapsed time. Moment transport also allows
the accumulated predecessor gaps of the native clock. When no nearest
shift can be certified the squared norm still cannot grow beyond the
rounding bound. These are necessary conditions on missing history.

## Reproducing the edit

Use Julia 1.13.5 and a test environment pointing at the checkout.
Set STUDY to the absolute path of this directory and WORK to a fresh
directory. From the original checkout at `7779262b` run

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project="$TEST_ENV" "$STUDY/probe.jl" "$WORK" original
```

Repeat with the corrected checkout and `fixed` in place of `original`.
The second invocation reads the earlier altered files. The first combined
timing attempt also required creation of its benchmark directories.
