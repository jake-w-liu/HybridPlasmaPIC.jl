# Refill limits and coupled radiation history

The opening ledger could count cooling after the last possible kick
toward a refill. A run with capacity C and kicks at zero and 3/8
can absorb at most 7C/4 by time one when cooling at 3C per unit time.
The earlier reader accepted 2C. A second issue let the ledger count
work from an empty population. A third allowed variable cooling
durations whose two exact partial sums require more represented
steps than the clock records. The [first test run](initial.txt)
failed five assertions.

The receiver now checks the maximum refill through the last eligible
kick interval. A binary sum with separated groups of significant bits
can require several floating-point durations. Restore checks the
minimum counts on both sides of a single deposit. The tests include
a split at 1/8 + 2⁻¹⁰⁰ of a total duration 3/4. Neither part fits in
one Float64 interval. Three steps cannot represent both sums.

The [intermediate wrapper](r514before.txt) still allowed a forged
inner full-time history with simultaneous edits to prior radiation
and the particle energy defect. The coupled solver now checks that
a nonzero balance has an emitter with positive marker weight. The
registered tests include empty and zero-weight populations and
preservation of a live destination on failure.

## Verification

- [Julia 1.13.5](r514suite.txt) and [1.13.6](r520suite.txt) passed
  18,223 checks each. They cover coupled and radiating EMPIC,
  radiation reaction, particle kinematics and the antenna models.
- [Independent tests](check.jl) retained [86,400 admissible duration
  sums and 163,800 short receiver histories](r514check.txt). Both
  raw and archive restores refused coordinated edits and loaded
  the genuine records. The [previous controls](../verifyrad.jl)
  also [ran again](r514verify.txt).
- The [earlier](r511before.txt) and [revised receiver](r511after.txt)
  matched the sealed and cooled states, diagnostics and next step at
  512 steps. The comparison used the carried scheme before the separate
  coupled guard. Cooling still increased retained history from 4,616
  bytes at 16 steps to 127,632 at 512. The sealed history remained
  992 bytes. Long-duration memory qualification stays open.

Use the [previous reproduction procedure](../README.md) with receiver
sources before and after this change, running check.jl on the revised
version. The registered selectors are `models/radiating_empic
models/coupled_empic particles/radiation_reaction particles/kinematics_range
fields/antenna models/antenna_hybrid`. The logs normalize local paths.
