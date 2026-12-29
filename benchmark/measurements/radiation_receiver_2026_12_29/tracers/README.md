# Radiation from persistent populations with zero weight

A scheduled tracer can receive a kick without delivering radiation.
A persistent event calendar binds weights between initializations.
A population can supply work only when the coefficient is active and
at least one marker carries positive weight. The last possible refill
of a cooling receiver must satisfy the same test.

The [independent trial](tracers.jl) uses two mobile relativistic
populations with periods 1 and 1/4, plus a stationary background.
One edit raises the latest and cumulative emitted energy by one even
though every emitter has zero weight. A second edit does this on a
quarter-step where the only population receiving a kick carries no
weight. A third reduces both saved cooling totals consistently. This
raises the apparent heat from 1/4 to 1/2 of capacity.

The [previous reader](r556before.txt) admitted all twelve edits across
fixed and variable clocks, raw checkpoints and archives. The
[revised reader](r556after.txt) refused all twelve before publication.
Both readers accepted all twelve unchanged files. Where there is one
active emitter, the destination initially assigns the weight to the
opposite population. The test checks the saved weights and compares
the complete state after another step with a fresh uninterrupted
calculation. It repeats this after every rejected edit and subsequent
valid reload.

This check applies to persistent calendars, including receiver schemas
9 and 11 and the corresponding uncooled schemas 3 and 5. Schedules
permitting earlier changes to weights cannot use the closing weights
to establish the same fact about every earlier kick.

## Reproduction

Run Julia 1.13.5 with the active package in a separate test project
including MPI, FFTW and the test dependencies. Use a single Julia,
BLAS and FFTW thread. Run the driver by absolute path from the package
root. Use the radiation sources at `c4ccdbaa` and `before` for the old
reader, then this revision and `fixed`. Unrelated solvers differed
between the two isolated trees.

```text
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=1600M DRIVER MODE
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=1650M test/runtests.jl particles/radiation_reaction models/radiating_empic models/empic_schedule_planning models/empic_ngp_persistent models/empic_restart models/coupled_empic
python -B verify.py
```

An [initial selector](r556tests.txt) referred to a nonexistent calendar
file. The [corrected selection](r556registered.txt) passed 5,483 assertions.
The [reduction](verify.py) checks the full witness matrix against the
[retained counts](summary.txt). These short histories do not resolve
long-term growth of the exact cooled momentum ledger.
