# A live RF ramp with an ion striking the inner wall

A 60 MHz electron launch heated a 3 × 5 × 3 annulus containing 30
cold markers and a moving ion of weight 1/4096. The extra ion started
on the outboard midplane with radial velocity −1/8. Its distance from
the inner wall gave a ballistic contact at two thirds of the pulse.
The inner wall returned half of the incoming normal speed. Every run
had one contact within 0.0001 of the predicted fraction of the pulse.
The source sampled the opening plasma again on every interval.

The launch power was 256 times a gain increasing linearly from 0 to 1
over H = 1/8192. The energy cap was 1/64, the exact integral of this
pulse. The [Julia driver](contact.jl) compares the heated result with
an otherwise identical run at zero gain. Fields, pressure and particles
evolve in both runs. The map uses midpoint assignment and ray tolerance
10⁻⁹. Mode conversion was disabled for this test.

## Predicting the change in normal velocity

Write x = t/H, c = 2/3 and e = 1/2. Let A be −(γ−1) times the
derivative of the opening power density along increasing minor radius divided by
the local electron number density. The derivative uses the inner
node and its first neighbor at zero poloidal and toroidal angle.
The velocity scale A H² was 1.36254 × 10⁻⁹. This scale uses the
first measured power map. The test checks how the solver applies
that map to the plasma.

At leading order over the short pulse, the accumulated heating
contributes x²/2 to the normalized acceleration. Its integral
before the strike is c³/6. Restitution changes the contribution
of this earlier interval by a factor of −e. The final change in
normal velocity divided by A H² therefore approaches

    [1 − (1 + e)c³] / 6 = 5/54

in this short-time approximation. Higher-order plasma response
and changes to the opening map are outside that estimate.

With N equal steps, each half kick uses the same mean gain as the
other half of that step. The pressure contribution follows the
linear interpolant of x²/2. The drift applies the wall law between
the two kicks. Put z = (floor(Nc) + 1/2)/N. The integrated contribution
before the drift is a = z³/6 + z/(12N²) and the full contribution
is b = 1/6 + 1/(12N²). The prediction for the final velocity is
b − (1 + e)a. The normalized change in wall impulse is (1 + e)a. The
normalized change in the ion heat from the wall is (1 − e²)a.
The impulse scale includes the ion weight and the heat scale also
includes the incident speed. The [independent reduction](contact_check.py)
integrates the two half intervals as separate trapezoids using exact
rational arithmetic.

| Steps | Predicted at this step size | Measured | Measured minus 5/54 | Relative error versus 5/54 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.10595703 | 0.10595716 | +0.01336457 | 14.434% |
| 8 | 0.08538818 | 0.08538832 | −0.00720427 | 7.781% |
| 16 | 0.09601593 | 0.09601603 | +0.00342344 | 3.697% |

The split between the two kicks alternates between earlier and later
than the ballistic strike. The shift in normalized time has magnitude
1/(6N). This accounts for the alternating sign and leading first-order
error. The slope from the 4- and 16-step absolute errors was 0.98245,
against 0.98246 predicted. All three errors decreased in magnitude.

The original 0.001 limit compares each observation with the prediction
at its own step size. The largest absolute difference over incoming
and final velocities, impulse, heat and the sum of final velocity and
impulse was 2.89 × 10⁻⁷ or less. Omitting the reflection, reversing its
sign or using an elastic wall missed the normalized velocity by more
than 0.01 in every run. The 16-step result was still 3.697% above the
leading continuous value. These results cover one deterministic
Float64 trajectory on a fixed grid. Other contact phases, thermal
re-emission, several simultaneous hits and ion heating at a wall
require separate tests.

## Ledgers, rollback and continuation

Every step checked the launch balance, the plasma and wall energies,
represented charge and the signed impulse. The 16-step run deposited
0.634453 of the finite electron launch in the annulus. A separate
zero-contact budget forced rejection of the step containing the hit.
The saved state stayed unchanged and a shorter retry advanced.

The [writer](r811write.txt) passed 765 assertions. It saved the four-step
run after steps two and three, immediately before and after the interval
containing the strike. A [fresh reader](r811read.txt) passed 92 assertions,
restoring both the raw files and the archives. All four continuations
matched the complete uninterrupted checkpoint at step four.

## Reproduction

Use Julia 1.13.6 with one Julia compute thread and one BLAS thread,
and start in the package root. The annular and Raycon sources match
bb3ce1d8. Four unrelated implicit solver files differed in the test
checkout. Set D to the absolute study directory and OUT to a new path.
Run the writer and reader in separate processes.

```sh
julia --startup-file=no --threads=1,0 --project=. -O1 --check-bounds=yes "$D/contact.jl" write "$OUT"
julia --startup-file=no --threads=1,0 --project=. -O1 --check-bounds=yes "$D/contact.jl" read "$OUT"
python -B "$D/contact_check.py" "$D/r811write.txt" "$D/r811read.txt"
```

The [first reduction](contact_check.txt) checks that both processes
ran the same driver. The [repeat writer](r818write.txt) and [fresh
reader](r818read.txt) used the formatted script in this directory on
`675a877f` with the two-receiver admission change in `86baf2a2`.
The [repeat reduction](verified.txt) matched every reported observation.
For that pair, pass the LF version of `contact.jl` as the last argument
to the Python script to verify its recorded SHA-256.
