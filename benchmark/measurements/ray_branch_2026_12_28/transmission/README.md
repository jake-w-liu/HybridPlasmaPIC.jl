# Raycon transmission and RF histories

The serial P38 / M063 checks used Julia 1.13.5, one Julia and BLAS
thread, startup disabled, -O1 and bounds checks. The comparison is
6544587f against the Raycon, annulus and RF changes in this revision.
The original audit used an isolated b7234019 tree with the preceding
Raycon changes overlaid. A second run used a clean archive of 6544587f
with these changes. Files starting with trans are from the second run.
The scripts assume the checkout as the working directory and a Julia
project that resolves that copy of HybridPlasmaPIC. Run writers only in
scratch copies. The Python checks use the standard library.

## A second intersection on the incoming side

[The original sweep](baseline.txt) of 180 C-Mod launches produced 14
transmissions. In four of them the solution was on the incident side.
Measure distance along the segment from the incoming point at 0 through
the saddle at 1. At s = 0.67, kphi = 1 and angle 2 or 4.3 radians,
both tensor models gave a root near −1e−6. At angle 2 the 2×2 solve
assigned 87.92% of the power to this ray. A small eigenvalue residual
alone cannot identify the branch.

Run `python rootproof.py` here. It uses the logged incoming and saddle
coordinates to evaluate the determinant in an independent transverse
basis, clears the cyclotron denominators and converts its numerator
to Bernstein form. The [degree 44 and 62 polynomials](rootproof.txt)
change sign within 1e−10 of each reported factor. All coefficients
are strictly positive on [1, 12], excluding even a multiple zero on
that segment. This certificate applies to those four lines and the
specified interval only.

New conversions require a root beyond the saddle. Run [probes.jl](probes.jl)
and [roots.jl](roots.jl) in separate processes. The [repeat](trans128probes.txt)
gave ten transmissions and rejected negative temperatures, incomplete
geometry under an absorbed parent, malformed amplitude flags and switch
counts, and decreasing absorption outside the chosen receiver. At the
exact cyclotron frequency a zero-density species had produced NaNs in
two Stix elements. The [recheck](trans126roots.txt) matches the reduced
plasma at that frequency. Some tighter amplitude traces still report
caustic failure. Those traces are ineligible for heating.

## Numerical controls

* The [13-file test selection](trans126reg.txt) passed 7,077 assertions.
  Its depth-one records give the file arguments for test/runtests.jl.
  [The harmonic controls and Case 33](trans126combined.txt) passed
  102 and 29 checks. The independent audit compared the seven Case 33
  CSVs byte for byte and the eight conversion amplitudes against
  decimal arithmetic. To repeat [casecheck.py](casecheck.py), run
  the Case 33 runner into case33-baseline and case33-patched in the
  same scratch directory. [All eight](casecheck.txt) factors exceed 1.81.
* [science.jl](science.jl) passed [2,075 checks](trans127science.txt).
  The independent SI calculation differed by 7.13e−11 in the electron
  share. Reversing the circular projection, dropping the Landau term
  and changing the intensity convention missed by 0.157, 0.138 and
  0.235. The initial harness used two script-relative include paths
  and failed to load the noise and mixed-ion studies. The recorded
  repeat ran both from the checkout. The fitted mesh and loading orders
  were 1.843 and 2.000. Mixed-ion velocity orders were 1.004 and 0.785.
  These controls cover the declared model. The polarization convention,
  experimental absorption and general wall convergence remain separate
  scientific questions.

## Restart and exposure

Run priorwriter.jl with argument stable or frozen in separate fresh
processes with b7234019 and 6544587f available as stable-src and
frozen-src. Keep the resulting stable-state and frozen-state directories
and run priorreader.jl with argument read on the corrected source.
The [72 comparisons](trans126prior.txt) recovered each exact prior map
and continued raw and archive histories with the current rule. The
[48-case scan](trans128migration.txt) with migration.jl distinguished
four maps from both the earlier and current rules. A refusal of an
incomplete old trace has no checkpoint to migrate. The distinguishing
launches exercise tiny outside powers with no in-mesh heating.

For positive heating, writer.jl takes frozenHistory or patchedHistory
as its output directory. Run reader.jl with both directories on the
new version, then rawledger.jl in their parent. The [fresh reader](continuation.txt)
continued both species from 96 to 128 steps. Run `python ledgerproof.py`
here to reconcile the saved exact work.tsv entries with both writer
logs. With both history directories present this also checks file
sizes and compares bytes as in [the original run](ledgerproof.txt).
Raw records agreed. The archive containers can differ while decoded
values agree. These runs disable conversions.

At four steps of 1/1024 the last step fixes the opening within half
a final spacing of 3/1024. Earlier additions have at most half the
final spacing. An exact exposure 1.5 spacings above the closing time
was impossible but accepted. [clockprobe.jl](clockprobe.jl) now
[rejects both edited checkpoints](trans128clockprobe.txt).
[clockstress.jl](trans126clock.txt) exercised 20,000 valid histories
in each precision. Run `python clockproof.py` here for the
[reduced binary clocks](clockproof.txt) through ten steps. The new
bound cannot uniquely recover arbitrary omitted earlier timesteps.

P38 remains open for broader conversions, geometries, receivers and
resource qualification.
