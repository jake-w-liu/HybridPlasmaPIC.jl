# Qualification scope

These checks apply to the two modified files listed in [the source
digests](sources.tsv) relative to 023ce48c. They exercise the serial
periodic ionizing electrostatic source and its checkpoint readers,
with prescribed paired electromagnetic injection as a neighboring
model. Use the package's [P36 acceptance
criteria](../../../docs/OPENCODE_IMPLEMENTATION_HANDOFF.md#p36).
M061 also depends on P37. M062 also depends on P37 and P38.

| Gate | Evidence and scope |
| --- | --- |
| G1 | [The interpolation bound](../reaction_drift_2026_12_29/README.md#why-the-sign-matters) follows from the integer translations underlying periodic overlap. The comparison uses exact units for the represented mass and allows known clock and stock rounding. Its application requires a common cold drift without earlier withdrawals or supply. |
| G2 | Both prescribed cell stock and coherent cold moments pass their earlier transport opening to the same validator. The raw and archive dispatchers check this before restoring or publishing. Checkpoint fields, public constructors, source stepping and diagnostics are unchanged. |
| G3 | The [wrong-direction files](../reaction_drift_2026_12_29/drift-parent.txt) changed real birth and identifier decisions. The [independent displacement calculation](../reaction_drift_2026_12_29/oracle.py) also challenges omitted transport, truncation and instantaneous mixing. |
| G4 | The independent displacement bounds, full Case 49, nonlinear charged tests and separate time, mesh and noise studies apply to their documented configurations. The prescribed electromagnetic source has no impact rate or moving target dynamics. |
| G5 | Both Julia builds check unchanged destinations on refusal, preservation of existing files on refused writes and subsequent valid recovery. Neighbor tests cover invalid inputs and source exhaustion. These runs do not inject transport failures. |
| G6 | The [earlier](candidate.txt) and [fresh](fresh.txt) raw and wrapped histories match. An [incompatible RNG](compatibility.txt) refuses both formats before mutation. No change of rank or device was exercised. |
| G7 | Julia 1.13.5 and 1.13.6 passed the focused arithmetic, writer and concrete inference checks. The broader registered selection passed on [1.13.5](../reaction_drift_2026_12_29/registry.txt) and [1.13.6](registry36.txt). Integration, supported build coverage, Aqua and whole-tree JET need their own logs for the accepted revision. |
| G8 | CPU thread counts exercise independent validation sections. The [earlier migration tests](../reaction_growth_2026_12_28/transport/README.md) cover earlier revisions. Current multi-rank and accelerator coverage needs separate evidence wherever claimed. |
| G9 | The [operation costs](README.md#resource-observations) and paired controls retain every observation, including GC pauses and individual timing misses. They cannot bound indefinite evolution, allocator demand under different workloads or communication costs. Earlier misses remain recorded. |
| G10 | [Reproduction](reproduce.md), [source fingerprints](sources.tsv), [dependency versions](../reaction_drift_2026_12_29/dependencies.tsv) and raw logs accompany this slice. The integrated documentation, support matrix and trackers determine the status of the package revision. |

A surviving opening is consistent with these necessary tests. The
unknown sequence of intervals still precludes exact reconstruction.
