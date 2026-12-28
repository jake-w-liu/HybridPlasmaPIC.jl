# Repeat of the oblique enthalpy cases at 2104c273

The [two hosted jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52246465148)
ran the same base problem independently after the
[scalar reduction change](../../oblique_history_2026_12_28/reduction/README.md).
The downstream field now agrees exactly at 2.835711942216044.
The speed, scatter and peak also agree. The original downstream
averages in the earlier run differed by one Float64 spacing.

Both profile tables reproduce every archived decimal entry. All
tolerances and all pass or fail decisions are unchanged. The original
[Case 42 comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52246465148/job/161578067673)
still passed only 18 of 24 checks. The
[mesh comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52246465148/job/161578067700)
passed 9 of 12. Its remaining failures are the magnetic peak
(11.776%), magnetic profile (13.375%) and magnetic profile change
between meshes (5.974%). Each has a 5% limit. The increased
reproducibility does not resolve the disagreement with the experiment.

Run `python -B verify.py` from this directory. It calls the original
decimal checks with the repeated enthalpy tables and the unchanged
pressure controls. The [output](verified.txt) includes 72 decisions
and the exact shared scalar values. This script verifies the recorded
decisions, including the failures.

The tables use tabs in place of the original commas. The scalar
files record the settings and measurements from the job logs.
The verification checks the hashes of the original CSV data after
reversing the delimiter substitution.

| Case | Artifact | ZIP SHA-256 |
| --- | --- | --- |
| 42 | 18036187007 | `0fa874cc8aa0c57d7c895c822577b389535f1dbb7642b09cbc2f32ddc0a8f0b2` |
| 46 | 18050426084 | `2edbd1f971b275ae96d1e816a8a0e4adc5ba073346efa657279c61c1d0637b15` |
