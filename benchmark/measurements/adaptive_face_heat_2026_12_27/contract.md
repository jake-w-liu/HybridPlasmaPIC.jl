# Limited transverse reconstruction at a refinement interface

Baseline `6db665027b9a9823738c173e608e69cb221e63e1` on the Windows
workstation, Julia 1.13.5 and one CPU thread. The [transverse
profile](../adaptive_crossings_2026_12_27/README.md#transverse-heat)
has a spurious normal flux of magnitude 1/3 at every coarse/fine tile.
Preserve that two-point option and its saved states. Add an explicit
limited option for the single-pass, scalar or diagonal leaf reservoir.

On each 2:1 face, pair a fine tile i with the one at the opposite
tangential offset j. At the coarse half-width use temperature C plus
minmod(Tᵢ−C, C−Tⱼ). Equal-level fluxes stay unchanged. Use the existing
conductance dt κ A/d, optional cap dt F A, per-leaf CFL and exact heat
balance. Reject an overdraft before publication. Recompute the pairing
after remeshing and bind the law to schemas 61, 62 and 63, plus the
existing local-ion and species offsets.

Require exact zero ideal transfer for piecewise affine transverse
profiles, a nonzero normal flux with the original area and spacing,
the existing cap, positivity at cold extrema and a conservative sum.
Perturbing the opposite tile, omitting periodic faces or forgetting
the factor 3/4 in d must change one of these results. For the oblique
test take u=x−1/2 and T=2+u+u²+4y near the interface. At coarse
width h the mean normal gradient has error h/3. Test this at h=1/4,
1/8 and 1/16 and retain the individual tile errors.

Test unsupported options and failure before a regrid publishes its
replacement. Require exact continuation from raw and archive files
in a fresh process for both new and earlier records. Reject stale
laws and corrupted saved transfers. Time warm steps with setup,
diagnostics, both file formats and process peak memory. Report samples
at fixed inputs and preserve the existing tests and resource gates.
