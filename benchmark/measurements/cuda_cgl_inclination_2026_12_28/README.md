# Inclined magnetic field and pressure on CUDA

The [specified comparison](plan.md) uses the odd derivative of the
projected pressure tensor. With n = (1,2,1,1) and invariants (2⁶⁰,1),
the unit axial guide gives 7π/4 at the origin. Adding a field
of 2⁻³⁰ in one transverse direction changes the derivative to 2π
at working precision. Adding another component of −2⁻²⁹ changes it
to 3π. Normalizing the direction at grid precision and subtracting
the two large derivatives can give zero in every case with a tilt.

[All 48 initial values](tiltBefore.txt) were zero under policy 2.
When the same active direction i dominates everywhere, policy 3 uses

```text
Pᵢᵢ = p∥ + (p⊥ − p∥) (Bⱼ² + Bₖ²) / |B|² .
```

The two terms have separate derivatives. The revised
[6.6.0](tilt6.txt) and [6.4.1](tilt641.txt) runs passed all 48
controls each, including the high-range cases in the plan.
The [6.6.0](tiltTests6.txt) and [6.4.1](tiltTests641.txt)
integration runs passed 239 Cartesian CGL assertions apiece.
No mixed-direction generalization of the accuracy result is implied.

## Compatibility

Two older builds wrote 12 advanced states apiece, each to both raw
and run-archive formats. The first used [CUDA.jl 6.6.0](incwriteA2.txt)
and the pressure arithmetic at `1900be94`. The second used
[CUDA.jl 6.4.1](incwriteB2.txt) with axial CGL policy 2 and heat
policy 4 as at `45ccdbee`. Each new reader started with one marker
and restored 16. The readers verified the entire saved state under
the old policy before the next positive step and agreed exactly
on the resulting state. Rejection and re-saving did not change
the arithmetic policy.

| Writer | Same CUDA.jl version | Other CUDA.jl version |
| --- | --- | --- |
| 6.6.0 | [204 passed](incsamerA.txt) | [204 passed](increadA3.txt) |
| 6.4.1 | [204 passed](incsamerB.txt) | [204 passed](increadB2.txt) |

The [first cross-version comparison](increadA2.txt) had 96 failures.
The new snapshots name the current CUDA.jl and cuFFT.jl versions.
[Each printed pair](mismatches.tsv) matched character for character
after changing only those two strings. The rerun checks the new
versions against the loaded modules and compares all other fields
exactly. The same-version comparisons check the full original metadata.

The [first](incwriteA.txt) and [second](incwriteB.txt) historical
builds both refused the extreme Float32 step at h = 2⁻⁶² during the
endpoint Ohm calculation. Neither produced a file. The subsequent
reads could not start. All 48 extreme force results above are for
the initial state. The history results for inclined fields use
the separate e = 16 control.

## Reproduction

Use the RTX PRO 4000 Blackwell, Julia 1.13.5 and the specified CUDA
versions in standalone Julia processes outside MPI. Use
`--startup-file=no --threads=1,0 --gcthreads=1 --heap-size-hint=1050M`
for [tilt.jl](tilt.jl) and `test/runtests.jl device/cuda_cartesian_cgl`.
For [replay.jl](replay.jl) use a 1200M heap hint. Pass `write DIRECTORY`
in the old project, then `read DIRECTORY` with each reader. Use
separate empty directories for the two writers. Prefix the writer
arguments with `extreme` to repeat the earlier refusal.
