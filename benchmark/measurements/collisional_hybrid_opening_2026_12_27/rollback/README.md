# Particle and field rollback for serial collisional hybrid steps

The four-marker [late failure probe](../../collisional_hybrid_clock_2026_12_27/rollback.jl)
collides the first pair and then overflows a relative speed in the second cell.
To test a damaged particle snapshot, replace its one assignment to
`s.transaction.rng` with

```julia
w = s.transaction
w.v = (w.v[2], w.v[2], w.v[3])
```

Copying the second velocity component then overwrites the backup of the first.
The [original run](witness-before.txt) restored the stream and clock but
changed the velocities with both generators. The
[corrected run](suite-rollback-final.txt) refused the shared storage before
copying and preserved the velocities. Normal construction supplies independent
arrays. The [tests](../../../../test/integrators/collisional_hybrid.jl) also
exercise shared position and velocity storage, gathers and magnetic stages,
incorrect lengths, retry, and the distinct CGL check.

The first [focused run](suite-rollback1.txt) passed 1,248 checks including
electron–ion thermal exchange. After retaining the separate CGL checks at
construction and the close of a step, the [bounds run](suite-rollback-final.txt)
passed 337 checks. JuliaFormatter 1.0.62 left both Julia files unchanged.

## Matched runs

The baseline collisional owner at `4cd0d1ba` has SHA-256
`61cca31449b4765626f6696b8f16ad4538483105055bff423d9c34a7679e2aa5`.
The candidate for this check has SHA-256
`2100a51168b6c2de476e1552292f2941920480465ccb7d0438bc370a75251af4`.
Both used the same Windows workstation, Core Ultra 7 265K, Julia 1.13.5,
one Julia and one OpenBLAS thread, MPI.jl 0.20.29 and FFTW.jl 1.10.0.
Unrelated work was active on the machine.

The [existing comparison](../../collisional_hybrid_clock_2026_12_27/timing.jl)
restores the same checkpoint before each of eleven batches of 64 complete
steps. Both revisions already check the clock, so both use the `after` mode.
In the unpinned [baseline](timing-rollback-before.txt) and [first
candidate](timing-rollback-after1.txt), the MersenneTwister four-marker
step at count 2⁵⁰ rose from 12.40 to 20.51 µs, above the 1.5 ratio screen.
The [baseline](pinned-rollback-before.txt) and [final
candidate](pinned-rollback-after.txt) on logical processor zero gave
the following median times in µs. Every measured step allocated 6,960 bytes.
The variation in these short timings precludes a speedup claim.

| Generator | Markers | Count | Before | After |
|---|---:|---:|---:|---:|
| Xoshiro | 4 | 6 | 23.25 | 12.77 |
| Xoshiro | 4 | 2⁵⁰ | 23.57 | 13.22 |
| Xoshiro | 1,024 | 6 | 177.24 | 155.54 |
| Xoshiro | 1,024 | 2⁵⁰ | 193.01 | 156.16 |
| MersenneTwister | 4 | 6 | 12.16 | 14.17 |
| MersenneTwister | 4 | 2⁵⁰ | 13.45 | 14.11 |
| MersenneTwister | 1,024 | 6 | 206.83 | 188.14 |
| MersenneTwister | 1,024 | 2⁵⁰ | 318.12 | 162.44 |

Use a project pointing at each checkout, with one OpenBLAS thread. Run from
the checkout root, with the modified probe saved separately as `alias.jl`.

```text
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing -O0 alias.jl
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing -O0 test/runtests.jl integrators/collisional_hybrid electrons/thermal_exchange
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing -O0 --check-bounds=yes -L alias.jl test/runtests.jl integrators/collisional_hybrid
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing benchmark/measurements/collisional_hybrid_clock_2026_12_27/timing.jl after
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing benchmark/measurements/collisional_hybrid_clock_2026_12_27/pin.jl after
```
