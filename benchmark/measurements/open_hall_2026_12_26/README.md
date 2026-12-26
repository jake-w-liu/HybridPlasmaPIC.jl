# Open Hall ion transport

The concrete wall law and its ledger now reach the flight loop once per species.
This keeps interior flights from allocating a boxed set of arguments on every
marker. The calculation still visits the original ions in order and appends
births after the surviving ions. The ledger uses exact arithmetic on contact.

The [runner](../../open_hall_interior.jl) performs five warmup steps followed by
15 steps for each Case 41 setting or six steps for Cases 42 and 46. All use seed
1 on the production meshes. These are early full steps, through time 0.10, 0.05,
0.11 and 0.11 respectively. They do not measure agreement with shock profiles
at late times. Each final checksum covers the serialized names and values of
all checkpoint leaves. Compare checksums on the same machine and Julia release.

## Reproduction

Run the same script from the current checkout with each project. Use an
instantiated checkout of `9c095f90` for `old` and the tree containing the
species loop for `new`. The commands below use project directories that
resolve HybridPlasmaPIC to those checkouts.

```sh
julia --startup-file=no --threads=1 --heap-size-hint=1G --heap-target-increment=512M --gc-sweep-always-full --project=old benchmark/open_hall_interior.jl > before.txt
julia --startup-file=no --threads=1 --heap-size-hint=1G --heap-target-increment=512M --gc-sweep-always-full --project=new benchmark/open_hall_interior.jl before.txt > after.txt
julia --startup-file=no --threads=1 --heap-size-hint=1G --heap-target-increment=512M --gc-sweep-always-full --project=new benchmark/open_hall_interior.jl before.txt > after-reverse.txt
julia --startup-file=no --threads=1 --heap-size-hint=1G --heap-target-increment=512M --gc-sweep-always-full --project=old benchmark/open_hall_interior.jl after-reverse.txt > before-reverse.txt
```

With Julia 1.13.5 on Windows, Intel Core Ultra 7 265K, FFTW.jl 1.10.0 and
one thread each for Julia, BLAS and FFTW, the [original](before.txt) and
[changed](after.txt) runs agreed on every checkpoint digest. The second pair
used two copies of `9c095f90`, differing only in `src/boundaries/open_hall_reservoir.jl`.
It ran the [changed](after-reverse.txt) code first and the [original](before-reverse.txt)
second. All four checkpoint digests matched again.

Each pair below gives original → changed medians per step. Allocation values
come from the second pair. One MB is a million bytes.

| Case | Allocated MB | First pair, ms | Second pair, ms |
|---|---:|---:|---:|
| 41 base | 27.97 → 10.68 | 56.2 → 66.0 | 46.0 → 43.1 |
| 41 mesh | 114.07 → 45.16 | 237.5 → 270.9 | 204.5 → 172.3 |
| 42 base | 124.73 → 32.72 | 277.9 → 304.2 | 245.8 → 216.6 |
| 46 mesh | 169.19 → 54.16 | 1067.0 → 1291.2 | 862.7 → 824.3 |

Median allocation fell by 60–74% in both pairs. Bytes allocated measure
cumulative allocations, which can include reclaimed memory. They do not
measure peak resident memory. Other CPU jobs ran during these measurements,
including an MPI launch during the second half of the first pair. The timing
differences changed sign, so these measurements establish no wall-time gain.
