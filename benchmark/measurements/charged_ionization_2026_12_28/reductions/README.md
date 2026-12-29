# Why two wave tables differed

The documented Julia 1.13.5 launch [matched all seven archived CSV files](r582default.txt).
Changing only Julia's optimization level to `-O1` [failed the strict comparison](r583level1.txt).
The two affected tables were the wave observations and their derived gates.
All 108 pass flags stayed the same. The original byte comparisons and
physics tolerances are unchanged.

## Isolation

1. We repeated the [original commands](../README.md#reproduction) in
   separate directories with the same package, dependencies and thread
   counts. The [seven pairs of digests](repeats.tsv) show that both
   first-passage and threshold studies matched at both levels.
2. [capture.jl](capture.jl) inserts a copy of the axial field immediately
   before the two reductions in the original observer. Both
   [default](r584default.txt) and [level 1](r584level1.txt) produced
   exactly the same 97,280 bytes for the 512 vectors including their
   lengths. Each also reproduced its own uninstrumented wave and gate digests.
3. [observe.jl](observe.jl) reads only the **default** field trace.
   It uses the mesh size and amplitude in the corresponding wave table
   without loading the solver. At each optimization level it recovered
   every reported field amplitude and energy exactly. The largest absolute
   differences against the 256-bit calculations were 2.51 × 10⁻¹⁶ for
   the amplitude and 2.42 × 10⁻¹⁶ for the energy across the two builds.
   See the [default](r591default.txt) and [level 1](r591level1.txt) checks.

The field-vector comparison and isolated replay locate the difference
in the two floating-point reductions. Field energy also enters the
reported energy defect. In the [level 1 observations](wave-level1.tsv)
only the amplitude, field energy and defect changed. The largest change
in a [derived value](gates-level1.tsv) was 2.22 × 10⁻¹⁵. Particle fluxes,
birth counts, peak fields and all other wave columns agreed. The five
exactly repeated tables are available with the original study.

## Reproduction

Use Julia 1.13.5, one thread for Julia, FFTW and BLAS, and the
ionizing solver at `7779262b`. The experiments used the equivalent
ionizing source on `1b9345de` with the periodic variation fix.
First run the parent commands twice, with different output directories
and adding `-O1` only to Julia for the second set. Its strict verifier
is expected to exit 1 on this platform. For the following commands use
two more fresh directories. Set D to the absolute path of this folder.

```sh
julia --startup-file=no --threads=1,0 --project="$TEST_ENV" "$D/capture.jl" "$NORMAL"
julia --startup-file=no --threads=1,0 --project="$TEST_ENV" -O1 "$D/capture.jl" "$LEVEL1"
julia --startup-file=no --threads=1,0 "$D/observe.jl" "$NORMAL/fields.bin" "$NORMAL"
julia --startup-file=no --threads=1,0 -O1 "$D/observe.jl" "$NORMAL/fields.bin" "$LEVEL1"
python -B "$D/verify.py"
```

[verify.py](verify.py) recomputes the [summary](summary.txt) from
the retained measurements. The field trace is generated locally.
The observer checks its archived digest before using it.
