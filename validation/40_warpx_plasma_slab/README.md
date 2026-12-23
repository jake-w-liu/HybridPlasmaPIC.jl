# Case 40 — A plasma that drains onto two plates, compared with WarpX

A uniform plasma of electrons and ions fills the space between two conducting plates that collect
every particle. The fast electrons leave first and charge the plates, a sheath forms, and the ions
then flow out for the rest of the run. A wave of the cavity rings across the plasma at the same
time, and its frequency falls while the plasma drains. The case runs
[`YeeElectromagneticPIC`](../../docs/YEE_TERMINAL_CAPTURE.md) and
[WarpX](https://github.com/BLAST-WarpX/warpx) 26.12, an independent electromagnetic PIC code.

| Quantity | Value |
| --- | --- |
| Distance of the plates | 24 Debye lengths |
| Speed of light | 16 thermal speeds of the electrons |
| Ion mass | 25 electron masses, equal temperatures |
| Opening wave | `E_y = 0.5 sin(πx/L)` in units of `m v_th ω_p/e` |
| Duration | 60 inverse plasma frequencies |
| Coarse runs | 48 cells, 128 markers per cell and species |
| Fine runs | 96 cells, 64 markers per cell and species |
| Seeds | four for each code and grid |

WarpX moves its particles relativistically and this package does not. The thermal speed is 1/16 of
the speed of light, so the two differ by terms of order 1/256.

## Checks

The limits were fixed before the first run. They apply to means over the four seeds and over two
time units before the times 20, 40 and 60.

| Quantity | Largest difference |
| --- | ---: |
| Part of the electrons and of the ions that is left | 0.02 |
| Potential of the middle against the plates, in electron temperatures | 0.1 |
| Electron temperature along the normal | 0.05 |
| Ion density, root mean square over the slab | 0.04 |
| Frequency of the wave in the first and the last 20 time units, relative | 0.01 |
| Amplitude of the wave in the same times, relative to its opening value | 0.05 |

Each limit applies to the fine runs of both codes and to the change from coarse to fine runs in
either code. The standard errors of the means must stay below half of the limits. A run of this
package with ions of mass 36 must exceed at least one limit twice, so the checks can tell a wrong
ion response.

## Results

All 59 checks passed in the [run of 2026-12-23](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51322290063). The numbers are means of the fine runs
with their standard errors over the four seeds. The potential is that of the middle against the
plates.

| Quantity | Time | This package | WarpX |
| --- | ---: | ---: | ---: |
| Electrons left | 20 | 0.780 ± 0.002 | 0.786 ± 0.002 |
| | 60 | 0.475 ± 0.005 | 0.481 ± 0.003 |
| Ions left | 20 | 0.808 ± 0.002 | 0.812 ± 0.001 |
| | 60 | 0.482 ± 0.005 | 0.487 ± 0.003 |
| Potential in electron temperatures | 20 | 0.66 ± 0.04 | 0.60 ± 0.03 |
| | 60 | 0.19 ± 0.03 | 0.19 ± 0.02 |
| Electron temperature along the normal | 20 | 0.520 ± 0.002 | 0.509 ± 0.003 |
| | 60 | 0.151 ± 0.001 | 0.152 ± 0.001 |
| Frequency of the wave | 0 to 20 | 2.3229 ± 0.0003 | 2.3199 ± 0.0004 |
| | 40 to 60 | 2.2359 ± 0.0012 | 2.2371 ± 0.0010 |
| Amplitude of the wave | 0 to 20 | 0.9973 ± 0.0006 | 0.9977 ± 0.0003 |
| | 40 to 60 | 0.9782 ± 0.0007 | 0.9799 ± 0.0005 |

The ion density profiles differ by at most 0.031. Twice the cells change no quantity by more than
half of its limit. The largest standard error is 0.38 of a limit, and the run with heavier ions
exceeds a limit 3.2 times.

A fine run took 48 to 52 minutes here, with four runs side by side on the runner, and
about 5 seconds in WarpX. The case took 87 minutes and at most 4.4 GiB.

## Running

[`install_warpx.sh`](install_warpx.sh) installs the packages of `environment.lock` and checks the
SHA-256 of each. It needs Linux on x86-64.

```bash
validation/40_warpx_plasma_slab/install_warpx.sh install /path/to/new/directory
WARPX_PREFIX=/path/to/new/directory julia --threads=auto --heap-target-increment=1G \
    --gc-sweep-always-full --project=validation \
    validation/run_validation.jl --case 40_warpx_plasma_slab
```

The two options of the garbage collector bound the memory, as
[case 41](../41_open_hall_shock/README.md#running) explains.

On GitHub the group `external-pic` of the workflow "Physics validation cases" does the same.
[`slab.jl`](slab.jl) holds the runs of this package and what is compared,
[`slab_inputs`](slab_inputs) the input of WarpX and [`slab_history.py`](slab_history.py) the
reduction of its output.
