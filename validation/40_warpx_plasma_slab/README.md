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

## Running

[`install_warpx.sh`](install_warpx.sh) installs the packages of `environment.lock` and checks the
SHA-256 of each. It needs Linux on x86-64.

```bash
validation/40_warpx_plasma_slab/install_warpx.sh install /path/to/new/directory
WARPX_PREFIX=/path/to/new/directory julia --threads=auto --project=validation \
    validation/run_validation.jl --case 40_warpx_plasma_slab
```

On GitHub the group `external-pic` of the workflow "Physics validation cases" does the same.
[`slab.jl`](slab.jl) holds the runs of this package and what is compared,
[`slab_inputs`](slab_inputs) the input of WarpX and [`slab_history.py`](slab_history.py) the
reduction of its output.
