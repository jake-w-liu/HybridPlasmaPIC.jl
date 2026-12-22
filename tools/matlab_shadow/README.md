# MATLAB shadow for the RAYCON reference fixture

`dmagnetic.m` here replaces the upstream RAYCON `dmagnetic.m` when
[`tools/raycon_reference.m`](../raycon_reference.m) generates
`test/reference/raycon_reference.json` (the data behind
`test/reference/raycon_reference.txt`, which `test/raycon/raycon.jl` reads).
Add this directory to the MATLAB path before the RAYCON directory.

The only change from upstream is the central-difference step: 1e-5 instead of
1e-8. At 1e-8, roundoff of about 4·eps·|b|/h² puts 10–20% noise on the second
derivatives of |B|. That noise enters the mode-conversion Hessian; at the C-Mod
reference point it gave η² = 0.2435 instead of 0.2804.

The Julia port does not use finite differences: `_dmagnetic` in
[`src/raycon/raycon_magnetic.jl`](../../src/raycon/raycon_magnetic.jl)
differentiates the Solovev field magnitude analytically.
