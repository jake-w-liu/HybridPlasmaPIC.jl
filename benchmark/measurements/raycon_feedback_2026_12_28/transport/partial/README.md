# Conversion with a deposition-only transmitted ray

[The split test](partial.jl) uses a normalized C-Mod launch with a
single conversion. The incident tube power is 0.99254059. The split
coefficient requires 0.43733873 at the parent restart. Set just
that sample to 2.97762178. Each leg by itself still has nonincreasing
power. The integrated deposition in this test is unchanged.

When the transmitted child omitted its optional log powers, the
electron, ion and shared ion preparations all accepted this
inconsistent parent at `b9aacc41`. The [first run](partial-red.txt)
passed 14 of 17 assertions. Each preparation rejected the same parent
with the child's powers present. The [repaired run](partial-green.txt)
passed all 17. It checks the parent when available, and both legs
when possible. The fully prescribed deposition control without
any log powers still works.

## Reproduction and checks

Use Julia 1.13.5 at the checkout root with the CPU test environment,
one Julia and one BLAS thread, startup disabled and optimization level
one. Run `partial.jl` and [science.jl](science.jl) as separate processes.
The split reproducer used a 1,500 MB heap hint. File paths in the
logs are abbreviated. Source line numbers are from before formatting.

The verification tree used `0572a5b8` plus the parent check and test.
The [four test groups](r357core.txt) passed 1,037 checks with bounds
checking. Run `test/runtests.jl electrons/annulus_rf_heating
models/toroidal_annulus_ion_rf raycon/annulus_feedback raycon/annulus_heating`.
The [fresh reader](r357cross.txt) passed 120 checks using the
[larger receiver driver](../../scale.jl) in read mode.

The [scientific checks](r357science.txt) passed 1,620 assertions.
An independent SI calculation differed from the measured electron
share by 7.14 × 10⁻¹¹ or less. Reversing a polarization sign, dropping
the Landau contribution and halving the rate changed the result by
0.157, 0.138 and 0.235. Live time orders for pressure, electron
absorption, ion dose and ion velocity were 1.000, 1.000, 0.930 and
0.997. The mesh and quiet loading orders were 1.843 and 2.000.
Random radial sampling gave orders 0.482 for density and 0.477 for
power. These checks use the existing cold model and damping law.
