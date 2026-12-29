# Local CUDA tests for the slab solver

These runs exercise physical kernels on one RTX PRO 4000 Blackwell,
outside MPI, on Windows with Julia 1.13.5 and one BLAS thread.
No result here establishes delivery to a second GPU. Restart across
ranks, transport, live rebalance, conservation and scaling on distinct
devices remain open.

## Unresolved first-cell displacement

[baseline.jl](baseline.jl) loads the previous slab code at `c4ccdbaa`.
With x = 2⁻¹⁰⁰⁰, dx = 2¹⁰⁰ and w = 2⁹⁷⁰, the cell fraction rounds to
zero. Rational arithmetic gives the second CIC node a contribution
w x / dx² = 2⁻²³⁰. With eight cells and unit step the corresponding
mean current impulse is w x / (8 dx) = 2⁻¹³³.
On [6.4.1](r577before641.txt) and [6.6.0](r579baseline6.txt)
the first node cancelled its opposite weight, the whole array was
zero, both drift paths reported success and the general route lost
the current. The host restart routine assigned cell 1.

The [new tests](../../../../test/device/cuda_slab_kernels.jl) require
the same supported range for ownership, charge, both routes and
checkpoint repartition. Both builds passed all 29 checks in this test
set. TSC uses the same floor coordinate for ownership and current.

Run the driver in a CUDA test environment pointing at the respective
checkout, from its root. Set STUDY to the absolute path of this folder.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G "$STUDY/baseline.jl"
```
