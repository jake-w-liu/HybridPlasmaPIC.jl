# Fixed magnetic field with zero inlet pressure slope

This is an independent numerical boundary experiment under P26. Keep
all four preceding treatments. [Leroy et al.](https://doi.org/10.1029/JA087iA07p05081)
give the normal electric field in equation (5) on p. 5082. On
[p. 5083](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=3)
they fix both magnetic endpoints and permit either constant pressure
or zero pressure derivative at the upstream end. Here the inlet is
on the right. The paper does not fix the discrete pressure stencil.

Use the same one-sided derivative as the production force. Set the
rightmost pressure equal to its neighbor before every force and at
all four pressure stages. The left electron pressure keeps the
existing downstream value. Use the package's pressure rate at every
interior node and set the right rate to that of its neighbor. Keep
the existing pressure floor and count all activations.

At each pressure substep compare the change in electron internal energy
with the independent sum of advective boundary fluxes, compressional
work, Ohmic heating, diffusive boundary fluxes, change of the inlet
half cell and any floor correction. Use the same RK weights. Require
an error below 1e−10 times the larger of one and the opening and closing
energy magnitudes. Check the inlet pressure derivative exactly at each
force evaluation. Record extreme inlet pressures to detect drift.

Run the original Case 25 suite on `476d349ce28d0ce41d550a6f236d40eda27b916e`
with only this change in the benchmark module. Keep the 20 published
gates, their seed and time windows, the four default coarse driver
checks and all auxiliary sensitivities. Invalid or failed runs stay
failed. No production API or default changes.
