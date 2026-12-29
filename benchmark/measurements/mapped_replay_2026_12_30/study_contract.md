# P19 independent controls at 26c48418

The known four axial flows in the PEC record and circular harmonics from
k = 0 to 3 are development checks. Use the exact opening derivative in
meridional coordinates. Compare the face rate with the stored 3-D step
errors for 24 combinations of resolution, duration and profile. Expect
absolute differences below 5e-6 in the relative error. Report the final
three radial shells separately, with full physical volume weights.
A different profile shape is allowed to give a different order.

Hold out R0 = 2.63 and a = 0.91, theta length 3n + 3, phi length 5n + 1,
phase 0.437 and poloidal harmonic 2 in a double-zero flux potential. Test
n = 16, 32, 64, 128 and both all-cell and wall-current RMS rates against
the analytic meridional Laplacian. Require rates above 1.5 at the last two
doublings. For axial p = 2, m = 3 at the same geometry, test the predicted
1.5 global opening rate and 1.0 exterior RMS rate within 0.15 at the last
two doublings. These are spatial operator comparisons.

Independently integrate a constant physical population on three meshes,
including a narrow central hole and odd/even angular lengths. Verify
maximum density defects below 2e-12 and random vector adjoint defects
below 2e-12 times the integrated absolute virtual work. Check that omitting
the radial correction, using plain angular weights or using a uniform
near-axis fan each produces a distinguishable error above 1e-7. Include
a checker for unreachable solid-mesh step counts and malformed live clocks.
Use Python with one BLAS thread and retain the numeric output.
