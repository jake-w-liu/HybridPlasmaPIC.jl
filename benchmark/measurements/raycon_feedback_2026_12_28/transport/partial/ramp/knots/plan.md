# Resolve the source before comparing ion impulses

For equal delivered work and a frozen opening map, the leading velocity
change is proportional to the integral of the cumulative gain. Normalize
by a steady half-power interval. Use the torus, fields, weights and
independent physical gradient in the [pulse study](../../dose/splits/pulse.jl).
The unit of time is one step. Test a quarter-step burst at either end
(7/4 and 1/4), a depleted quarter or half (7/4 and 3/2), a triangular
pulse peaking at 1/4 (7/6), a fully supplied ramp up or down (2/3 and
4/3), and a late linear ramp occupying the last sixteenth (1/24).
Retain the direct single-step results. For live feedback without wall
splitting require relative vector residual below 0.01 of the steady
signal with the event limit. Test the identical gate on constant bursts
with wall splitting and all ramps at eight steps per smooth segment.
Check that the energy balance is exact after every accepted interval.
Keep all existing fixed-step tests including the clipped mean-gain rule.

Measure proposed-step and advancement work separately. Use Julia
1.13.5, one compute and BLAS thread. Include the extra accepted steps
in every total and preserve all timing samples. Test Float32 and
Float64 clock boundaries on exact schedules and compare 2,048 analytic
and near-knot decisions with rational bisection by a separate route.
