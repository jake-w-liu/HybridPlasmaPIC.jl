# Equatorial mode conversion and caustics

A C-Mod launch at 62 MHz with s = 0.55, θ = kφ = kZ = 0 and an initial
kR guess of −31.5 m⁻¹ has two nearby monitor minima. The ray first travels
inward and then reflects. At a span of 0.020 with the default relative
tolerance of 10⁻⁶, the original sampled monitor reached the inward
minimum on sample 13 for the two-component model and sample 12 for
the three-component model. Both fell inside the 15-sample warmup.
Sample 19 on the outgoing leg gave kR = +11.353 m⁻¹. At a relative
tolerance of 10⁻⁸ the first sampled minimum was late enough for the
same monitor to accept an inward ray.

## Independent radial calculation

On the equator the electric field aligned with B decouples. Let F and G
be the two circular entries of the cold dielectric tensor, including the
vacuum term. The dispersion relation fixes q = N⊥² = 2FG/(F+G), and the
incoming radial wave number is −ω√q/c. The monitor is |q−F−G| for the
two-component model and |(q−F−G)(q−P)| with the longitudinal component.
The [calculation](study.jl) minimizes this scalar directly and integrates
dR/(∂U/∂kR) from the launch radius in 256-bit arithmetic. Simpson sums at
512 and 1024 intervals agree to better than one part in 10¹⁰.

| Model | σ at first minimum | R in m | kR in m⁻¹ |
| --- | ---: | ---: | ---: |
| Two components | 0.000820576427005 | 0.77025483089078 | −10.86705867589 |
| Three components | 0.000793874844106 | 0.77057669416311 | −11.28517227488 |

For each model the script tests three integration spans, six choices
of initial step and relative tolerances of 10⁻⁶, 10⁻⁸ and 10⁻¹⁰.
Absolute tolerances are one tenth as large. All 108 runs find the
incoming minimum. The largest relative error in σ drops from
2.44 × 10⁻⁷ or less to 1.76 × 10⁻¹¹ or less. This check covers zero
toroidal wave number. Oblique conversion events still use the original
sampled monitor.

## Focusing through caustics

With W initially diagonal with entries 0 and −900, both reciprocal
representations can exceed their norm thresholds at once. Repeated
switches consume the Maslov budget before the ray reaches the end
of the interval. Comparing the norms relative to their thresholds
prevents this oscillation.

The script propagates a 4 × 4 tangent map with fixed-step fourth-order
Runge–Kutta. This calculation shares the Hamiltonian gradient and
Hessian with the ray solver. It determines the front, intensity and
phase independently of Riccati transport and chart switches. The
signed crossing counts are −4 on the parent and −1 on the child.
The exactly perpendicular match uses the incoming front because the
vertical derivatives vanish by symmetry. This test makes no claim of
continuity between that prescription and a slightly tilted launch.

## Near the magnetic axis

A 63 MHz launch at an angle of 0.001 rad passes within 32 μm of
the axis. Differentiating the rapidly rotating transverse basis
produced a Hessian asymmetry of 5.28 × 10⁻⁶ and aborted the
three-component calculation. Where the circular branches are
separated, the invariant expression uses the field direction in
cylindrical coordinates. The script evaluates the unscaled
characteristic polynomial independently and differentiates with
256-bit centered differences at 10⁻¹⁴ and 10⁻¹⁶. Both step sizes
give the same rounded reference for 16 probes of distance, model
and toroidal wave number. Relative Hessian errors are below 8 ×
10⁻¹⁶. The flux-coordinate basis remains undefined on the axis itself.

## Reproduction and replay

Use Julia 1.13.5 with one Julia thread and one BLAS thread in an
environment that resolves HybridPlasmaPIC to the checkout under test.
Run `study.jl` with `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.

The [replay check](history.jl) takes two arguments, a mode and a
directory. Run `history.jl write DIR` on revision `dad36687` and
`history.jl read DIR` on the revised code, using the same directory
and Julia version. The eight cases span both models, both deposition
rules and launch angles of 0.3 and 0.5 rad. They compare the saved
density and complete power partition exactly. They use Julia
serialization of the feedback inputs and results. Package tests
separately exercise the checkpoint archive format.

### Results and cost on the workstation

The [study](mc189study.txt) passed 726 checks, including both
Hamiltonians, phase transport, split limits and the near-axis probes.
The [Raycon run](mc189ray.txt) passed 765 package assertions, 559
independent controls and all 29 Case 33 criteria. The [annulus
feedback run](mc189feedback.txt) passed 340 assertions. [JET](mc189exact.txt)
reported zero package errors and 86 reports in dependencies and Base.

We repeated the [writer](mc189write.txt) on `9a30e0d0` in addition
to the earlier `dad36687` records. The new solver recovered
[the first set](mc189prior.txt) and [the second set](mc189read.txt)
exactly. The prior policies apply to the entire map and power balance.
New predictions can change substantially. At θ = 0.5 in the two-component
model the first power component changes from 1.6096 × 10⁻⁵ to
6.7535 × 10⁻⁸⁶. The new results require separate physical qualification.

[cost.jl](cost.jl) times three warmed repetitions of each policy in
alternating groups. Run it under the same options as the study.
[The medians](mc189cost.txt) on the 0.012-span perpendicular case
increased from 43.93 to 67.30 ms with two components and from 82.33
to 118.23 ms with three. Allocated bytes grew by 55% and 44%.
These include the changed trajectories and subsequent transport.
The oblique median time ratios ranged from 0.973 to 1.039 on this
shared machine. The runs give no timing guarantee for other launches.
