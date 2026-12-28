# Cold charged wave with growth at the endpoint

The trial measures the combined response of old and new particles.
All tests use the physical GPU with device scalar indexing disabled.
Use a periodic 8 by 4 box in Float32 and an 8 by 4 by 4 box in Float64,
TSC deposition and gathering, one unit mass and unit charge magnitude
for both signs. Begin with unit density of each on matched quiet lattices.
The velocity of charge q along x is q A cos(2πx/8)/2, A = 1/64.
The prescribed supply adds unit density per sign per unit time.
Photoionization converts an initially unit density of stationary
neutrals at hazard 2 with equal photon and binding energy. Both laws
produce cold pairs. Stop at t = 1.

## Reference

Continuity and periodic Gauss imply E′ = −J for the resolved harmonic.
Taking the charge-weighted momentum moment gives J′ = 2 N(t) E through
first order in A. Advection of momentum is quadratic. Births have no
initial current and cannot kick before their own closing time. Density
per species N is 1+t or 2−exp(−2t). The leading continuum TSC response
multiplies each scatter and gather by S = sinc(1/n)³, where sinc uses
the π convention and n counts nodes along x. This gives E′ = −S J
and J′ = 2 S N E. J is the cosine coefficient of the particle current
before any stencil. Divide both observables by A. The initial values
are 0 and 1 respectively. Resolve the continuous reference with two
RK4 integrations of 512 and 1024 intervals agreeing to 2e−11.
The discrete reference takes both half kicks with the original
density, with a full field update between them. Also integrate the
contribution to the current from newborn populations separately.
This linear comparison excludes nonlinear harmonics, alias terms and
finite source sampling, which remain in the device data.

## Decisions fixed before the trials

Use 4,096 quiet markers per sign. Use each seed for the whole series
and report the jackknife standard error over seeds. Share draws
between dimensions. Report every result by law and dimension.

* Time uses 32 nodes along x, 4, 8, 16 and 32 steps and a reservoir of
  16,384 pairs. Use seeds 7101–7108. The first-order delay between a
  continuous source and endpoint insertion should give a log-log slope
  from 0.7 to 1.4 in absolute mean particle current error against the
  continuous reference at the same S. Require final error below 0.015.
* Mesh uses 16 steps, 4, 8, 16 and 32 nodes and the same capacity and
  seeds. The leading quadratic stencil error should give a slope from
  1.65 to 2.25 in the absolute mean of successive paired current
  differences, plotted against inverse coarse cell width. Require
  final error below 0.018 against the discrete reference with S = 1.
* Sampling uses 8 steps, 16 nodes and capacities 1,024, 4,096 and
  16,384 with seeds 7201–7232. The standard deviation of total particle
  current should scale with capacity to exponent −0.5. Require a decay
  exponent between 0.25 and 0.75.
* Hold out seeds 7301–7308 with 16 steps, 16 nodes, 16,384 pairs
  and A = 1/32. The absolute differences of the mean normalized E, J
  and current from new particles from the discrete modal reference
  must each be below 0.006. Require a mean normalized sine component
  of E below 0.006 in magnitude. The observable limits must reject
  each of three altered reference models using reversed force,
  no response from newborns, or the enlarged population receiving
  the birth interval's closing half kick.
* Every end state must contain the same number of negative and positive
  particles, exactly the scheduled count for prescribed supply, zero
  velocity of the last batch, zero net charge to 2e−5 in the mean
  field density and a consistent field/charge harmonic to 2e−5 after
  normalization. Reject a non-finite sample. No limit changes after a
  failed control or observation.
