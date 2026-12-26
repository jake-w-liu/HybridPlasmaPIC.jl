# Mach 10 sensitivity to downstream distance

[Section 2, p. 5083](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=3)
of Leroy et al. motivates a separate check of the available downstream
length. Disturbances advect at roughly the downstream speed V₂. The
Maxwellian reservoir assumption becomes questionable once they arrive.
In the normalized perpendicular jump with upstream density and field
one, pressure one and γ = 5/3, the nontrivial compression X satisfies
`X² + (2 M² + 15) X − 8 M² = 0`. At Mach 10, X = 3.65867 and
V₂ = 10/X. The nominal transit over 22 downstream lengths is 8.05,
while samples extend to 10.2.

Before either longer run, fix both magnetic fields and use the zero
inlet pressure derivative experiment. Compare lengths 30, 45 and 60.
Keep the shock 8 lengths behind the inlet, dx = 0.15, dt = 0.005,
two field substeps, η = 1.3, all eight seeds and the original 83 samples
per seed. Round the particle count to keep the individual marker weight
as close as possible to that at length 30. Require the short calculation
to reproduce all previously measured histories. The longer boxes alter
the random loading, so report separate seed standard errors. Keep the
original bands on potential and reflected fraction. Do not use the
additional boxes to replace failed gates.

Record the independent equation (7) potential from magnetic and
pressure differences and transverse ion drift, inlet pressure,
downstream endpoint density and velocity. Compare the time means
over the entire interval, its original 77-sample prefix and the last
six samples. A change with distance is a sensitivity measurement.
Transit time alone cannot identify an effect of the outlet on the front.
