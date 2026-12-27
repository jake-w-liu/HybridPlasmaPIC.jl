# Shock-flight controls

Source 7b3efdc95df41037c7675a6be85d0ea208ca03ab. F24, F34, P26,
G1–G6 and G9 on the serial CPU. Use Julia 1.13.5, Windows, one Julia,
BLAS and FFTW thread. Before changing the solver, record the exact
finite-factor witnesses on a unit box and the ten step timings in
cost.jl. Retain the 1.5× paired median screen and zero-allocation
wall path. The timings include all entry checks, particle and field
updates and publication.

The path is the opening coordinate plus the drift duration times the
post-Boris velocity. For injections multiply by the sampled uniform
age fraction. The wall at zero reverses strictly negative endpoints.
A trajectory past either +L or −L leaves the box. Leroy replaces a
particle past zero or L, and the new speed acts for the unused duration
only. Exact endpoint ties retain their original treatment. A second
exit in Leroy must reject before any public particle, field or random
state changes. Retain the same arguments, checkpoint layout and
generator draws on unchanged paths.

Challenge cancellation at the wall, rounding of the high endpoint,
erroneous time from rounded excess distance, and a hidden second
exit. Check both precisions and all dimensions against rational
trajectories, retries and existing neighbor suites. Repeat Case 25
with fixed endpoints and remaining drift on Table 1 and Mach 10.
Check all 1,280 archived observations and the original five published
limits, including the failing Table 1 overshoot. The two histories
cannot qualify all of Case 25.
