# Distributed mixed Hall ion reservoirs

Each enabled ion population has a low-x and a high-x `OpenHallReservoir`.
Their density, normal drift and spread, two tangential drift and spread
components, macro weight and tag use the same inputs as the
[serial reservoir](OPEN_HALL_HYBRID.md). A run also binds an explicit
nonnegative UInt64 seed, distinct 16-bit species namespaces and global caps
for births, particles and uniform random requests. Reservoir-enabled
ion populations require positive charge.

The represented normal flux per density determines each face's exact marker
rate `r = density * flux_per_density * face_area / marker_weight`. The next
step reserves `floor(carry + r*h)` births and retains the exact fractional
remainder. The individual species counter advances for every reserved
birth, including one that leaves again during the same step. Initial
particle IDs must be unique across ranks. The validation exchange routes
only the IDs to their check owners. The first birth ID starts one above
the greatest initial index in each species.

The communicator shares one physical birth reservation. Each rank samples
its own ordinals in the ordered species and face batch. The run seed and
full global particle ID select a fresh Xoshiro stream for each birth, so
the choice of sampling rank leaves its random sequence unchanged on the
recorded Julia runtime and platform. The shared sampler draws the inward
flux-weighted speed, residual age uniformly in `[0,h)`, transverse
coordinates and the two tangential normal variates. A newborn receives no
prior field kick. It moves ballistically over its sampled age, with complete
transverse wrapping and absorption at the first x exit. An absorbed newborn
contributes to both the birth and exit receipts. An accepted survivor joins
the candidate population before routing to its physical pencil.

Caps apply to the full planned birth inventory and to the old count plus
all births before absorption. The exact global uniform-request total is
checked before publication. A zero-birth interval updates its clock and
carry without drawing. Exact face receipts include signed charge, mass,
momentum and kinetic energy. The source phase binds the initial and current
species counters and exact elapsed duration. Its validation reconstructs
every face carry and cumulative birth count from the elapsed duration.

Executable acceptance should compare two MPI layouts on the same Julia
runtime by global ID, including a variable-step carry, same-step exits,
duplicate input IDs, exceeded limits and continuation from saved source
phase. Runtime, allocation and scaling evidence are pending.
