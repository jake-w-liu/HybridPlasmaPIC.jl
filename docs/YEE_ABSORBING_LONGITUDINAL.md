# Yee absorbing longitudinal PIC

`YeeAbsorbingLongitudinalPIC` is a nonrelativistic CPU Float32/Float64
longitudinal PIC model on a closed 1D Yee grid. Each external step admits either
no capture or exactly one isolated particle capture into a conducting end plate.
It is a reduced, ideal capture law; it does not complete
[bounded PIC](BOUNDED_PARTICLE_COUPLING_PLAN.md).

```julia
state = YeeAbsorbingLongitudinalPIC(grid;
    shape = YeeTriangularCloud(0.0625), max_root_refinements = 128)
init!(state, particles)
step!(state, particles, dt)
diagnostics = yee_absorbing_longitudinal_diagnostics(state, particles)
```

Constructor keywords: `shape::YeeTriangularCloud` (required), `background_charge`,
`left_plate_charge` (both default zero) and `max_root_refinements` (default
`2precision(T)`).

## Requirements and rejected cases

- The grid must be closed (PEC); a periodic grid is rejected.
- Particles are one `ParticleSet` or an ordered vector of them. Every particle
  array must be an ordinary `Vector`.
- Nearest rounding and gradual underflow must be active.
- The first successful `dt` fixes the external step; a different later `dt` is
  rejected.
- `max_root_refinements` is a work cap on root isolation, not an accuracy
  tolerance.
- Live particle centers must be strictly interior. Grazing or terminal contact,
  a second capture in the same step, unresolved ordering, an exhausted root
  budget, or an inconclusive coverage or passivity certificate rejects the whole
  step, leaving the published state unchanged.

## Capture law

The law is **passive instantaneous rigid-cloud-to-isolated-plate**. When a cloud
center reaches a wall, the particle first completes its final electric
half-kick, then the whole cloud, including any tail that already overlaps the
plate, transfers to that plate. There is no gradual erosion, sheath, circuit,
emission, image force or transverse radiation. The wall receives the incoming
momentum `m*w*v` and kinetic energy `m*w*v^2/2`. Zero-weight tracers are
removed and counted but carry no charge, momentum or energy.

With canonical cumulative cloud charge `A` and wall targets `Bleft = 0`,
`Bright = 1`, removing the source adds an exact impulse `q*w*(Bside - A(wall))`.
This current moves the full signed charge `q*w` onto the chosen plate and
updates `Ex` through the ordinary current row; there is no voltage reset or
Gauss projection. Plate charges are exact rationals:

- `left_plate_charge`: the initial left-plate configuration (immutable);
- `free_left_plate_charge[]`: the current left-plate charge;
- `right_plate_charge[]`: the current right-plate charge.

Received wall energy is `Kcaptured + Wdeath`, where `Wdeath` is the signed work
done by the death current on the fields. A negative received energy rejects the
step, and so does a failed certified lower bound (see below). The wall impulse
ledger excludes conductor and background stress, so it does not imply total
plasma-plus-wall momentum conservation.

## Energy ledgers

| Field | Meaning |
|---|---|
| `last_transport_work[]` | exact signed work of the moving sources |
| `last_wall_work` | exact per-wall death-current work |
| `last_work[]` | rounded total of the two above |
| `last_energy_defect[]` | rounded `ΔK_live + K_captured −` transport work |
| `last_physical_energy_change[]` | rounded `Δ(K_live + U)` |
| `last_total_energy_defect[]` | rounded `Δ(K_live + U) +` received wall energy |
| `last_field_energy_defect[]` | exact `ΔU +` total source work |

Captured kinetic energy, electrical work and received energy are kept as separate
exact last-step and cumulative per-wall ledgers. No defect is forced to zero.

## Particles, restart and archives

Survivor compaction is stable: particle objects, component array identities,
`q/m`, weights, ids and tags of survivors are preserved, and empty populations
keep their slot. Initial-minus-live counts and charges must equal cumulative
captures. External particle injection or resizing is not supported between
`init!` calls. One instance must not be stepped or mutated concurrently.

`save_checkpoint`, `load_checkpoint!` and `archive_run` use the tag
`:yee_absorbing_longitudinal_pic`, schema version 1 (no implicit migration from
other models). A checkpoint stores the configuration type and bits, fields, live
particles, both current plate charges, the initial source records, and the full
capture, certificate and energy histories. The last capture record, when present,
stores its exact elapsed time within the step and the external step index; it is
not an absolute timestamp. Archives use the shared container (version 4).

## Conditional capture certificate

The reference trajectory starts from this step's stored positions, velocities
and fields. Let `Qj = qj*wj`, `alpha_j = qj/mj`, `h = L/N`, `delta = stored_dx`
and `a_cloud` the cloud half-width. Cloud bounds give
`M = min(1/h, 1/a_cloud)`, `sum(g) <= 1/h` and `sum(abs(g')) <= 2/(a_cloud*h)`.
Before and after the capture, separately,

```text
E*=norminf(E0)+sum_initial abs(Qj)
Aj=abs(alpha_j)*delta*E*/h; Vj=abs(v0j)+Aj*tau
Jj=abs(alpha_j)*delta*((M/h)*sum_initial abs(Qk)*Vk
                              +2*E*/(a_cloud*h)*Vj).
```

Root gates isolate one true hit `t in [a,b]` with `0 < a <= s <= b < tau` and
`Delta = max(s-a, b-s)`; every other particle must clear both walls through `b`.
The measured predeath map (including snap and rounding) gives

```text
dxj=xminus,j-(x0j+s*v0j+s^2*a0j/2)
kappa_j=vminus,j-v0j-s*(a0j+a1minus,j)/2
rho_pre=Eminus-E0+Ipre,*
Xj=abs(dxj)+Jj*s^3/6+Vj*Delta  (survivors); Xcaptured=0
WX=sum_survivor abs(Qj)*Xj; eEpre=norminf(rho_pre)+M*WX
Dminus,j=abs(alpha_j)*delta*(eEpre/h+2*E*/(a_cloud*h)*Xj)
Bj=abs(kappa_j)+Delta*abs(a0j+a1minus,j)/2+b*Dminus,j/2+Jj*b^2/4.
```

`J` bounds apply only within a smooth epoch, never across the force jump at
capture. With represented mass `mu = m*w` and `ev = Bcaptured`, the step requires
`Ereceived >= eK + eW`, where

```text
eK=mu*(abs(vminus)*ev+ev^2/2)
eW=delta*sum(abs(Ideath,*))*eEpre
   +abs(delta*sum(Ideath,*(Eminus-Ideath,*/2))-Wdeath).
```

After capture, fresh gathers give survivor acceleration errors, and every
survivor must clear both walls over the enlarged remainder `[tau-b, tau-a]`.
These are conditional one-step bounds, not a whole-run accuracy or stability
claim. The implementation lives in
[`yee_absorbing_longitudinal_pic.jl`](../src/models/yee_absorbing_longitudinal_pic.jl)
and the shared remainder maps in
[`yee_impact_longitudinal_pic.jl`](../src/models/yee_impact_longitudinal_pic.jl).
The [reflection contract](BOUNDED_EVENT_COVERAGE_CONTRACT.md) has different
premises and does not certify this capture law.

## Tests and scope

[`test/models/yee_absorbing_longitudinal_pic.jl`](../test/models/yee_absorbing_longitudinal_pic.jl)
replays a capture at either wall in exact arithmetic with all its ledgers. It also
measures the order in time and the error bounds, continues a run from a file and
checks the refused captures. The steps without a capture are tested in
[`test/models/yee_longitudinal_pic.jl`](../test/models/yee_longitudinal_pic.jl). Multiple captures
per step, general material absorption or emission, transverse walls, and
relativistic, device or distributed execution are not supported. Status is
tracked in [package status](OPENCODE_PACKAGE_STATUS.md).
