# Adaptive Yee Hall density from ion paths

Pass `AdaptiveYeePathIonDensity(background)` in the density argument of
`adaptive_yee_hybrid_step` to use live ion residence on the fixed fully
periodic mesh. Supply a finite, strictly positive stationary charge density
as a scalar or a vector in canonical leaf order. A scalar applies to
every leaf. The constructor owns the exact background values.

For a trial of duration `h`, use its actual lifted ion trajectories from
the same stored electric and midpoint magnetic fields as the
[coupled Hall step](ADAPTIVE_YEE_HYBRID_STEP.md). Let `f[p,ℓ]` be the
fraction of the represented path of ion `p` spent in leaf `ℓ`. With
represented macrocharge `q[p]` and exact leaf volume `V[ℓ]`, the closure
uses

```text
Q_live[ℓ] = Σ_p q[p] f[p,ℓ]
nq[ℓ]     = background[ℓ] + Q_live[ℓ] / V[ℓ]
```

The deposition visits the exact periodic seam and conforming fan intervals
once for both residence and Whitney edge impulse. Each piece contributes
the product of its seam interval fraction and its fan interval fraction.
Its leaf is the owner selected by the canonical fan traversal, including
for a path on an interface. A stationary ion contributes its entire
charge to the leaf selected by canonical point ownership. Wrapped
endpoints alone are insufficient to determine residence, so the
deposition traverses every signed winding of the lifted path.

The moving fractions must be positive and sum exactly to one for each
ion, even when its charge is zero. The signed leaf charge sum must agree
with the ion macrocharge sum and with each endpoint's total deposited
nodal charge. Empty leaves retain the background. A leaf with signed
live charge is admitted only if the total density remains strictly
positive. The background enters the density of the Hall row and carries
no moving ion impulse.

Every coupled trial uses its own residence density with its own weak
ion current rate, the canonical edge impulse divided by `h`. Acceptance
regenerates both from the same paths. The original edge and face
residuals and signed work receipts then use that Hall row. A zero step
computes the density of the stationary paths and skips Hall evaluation.

The opt-in result adds the exact vectors `ion_charge_density` and
`live_leaf_charge` in canonical leaf order. Passing a scalar or vector
directly still selects the original prescribed-density step.

For repeated evolution, pass the same policy to the
[persistent hybrid model](ADAPTIVE_YEE_HYBRID_PIC.md). Its schema-2
checkpoint and checksummed archive replay the accepted live density
and Hall transition against the matching stationary background.

## Qualification

Hosted validation remains pending. Compare exact residence against an
independent leaf intersection reference, with unequal coarse/fine
volumes, an interface-aligned path, stationary and empty populations,
and both signs of a periodic winding. Verify signed and neutral charge,
rejection of nonpositive total density, unchanged legacy current and
result shape, and independent reconstruction of the accepted Hall edge,
face and work residuals using the returned density.
