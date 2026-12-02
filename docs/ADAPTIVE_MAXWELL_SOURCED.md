# Charge-conserving adaptive Maxwell

`AdaptiveMaxwellSourced` evolves the same fixed 3D adaptive Yee topology and
positive field Hodge as [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md).
The model owns the synchronized electric edge integrals, magnetic face fluxes,
and extensive nodal charge. Source data are current impulses integrated over
one field step. Supply `AdaptiveYeeCurrent(topology, q_before, q_after, impulse)`
to `step_maxwell!(model, h, current)`. The model checks the supplied starting
charge and the exact identity `q_after - q_before = Gᵀ impulse` on every node.
Calling the step without a current keeps the prescribed charge fixed.

`init!(model, electric, magnetic, charge)` starts a fresh phase. The specified
bulk Gauss discrepancy remains visible, and fully periodic topology requires
exact total neutrality. The homogeneous PEC wall constrains tangential E and
normal B. Nodal source charge on a wall remains part of the continuity ledger.
Induced conductor charge is reported separately. Impulses on constrained wall
edges are accounted for by continuity, while the reciprocal Ampère step and
field work use the free electric edge block.

The electric drift subtracts the edge impulse from the dual Ampère load.
Before rounding, the step checks that bulk electric Gauss changes by exactly
the charge change and that the field's modified energy changes by
`-(E_before + E_after)ᵀ impulse / 2`. Diagnostics report signed work into the
prescribed current, publication roundoff work, represented fields and the
bulk Gauss discrepancy. Fixed-step stability uses the vacuum bound for the
homogeneous evolution.

The sourced checkpoint and archive kind stores the complete synchronized
field record, nodal charge, and last current work. Load requires the original
topology, speed and precision and validates the fixed clock before publication.
The caller supplies subsequent source impulses.
