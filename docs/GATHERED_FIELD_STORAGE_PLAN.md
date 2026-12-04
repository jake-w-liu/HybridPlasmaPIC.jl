# Gathered push storage

`push_gathered!(ps, E, B, dt; xmid)` treats gathered fields as fixed
inputs while writing particle positions and velocities. Each gathered
field has one-based particle axes. Read-only field components may share
storage with one another or with unchanged particle weights or metadata.
A field that overlaps a writable particle position or velocity is rejected
before any output changes. Disjoint views remain valid.

The CPU and Metal entry points use the shared
`_check_gathered_field_storage` preflight. It uses the particle storage
alias predicates and checks one-based axes before indexing. For example,
passing `reverse(v₁)` as an electric field over an overlapping velocity
vector would expose a previous particle's write to a later read.
[Storage preflight](../src/particles/boris.jl).
[Particle alias predicates](../src/particles/particle_set.jl).

## Midpoint output storage

When supplied, `xmid` provides one writable, one-based vector per
spatial coordinate. Each vector must be independent of particle storage,
gathered fields and other midpoint vectors. The preflight rejects known
read-only or special-store wrappers. A midpoint cannot share its
position output because the midpoint write can change the coordinate
used by the final drift. The default `xmid=nothing` has no midpoint
destination. The alias predicates cover admitted public storage and
known wrappers. Independently wrapped unsafe pointers are outside that
ownership contract.

Both push entry points revalidate particle storage after a caller may
have resized an individual component. Storage rejections precede CPU
mutation and Metal launch, including zero-step calls.

## Evidence and qualification

The historical field-input case on `0f78536` passed its exact-revision
CI and compiler review. The midpoint repair at `a79a07b` passed its
exact-revision CI with CPU and actual-Metal controls. Source fixtures
cover overlaps, unchanged public state after rejection, and valid
read-only sharing. These receipts describe those push boundaries.
[Field-input tests](../test/test_gathered_field_storage.jl).
[Midpoint tests](../test/test_gathered_midpoint_storage.jl).
[Actual Metal field tests](../test/test_gathered_field_metal.jl).
[Actual Metal midpoint tests](../test/test_gathered_midpoint_metal.jl).

The distinct empty native Metal wrapper observed in the midpoint
audit had no elements to overwrite. The tested alias outputs and resource
receipts do not imply a transaction for arbitrary custom storage.
The pre-consolidation records are retained in Git at `85fa93ec`.
