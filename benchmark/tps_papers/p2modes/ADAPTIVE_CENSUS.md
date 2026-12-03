# Separate native P2 bounded count from the first measured level

This is a **different physical contour experiment**, not a finish flag for the
existing serial dyadic sweep or its optional *finished-source* extension. It
asks how many poles of the coarse P2 operator lie in the CCW rectangle
`[.024,.075] + i[.8,1.05]`, for open EM, open ES, and the same X mirror at
`r_X=-.9` with return delays `0` and `1.78`. It takes no reference counts,
identified poles, interpolated log-determinants or model fits as generation inputs.

## What is inherited, and what is measured anew?

* **One complete producer level**, not a prefix extrapolation. `base/` must
  contain the 60 original first-appearance node files and their byte-for-byte
  `level_0.toml`, covering `6/24/6/24` edges, once around the rectangle. Each
  node is bound to the original SHA ledger. The reader requires a separate,
  caller-supplied original directory and rechecks all 60 original node bytes
  and the producer's level record. It never needs a later dyadic node or
  `complete.toml`. The historical run predates in-producer SHA receipts: its
  *level record* is native producer output; its separate byte witness was made
  by an observer, not retroactively by the solver. New dyadic runs provide
  their own `node-sha256.tsv`.
* **Same physical operator.** The seed records the Table-I parameters and the
  SHA-256 of the two prescribed frozen optical bases. `model-source/` and
  `model-provenance.json` bind the evaluated functions, source equilibrium,
  basis/Green maps, orbit geometry, kinetic Galerkin response, cold DG/Hermite
  solver and exterior scattering to the base operator. Different source bytes
  or physical parameters require a distinct model identity. The isolated run
  used the sibling Julia sources at `cfae6c6`, not a second checkout or an
  archival response. Absolute determinants are those of the parity-projected
  full current closure plus the *separately tested* eliminated boundary.
* **New evaluations only.** A perimeter tick is an integer on `60*3^9` ticks.
  Base node `j` lies at `j*3^9`. New nodes trisect an existing interval. Each
  new tick has a nonintegral reduced **odd** denominator relative to a base
  interval, so it cannot coincide with *any* dyadic refinement, not only the
  finite 960-node cap. Lane `1+tick%2` owns it exclusively, once. Each frequency
  gets the actual dense kinetic matrix, lifted fields and return networks. The
  frequency's common orbit matrix and applicable field/trace maps are shared;
  cold response and parity are not equated. At every sector/network, a live
  vector orbit+cold action is compared with the projected matrix action and
  full-current parity is checked (both relative defects `<1e-9`).

## A finite calibration and stopping rule

1. Subdivide **every one** of the 60 base edges into thirds regardless of its
   apparent endpoint phase. This mandatory pass is 120 new physical evaluations.
   Every closed mesh has 12 absolute columns (boundary, minus, plus for four
   networks) and six controlled/open complex ratios (both delays and all three
   columns). Ratios use phase differences and differences of natural log
   magnitudes. No exponentiation of `log|det|`, no division of a phase by a
   dimensional frequency increment.
2. Recompute CCW principal increments, including last→first. Refine arcs with
   any `|Δarg| >= π/3` or a nonzero integer in the local `controlled − open −
   quotient` phase identity. For each *measured* trisection and all 18 columns,
   compare the three-child phase sum with the old parent phase. Any hidden
   integer turn triggers further sampling. So does a within-parent **backtrack**
   `Σ|Δchild| − |ΣΔchild| >= π/3` (it can have zero net winding), or either
   child's `log|det|` deviating by `>= log(3)` from its parent chord. Trisect
   flagged arcs and their immediate cyclic neighbours; never interpolate a
   missing value. Preserve the discovered hidden turns, cancellations and
   log-magnitude bends in the receipt.
3. Even after one mesh passes, challenge the peak phase arc and minimum log
   magnitude of **each varying column**, its adjacent arc(s), and six fixed
   locations spanning all four sides. Stop only at the first **two consecutive
   resolved, equal-count meshes**, with ratio = controlled − open, integer-turn
   residuals `<1e-9`, no unresolved parent diagnostics, and zero eliminated
   boundary counts. A nonzero ratio is allowed; the physical result must decide
   it. Limit: 768 new nodes, depth 9, at most 10 plans. Exhaustion is not a count.
4. A separate Python reader reconstructs this entire selection from raw inputs,
   rechecks physical identity, original seed and per-worker receipts, the two
   nested stopping meshes, phases and counts. Only **after that** does it read
   the fixed, SHA-pinned release: compare every collocated phase/log magnitude
   (`<1e-8`), independently unwrap its archived curves, and count individually
   identified bounded roots by current parity. Optionally recheck the eight
   native tracked coarse modes as a subset. A finite contour with calibration
   is numerical, not an analytic exclusion theorem for arbitrary structure
   below the smallest evaluated scale.

### New binary wire format (not the dyadic TOML reader)

`lane_{1,2}/p_TICK.bin` is exactly 352 bytes, little-endian: 8 ASCII bytes
`TPSACN01`, one signed 64-bit absolute tick, binary64 `γ,ω`, then networks
`em,es,mirror,delayed` in order. Each has `boundary,-1,1`; each column has
binary64 `principal_phase,logabs`; each parity additionally has binary64
`action_error,parity_leak`. Each immutable binary record has a producer SHA-256
in chronological order in its owning `points-sha256.tsv`. A round's `done_*.sha256`
binds its entire plan. Header, tick, physical coordinates, lengths, finite
values, lane identity, row order, missing/extra files, round metrics and all
hashes are checked. Hashes protect against accidents relative to the witnessed
bytes; they are not signatures against coordinated forgery of solver and ledgers.

## Physical result on the coarse grid

The count is **2 minus / 1 plus** for open EM, **2 / 2** for open ES, and
**2 / 1** for each mirror delay. All eliminated-boundary and controlled/open
ratio windings are zero. This is a count inside the stated rectangle only.
The solver used the 60 original measured coordinates and evaluated 326 new
ones. It found seven hidden column-turns during refinement. The last two
meshes (270 and 386 points) agreed, with largest phase increments of 0.879720
and 0.650817 radians, both below π/3. Post-solve checks matched 13 distinct
model/parity checkpoints and the eight freshly tracked coarse modes.

The **separate uniform sweep** exhausted 960 points with a 2.031559-radian
increment. It has no certificate. Its failed resolution test and the coarser
meshes' changing counts are part of the result, not discarded trials.

## Reproduce (integrated package)

Use a new evidence directory outside Git, one Julia and BLAS thread per lane.
`UNIFORM` is an original native dyadic **producer with a finished 60-node level**;
it may still be running. `FROZEN` is the prescribed output of `network_input.py`.
`ADAPT` must not exist and must be outside `UNIFORM`; `CERT` must be a new file
outside all inputs. `P=benchmark/tps_papers/p2modes`. Run from a package Git
checkout containing both original physical model revisions in `adaptive-source.toml`.

```bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
J=(julia --heap-size-hint=1150M --startup-file=no --compiled-modules=existing --project=.)
"$PY" -B "$P/freeze_adaptive_base.py" "$UNIFORM" "$FROZEN" "$ADAPT"
"$PY" -B "$P/adaptive_provenance.py" "$ADAPT" --git-model .
# The two numerical workers have disjoint ownership. The coordinator only reads
# their results and writes plans. Do not restart workers on a live experiment.
"${J[@]}" "$P/adaptive_lane.jl" "$ADAPT" 1 > "$ADAPT.lane1.log" 2>&1 & lane1=$!
"${J[@]}" "$P/adaptive_lane.jl" "$ADAPT" 2 > "$ADAPT.lane2.log" 2>&1 & lane2=$!
"${J[@]}" "$P/adaptive_coordinator.jl" "$ADAPT" > "$ADAPT.coord.log" 2>&1
wait "$lane1"; wait "$lane2"
"$PY" -B "$P/verify_adaptive_census.py" "$P2_ARCHIVE" "$ADAPT" \
  --uniform-source "$UNIFORM" --native-modes "$NATIVE_MODES" --output "$CERT"
```

`--git-model .` reads only the pinned module blobs from local Git, without a
checkout or network request. If those commits are unavailable, pass `--modules`
and `--kinetics` pointing to exact source exports instead. `--driver` can select
the original directory containing the two benchmark function fragments. The
physical lane rechecks all 11 source hashes and runs those bytes in a private
Julia module; it does not substitute the currently installed package. To move
an old witness separately, pass `--source-witness` to the freezer and verifier.
None of these commands writes into `UNIFORM`.

Success: exit 0, `schema=p2modes.calibrated-baselevel-census.v1`,
`native_method=native_level0_global_then_adaptive_trisection`,
`certifies_dyadic_census=false`. Refusal: exit 1, **no certificate**. There is
no prefix/corner mode and no conversion to `verify_full_census.py` success.

## Response/reader regression

`tps_adaptive_fixture.jl base NEW_ORIGINAL` makes an explicitly *analytic*
60-point base with closely spaced zeros. Freeze it with the same control file
and seal sources as above. Run `tps_adaptive_fixture.jl lane ADAPT 1|2` instead
of the physical lane executable; use the same native coordinator. The fixture
has known opposite-signed ratio counts, hidden turns, log-magnitude bends and
log magnitudes above 950. Check its binary response and negative controls:

```bash
"$PY" -B "$P/tps_adaptive_reader_test.py" "$ANALYTIC_ADAPT" \
  --uniform-source "$ANALYTIC_ORIGINAL" --analytic --archive "$P2_ARCHIVE"
# Re-run corruption controls against TEMPORARY copies of genuine physical files:
"$PY" -B "$P/tps_adaptive_reader_test.py" "$ADAPT" --uniform-source "$UNIFORM"
```

The valid analytic endpoint must fail **physical** release verification. Neither
its numbers nor the first-level producer receipt are a result of this experiment.
