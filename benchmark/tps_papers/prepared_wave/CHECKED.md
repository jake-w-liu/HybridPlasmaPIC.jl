# Checked fresh preparation → wave result (nominal seed 744)

These are **new nonlinear runs**, not the published/supplied positive-seed continuations. The only particle observations used for the initial condition are the two `τ=160.1125` marginal records from the checked v2 preparation. The independently generated 3V force is a *post-run* comparator. Procedures, CLI and trust roots are described in [README.md](README.md); generated states and tables are private evidence, not repository fixtures.

| Fixed experiment, `160.1125 → 160.155` | History | Reset |
|---|---:|---:|
| Accepted plasma steps (one Julia + one BLAS thread) | 2671 | 2535 |
| Initial `Σ|E_m|²`, both | `1.0000e-16` | `1.0000e-16` |
| Final `Σ|E_m|²` | `3.76844048e-12` | `9.24510920e-31` |
| Signed additional work (`work − reference`, measured by stage integral) | `+4.89251256e-8` | `+2.17074752e-14` |
| Same quantity via difference of the two kinetic/field budgets | `+4.89231877e-8` | `−7.08457590e-13` |
| Numerical floor (resolution requires `100 × floor`) | `1.92552489e-12` | `1.0000e-12` |
| Signed last-step additional field, `Ehat` | `−2.77970929e-4` | `−3.90177510e-10` |
| Conditional non-inertial work, same causal current, `h=.0025` | `1.31572542e-4` | `6.66999968e-5` |
| Endpoint conditional mechanical field, `h=.0025` | `−3.05912090e-2` | `−1.95443138e-2` |
| Additional / non-inertial work (fraction, **not percent**) | `3.71849057e-4` | **not resolved; no ratio** |
| Additional / (non-inertial + wave-free reference work) | `4.46436126e-6` | not reported |
| Last additional / endpoint mechanical field | `9.08662777e-3` | not reported |

Both use four harmonics initially, eight evolved positive harmonics, 16,385 nodes/species, 35,322 weighted passive beam nodes, `K1=.04`, `ν*/ωpe=4.194053105627799e-8`, `dtmax=400`, `CFL=.8`, exact source corner `160.15` and the same causal physical current. The fresh history-derived `D_e=2.75923105e-8`, reset `D_e=2.75907397e-8`, follow the measured distributions; they were not made equal by tuning. The independent beam/ambient moment audit used `I_e=-0.5831115098828502`, observed maximum initial Gauss error `6.50e-20`, moving-current residual `4.66e-24` and beam-seed discrepancy `8.24e-24`. The two branches share every initial modal coefficient byte and differ in their background. Their strict initial ambient phase bounds are positive even in the tails. End-of-run ion lower bounds are **slightly negative** (`−1.28e-32`, `−1.22e-32`), within the declared `−2e-12` numerical tolerance; no clipping or strict endpoint positivity claim.

The retained wave initially decays, then grows. The maximum endpoint `|δf_e|/F_ref` on the reported phase-space panel is `1.37280e-3` (reset `1.31761e-12`). The independently reconstructed manuscript-phase surfaces differ from the reported surfaces by at most `2.17e-19`; final Gauss residual is at most `2.37e-17`, largest independently checked current discrepancy `1.78e-15`. Independent advection/inflow characteristics reproduce both reference profiles to `3.22e-8` of peak or better. Separate two-node Gaussian quadrature on the whole time interval reproduces the three conditional work/field rows within `3.47e-18`. The reset's two differential work estimates have **opposite** signs below the floor; there is no physically resolved reset sign.

The conditional fields at `τ=(160.1125,160.135,160.15,160.165)` bracket the measurement window; no last observation is relabelled as the endpoint. Both branches have `(N_e,N_i)` of `(204847,210487)`, `(205817,210487)`, `(206464,210487)`, `(206466,210487)`, with different force samples and receipts. Each uses 96 independent conditional ion draws per electron, with common pair choices across the three finite collision steps. See the bound raw reports for the quadrature and marker sampling-error estimates; the pair is one preparation realization, not a population uncertainty interval. Mechanical work is not the wave-free Vlasov work. The dimensional signed history measurement is `8.10581e-10 J m⁻³` (unit `0.016567788 J m⁻³`); these are fixed-window model results, not evidence of saturation, long-time transport, or convergence across fresh preparations.

Private evidence root: `/private/tmp/tps-development.tSdZTQ/prepared-wave/`. `pair/pair.toml` SHA-256 `b91a151f8cac1eb581cb7a997d694cdcb68fa99c161954fdce59775a25412b0b`. Wave `complete.toml` SHA-256 history `f5234e8a0de235bae3bdd8888bca1e7b9215068f48c877bc8486eb33bec884bd`, reset `babe3804e24f61f33498fcdccafc2ffb08f9f27185b775904b8eeae31a6742c7`. Corresponding `products-{history,reset}/complete.toml` SHA-256 `f216bb7844e80f571dfc537eae03a1415eaa15f726366b9025b34bc9d358136a`, `eee9b1b3a5390e16afb94c315800661911a7976bcb49a5d27c57830fd7671534`. Check `verified-seed-final.json`, `verified-{history,reset}-final.json`, `final-tests.log`, `negative.log`, `negative-science.log`. The two full waves were generated with `2f4592f6dc202ac17af3a7664afe3e54156dfc84`; later changes confined the optional resume path and expanded verification/postprocessing, not the numerical wave or seed.
