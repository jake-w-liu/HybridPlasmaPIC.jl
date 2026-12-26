# Validation Suite

This folder holds reproducible validation cases for `HybridPlasmaPIC.jl`.
Each case compares package output against an analytical, published or
independently computed reference and writes CSV/PDF artifacts for review.

## Running

```sh
julia --project=validation validation/run_validation.jl --quick   # default cases
julia --project=validation validation/run_validation.jl --all     # every discovered case
julia --project=validation validation/run_validation.jl --list    # id, quick/all, description
julia --project=validation validation/run_validation.jl --case 18_hybrid_ion_acoustic_dispersion
```

With no selection flag the runner runs the quick (default) cases. `--case <id>`
can be repeated and runs exactly the named cases. `--quick` and `--all` are
mutually exclusive. `--artifact-dir <dir>` moves the summary output, and
`--no-plots` skips plotting. The runner exits with status 1 if any metric
fails.

`validation/Project.toml` includes `HDF5`, `MPI`, `PencilArrays` and
`PencilFFTs`, so the extension cases run when the suite is launched with
`--project=validation`.

## Layout and artifacts

The runner discovers every subfolder that contains a `run.jl`. Each case folder
has:

- `README.md`: what is tested, the reference, and the fixed acceptance limits;
- `run.jl`: the case runner, which defines `VALIDATION_CASE`;
- `plot.jl`: the case plotter;
- `artifacts/`: the generated CSV/PDF files.

Suite results go to `validation/artifacts/validation_summary.csv` and
`validation_metadata.csv`. With a custom `--artifact-dir <dir>`, case
artifacts go to `<dir>/<case_id>/artifacts/`. All generated artifacts are
gitignored. At the start of each run the runner deletes top-level `*.csv` and
`*.pdf` files in the summary folder and in every discovered case's artifact
folder, so the outputs always match the current selection. Subdirectories
are not touched.

## Implemented Cases

| id | model path | comparison reference | default |
| --- | --- | --- | --- |
| `01_analytic_poisson_2d` | 2D electrostatic spectral Poisson solve | exact Fourier-mode electric field | quick |
| `02_analytic_hall_mhd_continuity` | Hall-MHD continuity RHS | exact advected density wave RHS | quick |
| `03_analytic_spectral_operators` | Fourier derivative, gradient, divergence, curl, projection, Laplacian | exact trigonometric derivatives and vector identities | quick |
| `04_particle_push_collision_boundaries` | Boris pusher, periodic/reflecting boundaries, BGK collisions | magnetic-speed invariant, exact boundary maps, momentum/energy conservation | quick |
| `05_particle_coupling_diagnostics` | particle deposition/gather, density, pressure tensor, velocity histogram | partition of unity, CIC linear reproduction, adjoint identity, exact centered pressure, weight conservation | quick |
| `06_boundary_loading_kdv_smoothing` | open absorbing boundary, loading/weights, flux injection, binomial smoothing, KdV | exact compaction/cold flux, transfer function, analytic `sech^2` soliton | quick |
| `07_closure_budget_filter_diagnostics` | electron pressure evolution, energy/work budgets, pressure tensor/strain, power spectrum | exact manufactured fields and budget arithmetic | quick |
| `08_metrics_loadbalance_validation` | particle work, mixed SBP/Fourier residual, sorting, load balance, memory estimate | uniform-field work identity, residual convergence, exact cell/load arithmetic | quick |
| `09_normalization_migration_io` | unit normalization, logical rank layout/migration, checkpoint/restart | inverse unit maps, exact rank geometry, migration invariants, bitwise restart | quick |
| `10_io_metadata_archive_validation` | metadata, portable field dumps, async save, run/archive containers, sampled particle dumps | exact roundtrip and checksum/oracle equality | quick |
| `11_api_contract_regression_validation` | exported API contracts, FD/spectral helpers, provenance IDs, RH solver, diagnostic reductions, restart/reference helpers | deterministic contracts, SBP identity, Fourier derivative, RH conservation residuals, exact roundtrips | quick |
| `12_model_runtime_smoke_validation` | Ohm/Faraday, moment construction, pusher equivalence, electrostatic PIC, Hall-MHD, 1D/2D/3D shock init/step | exact field identities, uniform equilibria, single/multi-species equality, finite zero-step shock contracts | quick |
| `13_threaded_backend_api_validation` | threaded deposition/density, CPU backend storage, memory telemetry, extension API fallbacks | serial deposition/density references, exact CPU particle roundtrip, extension contract behavior | quick |
| `14_parallel_backend_extension_validation` | extension metadata, CPU backend, pencil decomposition, local halo exchange, MPI single-rank smoke | exact contracts/ranges/halo arrays, MPI `COMM_WORLD` size-1 when loadable | quick |
| `15_mpi_single_rank_validation` | MPI.jl `COMM_SELF` reductions, staging, moments, migration, halos, checkpoint/restart | serial moment/reduction references and exact one-rank roundtrip invariants | quick |
| `16_pic1d_hdf5_extension_validation` | `Electrostatic1D`, `EMPIC1D`, mobile/subcycled PIC, HDF5 extension | 1D Poisson exact field, discrete charge conservation, HDF5 dense-array roundtrip | quick |
| `17_distributed_fft_roundtrip` | PencilFFTs/PencilArrays extension | serial FFTW reference and inverse roundtrip | quick |
| `18_hybrid_ion_acoustic_dispersion` | hybrid PIC linear ion-acoustic wave | analytic `omega = k sqrt(Te)` | all |
| `19_integrator_camcl_semiimplicit` | CAM-CL hybrid integrator and semi-implicit whistler integrator | ion-acoustic dispersion, hybrid-stepper frequency, CN/Euler amplification factors | all |
| `20_empic_transverse_dispersion_2d` | 2D electromagnetic PIC transverse wave | analytic `omega^2 = omega_pe^2 + c^2 k^2` | all |
| `21_published_preisser2020_summary` | bundled hybrid shock reference oracle | scalar summary from Preisser et al. Zenodo DOI `10.5281/zenodo.3697360` | quick |
| `22_shock_spacecraft_diagnostics` | shock-front, crossing, boundary-flux, frame-transform, and synthetic-spacecraft diagnostics | constructed shock/particle/spacecraft references | quick |
| `23_shock_multidim_ramp_validation` | 2D/3D constructed shock surfaces, 3D `div B`, initial tanh ramp | constructed front positions/spectrum, uniform `div B`, analytic tanh field | quick |
| `24_shock_driver_sweep_validation` | 1D shock sweep/convergence drivers and 3D campaign/dimension-comparison wrappers | flux-freezing, mass conservation, convergence threshold, and low-cost driver contract checks | all |
| `25_leroy1982_perp_shock` | perpendicular shocks of Leroy et al. (1982) | [Two boundary comparisons](25_leroy1982_perp_shock/README.md#two-complete-comparisons) each pass 23/24 checks. The Mach sweep uses the published 2–10.2 interval. | all |
| `26_hellinger2002_resolution` | perpendicular-shock resolution sweep | published maximum-gradient resolution trends | all |
| `27_nhds_dispersion_comparison` | independent Hall-MHD eigenvalue oracle | pinned NHDS kinetic dispersion; does not evolve the production solver | all |
| `28_hybridvpic_perp_shock` | perpendicular shock of the hybrid model | the same equations in the pinned Hybrid-VPIC: speed, compression, overshoot, resistivity and mean profiles in the frame of the front, on two grids | all |
| `29_firehose_instability` | anisotropic hybrid ions | unstable/stable threshold; growth rate, frequency and ion response of single waves against the kinetic dispersion relation | all |
| `30_ion_cyclotron_instability` | anisotropic hybrid ions | ion-cyclotron threshold; the same comparison of single waves with the kinetic dispersion relation | all |
| `31_weibel_instability` | counterstreaming electromagnetic PIC | field-energy growth versus a nonstreaming control | all |
| `32_magnetic_reconnection` | hybrid Harris sheet | mode growth versus a uniform-field control; reconnected flux against the resistive, hyperresistive and inertial terms of Ohm's law at the X and O points | all |
| `33_raycon_paper_validation` | ray propagation and mode conversion | exact Tracy identities and figure-derived Jaun targets | all |
| `34_production_parallel_dispersion` | evolved cold parallel hybrid/Hall waves | independent continuum/discrete equations, signed frequency/rate fits and refinement | all |
| `35_production_oblique_hall` | evolved oblique periodic Hall-MHD waves | independent fluid branches, signed complex-history frequency/rate fits and fourth-order time refinement | all |
| `36_production_oblique_kinetic_empic` | evolved 2D oblique electromagnetic Maxwellian electron waves | independent Vlasov–Maxwell orbit roots, signed damping and held-out polarization | all |
| `37_production_electrostatic_kinetic_damping` | evolved 1D electrostatic Langmuir and mobile-ion ion-acoustic waves | independent Maxwellian susceptibility roots, signed damping fits, refinement, recurrence and mass-ratio trend gates | all |
| `38_production_thermal_weibel` | stationary unmagnetized bi-Maxwellian electrons in Fourier EMPIC | independent Vlasov–Maxwell growth pole, held-out electric/current polarization, refinement and isotropic control | all |
| [`39_production_mobile_whistler`](39_production_mobile_whistler/README.md) | parallel electromagnetic whistlers with live ions at mass ratios 16 and 64 | kinetic damping, signed frequency, held-out polarization, seed and refinement checks | all |
| [`40_warpx_plasma_slab`](40_warpx_plasma_slab/README.md) | electromagnetic PIC between two collecting plates | the pinned code WarpX: remaining charge, potential, temperature, density and a cavity wave while the plasma drains, on two grids | all |
| [`41_open_hall_shock`](41_open_hall_shock/README.md) | resistive perpendicular shock of the open Hall model between a reflecting wall and a reservoir | the separate model `PerpShock` and the jump conditions; refinement of mesh, step, markers and births, and the energy that the scheme creates | all |
| [`42_preisser2020_oblique_shock`](42_preisser2020_oblique_shock/README.md) | oblique shocks with protons and He++ in the open Hall model | published data of Preisser et al. (2020), Zenodo DOI `10.5281/zenodo.3697360`: speed of the front and mean profiles of the field and both densities, including [local alignment](42_preisser2020_oblique_shock/README.md#locating-the-front-in-each-strip) | all |
| [`43_slab_temperature_gradient`](43_slab_temperature_gradient/README.md) | temperature-gradient instability of the gyrokinetic slab | the linear full-f equations, solved separately: frequency, growth rate, shape and heat flux of the mode, on two meshes and with refined step, markers, velocities and rings | all |
| [`44_toroidal_annulus_walls`](44_toroidal_annulus_walls/README.md) | hybrid plasma between the walls of a toroidal annulus | the linear cold Hall equations between conducting walls, solved separately: velocity, field and order of three waves in circular and shaped sections; a rigidly rotating gas between diffuse walls: density, velocity and temperature | all |
| [`45_open_hall_shock_plane`](45_open_hall_shock_plane/README.md) | the shock of case 41 in a plane with the whole Hall term | the jump conditions; refinement of mesh, step, markers and births, and the energy that the scheme creates | all |
| [`46_oblique_shock_mesh`](46_oblique_shock_mesh/README.md) | the shock of case 42 on cells of half the width | the published data and the run on the published cells | all |
| [`47_collisional_relaxation`](47_collisional_relaxation/README.md) | protons, He++ and fluid electrons of the collisional hybrid | the Landau equation of the ions and the equations of the drifts, solved separately: temperatures, fourth moments and drifts, with refined step and markers | all |
| [`48_collision_split_order`](48_collision_split_order/README.md) | waves with friction in the electrostatic, electromagnetic, coupled and hybrid models with Coulomb collisions | the exact mean of the waves on the same grid: order in the time step of the one-sided and two-sided splits, with equal and unequal steps and both angle laws; the Landau equation of case 47 for the angle laws at a real collision rate | all |
| [`49_reaction_statistics`](49_reaction_statistics/README.md) | electrons that ionize, scatter and recombine in a uniform gas | rate equations, kinematics and conserved sums, solved separately: thresholds, rates, directions and energies after single batches; an avalanche with a finite gas, cooling, equilibrium and recombination | all |
| [`50_coupled_error_control`](50_coupled_error_control/README.md) | electromagnetic steps whose intervals follow an error estimate, in plasmas whose particles cross many cells | the same equations with continuous time, solved separately: order in the step and in the tolerance, the error of single intervals, and continuation in a new process | all |

Quick cases use deterministic inputs. Each `all` case README documents its
initialization, reference assumptions and fixed acceptance limits. Cases
34–39 fit signed frequencies and rates to complex histories from the production
solvers and report conditional fit errors separately from discretization and
correlated-particle uncertainty. Cases 36–39 preserve every attempt in
its own `run_<UTC time>_<suffix>` subdirectory.

## Tests of the tools

`validation/test` checks the references, fits and receipts that the cases
share. The workflow "Physics validation cases" runs these tests before every
case, and alone if its group is `tools`:

```sh
julia --project=validation validation/test/runtests.jl
```

## Plotting

Unless `--no-plots` is given, `run_validation.jl` runs
`validation/plot_validation.jl` in Julia's shared environment for the selected
cases. To replot existing artifacts, repeating `--case` for a subset:

```sh
julia --project=@v#.# validation/plot_validation.jl --artifact-dir validation/artifacts --case 01_analytic_poisson_2d
```

The plotter requires a global `PlotlySupply` at exactly `1.8.0` and stops
otherwise. It uses PlotlySupply's high-level constructors without overriding
the package template or axis styling, and records the version, path and
active template in `plot_metadata.csv`. `validation/test/plots.jl` tests the
selection of the cases in the same environment.

## External Open-Source Cross-Checks

Cases 27 (NHDS) and 28 (Hybrid-VPIC) build their external references from
the pinned revisions in [`reference_sources.toml`](reference_sources.toml)
through [`reference_provenance.jl`](reference_provenance.jl). The needed
toolchains (Fortran compiler and make for NHDS; MPI compilers, CMake and an
MPI launcher for Hybrid-VPIC) must already be installed. A missing or failed
reference build is reported as a failed metric, not skipped. A cached build
is reused only when its recorded source, tools, inputs and outputs still
match; changed or corrupt attempts are kept for inspection.

Case 27 compares eigenvalues. Case 34 measures production solver histories.
The [case 39 NHDS campaign](39_production_mobile_whistler/README.md#matched-nhds-comparison)
compares production whistler fits with an independent kinetic angular scan. To compare solver cost at matched physical error, use the
[error-matched campaign scorer](ERROR_MATCHED_CAMPAIGN.md).

## Gates of the wave cases

Record of P25 for the [gates of every package](../docs/OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
All cases ran at `6f4afb79`, followed by full CI at `f5f4c400`.
After `7b0915d5` strengthened the [electrostatic storage checks](../src/models/electrostatic.jl),
the December 26 repeat at `e7d90544` included the following jobs.

| Hosted group | Cases | Passing checks |
| --- | --- | ---: |
| [Fluid waves](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933596754) | 18, 19, 20, 34, 35 | 1,083 |
| [Kinetic EM waves](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933593520) | 36, 38, 39 | 1,065 |
| [Electrostatic damping](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933590360/job/160573543889) | 37 | 964 |
| [External references](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933599882) | 27, 28, 39 with NHDS | 482 |

The 12 jobs reported 3,594 passing checks and no failed or skipped metrics.
The count includes both runs of Case 39 and the 90 checks of the Case 28
shock comparison with Hybrid-VPIC.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | The README of each case states equations, units, branch, sign and limits. |
| G2 architecture | pass | One fit in `mode_history.jl` serves the production cases 34 to 39 and never receives theory. |
| G3 discriminators | pass | Tests of the fit detect a drifting frequency, a changing rate and a second mode, and refuse phases that are sampled too rarely. |
| G4 independent result | pass | Cases [18, 19, 20, 34 and 35](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51270655004), [36, 38 and 39](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51270660084), [37](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51270664413) and the [NHDS comparisons](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51270669469). The kinetic roots of cases 36, 38 and 39 were found again with separately written dispersion functions and agree to at least 7 digits. |
| G5 failure | pass | The tests of the tools refuse undersampled, vanishing and nonfinite histories. A failed fit counts as a failed check. |
| G6 persistence | pass | Case 36 continues a run from a file. Every attempt of cases 36 to 39 keeps its own directory. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51282570926) at `f5f4c400`. |
| G8 backends | not applicable | The cases run the serial solvers. |
| G9 resources and review | pass | The review compared fits, windows, seeds and references with the text of each case and repeated the reference roots. |
| G10 documentation | pass | This guide and the README of each case. |
