# Crank–Nicolson field advance for the 3-D perpendicular shock

`step_shock3d!(sh, ps, dt; field_method = :cn)` advances the magnetic field of
`PerpShock3D` with a converged trapezoid step instead of RK4. The particle push,
wall/periodic/absorbing boundaries and moment deposition are unchanged.

## Equation and solve

Each of the `NB` field substeps of length `h` freezes the deposited bulk
velocity `u` and solves the trapezoid rule for the reduced induction equation
`∂t B = L B + b`:

```
L B = -∇×(-u×B + η ∇×B) - (τ/H_nx) S B,    b = (τ/H_nx) B0 S ẑ,
(I - h/2 L) B¹ = (I + h/2 L) B⁰ + h b,
```

where `x` uses the SBP-(2,1) derivative with norm `H`, `y` and `z` use Fourier
derivatives with the Nyquist mode zeroed, and `S` selects the `x = Lx` face.
Hall terms stay in the particle electric field only.

Restarted GMRES starts from `B⁰` and targets half the tolerance. Acceptance uses
a fresh true residual `‖(I - h/2 L) B¹ - rhs‖₂ ≤ cn_atol + cn_rtol ‖rhs‖₂`;
an initial state already within tolerance is accepted without iterating.
Nonzero time steps and nonzero CN tolerances must remain nonzero at the
grid precision. The step rejects a lost value before staging any particles.
Nonfinite norms, tolerances or solutions raise `ShockCNConvergenceError`.
The whole step runs on the workspace trial copy, so any failure leaves the
caller's shock and particles bitwise unchanged.

## Workspace and Fourier cache

`ShockCNWorkspace(sh, ps; memory)` holds the trial shock and particles, the
GMRES storage, three solver vectors, and a transverse Fourier cache:

- one complex spectrum the size of the grid;
- in-place forward and inverse FFT plans along `y` and `z` (default
  `ESTIMATE` planning), created once and bound to that spectrum;
- the wavenumbers `2πm/L` along `y` and `z` with the Nyquist entry zeroed.

Every operator application in a CN solve takes its eight transverse
derivatives through the cache, so no spectrum is allocated and no plan is built
per derivative. Each solve computes the wavenumbers from the current `Ly`/`Lz`,
so the transverse periods may change between steps. A workspace for another grid
size raises a `DimensionMismatch`. RK4, `compute_E3d!` and
`magnetic_divergence3d` keep the uncached per-call transforms.

Both derivatives share their wavenumbers and the code around the transforms.
Results agree to FFT roundoff; bitwise equality is expected but not promised,
because FFTW may choose different kernels for different buffers.

The workspace holds no checkpoint state or history between steps. One workspace
serves one task at a time. Keep its arrays separate from one another and from
the caller's shock and particles. The step checks the field, geometry, Fourier
and solver dimensions and rejects shared storage before copying any state.
`deepcopy` creates an independent spectrum and new plans for the copy.

## Regression coverage

[`test/initial_conditions/shock_cn.jl`](../test/initial_conditions/shock_cn.jl) compares a
step with a dense trapezoid that is assembled independently. It also covers changed
transverse periods, copied workspaces, a solve that does not converge and the allocations of
the cached operator.

[`benchmark/shock_cn_steps.jl`](../benchmark/shock_cn_steps.jl) compares
whole-step time and allocation with the `ce52836` CN baseline. At `4abd3821` the
[states agreed bit for bit](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50474677555)
and a step allocated 0.21, 0.63 and 1.58 MB instead of 6.65, 20.7 and 52.1 MB on
32×8×8, 48×15×9 and 64×16×16 cells. It also took 22.5, 73.4 and 196.7 ms instead of
8.15, 21.7 and 64.4 ms, because the whole-batch Boris bound rejects a thermal shock
population and each particle then took the double-double check. A first-order check now
precedes it ([CPU Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md)). At `438544a3` the
[states still agreed bit for bit](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50479262393)
and steps took 5.37, 17.9 and 54.3 ms, against 6.26, 17.4 and 49.9 ms for the baseline on
the same runner. The largest grid is therefore still 9% slower than the baseline.

[`implicit_time_to_error.jl`](../benchmark/implicit_time_to_error.jl) compares the implicit
step with explicit Runge–Kutta parts for one stiff diffusion step. In
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51395581843) Crank–Nicolson had the order 2.00 and reached the errors 0.1, 0.01
and 0.001 in 0.077, 0.095 and 0.15 s. Runge–Kutta is unstable below 16 parts. With 16 parts it
took 0.048 s and had an error of 1e-6, so it is the better choice for this stiffness.
