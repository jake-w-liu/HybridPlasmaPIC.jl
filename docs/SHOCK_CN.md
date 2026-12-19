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
Nonfinite norms, tolerances or solutions raise `ShockCNConvergenceError`.
The whole step runs on the workspace trial copy, so any failure leaves the
caller's shock and particles bitwise unchanged.

## Workspace and Fourier cache

`ShockCNWorkspace(sh, ps; memory)` holds the trial shock and particles, the
GMRES storage, three solver vectors, and a transverse Fourier cache:

- one complex spectrum the size of the grid;
- in-place forward and inverse FFT plans along `y` and `z` (default
  `ESTIMATE` planning), created once and bound to that spectrum;
- the `y`/`z` multipliers `2πm/L` with the Nyquist entry zeroed, and the
  `(Ly, Lz)` they were built from.

Every operator application in a CN solve takes its eight transverse
derivatives through the cache, so no spectrum is allocated and no plan is built
per derivative. Each solve first checks the cache dimensions against the grid
(`DimensionMismatch`) and recomputes the multipliers from the current `Ly`/`Lz`,
so consistent changes of the transverse periods between steps are supported. A
derivative requested with a period that differs from the recorded one raises an
`ArgumentError`. RK4, `compute_E3d!` and `magnetic_divergence3d` keep the
uncached per-call transforms.

The cached multipliers are computed by the same expression as the uncached
derivative, and the transform sequence is the same. Results agree with the
uncached derivative to FFT roundoff; bitwise equality is expected but not
promised, because FFTW may choose different kernels for different buffers.

The workspace is scratch, never checkpoint state, and holds no history between
steps. One workspace serves one task at a time. Workspace validation rejects
cache arrays that alias the solver vectors, either shock, or either particle
set. `deepcopy` gives the copy its own spectrum and newly created plans, so
neither copy depends on plans destroyed with the other.

## Regression coverage

`test/test_shock_cn.jl` compares the solve with an independently assembled
dense trapezoid, analytic Fourier modes, restart and transaction behavior.
`test/test_shock_cn_fourier_cache.jl` compares the cached derivative and
operator with dense Fourier-series matrices. It also covers period refresh,
stale-cache rejection, `deepcopy` independence, dimension admission, and
operator allocation below one spectrum against the uncached path's eight.

The [solver tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50465611593/job/155715447803) and the [cache tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50465611593/job/155715447932)
passed at `24a790c0`. [`benchmark/shock_cn_steps.jl`](../benchmark/shock_cn_steps.jl) compares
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
