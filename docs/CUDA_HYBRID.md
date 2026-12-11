# Resident CUDA isothermal hybrid

`cuda_hybrid_stepper` builds a periodic, single-NVIDIA-device, D1/3V Float64
hybrid solver whose particles and fields stay resident on the GPU. Ions keep
all three velocity components; massless isothermal electrons supply the
quasineutral Ohm closure. Both transverse magnetic polarizations and Hall
evolution are included. The state is a `CUDAHybridStepper`, available after
`import CUDA`; the CPU `HybridStepper` is unchanged.

Status: host admission and extension loading run in CI. Execution on NVIDIA
hardware has not been qualified; it is tracked under P13 in
[package status](OPENCODE_PACKAGE_STATUS.md). No device trajectory, memory or
speed result is asserted here.

## Requirements

CUDA.jl 6.4.1 or a later 6.x, SpectralOperators 0.1.9 or a later 0.1.x,
Julia 1.12 or the latest stable release, a 64-bit host, and functional CUDA
and cuFFT. The factory creates full-complex device FFT plans and propagates
failures.

## Load, initialize and advance

```julia
using HybridPlasmaPIC
import CUDA

N, L = 64, 2π
np, n0 = 4N, 1.0
host = ParticleSet{1,Float64}(np; q=1.0, m=1.0)
load_lattice!(host, (0.0,), (L,), (np,))
fill!(host.weight, n0*L/np)   # number weight for uniform density n0

# Request DeviceMemory explicitly; unified/host memory is rejected.
dev(a::Vector{T}) where T = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
ions = ParticleSet{1,Float64}(map(dev,host.x), map(dev,host.v),
    dev(host.weight), dev(host.id), dev(host.tag), host.q, host.m)
species = [ions]
B = (dev(ones(N)), dev(zeros(N)), dev(zeros(N)))
model = HybridModel(IsothermalElectrons(0.1); nfloor=1e-8)
st = cuda_hybrid_stepper((N,), (L,), model, species; dt=1e-4, NB=2, B=B)  # shape=CIC() default, or TSC()
init!(st)
step!(st)            # constructor interval dt
step!(st; dt=5e-5)   # any admitted positive interval
snapshot = cuda_hybrid_host_snapshot(st)
budget = cuda_hybrid_host_diagnostics(st)
```

The example values are not a stability or accuracy bound. A single
`ParticleSet` may be passed in place of the vector. Consecutive intervals may
differ; `NB` is fixed for the state, so every step uses `NB` magnetic
subcycles of `h/NB`. `step!(st; dt=0.0)` validates the boundary and advances
nothing. A nonzero duration that underflows in Float64 is an error.

## Model and numerical map

Units are Ωci-normalized with unit elementary charge and μ0. Each population
keeps its own positive q, m and number weights. The grid density is the
charge-equivalent `n = Σ q_s n_s`; ion bulk velocity is
`u_i = Σ q_s n_s u_s / n`. The equations are

    pe = Te n,   J = curl B,   E = -u_i × B + (J × B)/n - grad(pe)/n,   dB/dt = -curl E.

`shape=CIC()` (default) or `shape=TSC()` sets the same periodic stencil for
moment scatter and for E and B gathers at every stage. TSC uses the shared
CUDA electrostatic three-node stencil; on the smallest grids aliased nodes
accumulate together.

A step of length `h` follows the CPU `HybridStepper` variable-interval map. An
unprimed state first takes an Euler half-kick of `h/2`. The Boris kick spans
`h` on the first step and `last_dt/2 + h/2` afterward. Particles drift by `h`
with frozen midpoint moments at `h/2`, and B advances with four RK4 stages in
each of `NB` subcycles. Endpoint moments and a forward half-kick predictor
over `h/2` then rebuild the carried integer-time E; the predictor does not
replace the carried half-time velocity.

Derivatives are collocated spectral with the even-grid Nyquist mode zeroed,
using full-complex cuFFT normalized once on inverse. Constant Bx is kept.
Atomic scatter order and cuFFT rounding need not match CPU bits or repeat
between runs. No discrete energy theorem or nonlinear stability is asserted.

## Admission, ownership and failure

- CIC or TSC; finite `Te ≥ 0`; positive normal `nfloor`;
  `eta = etaH = de2 = 0`; `2 ≤ N ≤ typemax(Int32) - 2`; positive normal L
  and dx.
- For each step: `h`, `h/2`, `h/NB`, `h/NB/2`, `h/NB/6` and the kick interval
  `last_dt/2 + h/2` must be positive normal. These are checked before any
  device work.
- q, m and q/m must be positive normal Float64. Physical values must be zero
  or normal; unsupported native-certificate, deposition, Ohm, RK4 or FFT
  rescaling events reject. Density must stay at least `nfloor` at every
  deposit; no floor or clipping is applied.
- Particle leaves must be ordinary, independent, contiguous `DeviceMemory`
  CuVectors on one device (Float64 x/v/weight, UInt64 id, UInt32 tag). Empty
  populations are allowed, but initialization needs positive density
  everywhere. Views, wrappers, unified/host memory, cross-device leaves,
  aliasing and out-of-domain positions are rejected.

Population objects, order and q/m are fixed; counts and leaf bindings may
change only through `init!` or restore. Call `init!` after loading new
x/v/weights/B; it treats velocities as physical and resets time and phase. An
atomic guard rejects overlapping public operations.

A successful step replaces particle x/v and public field leaves. Refetch
`ions.x`, `ions.v` and `st.fields` afterward; old references may become
private scratch. Snapshots are detached host arrays. All expected validation
and numerical failures occur on private candidates before publication.
Device or context loss, out-of-memory and asynchronous driver errors
propagate. The factory leaves the caller's CUDA scalar-indexing setting
unchanged.

## Phase, diagnostics and continuation

After `init!`, x, B, E and physical v are at time 0, unprimed. After a
positive step, x, B and carried E are at integer time and v is at
`time - last_dt/2`. Advanced states require `primed = true`, positive normal
`last_dt` and `last_dt/2`, and `last_dt ≤ time`. Density, velocity moments,
pressure, gradient, reciprocal density and current are the final predictor
fields and are saved.

`cuda_hybrid_host_snapshot` synchronizes and copies every physical particle,
field and provenance leaf to the host. `cuda_hybrid_host_diagnostics` takes
one snapshot and applies the host energy, momentum and Fourier divergence
diagnostics. Neither changes the evolution state.

```julia
save_checkpoint("cuda-hybrid.chk", st)
archive_run("cuda-hybrid.run", st; rng_seed=0)
load_checkpoint!(st, "cuda-hybrid.chk")
load_archive!(st, "cuda-hybrid.run")
# Forms with an explicit species vector also exist; load_archive(path) only inspects.
```

The `:cuda_hybrid_d1` family writes schema 3 (CIC) or 4 (TSC) under numerical
policy 1, with `interval_policy=:variable_leapfrog_average_kick`. A payload
stores all sixteen field arrays, every ordered x/v/weight/id/tag/q/m record,
grid metadata, model, default interval, `NB`, shape and phase verbatim; the
saved `velocity_offset` is `-last_dt/2` after a step. Restore requires the
same shape, default interval and `NB`; the next step may use any admitted
interval. Restore accepts fixed-interval schemas 1 (CIC) and 2 (TSC) with
`last_dt == dt` after a completed step. These payloads lack `interval_policy`.
The archive uses the standard checksum container; `rng_seed` is provenance
only, since this family has no RNG. Plans, streams, contexts and device
pointers are not serialized.

Restore validates the payload, prepares same-device replacements, synchronizes
and then publishes. Saved particle counts may differ from the destination. No
deposit, field solve or recentering reconstructs saved values. Bitwise
continuation across devices or driver versions is not promised, and CPU,
Metal or other-family payloads cannot be loaded.

Init and step do no full host transfer; small scalar status transfers
synchronize the device. Not supported: D2/3, Float32, other shapes or
closures, per-step `NB`, sources or collisions, relativistic/ES/EM models,
walls and multi-GPU.

## Tests

- `test/test_cuda_hybrid_host.jl` (with `test/test_cuda_hybrid_intervals_host.jl`)
  runs in the `cuda-host` job of `.github/workflows/HybridPlasmaPIC-CI.yml`
  against CUDA 6.4.1 and the latest 6.x. It checks extension loading,
  dispatch and host admission, including interval phase, schema 3–4
  payloads and migration of fixed-interval schemas 1–2. Device evolution
  uses the device tests below.
- `test/test_cuda_hybrid_device.jl` needs working CUDA and cuFFT and fails,
  rather than skips, without them. It compares a small even-grid fixed-interval
  case and an odd-grid variable-interval case with the CPU method, each with an
  empty species and changed-count raw/archive continuation, plus a late
  rejection with unchanged public state.
  Run it with the manual `cuda-device-essentials.yml` workflow on a
  self-hosted Linux x64 runner labelled `cuda`.
