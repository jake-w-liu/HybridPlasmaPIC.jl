# Case 27 — Hall-MHD oracle comparison with NHDS

This case compares the independent Hall-MHD eigenvalue oracle in
[`test/oracles/hybrid_dispersion_oracle.jl`](../../test/oracles/hybrid_dispersion_oracle.jl)
with the external NHDS kinetic (Vlasov–Maxwell) dispersion solver. It does not
evolve a wave with the package's particle/field integrator.

NHDS runs its bundled `whistler.in` input (β_i = β_e = 1, propagation angle
0.01°). At each NHDS wavenumber the oracle's `dispersion_frequencies` is
evaluated for `k` parallel to `B₀`, with unit field and density and sound speed
`sqrt((5/3)*0.5)`; its highest real branch (the whistler) is compared.

## Gates

[`case_27_nhds_dispersion_comparison`](run.jl) passes when:

- NHDS output has at least five points with species/branch identifier `1`;
- the maximum relative frequency difference at `k*d_p >= 2` is at most 2%;
- the maximum relative difference over all points is at most 8%;
- the maximum low-k (`k*d_p < 2`) difference is at least twice the high-k maximum.

The last gate checks an ordering of the differences, not their physical cause.
The runner writes the metric CSV, a frequency-overlay CSV
(`27_nhds_dispersion_comparison_overlay.csv`) and the provenance record
`27_nhds_dispersion_comparison_provenance.toml` to its artifact directory.

The [hosted build and run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443741656)
passed all four gates at `4c40de80` with 150 whistler points. The largest
relative difference was 1.2% at `k*d_p >= 2` and 4.9% over all points.

## Running

The case is `default=false`.

```bash
bash validation/27_nhds_dispersion_comparison/build_nhds.sh   # optional: run.jl builds on demand
julia --project=validation validation/27_nhds_dispersion_comparison/run.jl
julia --project=validation validation/27_nhds_dispersion_comparison/plot.jl
```

Building needs Julia, Git, `make` and a Fortran compiler. `FC` selects the
compiler (default `gfortran`) and `JULIA` the Julia executable used by the shell
wrapper. Nothing is installed automatically. `build_nhds.sh` accepts an optional
cache-directory argument.

## Reference provenance

`build_nhds.sh` and `run.jl` both use [`reference_provenance.jl`](../reference_provenance.jl). The
[source lock](../reference_sources.toml) pins the full NHDS commit and the
checksum of its BSD-2-Clause license. Each build attempt under
`reference_cache/` keeps the detached source checkout, input, build log, binary,
raw output and a TOML checksum manifest; the runner verifies the manifest before
reading the output. A changed input, builder or tool identity starts a new
attempt, and a modified cached file fails visibly (move the attempt aside to
rebuild). A writer lock prevents concurrent publication; inspect a stale lock
before removing it. A failed attempt never replaces the last successful one.

Missing tools or a failed build produce a failed availability metric carrying
the original diagnostic; too few parsed points fail their metric. Neither is a
skip. The recorded identities verify the local cache; they do not make the
toolchain hermetic or guarantee bitwise agreement across machines. Offline
provenance failure tests are in `validation/test/reference_provenance.jl`.
