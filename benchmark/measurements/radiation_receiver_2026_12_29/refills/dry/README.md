# Cooling after a saturated kick

When the receiver cannot absorb all demand, it was full at least once.
If its final inventory falls below what a full tank would retain through
the known dry intervals, saturation occurred at least one interval
earlier. The released energy must cover an additional cooling interval
or a whole tank, whichever is less.

[The experiment](dry.jl) enumerates two early demands in sixteenths
of capacity, followed by a dry interval. Each cooling step removes at
most four units. Collecting 18 and releasing 7 leaves only 11 stored,
below the 12 left by a full tank. At least 8 must have been released.

Three unreachable pairs passed both readers [before](r592dryoriginal.txt).
[After the change](r592drycorrected.txt), all six attempts failed and
every reachable control loaded. The 43 assertions include checks of
the live receiver and source clock after failure. The [earlier checks](../check.jl)
retained 86,400 admissible sums and 163,800 histories. This verifies
an energy constraint without inferring the entire recoil history.

Run on Julia 1.13.6 with one BLAS thread. Use `original` on 2c799854
or `corrected` on this revision.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project=. benchmark/measurements/radiation_receiver_2026_12_29/refills/dry/dry.jl corrected
```

The [joint regression run](../../../implicit_clouds_2026_12_29/axial/r592tests.txt)
included both radiation suites and the neighboring antenna tests.
