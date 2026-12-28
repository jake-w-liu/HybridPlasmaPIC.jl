# Power at a late conversion

The [short-ray test](power.jl) propagates an undamped C-Mod ray at
62 MHz with a span ending 2×10⁻¹², 2×10⁻¹¹, 2×10⁻¹⁰ or 2×10⁻⁹
after a reference minimum. It requires one split, both trajectories and
both amplitude transports reaching the prescribed end, and unit total
branch power within twice Float64 epsilon.

[The solver at 3213e206](ra195red.txt) failed five of the 34 checks.
For the two-component model at the shortest interval the initial step
of both branches was smaller than the step floor. The incident ray
retained the opening power of one while the transmitted ray also
recorded 0.2382409853. For the three-component model two narrow
minima escaped the monitor. Their absolute values rounded out of order.

[All 34 checks passed](ra195green.txt) when the driver retained the
outgoing amplitude even for a zero-length continuation, raised the
default starting step above the floor for resolvable intervals, and
checked uncertain minima through the integrated change in the monitor
on both sides. Both models finished the shortest interval with a
combined power of 1.0. The same tolerance applies to every interval.

## Independent checks and replay

[The launch comparison](history.jl) wrote six starting states from the
[earlier solver](ra195write.txt) and recovered each [exactly](ra195read.txt)
in a fresh process. The two prior policies differ at ±π. The first
slope-based policy retained a tiny height but had zero vertical wave
number there. Its predecessor also had a nonzero vertical wave number.
The new perpendicular launches at ±π and 2π start with both quantities
zero. Adjacent angles and large arguments remain distinct. Feedback
replay accepts only a complete matching map and power partition.

The [ray tests](ra195final.txt) passed 877 checks, [annular feedback](ra195feedback.txt)
344 and [the radial, symmetry and Hessian probes](ra195study.txt)
726. All 29 [case 33 metrics](ra195case.txt) passed and all [seven CSV
files](case33.sha256) matched the earlier run byte for byte. This case
uses nonzero toroidal wave numbers and retains sampled minima. A pass
does not establish that the first physical minimum is always detected
there or certify results at other launch frequencies.

Run from each source root with the local package in its own project.
Use Julia 1.13.5 with one Julia thread and one BLAS thread. The scripts
are independent of the active working directory. Set `d` to their
absolute directory and use the same absolute `state` path for both runs.

    jl() { julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=1G --project="$project" "$@"; }
    jl "$d/power.jl"
    jl "$d/history.jl" write "$state"

The power check reproduces the five failures on the earlier solver.
Run the writer only there. Switch the project to the updated solver,
run the power test again, then run the following commands.

    jl "$d/history.jl" read "$state"
    jl "$d/../study.jl"
    jl test/runtests.jl raycon/raycon raycon/annulus_feedback
    jl validation/33_raycon_paper_validation/run.jl
