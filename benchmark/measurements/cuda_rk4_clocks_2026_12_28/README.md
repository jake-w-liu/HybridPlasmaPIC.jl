# An implied RK4 opening time

Start with a quiescent D1 state after two valid RK4 steps, each with
h = 12 NB floatmin(T). Keep the step count and last interval. Replace
the total time with h + 2 floatmin(T) for NB = 1 or h + 6 floatmin(T)
for NB = 3. No opening step producing this total can execute the
required normal RK4 weights. The generic boundary allowed the state
when the snapshot had no explicit opening clock.

[Before](rkpre.txt), 36 of 54 checks failed on the physical device.
All six combinations allowed live advancement and a damaged write
and restore. Run [clock.jl](clock.jl) with Julia 1.13.5 and a project
containing the local checkout, MPI and CUDA, outside MPI. The file
uses a real RTX PRO 4000 Blackwell. In the old checkout copy the
driver and its adjacent setup dependency. The correction is in
the CUDA boundary, snapshot and restore paths. CAM-CL uses a
different set of substeps and keeps its own validation.

Find the smallest representable duration passing the actual rounded
division by NB and six. Advance the minimum clock by the existing
rounded addition replay. At ordinary scales a conservative upper
bound on the minimum avoids replay. The minimum interval is below
16 NB floatmin and a rounded positive increment advances by at most
twice its size. The final addition can absorb a small positive
opening. The check therefore compares the rounded sum directly.
It is a necessary condition and does not reconstruct an unknown
sequence of variable intervals.

[6.4.1](rk93chk641.txt) and [6.6.0](rk93chk6.txt) each passed 54
physical checks. The first [host and device run](rk93test6.txt)
reported 27 failures and 17 errors because the host fixture stores
NB in the saved configuration. Use the already matched configuration
for validation. The same selection then passed 3,406 checks on
[6.4.1](rk93test641.txt) and [6.6.0](rk936next.txt), including both
storage precisions, four subcycle counts, minimum neighbors and
the rounded addition case. Run `test/runtests.jl device/cuda_host device/cuda_hybrid`.
Long failure lines are abbreviated with the SHA256 of the full
path-normalized line. Earlier runs preceded the unrelated tiny
transverse correction.
