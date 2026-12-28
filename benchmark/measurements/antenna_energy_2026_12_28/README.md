# Checking magnetic work after a silent interval

In a four-cell periodic problem, the drive changes the field, rests for
one interval and resumes. The integral in the middle interval and the
latest work are zero. [The probe](antenna.jl) subtracts the same credit
from the previous and cumulative work before loading a detached copy.
This leaves the signed difference and all field values intact.

At `2a56e9cc`, [restore](ant0.txt) accepted a credit of 1/4. The
reservoir then held 0.39726 instead of 0.14726. The first Bz value
after the next pulse changed from 0.05758 to 0.03592. A credit of 1/3
gave 0.03039. Even a credit half the smallest possible energy increment
was accepted. That one was too small to change the next field value.

For floating type T let t be the least positive value, including
subnormals. The magnetic components are integers times t. Cell volume
V is the exact product of represented widths. Hence every endpoint
energy and signed work difference has an integer ratio to V t²/2.
Capacity and external power have no such restriction. This necessary
condition leaves other possible errors in earlier histories undetected.

On Julia 1.13.5 run `antenna.jl` from the checkout root in a project
containing HybridPlasmaPIC. [After correction](ant1.txt) all three
credits were rejected. The [integer oracle](grid_oracle.py) uses
Python fractions and arbitrary finite IEEE bit patterns in one to
three dimensions. `python grid_oracle.py` [passed](grid.txt)
15,360 conditions per precision.

The integrated run used `d0a4ffca` with the antenna changes in
`1ab4298d` on Windows. The [serial selection](ant94serial.txt)
passed 4,653 assertions across the antenna and radiation models.
Use `test/runtests.jl particles/radiation_reaction fields/antenna models/antenna_hybrid models/radiating_empic`.
With Microsoft MPI 10.1 and MPI.jl 0.20.29 on one host, run
`mpi/pencil_hybrid_antenna` through the MPI harness. Every rank
passed 12 checks on [two](ant94r2.txt), [four](ant94r4.txt)
and [eight](ant94r8.txt) ranks. Each repeated both the coordinated
invalid history and the next exchange after restoring valid work.
