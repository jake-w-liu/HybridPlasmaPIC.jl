# Distributed collisional interval and clock checks

Run `python -B oracle_mpi.py`. [Independent arithmetic](r834mpiclock.txt)
examines 12,288 admissible histories per precision with one, two, three
and five fast updates per macro. It also constructs three counterexamples.

* A positive interval just below twice the minimum normal number rounds
  up to the limit. Both the source value and its conversion must pass.
* The hybrid clock after four additions of 0.1 cannot be one representable
  step above that sum. A budget of 1.5 units in the last place admitted
  the edit. Sequential rounded addition is monotone.
* In EMPIC, two macros using their entire 3/16 caps require six fast
  additions of 1/16. Both neighbors of the resulting 3/8 reach the same
  closing time 9/16 after three more additions. Only 3/8 is possible.
  The test also edits the exact elapsed time to be just below the cap
  and the opening to be above its maximum.

The bounds establish necessary conditions. Only when the exact sum
exhausts the whole cap is every preceding duration determined by it.

## Four ranks

Use Julia 1.13.6 on Windows with a single Julia and BLAS thread per
rank, MPI, PencilArrays and PencilFFTs in the test environment, and
`--startup-file=no --compiled-modules=existing --threads=1,0 -O1 --check-bounds=yes`.
Run the three `mpi/pencil_collisional_` test files in electrostatic,
hybrid and EMPIC order on the same four ranks. The run used
`a598e3c9` with these source changes and regressions.

The [initial new test](r799four.txt) passed a minimum positive interval
to unaffected ranks with fixed step sizes. They correctly rejected
their local duration, obscuring the remote error. The final fixture
supplies each unaffected rank its configured fixed step. Rank one
retains the invalid pre-conversion value. Every rank must identify the
expected local or remote refusal without changing published state.
The [rerun](r831four.txt) passed 2,040 electrostatic, 1,420 hybrid
and 1,304 EMPIC assertions across all ranks. This is a single workstation.
