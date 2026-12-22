# Tests

The suite shows that every public function and every code path does what its documentation
says. It must also stay small and fast, because a slow suite is run rarely and a long one is
not read. A complete run of the main workflow takes 7 to 11 minutes.

## Running

Every file in the directories below is a test file. An argument selects files by the start of
their path:

```julia
using Pkg
Pkg.test()                                          # everything that needs no accelerator
Pkg.test(; test_args = ["particles", "models/empic"]) # a directory and some files
Pkg.test(; test_args = ["mpi"])                     # on 4 MPI ranks, or HPIC_MPI_RANKS
```

`HPIC_TEST_PROCESSES=3` lets three processes work through the files that need no ranks.
The files of `models`, `integrators`, `initial_conditions` and `raycon` then run with `-O0`,
because they spend most of their time on compilation.
`HPIC_TEST_SHARE=2/8` takes every eighth file from the second on.

The [main workflow](../.github/workflows/HybridPlasmaPIC-CI.yml) accepts the same arguments
when it is started by hand. Each run prints the time and compile time of every testset. The
[coverage workflow](../.github/workflows/source-coverage.yml) lists the source lines that no
test ran and the lines that each testset ran. It can also change single expressions of the
source, one at a time, and report which of these faults no test notices.

## Layout

| Directory | Content |
|---|---|
| `support` | `TestSupport`, the checks shared by all files, and fixtures used by several files |
| `mpi` | programs that need several ranks |
| `device` | programs that need a GPU; they run only on request |
| `quality` | static analysis of the whole package |
| `oracles`, `reference` | an independent dispersion solver and the numbers of the original ray tracing program |
| all others | the tests of the directory with the same name in `src` |

A file covers the source file of the same name. A model often has source in several
directories, such as `models`, `io` and `diagnostics`. All of it is tested in one file, or in a
few files that share the start of their name, below `models`.

Each file runs in its own module and loads what it needs, usually
`using HybridPlasmaPIC, Test, Main.TestSupport`.

## What a test contains

**A named behavior.** The testset name states the property that the test proves, such as
"The Boris rotation keeps the speed". One scenario checks everything it can show.

**An independent expected value.** Use a closed form, exact rational arithmetic, a conserved
quantity, a symmetry or a second discretization that shares no code with the package. A
comparison with an earlier version of the same code proves nothing. A comment says where a
number comes from.

**A tolerance with a reason.** Compare exactly where the result is exact. Otherwise derive the
bound from rounding or from the order of the method, and check the order with two resolutions.

**The smallest problem that can fail.** Use a few cells, a few particles and one or two steps.
Long physical studies belong in [`validation`](../validation/README.md).

**Numbers that differ.** Give a grid unequal cell sides whose product is not one, and give each
component, species and cell its own value. A cell side of one hides a factor that is divided
instead of multiplied, and equal components hide an exchanged index.

## How much to test

| Level | Cover |
|---|---|
| Building block | every method and branch once: each shape, dimension and closure that has its own code; `Float32` as well as `Float64`; one extreme input for each documented range limit |
| Model | in `Float64`, the smallest dimension and `CIC`: each physical option once against an expected value, the conservation ledger, and the two contracts below |
| Several ranks | only what depends on the ranks: ownership, migration, reductions, collective failure and restart on another layout |

Add another type, shape, dimension or size only when it runs different source code. Each new
combination costs seconds of compilation and usually shows nothing new.

Two contracts hold for every model, and `TestSupport` checks them:

- `check_restart(fresh, advance!)`: both restart formats restore the complete state, and the
  next step repeats the original bit for bit.
- `check_rejected(operation, message, model, particles...)`: a step or a load that fails leaves
  the model unchanged.

Invalid arguments go into one `check_inputs(message => operation, ...)` table with one row for
each separate check in the source. The message shows that the intended check failed.

`TestSupport` also holds `in_directory(f)` for temporary files, `contents(values...)` for
comparing a model that is too damaged for a checkpoint, and `without_subnormals(f)` for a
processor mode that the exact arithmetic refuses.

Allocations are tested only for functions that promise not to allocate, with
`allocations(f, arguments...)`. Time is measured in [`benchmark`](../benchmark), never in a test.

## Tests on several ranks

The files in `mpi` share one launch on 4 ranks, which also shares their compilation.
`support/pencil_fields.jl` holds the helpers for fields that are divided between the ranks.

- Give each cell and each particle a value that follows from its global index or its ID. Every
  rank can then check its own part, and nothing has to be gathered.
- When only rank 1 finds an error, the other ranks must report that another rank failed.
  `on_rank(1, message)` is the message that each rank expects.
- A failed test on any rank ends the launch. Never put a call that waits for the other ranks
  into a `finally` block, because it would wait forever.
- `check_restart` also handles checkpoints with one file per rank. It damages the file of
  rank 1, and `refused_manifests` changes the record that describes the files of all ranks.

## Budgets

A testset takes at most 10 seconds and a file at most 60 seconds on a hosted runner, including
compilation. If a file needs more, look for a repeated combination first.
