# Replay the model measurements

Use Julia 1.13.5 and 1.13.6 on the same machine. The [package
versions](../reaction_drift_2026_12_29/dependencies.tsv) include
FFTW.jl 1.10.0 and SpectralOperators.jl 0.1.10. Set the following shell
variables to absolute paths. CANDIDATE, PARENT and EARLY are source
directories for this revision, 023ce48c and 281dabe9. Each needs a
matching environment pointing to its package root, respectively
CANDIDATE_ENV, PARENT_ENV and EARLY_ENV. JULIA5 and JULIA6 select
the two Julia binaries. OUT is a new work directory. A matching
check.jl run asserts the selected package directory and thread counts.
Use Python 3.12.10 with NumPy 2.5.2 and SciPy 1.18.1 for the independent checks.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HPIC_TEST_PROCESSES=1
D=$CANDIDATE/benchmark/measurements
study=$D/reaction_models_2026_12_29
drift=$D/reaction_drift_2026_12_29
growth=$D/reaction_growth_2026_12_28
charged=$D/charged_ionization_2026_12_28
models=$(tr -d '\r' < "$growth/probability/survivors/names.txt")
recomb="equal_pairs unequal_pairs atoms mixed_atoms atoms_in_cells atoms_on_paths"
pairs="pair_line pair_plane pair_box"
mkdir -p "$OUT/before" "$OUT/after" "$OUT/ebefore" "$OUT/legacy-inputs" \
    "$OUT/prior" "$OUT/post" "$OUT/single" "$OUT/threaded" \
    "$OUT/charged/verified" "$OUT/charged/nonlinear" "$OUT/charged/passage"
run_julia() (
    cd "$1" || exit 1
    envdir=$2
    julia=$3
    threads=$4
    shift 4
    "$julia" --startup-file=no --compiled-modules=existing --threads="$threads,0" \
        --heap-size-hint=1500M --project="$envdir" "$@"
)
run_serial_model() {
    tree=$1
    project=$2
    version=$3
    shift 3
    run_julia "$tree" "$project" "$version" 1 -O1 --check-bounds=yes "$drift/check.jl" "$@"
}
run_parent_model() {
    run_serial_model "$PARENT" "$PARENT_ENV" "$JULIA5" "$@"
}
run_candidate_model() {
    run_serial_model "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" "$@"
}
run_parent_model benchmark/ionizing_electrostatic.jl measure "$OUT/before" $models
run_serial_model "$EARLY" "$EARLY_ENV" "$JULIA5" "$growth/probability/survivors/bench.jl" \
    measure "$OUT/legacy-inputs" $recomb
run_parent_model benchmark/empic_restart.jl measure "$OUT/ebefore" $pairs
run_parent_model benchmark/empic_restart.jl replay "$OUT/ebefore" $pairs
run_candidate_model "$growth/probability/candidate.jl" "$OUT/before" measure "$OUT/after" $models
run_candidate_model "$study/fresh.jl" replay "$OUT/after" $models
run_serial_model "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA6" "$study/compat.jl" "$OUT"
run_parent_model "$study/quiet.jl" "$OUT" prior
run_candidate_model "$study/quiet.jl" "$OUT" post
python -B "$study/fixtures.py" "$OUT" > "$OUT/fixtures.tsv"
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 1 -O2 "$drift/check.jl" \
    "$study/case.jl" "$OUT/single/case49"
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 4 -O2 "$drift/check.jl" \
    "$study/case.jl" "$OUT/threaded/case49"
for t in single threaded
do
    cp "$growth/check49.py" "$OUT/$t/"
    python -B "$OUT/$t/check49.py"
done
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 1 -O1 "$drift/check.jl" \
    "$growth/residence/histories/controls/single.jl" "$EARLY" "$OUT/legacy-inputs" 1
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 1 -O1 "$drift/check.jl" \
    "$growth/probability/survivors/calibration/current.jl" "$EARLY" "$OUT/legacy-inputs" 4
run_candidate_model "$study/writers.jl" "$drift/drift.jl"
run_serial_model "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA6" "$study/writers.jl" "$drift/drift.jl"
run_candidate_model "$study/held.jl" "$OUT"
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 1 -O1 --check-bounds=yes \
    --depwarn=error "$drift/check.jl" "$study/saves.jl" "$PARENT" "$OUT"
run_candidate_model "$D/reaction_history_2026_12_27/repeat.jl" replay "$OUT/before" $models
run_parent_model "$D/reaction_history_2026_12_27/repeat.jl" replay "$OUT/before" $models
python -B "$charged/threshold_reference.py" "$OUT/charged/nonlinear"
python -B "$charged/passage_reference.py" "$OUT/charged/passage"
run_julia "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA5" 1 -O2 "$drift/check.jl" \
    "$study/charged.jl" "$OUT/charged"
python -B "$charged/passage_reference.py" "$OUT/charged/passage" score
python -B "$charged/crosscheck.py"
python -B "$charged/crosscheck.py" "$OUT/charged"
run_serial_model "$CANDIDATE" "$CANDIDATE_ENV" "$JULIA6" test/runtests.jl particles/collisions \
    particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic \
    models/paired_empic
run_parent_model "$study/followup.jl" "$OUT/before"
run_candidate_model "$study/followup.jl" "$OUT/before"
~~~

Run the following command on the retained logs to recalculate timing
ratios, controls and pass counts and to check the published tables.
Filesystem paths in those logs use markers for the user directory
and scratch files. Wall-clock times depend on the host and its load.

~~~sh
python -B "$study/compare.py"
~~~

### Reproduce the discarded measurements

The [initial save and step trial](saves.txt) and the
[isolated borrowed-state trial](held.txt) exit with code 1. Run them
separately from the commands above to reproduce the observation error.

~~~sh
run_candidate_model "$study/saves-early-source.txt" "$PARENT" "$OUT"
run_candidate_model "$study/held-early-source.txt" "$OUT"
~~~

The first trial also resolved the new method inside the installation
function, triggering a world-age warning. The revised script resolves
the binding from a later top-level expression and treats deprecations
as errors. It freezes the step input before advancing the source, then
checks each restoration before timing. The timed statements are unchanged.
