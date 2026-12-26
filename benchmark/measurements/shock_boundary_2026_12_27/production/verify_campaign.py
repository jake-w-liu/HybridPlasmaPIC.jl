"""Recompute all gates and cross-check the independent crossing experiment."""

import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shock_reductions_2026_12_27"))
from reduce import ARCHIVE, SEEDS, TABLE1, estimate, history, read, require
from verify_gradient import verify


def campaign(folder):
    def records(key):
        name = folder / f"{key}.csv"
        return read(name if name.exists() else name.with_suffix(".tsv"))

    summary = records("validation_summary")
    metrics = records("25_leroy1982_perp_shock")
    require(len(summary) == len(metrics) == 24, "missing metrics")
    for row, control in zip(summary, metrics, strict=True):
        require(
            all(row[k] == v for k, v in control.items()),
            "summary does not match the metrics",
        )
        require(
            "fixed_states=both, reinjection=remaining_drift." in row["notes"],
            "unexpected step options",
        )
    independent = read(HERE.parent / "crossing.tsv")
    for mach, key, end in ((6, "table1", 96), (10, "table4_MA_10", 102)):
        rows = [
            row
            for row in independent
            if row["pressure"] == "both" and int(row["MA"]) == mach
        ]
        actual = history(records(f"25_leroy1982_{key}_histories"), end)
        require(
            actual == history(rows, end, "time"), f"crossing mismatch at Mach {mach}"
        )
        print("Exact crossing comparison", mach, len(rows))
        previous = history(
            read(ARCHIVE / "run-both" / f"25_leroy1982_{key}_histories.csv"), end
        )
        for i, name in enumerate(TABLE1):
            changes = [
                st.mean(
                    b[i] - a[i] for a, b in zip(previous[s], actual[s], strict=True)
                )
                for s in SEEDS
            ]
            print("Remaining drift minus fixed offset", key, name, estimate(changes))
    return verify(folder)


if __name__ == "__main__":
    sys.exit(campaign(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "campaign"))
