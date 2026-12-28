"""Recompute warm costs for source copies and checkouts."""
from pathlib import Path
from statistics import median

for file in ("before", "after", "gitold", "gitnew"):
    raw = Path(__file__).with_name(f"r347{file}.txt").read_text(encoding="utf-8")
    assert "exit = 0" in raw
    rows = [s.split(",") for s in raw.splitlines() if s.startswith("profile,")]
    assert len(rows) == 100
    for task in ("commit", "metadata", "cpu", "toml"):
        samples = [row for row in rows if row[2] == task]
        assert [int(row[1]) for row in samples] == list(range(25))
        ms = median(float(row[3]) for row in samples[1:]) * 1000
        allocated = median(int(row[4]) for row in samples[1:])
        print(f"{file} {task} {ms:.6f} ms {allocated:.0f} bytes")
