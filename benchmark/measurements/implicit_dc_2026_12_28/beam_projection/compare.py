"""Verify the projection comparison from the emitted row data."""
from pathlib import Path
from csv import reader

root = Path(__file__).parent
prior = root.parent / "beams"


def table(path):
    return {int(row[0]): row for row in map(str.split, path.read_text().splitlines())}


old = table(prior / "widebase.txt")
control = table(prior / "wideproposal.txt")
early = table(root / "early.txt")
assert old.keys() == control.keys() == early.keys() == set(range(1, 5401))
assert all(early[i] == row for i, row in old.items() if row[2] == "ok")
assert all(row[2] == early[i][2] for i, row in control.items())
first = {i for i in old if old[i][2] == "ok"}
later = {i for i in early if early[i][2] == "ok"} - first
print("Completions retained", len(first), "+", len(later))
changed = [i for i in later if early[i] != control[i]]
physical = sorted(i for i in changed if early[i][5:] != control[i][5:])
print("Changed", len(changed), "with changed signed work", physical)
deltas = [int(early[i][4]) - int(control[i][4]) for i in later]
print("Evaluation delta on gains", sum(deltas), "increases", sorted(x for x in deltas if x > 0))
with (root / "fullreference.csv").open(newline="") as stream:
    ref = {int(r[0]): list(map(float, r[6:])) for r in reader(stream) if r[2:4] == ["0", "0"]}
assert set(ref) == first | later
for ids in (first, later):
    rows = [ref[i] for i in ids]
    assert all(r[0] * r[2] > 0 for r in rows)
    print("Size", len(ids), "max |relative kinetic, work, field errors| and v / eps",
          *(max(abs(r[j]) for r in rows) for j in (4, 5, 7, 8)))
    for column, label in ((1, "stored"), (3, "rounded reference")):
        print(label, "reversed", sum(r[column] * r[0] < 0 for r in rows),
              "zero", sum(r[column] == 0 for r in rows))
for i in physical:
    initial = float(control[i][5]) / ref[i][0] - 1
    assert abs(ref[i][4]) < abs(initial)
    print(i, "relative kinetic error", initial, "to", ref[i][4])
