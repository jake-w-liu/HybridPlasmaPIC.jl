"""Replay the unmodified decimal checks on the repeated enthalpy jobs."""

import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import compare


def decisions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [(row["metric"], row["tolerance"], row["status"]) for row in
                csv.DictReader(stream, delimiter="\t")]


def main():
    compare.DIGESTS.update({
        "metrics42_enthalpy": "64663ceb5f5e333d098727b630a1dc8f0a2351f5f910f069cb112bd9fbc7debb",
        "metrics46_enthalpy": "968322ad5064af956fb36a6134aa2bcf26bead43955373740e29ed886966d044",
        "profiles46_enthalpy": "0b972b75253126c6fb2c2d73b4d3bcffadb6d1630c609597debb5dc0bf0487ce",
    })
    with TemporaryDirectory() as directory:
        compare.ROOT = root = Path(directory)
        common = []
        for case in (42, 46):
            for prefix, suffix in (("metrics", "tsv"), ("profiles", "tsv"), ("scalars", "txt")):
                name = f"{prefix}{case}.{suffix}"
                shutil.copyfile(BASE / name, root / name)
                name = f"{prefix}{case}_enthalpy.{suffix}"
                shutil.copyfile(HERE / name, root / name)
                if prefix == "metrics":
                    assert decisions(BASE / name) == decisions(HERE / name)
                elif prefix == "profiles":
                    assert (BASE / name).read_text() == (HERE / name).read_text()
                else:
                    rows = (HERE / name).read_text().splitlines()
                    base, = [row for row in rows if row.startswith("base ")]
                    common.append(base.split(", seconds = ")[0])
        assert common[0] == common[1]
        print("Shared scalar record", common[0] + ")")
        print("Both profile tables, all metric labels, tolerances and decisions match the first run")
        compare.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    main()
