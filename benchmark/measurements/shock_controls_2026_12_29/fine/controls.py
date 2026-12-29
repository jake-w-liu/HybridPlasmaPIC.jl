"""Prove that malformed fine-grid records fail before reporting results."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import verify


def main():
    root = verify.here
    trials = (
        ("ledger", "stages", "3199"),
        ("ledger", "time", "2"),
        ("ledger", "worst_energy", "1e-8"),
        ("ledger", "change", "1.0"),
        ("ledger", "residual", "-1e-6"),
        ("profiles", "boundary", "both"),
        ("profiles", "pe", "0"),
        ("profiles", "x", "0"),
        ("profiles", "speed", "nan"),
        ("profiles", "compression", "0"),
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("wall", "inlet"):
            for tag in ("ledger", "profiles"):
                file = name + "_" + tag + ".tsv"
                (folder / file).write_bytes((root / file).read_bytes())
        with contextlib.redirect_stdout(io.StringIO()):
            verify.analyze(folder)
        for name in ("wall", "inlet"):
            for kind, key, replacement in trials:
                dest = folder / (name + "_" + kind + ".tsv")
                original = dest.read_bytes()
                lines = original.decode().splitlines()
                row = lines[1].split("\t")
                index = lines[0].split("\t").index(key)
                assert row[index] != replacement
                row[index] = replacement
                lines[1] = "\t".join(row)
                dest.write_text("\n".join(lines)+"\n", encoding="utf-8")
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        verify.analyze(folder)
                except AssertionError:
                    print("rejected", name, kind, key)
                else:
                    raise RuntimeError("Unexpected acceptance of " + key)
                finally:
                    dest.write_bytes(original)


if __name__ == "__main__":
    main()
