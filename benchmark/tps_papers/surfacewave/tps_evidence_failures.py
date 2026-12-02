"""Fault-inject in disposable copies of fresh *Julia outputs*, never in the paper/reviewer archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
from check import inputs, require
import verify_covariance
import verify_maxwell
import verify_panels
import verify_pulse
import verify_stability


def main(root, paper):
    def replace_cell(lines, column, value):
        i = lines[0].split(",").index(column)
        cells = lines[1].split(",")
        cells[i] = value
        return [lines[0], ",".join(cells), *lines[2:]]

    # No production file is written: all unchanged siblings are read-only
    # symlinks; the sole changed table is created as a regular file in scratch.
    def reject(stage, file, change, check, expected_type, text):
        with TemporaryDirectory(dir=root.parent) as tmp:
            dest = Path(tmp)
            for f in (root / stage).glob("*.csv"):
                if f.name != file:
                    (dest / f.name).symlink_to(f.resolve())
                elif change is not None:
                    (dest / f.name).write_text(
                        "\n".join(change(f.read_text().splitlines())) + "\n"
                    )
            try:
                check(dest)
            except expected_type as err:
                require(text in str(err), f"unexpected rejection: {err}")
                print(f"rejected {stage}/{file}: {text}")
            else:
                raise AssertionError(f"accepted corrupt {stage}/{file}")

    reject(
        "panels",
        "fig2a_3c_electrostatic.csv",
        lambda ls: [ls[0].replace("split_r", "wrong_label"), *ls[1:]],
        lambda dest: verify_panels.main(dest, paper),
        ValueError,
        "panel columns",
    )
    reject(
        "pulse",
        "slow.csv",
        lambda ls: replace_cell(ls, "signal_i", "NaN"),
        lambda dest: verify_pulse.main(dest, paper),
        ValueError,
        "nonfinite table",
    )
    reject(
        "covariance",
        "boost_poles.csv",
        lambda ls: replace_cell(ls, "shifted_i", "0"),
        verify_covariance.main,
        ValueError,
        "Doppler shift",
    )
    reject(
        "maxwell",
        "tensors.csv",
        None,
        lambda dest: verify_maxwell.main(dest, paper),
        FileNotFoundError,
        "tensors.csv",
    )
    reject(
        "stability",
        "detected.csv",
        lambda ls: ls[:-1],
        lambda dest: verify_stability.main(dest, paper),
        ValueError,
        "count vs solved zeros",
    )


if __name__ == "__main__":
    main(*inputs())
