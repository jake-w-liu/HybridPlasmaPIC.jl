"""Verify a fresh output root; archive is read-only, never on the Julia generation path."""

from check import inputs
import verify_continuation
import verify_covariance
import verify_equilibrium
import verify_longitudinal
import verify_maxwell
import verify_panels
import verify_pulse
import verify_stability


def main(root, paper):
    for stage, check in (
        ("equilibrium", verify_equilibrium),
        ("longitudinal", verify_longitudinal),
        ("pulse", verify_pulse),
        ("maxwell", verify_maxwell),
        ("stability", verify_stability),
        ("continuation", verify_continuation),
        ("panels", verify_panels),
    ):
        check.main(root / stage, paper)
    verify_covariance.main(root / "covariance")


if __name__ == "__main__":
    main(*inputs())
