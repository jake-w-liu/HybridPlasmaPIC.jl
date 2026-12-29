"""Three-level frequency and damping differences of the nonlinear reduced model."""
import contextlib
import io
import math
from plane import case


def sample(d, n, h):
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        case(d, n, h, 128, 4, 0.01)
    text = capture.getvalue().strip()
    print(text, flush=True)
    fields = text.split()
    assert int(fields[-3]) >= 10
    return list(map(float, fields[-2:]))


def estimate(rows):
    result = []
    for a, b, c in zip(*rows):
        result.append(math.log2(abs((a - b) / (b - c))))
    return result


if __name__ == "__main__":
    print("dimension n h beams sub amplitude count_max omega_max gamma_max count_mode omega_mode gamma_mode")
    for d, n in [(1, 64), (2, 32), (3, 24)]:
        if d == 3:
            print("Insufficient peaks at the coarsest D3 mesh")
            case(d, 12, 1 / 16, 128, 4, 0.01)
            levels = [24, 48, 96]
        else:
            levels = [n // 2, n, 2 * n]
        space = [sample(d, m, 1 / 16) for m in levels]

        time = [sample(d, n, 1 / 8), space[levels.index(n)], sample(d, n, 1 / 32)]
        print(d, "mode orders in space", *estimate(space))
        print(d, "mode orders in time", *estimate(time))
