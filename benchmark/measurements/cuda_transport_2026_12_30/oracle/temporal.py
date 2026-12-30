from analytic import *
from discrete import discrete


def temporal(log):
    data = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if "b_error =" not in line:
            continue
        x = re.match(
            r'\(backend = "cuda", T = Float(\d+), D = (\d+), sign = (-?1), h = (.+?), b_error = (.+?), u_error = (.+?), heat_error = (.+?), drift = (.+?)\)',
            line,
        )
        assert x
        T, D, s, h, eb, ev, eh, dr = x.groups()
        data[int(T), int(D), int(s), float(h)] = list(map(float, (eb, ev, eh, dr)))
    return data


if __name__ == "__main__":
    data = temporal(base / "r715helical641.txt")
    v6 = temporal(base / "r715helical6.txt")
    assert len(data) == len(v6) == 36
    assert data == v6
    for T in (32, 64):
        slopes = []
        resid = []
        fine = []
        for D, s in itertools.product([1, 2, 3], [-1, 1]):
            H = [0.25, 0.125, 0.0625]
            seq = [data[T, D, s, h] for h in H]
            for q in range(3):
                slopes.extend(orders([x[q] for x in seq]))
            fine.append(seq[-1])
            for h in H:
                sol = discrete(1, s, h=h, t=1, rounded=(T == 32))
                resid.append([abs(a - b) for a, b in zip(data[T, D, s, h][:3], sol)])
        print(
            "T",
            T,
            "min/max slope",
            min(slopes),
            max(slopes),
            "max difference with reduced model",
            list(map(max, zip(*resid))),
            "max final error",
            list(map(max, zip(*fine))),
        )
    # independent modal counterfactuals by Taylor series
    for s in [-1, 1]:
        e, u, H = settings(s, t=1)
        for a, c in [
            (1j * k * k, 1j * k),
            ((-1j - eta) * k * k, 1j * k),
            (sigma, (1j - eta) * k),
        ]:
            b = A
            B = A
            U = u
            for j in range(1, 50):
                B, U = (a * B + 1j * k * U) / j, c * B / j
                b += B
            mismatch = abs(b / A - cm.exp(e))
            print(s, "challenge delta", mismatch)
            assert mismatch > 0.01
