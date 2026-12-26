import pathlib, csv, statistics as s, math

P = pathlib.Path(__file__).parent / "boundaries"
for ma in (6, 10):
    d = {}
    for k in ["none", "magnetic", "pressure", "both"]:
        lines = list(csv.DictReader((P / f"MA{ma}_{k}.csv").open()))
        assert len(lines) == 8 * (77 if ma == 6 else 83)
        assert all(
            math.isclose(
                float(t["potential_eq7"]),
                sum(float(t[j]) for j in ["pressure", "magnetic", "ion_drift"]),
                rel_tol=1e-14,
            )
            for t in lines
        )
        d[k] = [
            s.mean(float(t["potential"]) for t in lines if int(t["seed"]) == i)
            for i in range(1, 9)
        ]
        print(
            ma,
            k,
            *[
                f"{s.mean(float(r[a]) for r in lines):.5f}"
                for a in [
                    "overshoot",
                    "potential",
                    "reflected_fraction",
                    "potential_eq7",
                    "magnetic",
                    "pressure",
                    "ion_drift",
                    "inlet_pe",
                    "inlet_n",
                ]
            ],
        )
    for k in d:
        diff = [x - y for x, y in zip(d[k], d["none"])]
        print("pair", k, f"{s.mean(diff):.7f} +- {s.stdev(diff) / 8**0.5:.7f}")
