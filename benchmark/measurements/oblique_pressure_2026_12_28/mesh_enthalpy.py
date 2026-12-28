"""Extend the original exact comparison to the two independent enthalpy jobs."""
import compare


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The archive checks require Python assertions")
    compare.DIGESTS.update({
        "metrics46_enthalpy": "090f5d0ff4a7083bb66d89fd8c4308beebebe1463e1333252f26e96f93794603",
        "profiles46_enthalpy": "0b972b75253126c6fb2c2d73b4d3bcffadb6d1630c609597debb5dc0bf0487ce",
    })
    metrics, fields, scalars = compare.load("46_enthalpy")
    _, base_fields, base_scalars = compare.load("42_enthalpy")
    for q in compare.VARIABLES:
        assert fields["base", q] == base_fields["base", q]
    for q in ("speed", "behind", "peak"):
        print(q, "base values from cases 42 and 46", base_scalars["base", q], scalars["base", q])
    for q in compare.VARIABLES:
        pressure = compare.load("46")[1]
        unit = compare.scale(pressure["published_mesh", q], q)
        compare.profile(f"enthalpy - pressure mesh {q}", fields["mesh", q], pressure["mesh", q], unit)
    # Preserve the full original comparison, including cross-job scalar identity.
    compare.main()
