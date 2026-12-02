using TOML, SHA, LinearAlgebra
using HybridPlasmaPIC: TPSOpenPulse as P
function history(dir)
    m = TOML.parsefile(joinpath(dir, "run.toml"))
    m["complete"] || error("incomplete time evolution")
    m["count"] == round(Int, m["tmax"] / m["snapshot_dt"]) + 1 || error("wrong snapshot count")
    path = joinpath(dir, "fields.c128")
    open(io -> bytes2hex(sha256(io)), path) == m["field_sha256"] ||
        error("snapshot checksum mismatch")
    x = Matrix{ComplexF64}(undef, 6m["n"] * (1 + m["maxwell_degree"]), m["count"])
    open(path) do io
        read!(io, x)
        eof(io) || error("trailing snapshot bytes")
    end
    all(isfinite, x) || error("nonfinite fields")
    return m, collect((0:m["count"]-1) .* m["snapshot_dt"]), x
end
