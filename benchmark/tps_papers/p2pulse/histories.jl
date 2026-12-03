using TOML, SHA, LinearAlgebra
using HybridPlasmaPIC: TPSOpenPulse as P
function history(dir)
    m = TOML.parsefile(joinpath(dir, "run.toml"))
    m["complete"] === true || error("incomplete time evolution")
    n, degree, count = m["n"], m["maxwell_degree"], m["count"]
    dt, sample, stop = m["dt"], m["snapshot_dt"], m["tmax"]
    all(x -> x isa Int, (n, degree, count)) && n > 0 && iseven(n) && degree >= 0 && count > 1 ||
        error("invalid snapshot dimensions")
    all(x -> x isa Real && !(x isa Bool) && isfinite(x) && x > 0, (dt, sample, stop)) &&
        isapprox((count - 1) * sample, stop) &&
        isapprox(round(sample / dt) * dt, sample) ||
        error("inconsistent time grid or snapshot count")
    rows = Base.checked_mul(6, Base.checked_mul(n, Base.checked_add(degree, 1)))
    bytes = Base.checked_mul(sizeof(ComplexF64), Base.checked_mul(rows, count))
    path = joinpath(dir, "fields.c128")
    x = open(path) do io
        filesize(io) == bytes || error("invalid snapshot byte count")
        a = read!(io, Matrix{ComplexF64}(undef, rows, count))
        eof(io) || error("trailing snapshot bytes")
        bytes2hex(sha256(reinterpret(UInt8, vec(a)))) == m["field_sha256"] ||
            error("snapshot checksum mismatch")
        a
    end
    all(isfinite, x) || error("nonfinite fields")
    return m, collect((0:count-1) .* sample), x
end
