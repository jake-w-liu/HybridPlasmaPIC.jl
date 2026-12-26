# Shared inputs for the host admission checks and the NVIDIA comparisons.
const DT = 1 / 128

"Ions at equal distances with different velocities in a box of the length n."
function row(n, count; q = 1, m = 1, density = 1)
    ps = ParticleSet{1,Float64}(count; q, m)
    for i = 1:count
        ps.x[1][i] = n * (i - 0.7) / count
        # The native kick bounds the whole batch at its smallest velocity scale.
        # Vary vz within one binade so adding markers does not widen that range.
        velocity = (cospi(i / 3), 1 / i, -(1.5 + i / (8count))) ./ 64
        foreach((v, value) -> v[i] = value, ps.v, velocity)
    end
    ps.weight .= density * n / max(count, 1)
    return ps
end

# The highest wave of an even grid has a part in one component.
field(n) = (fill(0.5, n), [(-1)^i / 32 + i / 64 for i = 1:n], [cospi(2i / n) / 16 for i = 1:n])
pressure(n) = [1 / 16 + cospi(2i / n) / 64 for i = 1:n]

# Closure, cells, shape, coefficients, parts of a magnetic step and the lengths of the steps.
const THERMAL = IsothermalElectrons(1 / 16)
const SQUARE = PolytropicElectrons(3 / 32, 2.0, 2.0)
const CONDUCTING =
    FieldAlignedConductingElectrons(5 / 3; κ_parallel = 1 / 8, κ_perpendicular = 1 / 64)
const GYROTROPIC = CGLElectrons(1 / 16, 1 / 32, 1.0, 0.5)
const CASES = (
    (THERMAL, 8, CIC(), (;), 2, (DT, DT, DT)),
    (THERMAL, 9, TSC(), (; η = 1 / 16, ηH = 1 / 1024), 1, (DT / 2, 3DT / 4, DT)),
    (SQUARE, 8, TSC(), (; ηH = 1 / 1024), 2, (DT, DT / 2, DT)),
    (SQUARE, 9, CIC(), (; η = 1 / 16), 1, (DT, DT, DT)),
    (CONDUCTING, 8, CIC(), (;), 1, (DT, DT / 2, DT)),
    (GYROTROPIC, 9, TSC(), (;), 1, (DT, DT, DT / 2)),
)

function serial_case(n, closure, shape, coefficients)
    hosts = [row(n, 4n), row(n, n + 1; q = 2, m = 5, density = 1 / 4), row(n, 0; q = 3)]
    g = FourierGrid((n,), (Float64(n),))
    serial = HybridStepper(g, HybridModel(closure; coefficients...), shape, 0)
    foreach(copyto!, serial.fields.B, field(n))
    closure === CONDUCTING && copyto!(serial.fields.pe, pressure(n))
    init!(serial, hosts)
    return serial, hosts
end
