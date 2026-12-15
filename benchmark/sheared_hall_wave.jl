# julia --startup-file=no --threads=1 --project=. benchmark/sheared_hall_wave.jl
module ShearedHallWave
using HybridPlasmaPIC

const LENGTHS = (3.0, 3.0, 5.0)
const K = 2π / LENGTHS[3]
const SHEAR = 0.25
const B = 1 / 8
const STOP = 1 / 4

# A nodal TSC convolution has coefficients (1,6,1)/8. Translations
# in x and y leave the full lattice sum unchanged on each z plane.
function mode(alpha)
    trace = K^2 + alpha^2 - 1
    omega = (trace + hypot(trace, 2K)) / 2
    u = B * K * alpha / (omega + 1 - alpha^2)
    return (; alpha, omega, u)
end

function seed(::Type{T}, nz; quadrature = false) where {T}
    n = (3, 3, nz)
    g = FourierGrid(n, T.(LENGTHS))
    mesh = PeriodicShearGrid(g; amplitude = SHEAR)
    p = ParticleSet{3,T}(prod(n))
    load_sheared_uniform!(p, mesh; number_density = 1)
    wave = mode((3 + cospi(2 / nz)) / 4)
    # Every k_i beta_i vanishes in this mode. There is no nonzero
    # longitudinal scale for a relative divergence tolerance.
    st = ShearedPeriodicHybridPIC(mesh, [p]; Te = 0, div_atol = 1024eps(T))
    for (m, I) in enumerate(CartesianIndices(n))
        y = (I[2] - 1) / n[2]
        slope = 2π * SHEAR / LENGTHS[2] * cospi(2y)
        s, c = sincospi(2 * (I[3] - 1) / nz)
        st.beta[1][I] = B * (c - slope * s)
        st.beta[2][I] = B * s
        p.v[1][m] = wave.u * (quadrature ? -s : c)
        p.v[2][m] = wave.u * (quadrature ? c : s)
    end
    init!(st)
    return st, p, wave
end

function check_work(::Type{T}) where {T}
    # Turning v by a quarter cycle gives nonzero work on both sides of
    # the ion/grid and magnetic/curl pairings, with the same known scale.
    st, _, wave = seed(T, 5; quadrature = true)
    f = st.fields
    average(J) = sum(sum(J[c] .* f.E[c]) for c = 1:3) / length(f.n)
    expected = K * B * wave.alpha * wave.u
    ion, current = average(f.Ji), average(f.J)
    report = sheared_hybrid_diagnostics(st)
    @assert isapprox(ion, expected; rtol = 256eps(T))
    @assert isapprox(current, expected; rtol = 256eps(T))
    work = expected * prod(LENGTHS)
    @assert abs(report.ion_work_pairing_defect) <= 256eps(T) * work
    @assert abs(report.magnetic_curl_work_defect) <= 256eps(T) * work
    particle_defect = report.ion_work_pairing_defect
    curl_defect = report.magnetic_curl_work_defect
    println((; T, expected, ion, current, particle_defect, curl_defect))
end

function measure(nz, steps)
    st, p, wave = seed(Float64, nz)
    origin = map(copy, p.x)
    for _ = 1:steps
        step!(st, st.owners, STOP / steps)
    end
    @assert st.time == STOP && st.step == steps
    report = sheared_hybrid_diagnostics(st)
    @assert report.range_resolved && maximum(abs, st.fields.n .- 1) <= 4096eps(Float64)
    @assert maximum(abs, report.momentum) <= 4096eps(Float64) * prod(LENGTHS)
    field = velocity = orbit = continuum = 0.0
    ideal = mode(1.0)
    for (m, I) in enumerate(CartesianIndices(st.g.n))
        phase = 2π * (I[3] - 1) / nz
        w = cis(phase + wave.omega * STOP)
        b = complex(st.fields.B[1][I], st.fields.B[2][I])
        v = complex(p.v[1][m], p.v[2][m])
        field = max(field, abs(b - B * w), abs(st.fields.B[3][I] - 1))
        velocity = max(velocity, abs(v - wave.u * w), abs(p.v[3][m]))
        continuum = max(continuum, abs(b - B * cis(phase + ideal.omega * STOP)))
        # Compare physical coordinates across wraps using the analytic
        # embedding, without invoking either of the package's map functions.
        initial = origin[1][m] + SHEAR * sinpi(2 * origin[2][m] / LENGTHS[2])
        final = p.x[1][m] + SHEAR * sinpi(2 * p.x[2][m] / LENGTHS[2])
        motion = wave.u * (w - cis(phase)) / (im * wave.omega)
        dx = rem(final - initial - real(motion), LENGTHS[1], RoundNearest)
        dy = rem(p.x[2][m] - origin[2][m] - imag(motion), LENGTHS[2], RoundNearest)
        dz = rem(p.x[3][m] - origin[3][m], LENGTHS[3], RoundNearest)
        orbit = max(orbit, hypot(dx, dy, dz))
    end
    energy = prod(LENGTHS) * (1 + B^2 + wave.u^2) / 2
    drift = abs(report.energy.total - energy) / energy
    @assert drift <= 2 * field + 256eps(Float64)
    println((; nz, steps, wave, field, velocity, orbit, continuum, drift))
    return (; field, velocity, orbit, continuum)
end

function main()
    for T in (Float32, Float64)
        check_work(T)
    end
    previous = measure(5, 4)
    for steps in (8, 16)
        current = measure(5, steps)
        for observable in (:field, :velocity, :orbit)
            order = log2(previous[observable] / current[observable])
            println((; steps, observable, order))
            @assert abs(order - 4) < 0.2
        end
        previous = current
    end
    n = 9
    previous = measure(n, 16)
    for nz in (13, 17)
        current = measure(nz, 16)
        order = log(previous.continuum / current.continuum) / log(nz / n)
        println((; nz, observable = :continuum, order))
        @assert abs(order - 2) < 0.25
        previous, n = current, nz
    end
end

main()
end
