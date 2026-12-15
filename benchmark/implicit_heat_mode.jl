# julia --startup-file=no --threads=1 --project=. benchmark/implicit_heat_mode.jl
module ImplicitHeatMode
using HybridPlasmaPIC

const N = 8
const L = 2π
const DX = L / N
const AMPLITUDE = 2.0^-13
const SOLVE_TOL = 512eps(Float64)

# At k=1, A maps grid forces to marker velocities and marker velocities
# back to the grid. A displacement X*sin(x) deposits -D*X*cos(x).
symbols(::CIC) = (cos(DX / 2), 2sin(DX / 2) / DX, 0.5)
symbols(::TSC) = ((3 + cos(DX)) / 4, sin(DX) / DX, 0.0)
symbols(::PCS) = ((2 + cos(DX)) / 3, sin(DX) / DX, 0.0)

function thermal_mode(shape)
    A, D, offset = symbols(shape)
    # The real root solves the coupled density, longitudinal velocity
    # and pressure equations. The cubic increases on [-1,0] for these A.
    f(x) = x^3 + x^2 + 2A^2 * x + D * A
    lo, hi = -1.0, 0.0
    @assert f(lo) < 0 < f(hi) && 2A^2 > 1 / 3
    while nextfloat(lo) < hi
        mid = (lo + hi) / 2
        if f(mid) > 0
            hi = mid
        else
            lo = mid
        end
    end
    rate = lo
    velocity = -rate / D
    pressure = rate * velocity / A
    return (; rate, velocity, pressure, offset, displacement = -1 / D)
end

function setup(shape, closure)
    g = FourierGrid((N,), (L,))
    particles = ParticleSet{1,Float64}(N; q = 1.0, m = 1.0)
    particles.x[1] .= DX .* (0:(N-1))
    fill!(particles.weight, DX)
    species = [particles]
    st = ImplicitHybridStepper(
        g,
        HybridModel(closure),
        shape,
        species;
        nonlinear_atol = SOLVE_TOL,
        nonlinear_rtol = 0.0,
        preconditioner = :hall_advection,
    )
    fill!(st.fields.B[1], 1.0)
    return st, species
end

function measure(shape, steps)
    mode = thermal_mode(shape)
    closure = ConductingElectrons(2.0; κ = 1.0)
    st, species = setup(shape, closure)
    cosine = [cospi(2j / N) for j = 0:(N-1)]
    sine = [sinpi(2 * (j + mode.offset) / N) for j = 0:(N-1)]
    for j in eachindex(sine)
        origin = DX * (j - 1 + mode.offset)
        species[1].x[1][j] = origin + AMPLITUDE * mode.displacement * sine[j]
        species[1].v[1][j] = AMPLITUDE * mode.velocity * sine[j]
        st.fields.pe[j] = 1 + AMPLITUDE * mode.pressure * cosine[j]
    end
    init!(st, species)
    evaluations = 0
    for i = 1:steps
        step!(st, species, 1 / steps)
        report = st.last_report
        evaluations += report.solver.residual_evaluations
        @assert report.pressure.exact_residual <= Rational{BigInt}(SOLVE_TOL)
        @assert report.pressure.particle_work < 0 && report.pressure.ion_current_work < 0
        @assert minimum(st.fields.n) > 0 && minimum(st.fields.pe) > 0
        if steps == 8 && i == 4
            st, species = mktempdir() do dir
                path = joinpath(dir, "conduction.chk")
                save_checkpoint(path, st, species)
                restored, dest = setup(shape, closure)
                load_checkpoint!(restored, dest, path)
                @assert isequal(restored.fields.pe, st.fields.pe)
                @assert isequal(dest[1].x, species[1].x) && isequal(dest[1].v, species[1].v)
                return restored, dest
            end
        end
    end
    @assert st.time[] == 1 && st.step[] == steps
    project(a, basis) = 2sum(a .* basis) / (N * AMPLITUDE)
    gains = (
        project(st.fields.n .- 1, cosine),
        project(species[1].v[1], sine) / mode.velocity,
        project(st.fields.pe .- 1, cosine) / mode.pressure,
    )
    z = mode.rate / (2steps)
    midpoint = ((1 + z) / (1 - z))^steps
    # Quadratic terms populate zero and second harmonics. Allow for cubic
    # feedback and accumulated residuals in each normalized fundamental.
    tolerance = 32 * (AMPLITUDE^2 + steps * SOLVE_TOL / AMPLITUDE)
    @assert maximum(abs, gains .- midpoint) < tolerance
    errors = abs.(gains .- exp(mode.rate))
    println((; shape, steps, rate = mode.rate, gains, midpoint, errors, evaluations))
    return errors
end

function nyquist()
    # Oblique B=(1,1,0) gives Kxx=(κ_parallel+κ_perpendicular)/2.
    # The odd pressure gradient vanishes, while the full heat symbol remains.
    kp, kt = 1 / 8, 1 / 32
    closure = FieldAlignedConductingElectrons(2.0; κ_parallel = kp, κ_perpendicular = kt)
    st, species = setup(TSC(), closure)
    fill!(st.fields.B[2], 1.0)
    pattern = [(-1.0)^j / 4 for j = 0:(N-1)]
    st.fields.pe .= 1 .+ pattern
    init!(st, species)
    h = 1 / 8
    z = -h * (π / DX)^2 * (kp + kt) / 4
    factor = (1 + z) / (1 - z)
    for i = 1:8
        step!(st, species, h)
        error = maximum(abs, st.fields.pe .- (1 .+ pattern .* factor^i))
        @assert error <= 8i * SOLVE_TOL
        @assert all(v -> maximum(abs, v) <= 8i * SOLVE_TOL, species[1].v)
        println((; mode = :oblique_nyquist, i, factor, error))
    end
end

function main()
    for shape in (CIC(), TSC(), PCS())
        previous = measure(shape, 4)
        for steps in (8, 16)
            errors = measure(shape, steps)
            orders = log2.(previous ./ errors)
            println((; shape, steps, orders))
            @assert all(order -> abs(order - 2) < 0.15, orders)
            previous = errors
        end
    end
    nyquist()
end

main()
end
