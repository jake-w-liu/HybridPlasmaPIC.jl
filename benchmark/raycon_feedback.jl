# Separate the mesh, ray and time errors of the annular electron heating feedback.
#   julia --startup-file=no --threads=1 --project=. benchmark/raycon_feedback.jl
# Add --short-span to stop the coupled trace before deuterium resonance.
using HybridPlasmaPIC, LinearAlgebra, Test

const H = HybridPlasmaPIC
const LABELS = (0.30, 0.35, 0.40, 0.45, 0.50)
const INNER = 0.04
const OUTER = 0.14
const END_TIME = 1 / 256
const POWER = 512.0

# The absorption reference uses the launch and units in test/raycon/annulus_feedback.jl.
function setup()
    problem = H.Raycon.RayconProblem(;
        eq = H.Raycon.cmod_parameters().eq,
        amass = [1 / 1836, 2.0],
        acharge = [-1.0, 1.0],
        n0 = fill(1e20, 2),
        na = fill(0.9, 2),
        nb = ones(2),
        t0 = fill(3.0, 2),
        ta = fill(0.9, 2),
        tb = ones(2),
        freq = 60e6,
        kphi = -10.0,
    )
    density, temperature = (1e20, 3.0) .* (1 - 0.9 * 0.4^2)
    c = problem.cnst
    units = PlasmaUnits(density, 1.0, 2c.mp, c.e, 4e-7 * pi, c.c)
    kev = units.B0^2 / (1000 * units.mu0 * density * units.e)
    return (; problem, units, density, temperature, kev)
end

function source(case, n, T; labels = (0.4,), rtol = 1e-9, sigma_span = 8e-3, deposition = :midpoint)
    (; problem, units) = case
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        n;
        R0 = problem.eq.r0 / di,
        r_inner = INNER / di,
        r_outer = OUTER / di,
        elongation = problem.eq.elong,
        T,
    )
    feedback = (
        flux_surfaces = labels,
        blend_span = (0.1, 0.7),
        poloidal_samples = length(labels) == 1 ? 64 : 512,
        deposition_scale = 1.0,
    )
    heat = raycon_annulus_heating(
        mesh,
        units,
        problem;
        electron_species = 1,
        electron_power = POWER,
        feedback,
        deposition,
        s = 0.4,
        theta = 0.001,
        kr = -31.5 * di,
        kz = 0.0,
        sigma_span,
        max_conversions = 0,
        rtol,
        atol = rtol / 10,
    )
    return mesh, heat
end

# Independent shell integral. X=(R²−R₀²)/2 and Y=RZ/κ put the Solovev
# surface on a circle of radius A. Since dX dY = R²/κ dR dZ, the volume
# measure R dR dZ at fixed A gives weights proportional to 1/R.
function shell(eq, s, count)
    A = s * eq.iaspr * eq.r0^2
    number = pressure = volume = 0.0
    for i = 0:(count-1)
        sn, cs = sincospi(2i / count)
        R = sqrt(eq.r0^2 + 2A * cs)
        r2 = (R - eq.r0)^2 + (A * sn / R)^2
        number += (1 + r2 / (2OUTER^2)) / R
        pressure += (1 + 0.4 * (R - eq.r0) / OUTER) / R
        volume += inv(R)
    end
    return (number / volume, pressure / number)
end

function profile_error(case, T, m)
    n = (m + 1, 4m + 1, 3)
    mesh, heat = source(case, n, T; labels = LABELS)
    density, pressure = zeros(T, n), zeros(T, n)
    for I in CartesianIndices(density)
        i, j, k = Tuple(I)
        r = (INNER + (OUTER - INNER) * (i - 1) / m) / OUTER
        x = r * cospi(2 * (j - 1) / n[2])
        sn, cs = sincospi(2 * (k - 1) / n[3])
        density[I] = 1 + r^2 / 2 + cs / 8
        pressure[I] = 1 + 0.4x + sn / 4
    end
    samples = H._tah_rf_sample_feedback(heat, density, pressure)
    # Linear interpolation error <= h² max|f''|/8. Density is quadratic
    # in radius, pressure linear in radius and sinusoidal in poloidal angle.
    dn = ((OUTER - INNER) / (OUTER * m))^2 / 8
    dp = 0.4 * (2pi / n[2])^2 / 8
    err = map(LABELS, samples) do s, (number, temperature)
        exact = shell(case.problem.eq, s, 256)
        @test maximum(abs, exact .- shell(case.problem.eq, s, 128)) <= 64eps()
        difference = (number / case.density, temperature / case.kev) .- exact
        @test abs(first(difference)) <= dn + 64eps(T)
        @test abs(last(difference)) <= dp + 1.4dn + 64eps(T)
        return sum(abs2, difference)
    end
    return sqrt(sum(err))
end

function profiles(case, T)
    errors = map((4, 8, 16, 32)) do m
        sample = @timed profile_error(case, T, m)
        println((; T, m, error = sample.value, sample.time, sample.bytes))
        return sample.value
    end
    order = log2(first(errors) / last(errors)) / 3
    println((; T, mesh_order = order))
    @test all(diff(collect(errors)) .< 0)
    @test 1.6 <= order <= 2.4
end

function rays(case)
    for rtol in (1e-6, 1e-7, 1e-8, 1e-9)
        mesh, heat = source(case, (3, 5, 3), Float64; rtol)
        # The separate Python calculation reports seven decimal places.
        for (factor, reference) in ((1, 0.6661846), (2, 0.9228238))
            input = [(case.density, factor * case.temperature)]
            sample = @timed H._tah_rf_trace_feedback(mesh, heat, input)
            mapped, outside, residual = last(sample.value)
            @test mapped + outside + residual == POWER
            @test min(mapped, outside, residual) > 0
            absorbed = Float64((mapped + outside) / POWER)
            error = abs(absorbed - reference)
            println((; rtol, factor, absorbed, error, sample.time, sample.bytes))
            @test error <= 1e-5
            if rtol == 1e-9
                @test error <= 2e-7
            end
        end
    end
end

function plasma(case, sigma_span)
    mesh, heat = source(case, (3, 5, 3), Float64; sigma_span)
    ions = ParticleSet{3,Float64}(2 * 5 * 3; q = 1, m = 1)
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0)
    pe0 = fill(case.temperature / case.kev, mesh.n)
    st = ToroidalAnnulusHybridPIC(mesh, [ions]; pe0, rf_heating = heat)
    return init!(st, st.owners)
end

function trajectory(case, steps, sigma_span)
    build = @timed plasma(case, sigma_span)
    st = build.value
    evolve = @timed for _ = 1:steps
        step!(st, st.owners, END_TIME / steps)
    end
    observe = @timed toroidal_annulus_diagnostics(st)
    report = observe.value
    heat = report.rf_heating
    @test (report.time, report.step) == (END_TIME, steps)
    @test iszero(report.accounting_defect)
    absorbed = heat.cumulative_work + heat.cumulative_outside_absorbed_energy
    @test 0 < heat.cumulative_work < absorbed < POWER * END_TIME
    @test absorbed + heat.cumulative_unabsorbed_residual == POWER * END_TIME
    cost(sample) = (seconds = sample.time, bytes = sample.bytes)
    println((;
        steps,
        absorbed = Float64(absorbed),
        work = Float64(heat.cumulative_work),
        build = cost(build),
        evolve = cost(evolve),
        observe = cost(observe),
        peak_bytes = Sys.maxrss(),
    ))
    return (; pressure = report.fields.pe, absorbed = Float64(absorbed))
end

function feedback(case, sigma_span)
    trajectory(case, 1, sigma_span) # Warm up the complete operation.
    runs = map(steps -> trajectory(case, steps, sigma_span), (2, 4, 8, 16))
    # A trace held at each opening is a first-order approximation of the
    # evolving source. Compare successive solutions at the same physical time.
    for field in (:pressure, :absorbed)
        values = map(run -> getproperty(run, field), runs)
        differences = ntuple(i -> norm(values[i+1] - values[i]), 3)
        order = log2(first(differences) / last(differences)) / 2
        println((; field, differences, time_order = order))
        @test differences[1] > differences[2] > differences[3] > 0
        @test 0.7 <= order <= 1.3
    end
end

function main()
    isempty(ARGS) || ARGS == ["--short-span"] || error("Expected [--short-span]")
    sigma_span = isempty(ARGS) ? 8e-3 : 4e-3
    println((; julia = VERSION, cpu = Sys.CPU_NAME, threads = Threads.nthreads(), sigma_span))
    case = setup()
    @testset "Raycon electron feedback" begin
        @testset "Mesh in $T" for T in (Float32, Float64)
            profiles(case, T)
            flush(stdout)
        end
        @testset "Integrated absorption" begin
            rays(case)
            flush(stdout)
        end
        @testset "Coupled evolution" begin
            feedback(case, sigma_span)
        end
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
