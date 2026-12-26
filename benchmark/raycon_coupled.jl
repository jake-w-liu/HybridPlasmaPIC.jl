# julia --startup-file=no --threads=1 --project=. benchmark/raycon_coupled.jl
include("raycon_feedback.jl")
include("raycon_absorption_reference.jl")
const RefRay = RayconReference

function reference(profile)
    coarse, fine = map(n -> RefRay.integrate(profile, n), (8192, 16384))
    for wave in (coarse, fine)
        @test abs(wave.residual) <= 1e-8
        @test abs(wave.electron + wave.ion + wave.left - 1) <= 2e-8
    end
    @test abs(coarse.electron - fine.electron) <= 2e-8
    @test abs(coarse.ion - fine.ion) <= 2e-8
    @test abs(coarse.mapped_electron - fine.mapped_electron) <= 2e-8
    @test abs(coarse.mapped_ion - fine.mapped_ion) <= 2e-8
    return fine
end

function reference_controls(case)
    # Only inputs specified in the original two-species benchmark are shared.
    (; density, temperature, problem, units) = case
    for (te, ti, known) in ((1, 1, 0.6661846), (2, 1, 0.9228238), (1, 2, 0.3486897))
        input = RefRay.gains(density, te * temperature, density, ti * temperature)
        exact = reference(input)
        @test abs((ti == 2 ? exact.ion : exact.electron) - known) <= 5e-8
        mesh, heat = source(case, (3, 5, 3), Float64)
        if ti == 2
            heat = ion_source(mesh, units, problem)
        end
        # Use the full public standalone amplitude trace at the base setting.
        if te == ti == 1
            trace = H.Raycon.trace_rays(units, problem; heat.ray.launch..., amplitude = true)
            amplitude = only(trace.amplitude)
            @test only(trace.rays).status == amplitude.status == :end_of_span
            terminal = amplitude.y[:, end]
            di = inertial_length(units)
            si = terminal .* [di, di, 1 / di, 1 / di]
            expected = [exact.R, exact.Z, exact.kr, exact.kz]
            @test norm(si - expected) <= 1e-7 * norm(expected)
            @test abs(amplitude.dep[1, end] - exact.electron) <= 2e-7
            @test abs(amplitude.dep[2, end] - exact.ion) <= 2e-7
        end
        if ti == 2
            Q = Rational{BigInt}
            moments = [(
                Q(1),
                Q(ti * temperature) / heat.ray.temperature,
                Q(te * temperature) / heat.ray.temperature,
            )]
            _, shares = H._tah_ion_rf_trace_feedback(mesh, heat, moments)
            @test abs(Float64(sum(shares[1:2]) / POWER) - exact.ion) <= 2e-7
        else
            _, shares = H._tah_rf_trace_feedback(mesh, heat, [(density, te * temperature)])
            @test abs(Float64(sum(shares[1:2]) / POWER) - exact.electron) <= 2e-7
        end
        println((; te, ti, exact, measured = Float64(sum(shares[1:2]) / POWER)))
    end
end

function ion_source(mesh, units, problem; deposition = :midpoint)
    return raycon_annulus_ion_heating(
        mesh,
        units,
        problem;
        ion_species = 2,
        population = 1,
        ion_power = POWER,
        deposition_scale = 1,
        deposition,
        feedback = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64),
        s = 0.4,
        theta = 0.001,
        kr = -31.5 * inertial_length(units),
        kz = 0.0,
        sigma_span = 8e-3,
        max_conversions = 0,
        rtol = 1e-9,
        atol = 1e-10,
    )
end

function live(case, cells, radial; rtol = 1e-9, warm = false, deposition = :midpoint)
    n = (cells + 1, 2cells + 1, 3)
    mesh, heat = source(case, n, Float64; rtol, deposition)
    ppc = (radial, 1, warm ? 2 : 1)
    count = prod(ppc) * cells * n[2] * n[3]
    ions = ParticleSet{3,Float64}(count; q = 1, m = 1)
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0, particles_per_cell = ppc)
    temperature = case.temperature / case.kev
    pe0 = fill(temperature, n)
    if warm
        # Opposed beams in every cell supply all three thermal components.
        phase = floor.(Int, 2 .* ions.x[3] ./ mesh.dx[3])
        for v in ions.v
            v .= sqrt(temperature) .* (-1) .^ phase
        end
        ion = ion_source(mesh, case.units, case.problem; deposition)
        st = ToroidalAnnulusHybridPIC(mesh, [ions]; pe0, ion_rf_heating = ion)
    else
        st = ToroidalAnnulusHybridPIC(mesh, [ions]; pe0, rf_heating = heat)
    end
    init!(st, st.owners)
    return st
end

function observed(st)
    report = toroidal_annulus_diagnostics(st)
    @test iszero(report.accounting_defect)
    @test abs(report.deposited_charge_defect) <= 1e-12 * only(report.charge)
    return report
end

# Integrate over r,θ,φ with the two half-weight end rings. The toroidal
# sectors have equal extent. This uses no metric or quadrature helper.
function pressure_response(case, report, cells)
    heat = report.rf_heating
    pi0 = case.temperature / case.kev
    delta = report.fields.pe .- pi0
    source = Float64.(heat.gain_one_power_density)
    increment = report.last_dt * (5 / 3 - 1) .* source
    error = norm(delta .- increment) / norm(delta)
    @test error <= 1e-3
    di, eq = inertial_length(case.units), case.problem.eq
    dr = (OUTER - INNER) / (di * cells)
    ntheta, nphi = size(delta, 2), size(delta, 3)
    gained = 0.0
    for I in CartesianIndices(delta)
        i, j, _ = Tuple(I)
        r = INNER / di + (i - 1) * dr
        R = eq.r0 / di + r * cospi(2 * (j - 1) / ntheta)
        width = i in (1, cells + 1) ? dr / 2 : dr
        dV = width * (2pi)^2 * R * r * eq.elong / (ntheta * nphi)
        gained += delta[I] * dV / (5 / 3 - 1)
    end
    relative = abs(gained / Float64(heat.last_work) - 1)
    @test relative <= 1e-4
    return (; error, relative)
end

function crossing_width(case, heat, samples)
    # These are the actual adaptive segments. The SI reference independently
    # integrates to both wall crossings instead of classifying a midpoint.
    profile = H._tah_rf_profile_correction(heat.ray, case.problem, 1, samples)
    problem = H.Raycon._with_electron_profile(case.problem, profile)
    wave = only(H._tah_rf_run_trace(heat.ray, problem).amplitude)
    di = inertial_length(case.units)
    eq = problem.eq
    radius(j) = hypot(wave.y[1, j] * di - eq.r0, wave.y[2, j] * di / eq.elong)
    width = 0.0
    crossings = 0
    for i = 2:length(wave.sigma)
        if (radius(i - 1) < INNER) != (radius(i) < INNER)
            width += wave.dep[1, i] - wave.dep[1, i-1]
            crossings += 1
        end
    end
    @test crossings == 2
    return width
end

function check_electron(case, source, report, rtol)
    heat = report.rf_heating
    ne, te = only(heat.opening_density_and_temperature)
    truth = reference(RefRay.gains(ne, te))
    absorbed = heat.last_work + heat.last_outside_absorbed_energy
    @test 0 < heat.last_work <= absorbed
    @test absorbed + heat.last_unabsorbed_residual == report.last_dt * POWER
    actual = Float64(absorbed / heat.last_launch_energy)
    deviation = abs(actual - truth.electron)
    tolerance = rtol == 1e-9 ? 2e-7 : 1e-5
    @test deviation <= tolerance
    width = crossing_width(case, source, heat.opening_density_and_temperature)
    mapped = Float64(heat.last_work / heat.last_launch_energy)
    difference = mapped - truth.mapped_electron
    @test abs(difference) <= width + tolerance
    return (; actual, deviation, ne, te, mapped, difference, width)
end

function opening(case, cells, radial)
    st = live(case, cells, radial)
    sample = @timed step!(st, st.owners, 1 / 16384)
    report = observed(st)
    @test report.energy.kinetic > 0
    ray = check_electron(case, st.rf_heating, report, 1e-9)
    pressure = pressure_response(case, report, cells)
    println((; cells, radial, ray, pressure, sample.time, sample.bytes))
    flush(stdout)
    return ray.actual
end

function spatial(case)
    continuum = reference(RefRay.gains()).electron
    mesh = map(m -> opening(case, m, 1), (4, 8, 16))
    errors = abs.(mesh .- continuum)
    order = log2(errors[1] / errors[3]) / 2
    println((; continuum, errors, mesh_order = order))
    @test errors[1] > errors[2] > errors[3] > 0
    @test 1.5 <= order <= 2.5
    # Reuse the first mesh and vary the composite midpoint quadrature.
    load = (first(mesh), map(r -> opening(case, 4, r), (2, 4, 8))...)
    differences = abs.(diff(collect(load)))
    order = log2(differences[1] / differences[3]) / 2
    println((; differences, load_order = order))
    @test differences[1] > differences[2] > differences[3] > 0
    @test 1.5 <= order <= 2.5
end

function coupled_rays(case)
    widths = Float64[]
    for rtol in (1e-6, 1e-7, 1e-8, 1e-9)
        st = live(case, 2, 1; rtol)
        initial = deepcopy(st.beta)
        for i = 1:4
            step!(st, st.owners, END_TIME / 4)
            report = observed(st)
            @test report.energy.kinetic > 0 && report.beta != initial
            ray = check_electron(case, st.rf_heating, report, rtol)
            i == 1 && push!(widths, ray.width)
            println((; rtol, i, ray, transfer = Float64(report.rf_heating.cumulative_work)))
        end
    end
    @test last(widths) < first(widths)
end

function ion_history(case, steps)
    st = live(case, 2, 2; warm = true)
    dose = 0.0
    for _ = 1:steps
        step!(st, st.owners, END_TIME / steps)
        report = observed(st)
        heat = report.ion_rf_heating
        ne, ti, te = only(heat.opening_density_and_temperatures)
        exact = reference(RefRay.gains(ne, te, ne, ti))
        last = heat.last_partition
        absorbed = last.mapped_absorption + last.outside_absorption
        @test 0 < last.mapped_absorption <= absorbed
        @test absorbed + last.unabsorbed_residual == last.launched == report.last_dt * POWER
        @test heat.cumulative_work.ideal + heat.total_pending ==
              heat.cumulative_partition.mapped_absorption
        @test abs(Float64(absorbed / last.launched) - exact.ion) <= 2e-7
        dose += Float64(absorbed)
    end
    r = observed(st).ion_rf_heating
    @test r.cumulative_work.stored > 0
    println((;
        steps,
        dose,
        transfer = Float64(r.cumulative_work.stored),
        pending = Float64(r.total_pending),
    ))
    return (; dose, velocity = vcat(only(st.owners).v...))
end

function ion_limit(case)
    runs = map(n -> ion_history(case, n), (2, 4, 8, 16))
    for field in (:dose, :velocity)
        values = map(run -> getproperty(run, field), runs)
        differences = ntuple(i -> norm(values[i+1] - values[i]), 3)
        order = log2(first(differences) / last(differences)) / 2
        println((; field, differences, time_order = order))
        @test differences[1] > differences[2] > differences[3] > 0
        @test 0.7 <= order <= 1.3
    end
end

function coupled_main()
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    case = setup()
    @testset "Annulus heating with an independent ray" begin
        for (name, operation) in (
            ("SI absorption", reference_controls),
            ("Mesh and marker refinement", spatial),
            ("Adaptive rays", coupled_rays),
            ("Time refinement with ion heating", ion_limit),
        )
            @testset "$name" begin
                operation(case)
            end
            flush(stdout)
        end
    end
    println((; peak_bytes = Sys.maxrss()))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    coupled_main()
end
