using HybridPlasmaPIC
using FFTW: fft, ifft
using LinearAlgebra: norm

include("packet.jl")
include("reflection.jl")

# Fixed from the normal cases before any oblique result. Their measured return
# fluences differ from the discrete solution by at most 0.2%. A control must
# miss by more than this. PML and CPML use each other's stretch. The scalar
# layer nearly equals PML at normal incidence, so it uses its continuum limit.
const PREDICTION_TOLERANCE = 0.02

# The complete scattered trace must follow from the vacuum trace. Both runs and the transforms
# round in Float64, and the return of a layer is up to a thousand times smaller than its source.
# A layer with another stretch must miss by a thousand times this error.
const TRACE_TOLERANCE = 1e-8

# Grid, launch and reference controls that run in their own hosted job.
const NORMAL_CHECKS = ("normal-pml-fine", "normal-cpml-wide-taper", "normal-cpml-padded")

const CASES = [
    LayerCase("normal-conductive", :conductive),
    LayerCase("normal-pml", :pml),
    LayerCase("normal-cpml", :cpml),
    LayerCase("normal-cpml-long-wave", :cpml; wavelength = 2.0),
    LayerCase("normal-cpml-short-wave", :cpml; wavelength = 0.5),
    LayerCase("normal-cpml-fine", :cpml; resolution = 32),
    LayerCase("normal-pml-fine", :pml; resolution = 32),
    LayerCase("normal-cpml-wide-taper", :cpml; taper_flat = 2.5),
    LayerCase("normal-cpml-padded", :cpml; padding = 512),
    LayerCase("normal-cpml-shallow", :cpml; depth = 1.0),
    LayerCase("normal-cpml-deep", :cpml; depth = 3.0),
    LayerCase("oblique-conductive-te", :conductive; geometry = :slab, transverse_mode = 2),
    LayerCase("oblique-pml-te", :pml; geometry = :slab, transverse_mode = 2),
    LayerCase("oblique-cpml-te", :cpml; geometry = :slab, transverse_mode = 2),
    LayerCase("oblique-cpml-tm", :cpml; geometry = :slab, transverse_mode = 2, polarization = :tm),
    LayerCase("oblique-pml-tm", :pml; geometry = :slab, transverse_mode = 2, polarization = :tm),
    LayerCase("oblique-cpml-low-angle", :cpml; geometry = :slab, transverse_mode = 1),
    LayerCase("oblique-cpml-steep", :cpml; geometry = :slab, transverse_mode = 3),
    LayerCase(
        "oblique-cpml-te-coarse",
        :cpml;
        geometry = :slab,
        transverse_mode = 2,
        resolution = 8,
    ),
    LayerCase(
        "oblique-cpml-te-fine",
        :cpml;
        geometry = :slab,
        transverse_mode = 2,
        resolution = 32,
    ),
    LayerCase(
        "corner-conductive",
        :conductive;
        geometry = :corner,
        resolution = 8,
        depth = 1.5,
        profile = :cubic,
    ),
    LayerCase("corner-pml", :pml; geometry = :corner, resolution = 8, depth = 1.5),
    LayerCase("corner-cpml", :cpml; geometry = :corner, resolution = 8, depth = 1.5),
    LayerCase("corner-cpml-fine", :cpml; geometry = :corner, resolution = 16, depth = 1.5),
]

# Resident memory from Linux, or missing on other systems.
function resident_bytes()
    path = "/proc/self/statm"
    isfile(path) || return missing
    pages = parse(Int, split(read(path, String))[2])
    return pages * Int(ccall(:getpagesize, Cint, ()))
end

# The exact layer rows allocate many short-lived integers. Separate live data,
# uncollected garbage and memory that the C allocator keeps after a collection.
function report_memory(step, last_step)
    iszero(rem(step, 50)) || step == last_step || return nothing
    gib(value) = ismissing(value) ? value : round(value / 2^30; digits = 3)
    before = (live = Base.gc_live_bytes(), resident = resident_bytes())
    GC.gc()
    after = (live = Base.gc_live_bytes(), resident = resident_bytes())
    Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
    println((;
        step,
        last_step,
        live = gib(before.live),
        resident = gib(before.resident),
        collected_live = gib(after.live),
        collected_resident = gib(after.resident),
        trimmed_resident = gib(resident_bytes()),
    ))
    flush(stdout)
    return nothing
end

function matched_vacuum(n, case, plan)
    grid = YeeGrid(n, map(count -> count * plan.dx, n); boundaries = plan.boundaries)
    return seed_packet!(MaxwellVacuum(grid; c = 1.0), case, plan)
end

function check_common_seed(reference, vacuums)
    for vacuum in vacuums, family in (:E, :B)
        a, b = getproperty(vacuum.fields, family), getproperty(reference.fields, family)
        for (short, long) in zip(a, b)
            all(index -> isequal(short[index], long[index]), CartesianIndices(short)) || throw(
                ArgumentError(
                    "material and vacuum runs have different seed data on their common grid",
                ),
            )
        end
    end
    return nothing
end

function material_run(case, plan, active_axes)
    vacuum = matched_vacuum(plan.n, case, plan)
    cells = ntuple(d -> (0, d in active_axes ? plan.depth : 0), length(plan.n))
    peaks = map(width -> (0.0, iszero(width[2]) ? 0.0 : case.peak_rate), cells)
    dt, profile = plan.dt, case.profile
    owner = if case.method === :conductive
        YeeConductiveLayer(vacuum; dt, cells, peak_rate = peaks, profile, face_accounting = true)
    elseif case.method === :pml
        YeePML(vacuum; dt, cells, peak_rate = peaks, profile)
    else
        kappa = map(width -> (1.0, iszero(width[2]) ? 1.0 : CPML_PEAKS[1]), cells)
        alpha = map(width -> (0.0, iszero(width[2]) ? 0.0 : CPML_PEAKS[2]), cells)
        YeePML(
            vacuum;
            dt,
            cells,
            peak_rate = peaks,
            profile,
            kappa_peak = kappa,
            alpha_peak = alpha,
        )
    end
    init!(owner)
    return (; vacuum, owner)
end

function budget_row(run, name, stage)
    owner = run.owner
    if owner isa YeeConductiveLayer
        d = absorber_diagnostics(owner)
        return (;
            run = name,
            stage,
            d.step,
            d.time,
            field_energy = Float64(d.field_energy_exact),
            loss = Float64(d.total_loss),
            exchange = missing,
            defect = Float64(d.total_field_defect),
            high_x_loss = Float64(d.total_face_loss[1][2]),
            high_y_loss = length(d.total_face_loss) == 2 ? Float64(d.total_face_loss[2][2]) :
                          missing,
            electric_memory_square_sum = missing,
            magnetic_memory_square_sum = missing,
            exact_budget_closed = iszero(d.bookkeeping_residual),
        )
    end
    d = pml_diagnostics(owner)
    return (;
        run = name,
        stage,
        d.step,
        d.time,
        field_energy = Float64(d.field_energy_exact),
        loss = missing,
        exchange = Float64(d.total_exchange),
        defect = Float64(d.total_field_defect),
        high_x_loss = missing,
        high_y_loss = missing,
        electric_memory_square_sum = Float64(d.electric_memory_square_sum),
        magnetic_memory_square_sum = Float64(d.magnetic_memory_square_sum),
        exact_budget_closed = iszero(d.bookkeeping_residual),
    )
end

function checkpoint_stages(plan)
    stages = Dict(0 => :opening, plan.reflection.last => :return, plan.last_step => :late)
    plan.incident === nothing || (stages[plan.incident.last] = :incident)
    return stages
end

function slab_probe(vacuums, case, plan)
    electric = case.polarization === :te
    family = electric ? :electric : :magnetic
    coordinates = yee_coordinates(first(vacuums).g, family, 3)
    index = findfirst(==(plan.plane), first(coordinates))
    index === nothing && throw(ArgumentError("measurement plane is off its selected Yee lattice"))
    for vacuum in vacuums
        peer = yee_coordinates(vacuum.g, family, 3)
        peer[1][index] == plan.plane && (length(peer) == 1 || peer[2] == coordinates[2]) ||
            throw(ArgumentError("incident and reflected probe lattices differ"))
    end
    phase =
        length(coordinates) == 1 ? ComplexF64[] :
        map(y -> cis(-plan.carrier.k[2] * y), coordinates[2])
    return (; electric, index, phase)
end

function probe_value(vacuum, probe)
    field = probe.electric ? vacuum.fields.E[3] : vacuum.fields.B[3]
    index = probe.index
    isempty(probe.phase) && return ComplexF64(field[index])
    return sum(j -> field[index, j] * probe.phase[j], eachindex(probe.phase)) / length(probe.phase)
end

function fluence(samples, field, window, dt)
    return dt * sum(
        abs2(getproperty(sample, field)) for
        sample in samples if window.first <= sample.step <= window.last
    )
end

function spectrum(samples, field, window, omega, dt)
    return dt * sum(
        getproperty(sample, field) * cis(omega * sample.time) for
        sample in samples if window.first <= sample.step <= window.last
    )
end

# Compare the measured spectrum with the harmonic solution of the same map.
function predictions(case, plan, spectral)
    scalar, cpml = case.method === :conductive, case.method === :cpml
    peaks, other = cpml ? (CPML_PEAKS, CLASSICAL_PEAKS) : (CLASSICAL_PEAKS, CPML_PEAKS)
    rows = map(vec(plan.modes), vec(spectral)) do mode, row
        predicted, limit, control = if scalar
            power = conductive_continuum_power(case, mode)
            conductive_reflection(case, plan, harmonic(plan, mode)), power, power
        else
            wave = harmonic(plan, mode)
            discrete_reflection(case, plan, wave, peaks),
            continuum_power(case, mode, peaks),
            abs2(discrete_reflection(case, plan, wave, other))
        end
        measured = row.resolved ? complex(row.response_real, row.response_imag) : missing
        return (;
            row.frequency,
            incident_power = abs2(complex(row.incident_real, row.incident_imag)),
            measured_power = row.response_power,
            predicted_real = real(predicted),
            predicted_imag = imag(predicted),
            predicted_power = abs2(predicted),
            relative_error = abs(measured - predicted) / abs(predicted),
            continuum_power = limit,
            control_power = control,
            row.resolved,
        )
    end
    used = filter(row -> row.resolved, rows)
    isempty(used) && return nothing
    incident = sum(row -> row.incident_power, used)
    weighted(field) = sum(row -> row.incident_power * getproperty(row, field), used) / incident
    summary = (;
        discrete = weighted(:predicted_power),
        continuum = weighted(:continuum_power),
        control = weighted(:control_power),
        largest_bin_error = maximum(row -> row.relative_error, used),
    )
    return (; rows, summary)
end

# Compare the complete traces with the response of the same layer to the vacuum trace.
function causal_predictions(case, plan, samples)
    incident = [ComplexF64(sample.reference) for sample in samples]
    scalar, cpml = case.method === :conductive, case.method === :cpml
    peaks, other = cpml ? (CPML_PEAKS, CLASSICAL_PEAKS) : (CLASSICAL_PEAKS, CPML_PEAKS)
    respond(reflection) = causal_response(reflection, case, plan, incident)
    expected = respond() do wave
        return scalar ? conductive_reflection(case, plan, wave) :
               discrete_reflection(case, plan, wave, peaks)
    end
    control = respond(wave -> discrete_reflection(case, plan, wave, scalar ? peaks : other))
    bare = respond(wave -> bare_reflection(case, plan, wave))
    miss(prediction, field) =
        norm(getproperty.(samples, field) - prediction) / norm(getproperty.(samples, field))
    window = (plan.reflection.first+1):(plan.reflection.last+1)
    source = fluence(samples, :reference, plan.incident, plan.dt)
    returned(prediction) = plan.dt * sum(abs2, view(prediction, window)) / source
    summary = (;
        plan.single_echo,
        trace_error = miss(expected, :scattered),
        bare_trace_error = miss(bare, :pec_scattered),
        control_trace_error = miss(control, :scattered),
        discrete = returned(expected),
        control = returned(control),
    )
    return (; expected, summary)
end

function slab_measurements(case, plan)
    reference = matched_vacuum(plan.reference_n, case, plan)
    bare = matched_vacuum(plan.n, case, plan)
    active = material_run(case, plan, (1,))
    check_common_seed(reference, (bare, active.vacuum))
    probe = slab_probe((reference, bare, active.vacuum), case, plan)
    samples, budgets = NamedTuple[], NamedTuple[]
    stages = checkpoint_stages(plan)
    dt = plan.dt
    for step = 0:plan.last_step
        if step > 0
            step_maxwell!(reference, dt)
            step_maxwell!(bare, dt)
            step_maxwell!(active.owner, dt)
        end
        incoming = probe_value(reference, probe)
        measured = probe_value(active.vacuum, probe)
        control = probe_value(bare, probe)
        push!(
            samples,
            (;
                step,
                time = step * dt,
                reference = incoming,
                layer = measured,
                pec = control,
                scattered = measured - incoming,
                pec_scattered = control - incoming,
            ),
        )
        haskey(stages, step) && push!(budgets, budget_row(active, :layer, stages[step]))
        report_memory(step, plan.last_step)
    end
    incident = fluence(samples, :reference, plan.incident, dt)
    isfinite(incident) && incident > 0 ||
        throw(ArgumentError("reference incident probe has no resolved fluence"))
    ratio(field, window) = fluence(samples, field, window, dt) / incident
    summary = (
        incident_fluence = incident,
        return_fluence_ratio = ratio(:scattered, plan.reflection),
        late_fluence_ratio = ratio(:scattered, plan.late),
        pec_return_fluence_ratio = ratio(:pec_scattered, plan.reflection),
        reference_return_leakage = ratio(:reference, plan.reflection),
        pre_return_scattered_ratio = ratio(:scattered, plan.early),
    )
    frequencies = collect(mode.omega for mode in plan.modes)
    source = map(omega -> spectrum(samples, :reference, plan.incident, omega, dt), frequencies)
    largest = maximum(abs2, source)
    # The limit flags bins poorly illuminated by this finite observation. It
    # does not set a reflection acceptance threshold.
    floor = 1e-8 * largest
    spectral = map(frequencies, source) do omega, incoming
        scattered = spectrum(samples, :scattered, plan.reflection, omega, dt)
        control = spectrum(samples, :pec_scattered, plan.reflection, omega, dt)
        noise = spectrum(samples, :reference, plan.reflection, omega, dt)
        resolved = abs2(incoming) > floor
        response = resolved ? scattered / incoming : missing
        return (
            frequency = omega / (2π),
            incident_real = real(incoming),
            incident_imag = imag(incoming),
            reflected_real = real(scattered),
            reflected_imag = imag(scattered),
            response_real = resolved ? real(response) : missing,
            response_imag = resolved ? imag(response) : missing,
            response_power = resolved ? abs2(response) : missing,
            pec_power = resolved ? abs2(control / incoming) : missing,
            reference_leakage = resolved ? abs2(noise / incoming) : missing,
            resolved,
        )
    end
    causal = causal_predictions(case, plan, samples)
    trace = map(samples, causal.expected) do row, expected
        return (;
            row.step,
            row.time,
            reference_real = real(row.reference),
            reference_imag = imag(row.reference),
            layer_real = real(row.layer),
            layer_imag = imag(row.layer),
            pec_real = real(row.pec),
            pec_imag = imag(row.pec),
            scattered_real = real(row.scattered),
            scattered_imag = imag(row.scattered),
            expected_real = real(expected),
            expected_imag = imag(expected),
        )
    end
    prediction = predictions(case, plan, spectral)
    return (; trace, budgets, spectral, summary, prediction, causal = causal.summary)
end

function corner_ranges(vacuum, reference, roi)
    return ntuple(2) do field
        family = field == 1 ? :electric : :magnetic
        ntuple(3) do c
            points = yee_coordinates(vacuum.g, family, c)
            extended = yee_coordinates(reference.g, family, c)
            ranges = map(points, extended) do line, other
                indices = searchsortedfirst(line, roi[1]):searchsortedlast(line, roi[2])
                !isempty(indices) && all(i -> line[i] == other[i], indices) ||
                    throw(ArgumentError("corner observation mismatch between Yee lattices"))
                return indices
            end
            return CartesianIndices(ranges)
        end
    end
end

function corner_energy(both, x_only, y_only, bare, reference, ranges, volume)
    scattered = interaction = control = 0.0
    for (field, lattice) in zip((:E, :B), ranges)
        candidate, x, y, pec, free =
            map(v -> getproperty(v.fields, field), (both, x_only, y_only, bare, reference))
        for c = 1:3, index in lattice[c]
            scattered += abs2(candidate[c][index] - free[c][index])
            control += abs2(pec[c][index] - free[c][index])
            # Both single-face controls retain PEC on the inactive upper face.
            # Subtract the effect of switching on x at fixed y, once with and
            # once without the y layer. All four terms share the small grid.
            with_y = candidate[c][index] - y[c][index]
            without_y = x[c][index] - pec[c][index]
            interaction += abs2(with_y - without_y)
        end
    end
    return volume * scattered / 2, volume * interaction / 2, volume * control / 2
end

function corner_measurements(case, plan)
    reference = matched_vacuum(plan.reference_n, case, plan)
    bare = matched_vacuum(plan.n, case, plan)
    both = material_run(case, plan, (1, 2))
    x_only = material_run(case, plan, (1,))
    y_only = material_run(case, plan, (2,))
    check_common_seed(reference, (bare, both.vacuum, x_only.vacuum, y_only.vacuum))
    ranges = corner_ranges(both.vacuum, reference, plan.roi)
    initial = em_field_energy(reference)
    isfinite(initial) && initial > 0 ||
        throw(ArgumentError("corner seed has no finite reference energy"))
    trace, budgets = NamedTuple[], NamedTuple[]
    stages = checkpoint_stages(plan)
    for step = 0:plan.last_step
        if step > 0
            step_maxwell!(reference, plan.dt)
            step_maxwell!(bare, plan.dt)
            for run in (both, x_only, y_only)
                step_maxwell!(run.owner, plan.dt)
            end
        end
        if iszero(rem(step, plan.sample_stride))
            scattered, interaction, control = corner_energy(
                both.vacuum,
                x_only.vacuum,
                y_only.vacuum,
                bare,
                reference,
                ranges,
                plan.dx^2,
            )
            push!(
                trace,
                (;
                    step,
                    time = step * plan.dt,
                    scattered_energy = scattered,
                    interaction_energy = interaction,
                    scattered_ratio = scattered / initial,
                    interaction_ratio = interaction / initial,
                    pec_scattered_energy = control,
                    pec_scattered_ratio = control / initial,
                ),
            )
        end
        if haskey(stages, step)
            for (name, run) in zip((:both, :x_only, :y_only), (both, x_only, y_only))
                push!(budgets, budget_row(run, name, stages[step]))
            end
        end
        report_memory(step, plan.last_step)
    end
    peak(field, window) =
        maximum(getproperty(row, field) for row in trace if window.first <= row.step <= window.last)
    summary = (
        reference_initial_energy = initial,
        pre_return_peak = peak(:scattered_ratio, plan.early),
        return_peak = peak(:scattered_ratio, plan.reflection),
        peak_interaction = peak(:interaction_ratio, plan.reflection),
        pec_return_peak = peak(:pec_scattered_ratio, plan.reflection),
        late_peak = peak(:scattered_ratio, plan.late),
        late_peak_interaction = peak(:interaction_ratio, plan.late),
    )
    return (; trace, budgets, spectral = nothing, summary, prediction = nothing)
end

csv_cell(::Missing) = ""
function csv_cell(value::AbstractString)
    any(character -> character in (',', '"', '\n', '\r'), value) || return value
    return "\"" * replace(value, "\"" => "\"\"") * "\""
end
csv_cell(value) = string(value)

function write_table(path, rows)
    open(path, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(map(csv_cell, values(row)), ','))
        end
    end
end

function check_measurement(case, result)
    stats = result.summary
    println((; case = case.name, stats...))
    all(isfinite, stats) || error("Non-finite summary for $(case.name)")
    all(row -> row.exact_budget_closed, result.budgets) ||
        error("Field and material ledger mismatch for $(case.name)")
    if case.geometry === :corner
        # All three measurements are peaks of the same interior norm.
        max(stats.pre_return_peak, stats.return_peak, stats.late_peak) < stats.pec_return_peak ||
            error("Two-face layer did not reduce the bare PEC peak for $(case.name)")
    else
        power = [row.response_power for row in result.spectral if row.resolved]
        !isempty(power) && all(isfinite, power) ||
            error("Unresolved or non-finite spectrum for $(case.name)")
        println((; case = case.name, resolved = length(power), response_power = extrema(power)))
        stats.reference_return_leakage < stats.pec_return_fluence_ratio ||
            error("Reference leakage masks the bare PEC signal for $(case.name)")
        stats.return_fluence_ratio + stats.late_fluence_ratio < stats.pec_return_fluence_ratio ||
            error("Layer did not reduce the bare PEC return for $(case.name)")
        result.prediction === nothing && error("Missing reflection oracle for $(case.name)")
        check_causality(case, result.causal)
        # The bins describe one echo. Later echoes in the window need the complete response.
        oracle = result.causal.single_echo ? result.prediction.summary : result.causal
        check_prediction(case, stats.return_fluence_ratio, oracle)
    end
    return nothing
end

function check_causality(case, causal)
    println((; case = case.name, causal...))
    causal.trace_error <= TRACE_TOLERANCE ||
        error("The scattered trace differs from the causal response for $(case.name)")
    causal.bare_trace_error <= TRACE_TOLERANCE ||
        error("The bare wall differs from its causal response for $(case.name)")
    causal.control_trace_error > 1000 * TRACE_TOLERANCE ||
        error("The trace does not exclude the control for $(case.name)")
    return nothing
end

function check_prediction(case, measured, oracle)
    error_ratio = abs(measured / oracle.discrete - 1)
    control_ratio = abs(measured / oracle.control - 1)
    println((; case = case.name, measured, oracle..., error_ratio, control_ratio))
    error_ratio <= PREDICTION_TOLERANCE ||
        error("Return differs from the discrete layer solution for $(case.name)")
    control_ratio > PREDICTION_TOLERANCE ||
        error("The return does not exclude the control for $(case.name)")
    return nothing
end

function run_case(case, output)
    path = joinpath(output, case.name)
    ispath(path) && throw(ArgumentError("measurement directory already exists: $path"))
    plan = case_plan(case)
    println("Measuring ", case.name, " on ", plan.n, " against reference ", plan.reference_n)
    result =
        case.geometry === :corner ? corner_measurements(case, plan) : slab_measurements(case, plan)
    mkpath(output)
    mkdir(path)
    write_table(
        joinpath(path, "metadata.csv"),
        [(
            name = case.name,
            method = case.method,
            geometry = case.geometry,
            polarization = case.polarization,
            profile = case.profile,
            resolution = case.resolution,
            requested_vacuum_wavelength = case.wavelength,
            depth = case.depth,
            cells_per_layer = plan.depth,
            peak_rate = case.peak_rate,
            kappa_peak = case.method === :cpml ? CPML_PEAKS[1] : 1.0,
            alpha_peak = case.method === :cpml ? CPML_PEAKS[2] : 0.0,
            dx = plan.dx,
            dt = plan.dt,
            nx = first(plan.n),
            ny = length(plan.n) == 2 ? plan.n[2] : 1,
            reference_nx = first(plan.reference_n),
            reference_ny = length(plan.reference_n) == 2 ? plan.reference_n[2] : 1,
            carrier_frequency = plan.carrier.omega / (2π),
            kx = plan.carrier.k[1],
            ky = plan.carrier.k[2],
            group_vx = plan.carrier.group[1],
            group_vy = plan.carrier.group[2],
            window_group_min = plan.source_group_bounds[1],
            window_group_max = plan.source_group_bounds[2],
            group_angle_degrees = rad2deg(atan(plan.carrier.group[2], plan.carrier.group[1])),
            probe_x = case.geometry === :corner ? missing : plan.plane,
            roi_start = case.geometry === :corner ? plan.roi[1] : missing,
            roi_end = case.geometry === :corner ? plan.roi[2] : missing,
            interface_x = plan.interface,
            sample_stride = plan.sample_stride,
            incident_start = plan.incident === nothing ? missing : plan.incident.first * plan.dt,
            incident_end = plan.incident === nothing ? missing : plan.incident.last * plan.dt,
            return_start = plan.reflection.first * plan.dt,
            return_end = plan.reflection.last * plan.dt,
            late_start = plan.late.first * plan.dt,
            late_end = plan.late.last * plan.dt,
            last_step = plan.last_step,
            seed_x = plan.center[1],
            seed_y = plan.center[2],
            taper_flat_radius = plan.taper[1],
            taper_outer_radius = plan.taper[2],
            julia_version = VERSION,
            package_version = Base.pkgversion(HybridPlasmaPIC),
            revision = get(ENV, "HPIC_REVISION", ""),
        )],
    )
    write_table(joinpath(path, "trace.csv"), result.trace)
    write_table(joinpath(path, "budget.csv"), result.budgets)
    write_table(joinpath(path, "summary.csv"), [result.summary])
    result.spectral === nothing || write_table(joinpath(path, "spectrum.csv"), result.spectral)
    result.prediction === nothing ||
        write_table(joinpath(path, "prediction.csv"), result.prediction.rows)
    check_measurement(case, result)
    return nothing
end

function main(args)
    if args == ["--list"]
        foreach(case -> println(case.name), CASES)
        return
    end
    length(args) == 2 || throw(
        ArgumentError("usage: run.jl CASE|normal|oblique|corner|all OUTPUT; use --list for cases"),
    )
    requested, output = args
    selected = if requested == "all"
        CASES
    elseif requested in ("normal", "normal-base", "normal-variants", "normal-checks")
        filter(CASES) do case
            case.geometry === :normal || return false
            requested == "normal" && return true
            # The fine CPML grid runs in its own job. Partition every other
            # normal case by whether it departs from the three baseline models.
            case.name == "normal-cpml-fine" && return false
            checks = case.name in NORMAL_CHECKS
            checks == (requested == "normal-checks") || return false
            checks && return true
            base = case.name in ("normal-conductive", "normal-pml", "normal-cpml")
            return base == (requested == "normal-base")
        end
    elseif requested == "oblique"
        filter(case -> case.geometry === :slab, CASES)
    elseif requested == "corner"
        filter(case -> case.geometry === :corner, CASES)
    else
        filter(case -> case.name == requested, CASES)
    end
    isempty(selected) && throw(ArgumentError("unknown measurement case: $requested"))
    for case in selected
        run_case(case, output)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main(ARGS)
end
