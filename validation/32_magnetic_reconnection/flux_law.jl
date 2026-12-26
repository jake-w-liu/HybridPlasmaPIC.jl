# The flux between the X and the O point of a current sheet, and what may change it.
#
# With Bx = ∂yA and By = -∂xA, Faraday's law reads ∂tA = -Ez up to a constant. The hybrid electrons
# have an isotropic pressure, so Ohm's law with the electron inertial length de is
#
#     Ez - de² ∇²Ez = -(ue × B)z + η Jz - ηH ∇²Jz .
#
# The field in the plane vanishes at the X and O points and with it the first term on the right.
# The flux Φ = A(X) - A(O) can therefore change only by
#
#     dΦ/dt = -η [Jz(X) - Jz(O)] + ηH [∇²Jz(X) - ∇²Jz(O)] - de² [∇²Ez(X) - ∇²Ez(O)] .
#
# Φ comes from the magnetic field alone, and the right side from the current and Ez. The integral
# of -[Ez(X) - Ez(O)] separates the Faraday and Ohm residuals.

const _FLUX_REFINEMENT = 4 # Points of the fine mesh per cell

# These limits were set before the first run.
const _FLUX_LIMITS = (law = 0.1, repeat = 0.2, energy = 0.1)
const _FLUX_TERMS = (:resistive, :hyperresistive, :inertial)

struct _FluxMesh{W}
    kx::Vector{Float64}
    ky::Vector{Float64}
    k2::Matrix{Float64}
    work::W
end

function _FluxMesh(n, lengths)
    waves(count, width) = [2pi * m / width for m in fftfreq(count, count)]
    kx, ky = waves.(n, lengths)
    # The heat uses the full Laplacian. Only the first derivatives in curl drop Nyquist.
    k2 = kx .^ 2 .+ transpose(ky) .^ 2
    iseven(n[1]) && (kx[n[1]÷2+1] = 0.0)
    iseven(n[2]) && (ky[n[2]÷2+1] = 0.0)
    # Each history owns its mesh. Reuse plans and buffers across samples
    # without sharing mutable data between concurrently running profiles.
    spectral = ntuple(_ -> Matrix{ComplexF64}(undef, n), 7)
    fine = Matrix{ComplexF64}(undef, _FLUX_REFINEMENT .* n)
    values = Matrix{Float64}(undef, size(fine))
    work = (;
        spectral,
        fine,
        values,
        forward = plan_fft!(first(spectral)),
        inverse = plan_ifft!(first(spectral)),
        along_x = plan_fft!(first(spectral), 1),
        interpolate = plan_ifft!(fine),
        lowest = Vector{Int}(undef, size(fine, 1)),
        valley = Vector{Float64}(undef, size(fine, 1)),
        force = Matrix{Float64}(undef, n),
        laplacian = Matrix{Float64}(undef, n),
    )
    return _FluxMesh(kx, ky, k2, work)
end

# Values of a band-limited field on the fine mesh.
function _flux_pad!(fine, spectrum)
    n = size(spectrum)
    fill!(fine, 0)
    # The mode is at index m - 1. On odd grids the highest positive mode must stay positive.
    place(m, count) = m - 1 <= count ÷ 2 ? m : m + (_FLUX_REFINEMENT - 1) * count
    for j in axes(spectrum, 2), i in axes(spectrum, 1)
        # Exclude the even-grid Nyquist planes from the interpolated point diagnostics.
        (2(i - 1) == n[1] || 2(j - 1) == n[2]) && continue
        fine[place(i, n[1]), place(j, n[2])] = spectrum[i, j]
    end
    return fine
end

function _flux_refine(spectrum)
    fine = Matrix{ComplexF64}(undef, _FLUX_REFINEMENT .* size(spectrum))
    return real.(ifft!(_flux_pad!(fine, spectrum))) .* _FLUX_REFINEMENT^2
end

function _flux_refine!(work, spectrum)
    work.interpolate * _flux_pad!(work.fine, spectrum)
    scale = _FLUX_REFINEMENT^2
    @. work.values = real(work.fine) * scale
    return work.values
end

function _flux_transform!(spectrum, plan, field)
    size(spectrum) == size(field) || throw(DimensionMismatch("flux field and mesh sizes differ"))
    return plan * copyto!(spectrum, field)
end

function _flux_laplacian!(out, mesh, field)
    work = mesh.work
    spectrum = first(work.spectral)
    _flux_transform!(spectrum, work.forward, field)
    @. spectrum *= -mesh.k2
    work.inverse * spectrum
    @. out = real(spectrum)
    return out
end

_flux_laplacian(mesh, field) = _flux_laplacian!(similar(mesh.k2), mesh, field)

# The vertex of the parabola through three points, as an offset in cells, and its value.
function _flux_vertex(left, middle, right)
    slope, curvature = (right - left) / 2, right - 2middle + left
    iszero(curvature) && return 0.0, middle
    offset = clamp(-slope / curvature, -1.0, 1.0)
    return offset, middle + offset * (slope + offset * curvature / 2)
end

"""
    _flux_points(mesh, Bx, By, Ez)

Flux `Φ` of the lower sheet and the differences of `Jz`, `∇²Jz`, `Ez` and `∇²Ez` between its X and
O point. The sheet is a valley of `A` along x. Its highest point is the X point and its lowest
the O point. Each concurrent history must use its own mesh.
"""
function _flux_points(mesh::_FluxMesh, Bx, By, Ez)
    work = mesh.work
    bx, by, ez, a, j, j_laplacian, laplacian = work.spectral
    _flux_transform!(bx, work.forward, Bx)
    _flux_transform!(by, work.forward, By)
    _flux_transform!(ez, work.forward, Ez)
    for q in eachindex(mesh.ky), p in eachindex(mesh.kx)
        kx, ky = mesh.kx[p], mesh.ky[q]
        square = kx^2 + ky^2
        j[p, q] = im * (kx * by[p, q] - ky * bx[p, q])
        a[p, q] = iszero(square) ? 0.0 : j[p, q] / square
        j_laplacian[p, q] = -mesh.k2[p, q] * j[p, q]
        laplacian[p, q] = -square * ez[p, q]
    end
    A = _flux_refine!(work, a)
    nx, ny = size(A)
    rows = 2:(ny÷2-1)
    lowest, valley = work.lowest, work.valley
    for i = 1:nx
        l = rows[argmin(@view A[i, rows])]
        lowest[i] = l
        valley[i] = last(_flux_vertex(A[i, l-1], A[i, l], A[i, l+1]))
    end
    function point(i)
        l = lowest[i]
        west, east = mod1(i - 1, nx), mod1(i + 1, nx)
        dx, height = _flux_vertex(valley[west], valley[i], valley[east])
        dy, _ = _flux_vertex(A[i, l-1], A[i, l], A[i, l+1])
        return (; i, l, west, east, dx, dy, height)
    end
    # Save both locations before the next interpolation overwrites A.
    x, o = point(argmax(valley)), point(argmin(valley))
    function at(field, location)
        (; i, l, west, east, dx, dy) = location
        # The slopes suffice, because the points lie within one cell of the fine mesh.
        return field[i, l] +
               dx * (field[east, l] - field[west, l]) / 2 +
               dy * (field[i, l+1] - field[i, l-1]) / 2
    end
    function difference(spectrum)
        field = _flux_refine!(work, spectrum)
        return at(field, x) - at(field, o)
    end
    others = map(difference, (; current = j, j_laplacian, electric = ez, laplacian))
    return (; flux = x.height - o.height, others...)
end

function _flux_history(p)
    grid = FourierGrid(p.cells, (12.8, 12.8))
    model = HybridModel(IsothermalElectrons(0.25); η = p.eta, ηH = p.eta_h, de2 = p.de^2)
    count = p.particles_per_cell * prod(p.cells)
    state, particles = HybridStepper(grid, model, p.shape, count), ParticleSet{2,Float64}(count)
    HybridPlasmaPIC._harris_sheet!(
        particles,
        state.fields.B,
        grid.L;
        sheet = true,
        λ = 0.5,
        B0 = 1.0,
        Ti = 0.25,
        Te = 0.25,
        n_b = 0.2,
        δ = 0.1,
        seed = p.seed,
    )
    init!(state, particles)
    # The Runge-Kutta steps of the field are stable up to 2.8 over the fastest whistler, whose
    # frequency is k kx B/n. The background density is 0.2, and noise may lower it to 0.1.
    kx, ky = pi / grid.dx[1], pi / grid.dx[2]
    subcycles = ceil(Int, p.dt * hypot(kx, ky) * kx / 0.1 / 2.8)
    steps = round(Int, p.duration / p.dt)
    steps * p.dt ≈ p.duration || error("the duration must be a whole number of steps")
    mesh, cell = _FluxMesh(p.cells, grid.L), prod(grid.dx)
    fields, rows = state.fields, NamedTuple[]
    # Heat of the electrons from resistivity and hyperresistivity. The model does not store it.
    heat() = cell * sum(1:3) do c
        J = fields.J[c]
        force = mesh.work.force
        @. force = p.eta * J
        if !iszero(p.eta_h)
            lap = _flux_laplacian!(mesh.work.laplacian, mesh, J)
            @. force -= p.eta_h * lap
        end
        @. force *= J
        sum(force)
    end
    function mode_power()
        amplitude = first(mesh.work.spectral)
        _flux_transform!(amplitude, mesh.work.along_x, fields.B[2])
        return sum(abs2, @view amplitude[2, :])
    end
    resistive = hyperresistive = inertial = electric_part = ohmic = 0.0
    old = _flux_points(mesh, fields.B[1], fields.B[2], fields.E[3])
    old_heat = heat()
    energies() = energy_budget(particles, fields.B, fields.n, model.closure, grid; de2 = model.de2)
    first_energy, first_power = energies(), mode_power()
    parts() = (; resistive, hyperresistive, inertial, electric_part, ohmic)
    push!(rows, (; time = 0.0, old..., parts()..., power_ratio = 1.0))
    for step = 1:steps
        step!(state, particles, p.dt; NB = subcycles)
        new = _flux_points(mesh, fields.B[1], fields.B[2], fields.E[3])
        new_heat = heat()
        resistive -= p.eta * p.dt * (old.current + new.current) / 2
        hyperresistive += p.eta_h * p.dt * (old.j_laplacian + new.j_laplacian) / 2
        inertial -= p.de^2 * p.dt * (old.laplacian + new.laplacian) / 2
        electric_part -= p.dt * (old.electric + new.electric) / 2
        ohmic += p.dt * (old_heat + new_heat) / 2
        old, old_heat = new, new_heat
        power_ratio = mode_power() / first_power
        push!(rows, (; time = step * p.dt, new..., parts()..., power_ratio))
    end
    return (; rows, first_energy, last_energy = energies(), subcycles)
end

function _flux_profiles()
    base = (;
        name = "hyperresistive",
        term = :hyperresistive, # The law must fail without this term.
        eta = 0.0,
        eta_h = 1e-3,
        de = 0.0,
        shape = PCS(),
        cells = (64, 128),
        particles_per_cell = 64,
        dt = 0.01,
        duration = 16.0,
        seed = 1,
    )
    return [
        base,
        merge(base, (; name = "twice_hyperresistive", eta_h = 2e-3)),
        merge(base, (; name = "resistive", term = :resistive, eta = 0.1)),
        merge(base, (; name = "twice_resistive", term = :resistive, eta = 0.2)),
        merge(base, (; name = "inertial", term = :inertial, de = 0.3)),
        merge(base, (; name = "other_seed", seed = 2)),
        merge(base, (; name = "more_particles", particles_per_cell = 128)),
        merge(base, (; name = "half_step", dt = 0.005)),
        merge(base, (; name = "finer_cells", cells = (96, 192), dt = 0.005)),
    ]
end

# The largest deviation of the flux from the law at any time, and the same for the laws that miss
# one term.
function _flux_errors(rows)
    opening = first(rows).flux
    error(terms) =
        maximum(rows) do row
            return abs(row.flux - opening - sum(term -> row[term], terms))
        end
    missing_one = map(term -> error(filter(!=(term), _FLUX_TERMS)), _FLUX_TERMS)
    faraday = maximum(row -> abs(row.flux - opening - row.electric_part), rows)
    ohm = maximum(rows) do row
        abs(row.electric_part - sum(term -> row[term], _FLUX_TERMS))
    end
    without = NamedTuple{_FLUX_TERMS}(missing_one)
    return (; law = error(_FLUX_TERMS), faraday, ohm, without)
end

function _flux_totals(p, history)
    all(row -> all(isfinite, row), history.rows) || error("Nonfinite history for $(p.name)")
    all(isfinite, history.first_energy) && all(isfinite, history.last_energy) ||
        error("Nonfinite energy for $(p.name)")
    opening, closing = first(history.rows), last(history.rows)
    errors = _flux_errors(history.rows)
    gain(key) = getproperty(history.last_energy, key) - getproperty(history.first_energy, key)
    return (;
        p.name,
        p.eta,
        p.eta_h,
        p.de,
        cells_x = p.cells[1],
        cells_y = p.cells[2],
        p.particles_per_cell,
        p.dt,
        p.seed,
        history.subcycles,
        opening_flux = opening.flux,
        closing_flux = closing.flux,
        largest_change = maximum(row -> abs(row.flux - opening.flux), history.rows),
        law_error = errors.law,
        faraday_error = errors.faraday,
        ohm_error = errors.ohm,
        error_without_resistive = errors.without.resistive,
        error_without_hyperresistive = errors.without.hyperresistive,
        error_without_inertial = errors.without.inertial,
        closing.resistive,
        closing.hyperresistive,
        closing.inertial,
        closing.electric_part,
        closing.power_ratio,
        magnetic = gain(:magnetic),
        kinetic = gain(:kinetic),
        electron_internal = gain(:electron_internal),
        electron_inertia = gain(:electron_inertia),
        closing.ohmic,
        total = gain(:total),
    )
end

# Both runs start at zero and end at the same time. Compare at every coarser sample.
function _flux_change_difference(fine, coarse)
    length(coarse) >= 2 || error("A comparison needs at least one step")
    stride, rest = divrem(length(fine) - 1, length(coarse) - 1)
    stride > 0 && iszero(rest) || error("Incompatible flux sampling cadences")
    return maximum(eachindex(coarse)) do i
        left, right = fine[1+(i-1)*stride], coarse[i]
        left.time == right.time || error("Different flux sampling times")
        abs((left.flux - first(fine).flux) - (right.flux - first(coarse).flux))
    end
end

"""
    _flux_law_rows(artifact_dir, id)

Run the sheet with resistivity, hyperresistivity and electron inertia and return the rows of the
checks. Histories are written as `<id>_flux_<name>.csv` and the totals as `<id>_flux_totals.csv`.
"""
function _flux_law_rows(artifact_dir, id)
    limits, profiles = _FLUX_LIMITS, _flux_profiles()
    # The runs go side by side, and the longest one starts first.
    work(p) = prod(p.cells) * p.particles_per_cell / p.dt
    histories = Vector{Any}(undef, length(profiles))
    threads = FFTW.get_num_threads()
    try
        FFTW.set_num_threads(1)
        Threads.@threads :greedy for k in sortperm(profiles; by = work, rev = true)
            p, history = profiles[k], _flux_history(profiles[k])
            path = joinpath(artifact_dir, "$(id)_flux_$(p.name).csv")
            _write_csv(path, keys(first(history.rows)), history.rows)
            histories[k] = history
            println("finished the run ", p.name)
        end
    finally
        FFTW.set_num_threads(threads)
    end
    totals = map(_flux_totals, profiles, histories)
    _write_csv(joinpath(artifact_dir, "$(id)_flux_totals.csv"), keys(first(totals)), totals)
    samples = Dict(p.name => h.rows for (p, h) in zip(profiles, histories))
    reference, rows = first(totals), Tuple[]
    for (p, row) in zip(profiles, totals)
        for (label, defect) in
            (("flux_law", row.law_error), ("faraday", row.faraday_error), ("ohm", row.ohm_error))
            error = defect / row.largest_change
            push!(rows, ("$(row.name)_$label", defect, 0.0, "relative", error, limits.law))
        end
        # A law without the term that the run is about must miss twice the limit.
        wrong = row[Symbol(:error_without_, p.term)] / row.largest_change
        least = 2 * limits.law
        name = "$(row.name)_law_without_$(p.term)_term_fails"
        push!(rows, (name, wrong, least, "margin", max(0.0, least - wrong), 0.0))
    end
    for name in ("other_seed", "more_particles", "half_step", "finer_cells")
        difference = _flux_change_difference(samples[name], samples[reference.name])
        error = difference / reference.largest_change
        push!(rows, ("$(name)_change", difference, 0.0, "relative", error, limits.repeat))
    end
    # Compare both meshes at the same step, using every sample at that cadence.
    difference = _flux_change_difference(samples["finer_cells"], samples["half_step"])
    mesh_error = difference / reference.largest_change
    push!(rows, ("mesh_at_half_step", difference, 0.0, "relative", mesh_error, limits.repeat))
    # The energy that leaves the magnetic field must appear in the ions, in the pressure of the
    # electrons and in their Ohmic heat. This balance does not hold with electron inertia, because
    # the model keeps only the leading inertial term.
    for row in totals
        row.de > 0 && continue
        error = abs(row.total + row.ohmic) / abs(reference.magnetic)
        push!(rows, ("$(row.name)_energy", row.total, -row.ohmic, "relative", error, limits.energy))
    end
    return rows
end
