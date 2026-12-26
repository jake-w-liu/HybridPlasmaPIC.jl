# An independent solution of the same hybrid equations. For A = a (cos(kx) - s sin(ky)),
# B = (∂yA, -∂xA, kA) has curl B = kB. At unit density and with ui parallel to B, the whole
# field decays at (η k² + ηH k⁴) / (1 + de² k²). No field or current from the solver sets the rate.
function _force_free_history(eta, eta_h, de, steps)
    # The first harmonic fits exactly. Its initial flux is 1/2 and its peak field at most one.
    k, a, n = 2.0, 0.25, 8
    width, dt = 2pi / k, 1 / steps
    grid = FourierGrid((n, n), (width, width))
    mesh = _FluxMesh(grid.n, grid.L)
    model = HybridModel(IsothermalElectrons(0.25); η = eta, ηH = eta_h, de2 = de^2)
    st = HybridStepper(grid, model, CIC(), n^2)
    ions = ParticleSet{2,Float64}(n^2)
    ions.weight .= prod(grid.dx)
    B = st.fields.B
    # Massless electrons leave the cold ions at rest. With inertia use the helical mode,
    # independent of y, so the parallel ion acceleration never changes the sampled x.
    s = iszero(de) ? 1.0 : 0.0
    for j = 1:n, i = 1:n
        p = i + n * (j - 1)
        x, y = (i - 1) * grid.dx[1], (j - 1) * grid.dx[2]
        ions.x[1][p], ions.x[2][p] = x, y
        B[1][i, j] = -a * k * s * cos(k * y)
        B[2][i, j] = a * k * sin(k * x)
        B[3][i, j] = a * k * (cos(k * x) - s * sin(k * y))
    end
    initial = map(copy, B)
    rate = (eta * k^2 + eta_h * k^4) / (1 + de^2 * k^2)
    init!(st, ions)
    return map(0:steps) do step
        # Four field substeps put the largest field step at 1/128 for the decay controls.
        step > 0 && step!(st, ions, dt; NB = 4)
        time = step * dt
        decay = exp(-rate * time)
        predicted_flux = 2a * decay
        predicted_electric = rate * predicted_flux
        predicted_magnetic = width^2 * (1 + s^2) * (a * k * decay)^2 / 2
        points = _flux_points(mesh, B[1], B[2], st.fields.E[3])
        # The force E - (ηJ - ηH ∇²J) integrates to -de² k (1 - decay) B(0).
        velocity_time = step == 0 ? 0.0 : time - dt / 2
        factor = de^2 * k * expm1(-rate * velocity_time)
        velocity_error = maximum(1:3) do c
            maximum(abs, ions.v[c] .- factor .* vec(initial[c]))
        end
        (;
            time,
            points.flux,
            predicted_flux,
            points.electric,
            predicted_electric,
            magnetic = magnetic_energy(B, grid),
            predicted_magnetic,
            velocity_time,
            velocity_error,
        )
    end
end

function _force_free_rows(artifact_dir, id)
    # At k = 2 these choices give distinct decay rates 1/2, 1/4 and 3/8.
    settings = (
        ("resistive", 1 / 8, 0.0, 0.0),
        ("hyperresistive", 0.0, 1 / 64, 0.0),
        ("inertial", 1 / 8, 1 / 64, 0.5),
    )
    rows = Tuple[]
    for (name, eta, eta_h, de) in settings, steps in (32, 64)
        label = "force_free_$(name)_$steps"
        history = _force_free_history(eta, eta_h, de, steps)
        _write_csv(joinpath(artifact_dir, "$(id)_$label.csv"), keys(first(history)), history)
        # The field step is at most 1/128. The RK4 truncation error for the harmonic
        # is below 1e-11 over one unit. Allow for floating-point error in the spatial operators.
        for key in (:flux, :electric, :magnetic)
            predicted = Symbol(:predicted_, key)
            defect = maximum(row -> abs(row[key] - row[predicted]), history)
            push!(rows, ("$(label)_$key", defect, 0.0, "absolute", defect, 1e-8))
        end
        # Initial half kick and subsequent midpoint quadrature of the exponential.
        limit = iszero(de) ? 1e-8 : 0.01 / steps^2
        defect = maximum(row -> row.velocity_error, history)
        push!(rows, ("$(label)_velocity", defect, 0.0, "absolute", defect, limit))
    end
    return rows
end
