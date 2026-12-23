_implicit_hybrid_gyrotropic_workspace(g, ::ElectronClosure) = nothing
function _implicit_hybrid_gyrotropic_workspace(
    g::FourierGrid{D,T},
    ::EvolvingCGLElectrons,
) where {D,T}
    return _ImplicitHybridGyrotropicWorkspace(
        zeros(T, g.n),
        ntuple(_ -> ntuple(_ -> zeros(T, g.n), D), 3),
        (zero(_GyrotropicQ), zero(_GyrotropicQ)),
    )
end

_implicit_hybrid_gyrotropic_arrays(::Nothing) = ()
_implicit_hybrid_gyrotropic_arrays(work::_ImplicitHybridGyrotropicWorkspace) =
    (work.parallel_rate, Iterators.flatten(work.velocity_gradient)...)

function _implicit_hybrid_gyrotropic_storage(st)
    work = st.work.gyrotropic
    (st.model.closure isa EvolvingCGLElectrons) == (work !== nothing) ||
        throw(ArgumentError("implicit hybrid gyrotropic storage differs from its closure"))
    all(a -> size(a) == st.g.n, _implicit_hybrid_gyrotropic_arrays(work)) ||
        throw(DimensionMismatch("implicit hybrid gyrotropic work must match its grid"))
    return nothing
end

function _implicit_hybrid_gyrotropic_configuration(configuration, closure::EvolvingCGLElectrons)
    return merge(
        configuration,
        (
            minimum_B = closure.minimum_B,
            residual_policy = :boris_map_faraday_cgl_pressure_v1,
            norm_policy = :fixed_reference_shared_cgl_pressure_block_v1,
            pressure_policy = :positive_cgl_midpoint_v1,
            pressure_report_policy = :exact_cgl_trace_six_term_work_v1,
        ),
    )
end

function _implicit_hybrid_validate_gyrotropic(st, f)
    closure = st.model.closure
    closure isa EvolvingCGLElectrons &&
        _validate_gyrotropic_state(f.pe, f.cgl_dp, f.B, closure, st.g)
    return nothing
end

function gyrotropic_electron_pressures(st::ImplicitHybridStepper)
    st.model.closure isa EvolvingCGLElectrons ||
        throw(ArgumentError("gyrotropic pressure state requires EvolvingCGLElectrons"))
    return (perpendicular = st.fields.pe, parallel = st.fields.cgl_dp)
end

function _implicit_hybrid_gyrotropic_ohm!(st::ImplicitHybridStepper{D,T}, f) where {D,T}
    work, g = st.work, st.g
    perp, parallel = f.pe, f.cgl_dp
    try
        _validate_gyrotropic_state(perp, parallel, f.B, st.model.closure, g)
        _ohm_ninv!(f.ninv, f.n, T(st.model.nfloor), f.floor_count)
        _gyrotropic_force!(f, f.B, perp, parallel, g)
        # Only the endpoint publishes the gradient; the force above holds all of the pressure.
        f === work.midpoint || gradient!(f.gradp, perp, g)
        _ohm_Efield_aniso!(f.E, f.ui, f.B, f.J, f.lapJ, f.pforce, f.ninv, zero(T), zero(T), g)
    catch err
        err isa ArgumentError || rethrow()
        throw(
            _ImplicitHybridTrialError(:gyrotropic_field, CapturedException(err, catch_backtrace())),
        )
    end
    return nothing
end

function _implicit_hybrid_gyrotropic_rates!(st, gyro::_ImplicitHybridGyrotropicWorkspace)
    w, g = st.work, st.g
    f = w.midpoint
    ue, divue, perp, parallel = w.electron_velocity, w.divergence, f.pe, f.cgl_dp
    gradient = gyro.velocity_gradient
    try
        _gyrotropic_electron_velocity!(ue, f.ui, f.J, f.ninv)
        _gyrotropic_velocity_gradient!(gradient, ue, g)
        pairs = ((w.pressure_rate, perp, false), (gyro.parallel_rate, parallel, true))
        for (rate, pressure, along) in pairs
            _gyrotropic_pressure_rate!(rate, pressure, ue, divue, f, g, f.B, gradient, along)
        end
    catch err
        err isa ArgumentError || rethrow()
        throw(
            _ImplicitHybridTrialError(
                :gyrotropic_pressure_rate,
                CapturedException(err, catch_backtrace()),
            ),
        )
    end
    return nothing
end

function _implicit_hybrid_gyrotropic_report(
    st::ImplicitHybridStepper{D,T},
    pressure_work,
    before,
    after,
) where {D,T}
    w, g, Q = st.work, st.g, _exact_rational
    gyro = w.gyrotropic::_ImplicitHybridGyrotropicWorkspace{D,T}
    rate_work = Q(w.h) * _gyrotropic_energy(w.pressure_rate, gyro.parallel_rate, g)
    z = zero(_GyrotropicQ)
    terms = _implicit_hybrid_pressure_work(st, after - before, rate_work, pressure_work, z, z)
    return _ImplicitHybridGyrotropicPressureReport(
        w.pressure_residual,
        gyro.exact_residuals...,
        w.pressure_scale,
        before,
        after,
        terms...,
    )
end

function _implicit_hybrid_validate_report(
    r::_ImplicitHybridGyrotropicReport{T},
    ::Type{T},
    time,
    step,
    h,
) where {T}
    solver, p, Q = r.solver, r.gyrotropic_pressure, _exact_rational
    _implicit_hybrid_validate_report(solver, T, time, step, h)
    exact = (p.exact_perpendicular_residual, p.exact_parallel_residual)
    all(
        value -> denominator(value) > 0,
        (
            exact...,
            p.electron_before,
            p.electron_after,
            p.delta_kinetic,
            p.delta_magnetic,
            p.delta_electron,
            p.particle_work,
            p.ion_current_work,
            p.current_work,
            p.pressure_work,
            p.pressure_rate_work,
            p.pressure_residual_energy,
            p.defects...,
            p.energy_change,
        ),
    ) || throw(ArgumentError("implicit hybrid gyrotropic pressure work must be finite"))
    isfinite(p.scale) &&
        p.scale >= one(T) &&
        all(value -> 0 <= value <= Q(solver.tolerance), exact) &&
        isequal(p.residual, _from_exact(T, maximum(exact))) ||
        throw(ArgumentError("implicit hybrid gyrotropic pressure residual policy differs"))
    p.electron_before > 0 &&
        p.electron_after > 0 &&
        isequal(solver.electron_free_energy_before, _from_exact(T, p.electron_before)) &&
        isequal(solver.electron_free_energy_after, _from_exact(T, p.electron_after)) &&
        isequal(solver.pressure_work, _from_exact(T, p.pressure_work)) ||
        throw(ArgumentError("implicit hybrid gyrotropic reported reservoirs differ"))
    p.delta_electron == p.electron_after - p.electron_before &&
        p.pressure_residual_energy == p.delta_electron - p.pressure_rate_work &&
        p.defects == (
            p.delta_kinetic - p.particle_work,
            p.particle_work - p.ion_current_work,
            p.delta_magnetic + p.current_work,
            p.ion_current_work - p.current_work - p.pressure_work,
            p.pressure_residual_energy,
            p.pressure_rate_work + p.pressure_work,
        ) &&
        p.energy_change == p.delta_kinetic + p.delta_magnetic + p.delta_electron &&
        p.energy_change == sum(p.defects) ||
        throw(ArgumentError("implicit hybrid gyrotropic pressure work identities differ"))
    if solver.free_energy_defect !== nothing
        defect =
            Q(solver.electron_free_energy_after) - Q(solver.electron_free_energy_before) +
            p.pressure_work
        isequal(solver.free_energy_defect, _from_exact(T, defect)) ||
            throw(ArgumentError("implicit hybrid gyrotropic solver energy defect differs"))
    end
    return nothing
end

function _implicit_hybrid_gyrotropic_energy(st::ImplicitHybridStepper{D,T}, species) where {D,T}
    f, g = st.fields, st.g
    kinetic = _kinetic_energy_rational(species)
    magnetic = prod(_exact_rational, g.dx) * _field_square_sum_exact(f.B) / 2
    electron = _gyrotropic_energy(f.pe, f.cgl_dp, g)
    return (
        kinetic = _from_exact(T, kinetic),
        magnetic = _from_exact(T, magnetic),
        electron_internal = _from_exact(T, electron),
        electron_inertia = zero(T),
        total = _from_exact(T, kinetic + magnetic + electron),
    )
end
