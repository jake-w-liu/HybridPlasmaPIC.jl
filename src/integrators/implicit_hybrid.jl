# Synchronous periodic hybrid: one concrete joint particle-velocity/B solve.
# Canonical Boris, moments, gather, Ohm and Fourier owners remain unchanged.
struct _ImplicitHybridControls{T}
    rtol::T
    atol::T
    max_newton::Int
    max_linear::Int
    memory::Int
    max_backtrack::Int
    max_jv_shrink::Int
end

struct ImplicitHybridSolveReport{T}
    step::Int
    time::T
    dt::T
    initial_residual::T
    tolerance::T
    velocity_residual::T
    magnetic_residual::T
    velocity_scale::T
    magnetic_scale::T
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    electron_free_energy_before::T
    electron_free_energy_after::T
    pressure_work::T
    continuity_defect::T
    free_energy_defect::Union{Nothing,T}
    range_status::Symbol
end

# Schema1 keeps the exported report's layout. Schema2 adds a known numeric
# receipt; its exact values account for the represented map, not conservation.
struct _ImplicitHybridPressureReport{T}
    residual::T
    exact_residual::Rational{BigInt}
    scale::T
    gamma::T
    delta_kinetic::Rational{BigInt}
    delta_magnetic::Rational{BigInt}
    delta_electron::Rational{BigInt}
    particle_work::Rational{BigInt}
    ion_current_work::Rational{BigInt}
    current_work::Rational{BigInt}
    pressure_work::Rational{BigInt}
    pressure_rate_work::Rational{BigInt}
    pressure_residual_energy::Rational{BigInt}
    defects::NTuple{6,Rational{BigInt}}
    energy_change::Rational{BigInt}
end
const _ImplicitHybridEvolvingReport{T} = NamedTuple{
    (:solver, :pressure),
    Tuple{ImplicitHybridSolveReport{T},_ImplicitHybridPressureReport{T}},
}
const _ImplicitHybridTransportReport{T} = NamedTuple{
    (:solver, :pressure, :joule_work),
    Tuple{ImplicitHybridSolveReport{T},_ImplicitHybridPressureReport{T},Rational{BigInt}},
}
const _ImplicitHybridHeatedReport{T} = NamedTuple{
    (:solver, :pressure, :joule_work, :external_heat_work),
    Tuple{
        ImplicitHybridSolveReport{T},
        _ImplicitHybridPressureReport{T},
        Rational{BigInt},
        Rational{BigInt},
    },
}
struct _ImplicitHybridGyrotropicPressureReport{T}
    residual::T
    exact_perpendicular_residual::_GyrotropicQ
    exact_parallel_residual::_GyrotropicQ
    scale::T
    electron_before::_GyrotropicQ
    electron_after::_GyrotropicQ
    delta_kinetic::_GyrotropicQ
    delta_magnetic::_GyrotropicQ
    delta_electron::_GyrotropicQ
    particle_work::_GyrotropicQ
    ion_current_work::_GyrotropicQ
    current_work::_GyrotropicQ
    pressure_work::_GyrotropicQ
    pressure_rate_work::_GyrotropicQ
    pressure_residual_energy::_GyrotropicQ
    defects::NTuple{6,_GyrotropicQ}
    energy_change::_GyrotropicQ
end
const _ImplicitHybridGyrotropicReport{T} = NamedTuple{
    (:solver, :gyrotropic_pressure),
    Tuple{ImplicitHybridSolveReport{T},_ImplicitHybridGyrotropicPressureReport{T}},
}
const _ImplicitHybridReport{T} = Union{
    Nothing,
    ImplicitHybridSolveReport{T},
    _ImplicitHybridEvolvingReport{T},
    _ImplicitHybridTransportReport{T},
    _ImplicitHybridHeatedReport{T},
    _ImplicitHybridGyrotropicReport{T},
}
const _ImplicitHybridTransportClosure = Union{
    TransportElectrons,
    ConductingElectrons,
    FieldAlignedConductingElectrons,
    _FluxLimitedTransportClosure,
}
const _ImplicitHybridPressureClosure = Union{EvolvingElectrons,_ImplicitHybridTransportClosure}
const _ImplicitHybridIndependentPressure =
    Union{_ImplicitHybridPressureClosure,EvolvingCGLElectrons}

_implicit_hybrid_pressure_rows(::ElectronClosure) = 0
_implicit_hybrid_pressure_rows(::_ImplicitHybridPressureClosure) = 1
_implicit_hybrid_pressure_rows(::EvolvingCGLElectrons) = 2

_implicit_hybrid_pressure_arrays(f, ::ElectronClosure) = ()
_implicit_hybrid_pressure_arrays(f, ::_ImplicitHybridPressureClosure) = (f.pe,)
_implicit_hybrid_pressure_arrays(f, ::EvolvingCGLElectrons) = (f.pe, f.cgl_dp)

struct _ImplicitHybridHeatSource{D,T}
    power_density::Union{T,Array{T,D}}
    profile_reference::Union{Nothing,Array{T,D}}
    total_power::Rational{BigInt}
    energy_limit::Union{Nothing,T}
    envelope::Union{Nothing,_AntennaLinearEnvelope{Rational{BigInt}}}
    schedule::Tuple
end

const _ImplicitHybridHeatPhase{T} = NamedTuple{(:elapsed, :opening_time),Tuple{Rational{BigInt},T}}

"A bounded joint implicit solve failed before public state publication."
struct ImplicitHybridConvergenceError{T} <: Exception
    reason::Symbol
    velocity_residual::T
    magnetic_residual::T
    tolerance::T
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
    cause::Union{Nothing,CapturedException}
    pressure_residual::Union{Nothing,T}
end

function Base.showerror(io::IO, err::ImplicitHybridConvergenceError)
    print(
        io,
        "implicit hybrid ",
        err.reason,
        " after ",
        err.newton_iterations,
        " Newton iterations: velocity/B residuals ",
        err.velocity_residual,
        "/",
        err.magnetic_residual,
        ", tolerance ",
        err.tolerance,
    )
    err.pressure_residual === nothing || print(io, ", pressure residual ", err.pressure_residual)
    err.cause === nothing || (print(io, "; "); showerror(io, err.cause.ex))
end

# Only trial-domain failures permit bounded probe/line-search shrink.
# A conductive rate range failure carries its original error.
struct _ImplicitHybridTrialError <: Exception
    reason::Symbol
    cause::Union{Nothing,CapturedException}
end
_ImplicitHybridTrialError(reason::Symbol) = _ImplicitHybridTrialError(reason, nothing)
function Base.showerror(io::IO, err::_ImplicitHybridTrialError)
    print(io, "implicit hybrid trial is outside the admitted ", err.reason, " domain")
    err.cause === nothing || (print(io, "; "); showerror(io, err.cause.ex))
end

struct _ImplicitHybridHallWorkspace{D,T}
    inverse::Array{NTuple{9,T},D}
    spectra::NTuple{3,Array{Complex{T},D}}
end

struct _ImplicitHybridAdvectionWorkspace{D,T}
    magnetic_inverse::Array{NTuple{9,Complex{T}},D}
    pressure_inverse::Array{Complex{T},D}
    spectra::NTuple{3,Array{Complex{T},D}}
end

# The magnetic rows of the linearized equations, see `_ImplicitHybridMagneticRows`.
struct _ImplicitHybridMagneticWorkspace{D,T}
    flow::NTuple{3,Array{T,D}} # h/2 times the velocity of the electrons
    guide::NTuple{3,Array{T,D}} # h/2 times B/n
    change::NTuple{3,Array{T,D}}
    current::NTuple{3,Array{T,D}}
    electric::NTuple{3,Array{T,D}}
    input::Vector{T}
    solver::_RestartedGMRES{T}
end

mutable struct _ImplicitHybridGyrotropicWorkspace{D,T}
    const parallel_rate::Array{T,D}
    const velocity_gradient::NTuple{3,NTuple{D,Array{T,D}}}
    exact_residuals::NTuple{2,_GyrotropicQ}
end

mutable struct _ImplicitHybridWorkspace{D,T}
    const hall::Union{Nothing,_ImplicitHybridHallWorkspace{D,T}}
    const advection::Union{Nothing,_ImplicitHybridAdvectionWorkspace{D,T}}
    const magnetic::Union{Nothing,_ImplicitHybridMagneticWorkspace{D,T}} # with one of the two above
    const chain::Union{Nothing,Vector{NTuple{9,T}}}
    const ion_electric::Union{Nothing,NTuple{3,Array{T,D}}}
    const friction::Union{Nothing,_SpeciesFriction{D,T}} # only for several resistive ion species
    const conductivity::T
    const external_pressure_profile::Union{Nothing,Array{Rational{BigInt},D}}
    const conduction::Union{Nothing,_SpectralConductionWorkspace{D,T}}
    const gyrotropic::Union{Nothing,_ImplicitHybridGyrotropicWorkspace{D,T}}
    old::HybridFields{D,T}
    midpoint::HybridFields{D,T}
    endpoint::HybridFields{D,T}
    old_species::Vector{_ElectrostaticHostParticle{D,T}}
    midpoint_species::Vector{_ElectrostaticHostParticle{D,T}}
    endpoint_species::Vector{_ElectrostaticHostParticle{D,T}}
    moment::NTuple{3,Array{T,D}}
    density_scratch::Array{T,D}
    moment_scratch::NTuple{3,Array{T,D}}
    electron_velocity::NTuple{3,Array{T,D}}
    divergence::Array{T,D}
    rate::NTuple{3,Array{T,D}}
    pressure_rate::Array{T,D}
    Ep::NTuple{3,Vector{T}}
    Bp::NTuple{3,Vector{T}}
    z::Vector{T}
    residual::Vector{T}
    probe::Vector{T}
    probe_residual::Vector{T}
    trial::Vector{T}
    trial_residual::Vector{T}
    rhs::Vector{T}
    action::Vector{T}
    solver::_RestartedGMRES{T}
    h::T
    external_pressure_increment::Rational{BigInt}
    external_heat_work::Rational{BigInt}
    friction_work::NTuple{3,Rational{BigInt}} # of the midpoint, see `_implicit_hybrid_friction_work`
    velocity_scale::T
    magnetic_scale::T
    pressure_scale::T
    initial_residual::T
    tolerance::T
    velocity_residual::T
    magnetic_residual::T
    pressure_residual::T
    exact_pressure_residual::Rational{BigInt}
    newton_iterations::Int
    linear_iterations::Int
    residual_evaluations::Int
    backtracks::Int
end

mutable struct ImplicitHybridStepper{D,T,G,M,S<:Union{CIC,TSC,PCS}}
    const g::G
    const model::M
    const shape::S
    const fields::HybridFields{D,T}
    const owners::Vector{_ElectrostaticHostParticle{D,T}}
    const _species_scalars::Vector{Tuple{T,T}}
    const _population_counts::Vector{Int}
    const controls::_ImplicitHybridControls{T}
    const subcycles::Int
    const external_heat::Union{Nothing,_ImplicitHybridHeatSource{D,T}}
    const work::_ImplicitHybridWorkspace{D,T}
    const initialized::Base.RefValue{Bool}
    const time::Base.RefValue{T}
    const step::Base.RefValue{Int}
    const last_dt::Base.RefValue{T}
    heat_phase::Union{Nothing,_ImplicitHybridHeatPhase{T}}
    last_report::_ImplicitHybridReport{T}
    busy::Bool
end

include("implicit_hybrid_heating.jl")
include("implicit_hybrid_gyrotropic.jl")

function _implicit_hybrid_mode(::Type{T}) where {T}
    T in (Float32, Float64) && Base.rounding(T) === RoundNearest && !Base.get_zero_subnormals() ||
        throw(
            ArgumentError(
                "implicit hybrid requires CPU Float32/64 nearest rounding and gradual underflow",
            ),
        )
    return nothing
end

function _implicit_hybrid_model(model::HybridModel, ::Type{T}) where {T}
    if model.closure isa IsothermalElectrons{T}
        _require_finite_nonnegative_real("implicit hybrid Te", model.closure.Te, T)
    elseif model.closure isa _ImplicitHybridIndependentPressure
        _validate_evolving_model(model, T)
    else
        throw(
            ArgumentError(
                "implicit hybrid requires isothermal, evolving scalar, transport or evolving CGL electrons",
            ),
        )
    end
    iszero(model.ηH) &&
        iszero(model.de2) &&
        (model.closure isa _ImplicitHybridTransportClosure || iszero(model.η)) || throw(
        ArgumentError(
            "implicit hybrid requires etaH = de2 = 0 and a transport closure for eta > 0",
        ),
    )
    return _require_finite_positive_real("implicit hybrid nfloor", model.nfloor, T)
end

function _implicit_hybrid_nonnegative_limit(name, value)
    value isa Integer && 0 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a nonnegative Int-sized integer"))
    return Int(value)
end

function _implicit_hybrid_controls(
    ::Type{T},
    rtol,
    atol,
    max_newton,
    max_linear,
    memory,
    max_backtrack,
    max_jv_shrink,
) where {T}
    return _implicit_pic_controls(
        T,
        rtol,
        atol,
        max_newton,
        max_linear,
        memory,
        max_backtrack,
        max_jv_shrink,
        "implicit hybrid",
    )
end

_implicit_hybrid_preconditioned(w::_ImplicitHybridWorkspace) =
    w.magnetic !== nothing || w.chain !== nothing
# The inverse of the field rows is an iteration, and so it is no fixed matrix.
_implicit_hybrid_variable_rows(magnetic, n, particle_rows) =
    magnetic === nothing ? 0 : n - particle_rows

# Each interval h is split into N = subcycles particle substeps of exact
# duration h/N. A power of two keeps h/N exact while it remains normal, so the
# substep durations sum exactly to h. Bool is not an admitted count.
function _implicit_hybrid_subcycles(value)
    value isa Integer && !(value isa Bool) && 1 <= value <= typemax(Int) && ispow2(Int(value)) ||
        throw(
            ArgumentError(
                "implicit hybrid subcycles must be a positive power-of-two Int-sized integer",
            ),
        )
    return Int(value)
end

# The substep must resolve its own half step. The guard compares the stored
# quotient, which is exact whenever it is at least floatmin(T).
function _implicit_hybrid_substep_duration(st::ImplicitHybridStepper{D,T}, h::T) where {D,T}
    dtau = h / st.subcycles
    dtau >= 2 * floatmin(T) || throw(
        ArgumentError(
            "implicit hybrid substep dt/subcycles must be at least 2*floatmin($T) (got $dtau)",
        ),
    )
    return dtau
end

function _implicit_hybrid_configuration(st::ImplicitHybridStepper)
    configuration = _implicit_hybrid_midpoint_configuration(st)
    if st.subcycles != 1
        configuration = merge(
            configuration,
            (
                quadrature_policy = :orbit_averaged_power_two_substep_midpoint_v1,
                subcycles = st.subcycles,
            ),
        )
    end
    heat = st.external_heat
    return heat === nothing ? configuration :
           merge(configuration, (external_heat = _implicit_hybrid_heat_configuration(heat),))
end

function _implicit_hybrid_midpoint_configuration(st::ImplicitHybridStepper{D,T}) where {D,T}
    nf = _implicit_hybrid_model(st.model, T)
    c = st.controls
    configuration = (
        D = D,
        T = T,
        ncell = st.g.n,
        L = st.g.L,
        dx = st.g.dx,
        model = st.model,
        nfloor = nf,
        shape = st.shape isa CIC ? :cic : st.shape isa TSC ? :tsc : :pcs,
        mobility = :all_mobile,
        species_scalars = Tuple(st._species_scalars),
        residual_policy = :boris_map_faraday_v1,
        quadrature_policy = :lifted_single_midpoint_v1,
        phase_policy = :synchronous_integer,
        moment_policy = :canonical_charge_weighted_collection_v1,
        derivative_policy = :represented_odd_nyquist_zero_v1,
        density_policy = :strict_reject,
        field_policy = :complete_public_hybrid_fields_v1,
        norm_policy = :fixed_reference_block_infinity_v1,
        solver_policy = :newton_forward_jv_gmres_identity_armijo_v2,
        nonlinear_rtol = c.rtol,
        nonlinear_atol = c.atol,
        max_newton = c.max_newton,
        max_linear = c.max_linear,
        memory = c.memory,
        max_backtrack = c.max_backtrack,
        max_jv_shrink = c.max_jv_shrink,
    )
    if st.work.hall !== nothing
        configuration = merge(
            configuration,
            (
                solver_policy = :newton_forward_jv_flexible_gmres_hall_right_armijo_v3,
                preconditioner = :midpoint_magnetic_rows_old_mean_hall_v2,
            ),
        )
    elseif st.work.advection !== nothing
        configuration = merge(
            configuration,
            (
                solver_policy = :newton_forward_jv_flexible_gmres_hall_advection_right_armijo_v3,
                preconditioner = :midpoint_magnetic_rows_mean_hall_advection_v2,
            ),
        )
    end
    if st.work.chain !== nothing
        solver =
            st.work.advection === nothing ? :newton_forward_jv_gmres_boris_chain_right_armijo_v2 :
            :newton_forward_jv_flexible_gmres_hall_advection_boris_chain_right_armijo_v3
        configuration = merge(
            configuration,
            (
                solver_policy = solver,
                particle_preconditioner = :accepted_base_frozen_orbit_boris_chain_v1,
            ),
        )
    end
    st.model.closure isa EvolvingCGLElectrons &&
        return _implicit_hybrid_gyrotropic_configuration(configuration, st.model.closure)
    st.model.closure isa _ImplicitHybridPressureClosure || return configuration
    # Fixed numeric configuration retains the original coefficient exactly,
    # without retaining BigFloat backing storage or replacing the model on load.
    gamma = _exact_rational(st.model.closure.γ)
    model_signature = (
        model_type = typeof(st.model),
        closure_type = typeof(st.model.closure),
        gamma_type = typeof(st.model.closure.γ),
        gamma_grid = T(st.model.closure.γ),
        gamma_numerator = string(numerator(gamma)),
        gamma_denominator = string(denominator(gamma)),
        η = st.model.η,
        ηH = st.model.ηH,
        nfloor = st.model.nfloor,
        de2 = st.model.de2,
    )
    result = merge(
        configuration,
        (
            model = model_signature,
            residual_policy = :boris_map_faraday_pressure_v2,
            norm_policy = :fixed_three_block_infinity_v2,
            pressure_policy = :represented_adiabatic_midpoint_v1,
            pressure_report_policy = :exact_six_term_work_v1,
        ),
    )
    closure = st.model.closure
    closure isa _ImplicitHybridTransportClosure || return result
    result = merge(
        result,
        (
            residual_policy = :boris_ion_force_ohmic_faraday_pressure_v1,
            pressure_policy = :represented_ohmic_midpoint_v1,
            pressure_report_policy = :exact_joule_paired_six_term_work_v1,
        ),
    )
    if closure isa _FluxLimitedTransportClosure
        result = merge(
            result,
            (
                model = merge(model_signature, (heat_closure = closure,)),
                pressure_policy = :represented_ohmic_flux_limited_midpoint_v1,
                conduction_policy = :stage_flux_cap_odd_and_nyquist_global_mean_v2,
            ),
        )
        if st.work.advection !== nothing && st.work.conduction !== nothing
            result = merge(
                result,
                (preconditioner = :midpoint_magnetic_rows_mean_classical_conductivity_v2,),
            )
        end
        return result
    end
    if closure isa FieldAlignedConductingElectrons
        originals = map(_exact_rational, (closure.κ_parallel, closure.κ_perpendicular))
        conducting_model = merge(
            model_signature,
            (
                conductivity_type = typeof(closure.κ_parallel),
                conductivity_grid = _field_aligned_conductivities(closure, T),
                conductivity_numerator = map(x -> string(numerator(x)), originals),
                conductivity_denominator = map(x -> string(denominator(x)), originals),
            ),
        )
        result = merge(
            result,
            (
                model = conducting_model,
                pressure_policy = :represented_ohmic_field_aligned_conduction_midpoint_v1,
                conduction_policy = :stage_direction_odd_and_nyquist_global_mean_v2,
            ),
        )
        if st.work.advection !== nothing && st.work.conduction !== nothing
            result = merge(
                result,
                (preconditioner = :midpoint_magnetic_rows_mean_max_conduction_v2,),
            )
        end
        return result
    end
    closure isa ConductingElectrons || return result
    κ = _exact_rational(closure.κ)
    conducting_model = merge(
        model_signature,
        (
            conductivity_type = typeof(closure.κ),
            conductivity_grid = T(closure.κ),
            conductivity_numerator = string(numerator(κ)),
            conductivity_denominator = string(denominator(κ)),
        ),
    )
    result = merge(
        result,
        (
            model = conducting_model,
            pressure_policy = :represented_ohmic_isotropic_conduction_midpoint_v1,
            conduction_policy = :full_laplacian_global_mean_v3,
        ),
    )
    if st.work.advection !== nothing && st.work.conduction !== nothing
        result = merge(
            result,
            (preconditioner = :midpoint_magnetic_rows_mean_conduction_v2,),
        )
    end
    return result
end

function _implicit_hybrid_phase_values(
    initialized,
    time::T,
    step::Int,
    last_dt::T,
    report,
) where {T}
    initialized isa Bool && isfinite(time) && time >= zero(T) && step >= 0 ||
        throw(ArgumentError("implicit hybrid phase/clock is invalid"))
    isfinite(last_dt) && _stored_nonnegative(last_dt) ||
        throw(ArgumentError("implicit hybrid history must be finite and nonnegative"))
    if step == 0
        _particle_stored_zero(time) && _particle_stored_zero(last_dt) && report === nothing ||
            throw(
                ArgumentError(
                    "unstepped implicit hybrid requires zero clock/history and no solve report",
                ),
            )
    else
        initialized && time > zero(T) && _stored_positive(last_dt) && last_dt <= time || throw(
            ArgumentError(
                "advanced implicit hybrid requires initialized positive clock/history with last_dt <= time",
            ),
        )
        _require_resolved_dt("implicit hybrid history", last_dt)
        _implicit_hybrid_validate_report(report, T, time, step, last_dt)
    end
    return nothing
end

function _implicit_hybrid_validate_report(r, ::Type{T}, time, step, h) where {T}
    r isa ImplicitHybridSolveReport{T} &&
        r.step == step &&
        isequal(r.time, time) &&
        isequal(r.dt, h) ||
        throw(ArgumentError("implicit hybrid report must match its completed clock/history"))
    all(
            x -> isfinite(x) && _stored_nonnegative(x),
            (r.initial_residual, r.tolerance, r.velocity_residual, r.magnetic_residual),
        ) &&
        all(x -> isfinite(x) && x >= one(T), (r.velocity_scale, r.magnetic_scale)) &&
        max(r.velocity_residual, r.magnetic_residual) <= r.tolerance &&
        (iszero(r.initial_residual) || r.tolerance > zero(T)) ||
        throw(ArgumentError("implicit hybrid report has invalid residual metrics"))
    all(x -> x >= 0, (r.newton_iterations, r.linear_iterations, r.backtracks)) &&
        r.residual_evaluations > 0 &&
        !isnan(r.electron_free_energy_before) &&
        !isnan(r.electron_free_energy_after) &&
        !isnan(r.pressure_work) &&
        !isnan(r.continuity_defect) &&
        r.continuity_defect >= zero(T) ||
        throw(ArgumentError("implicit hybrid report has invalid counters or work values"))
    finite_energy =
        isfinite(r.electron_free_energy_before) && isfinite(r.electron_free_energy_after)
    (
        finite_energy ?
        r.range_status === :represented_reservoir &&
        r.free_energy_defect isa T &&
        !isnan(r.free_energy_defect) :
        r.range_status === :unresolved_free_energy_range && r.free_energy_defect === nothing
    ) || throw(ArgumentError("implicit hybrid report range status does not match its reservoirs"))
    return nothing
end

_implicit_hybrid_joule_work(::_ImplicitHybridEvolvingReport) = zero(Rational{BigInt})
_implicit_hybrid_joule_work(
    report::Union{_ImplicitHybridTransportReport,_ImplicitHybridHeatedReport},
) = report.joule_work
_implicit_hybrid_heat_work(report) = zero(Rational{BigInt})
_implicit_hybrid_heat_work(report::_ImplicitHybridHeatedReport) = report.external_heat_work

function _implicit_hybrid_validate_report(
    r::Union{
        _ImplicitHybridEvolvingReport{T},
        _ImplicitHybridTransportReport{T},
        _ImplicitHybridHeatedReport{T},
    },
    ::Type{T},
    time,
    step,
    h,
) where {T}
    _implicit_hybrid_validate_report(r.solver, T, time, step, h)
    p, Q = r.pressure, _exact_rational
    joule_work = _implicit_hybrid_joule_work(r)
    heat_work = _implicit_hybrid_heat_work(r)
    exact = (
        p.exact_residual,
        p.delta_kinetic,
        p.delta_magnetic,
        p.delta_electron,
        p.particle_work,
        p.ion_current_work,
        p.current_work,
        p.pressure_work,
        p.pressure_rate_work,
        p.pressure_residual_energy,
        joule_work,
        heat_work,
        p.defects...,
        p.energy_change,
    )
    all(x -> denominator(x) > 0, exact) && min(joule_work, heat_work) >= 0 ||
        throw(ArgumentError("implicit hybrid pressure report exact values must be finite"))
    isfinite(p.residual) &&
        p.residual >= zero(T) &&
        isfinite(p.scale) &&
        p.scale >= one(T) &&
        isfinite(p.gamma) &&
        p.gamma > one(T) &&
        0 <= p.exact_residual <= Q(r.solver.tolerance) &&
        isequal(p.residual, _from_exact(T, p.exact_residual)) ||
        throw(ArgumentError("implicit hybrid pressure report residual policy differs"))
    p.delta_electron - p.pressure_rate_work - heat_work == p.pressure_residual_energy &&
        p.defects == (
            p.delta_kinetic - p.particle_work,
            p.particle_work - p.ion_current_work,
            p.delta_magnetic + p.current_work,
            p.ion_current_work - p.current_work - p.pressure_work + joule_work,
            p.pressure_residual_energy,
            p.pressure_rate_work + p.pressure_work - joule_work,
        ) &&
        p.energy_change == p.delta_kinetic + p.delta_magnetic + p.delta_electron &&
        p.energy_change == sum(p.defects) + heat_work &&
        isequal(r.solver.pressure_work, _from_exact(T, p.pressure_work)) ||
        throw(ArgumentError("implicit hybrid complete pressure work identities differ"))
    if r isa _ImplicitHybridHeatedReport && r.solver.free_energy_defect !== nothing
        expected =
            Q(r.solver.electron_free_energy_after) - Q(r.solver.electron_free_energy_before) +
            p.pressure_work - joule_work - heat_work
        isequal(r.solver.free_energy_defect, _from_exact(T, expected)) ||
            throw(ArgumentError("implicit hybrid externally heated electron work differs"))
    end
    return nothing
end

function _implicit_hybrid_report_policy(st::ImplicitHybridStepper{D,T}, r) where {D,T}
    r === nothing && return nothing
    solver = if st.model.closure isa EvolvingCGLElectrons
        r isa _ImplicitHybridGyrotropicReport{T} ||
            throw(ArgumentError("implicit hybrid gyrotropic report/model policy differs"))
        (r::_ImplicitHybridGyrotropicReport{T}).solver
    elseif st.model.closure isa _ImplicitHybridPressureClosure
        # Narrow with literal types so the field access below is inferable.
        pressure_report = if st.external_heat !== nothing
            r isa _ImplicitHybridHeatedReport{T} ||
                throw(ArgumentError("implicit hybrid heated report/model policy differs"))
            r::_ImplicitHybridHeatedReport{T}
        elseif st.model.closure isa _ImplicitHybridTransportClosure
            r isa _ImplicitHybridTransportReport{T} ||
                throw(ArgumentError("implicit hybrid evolving report/model policy differs"))
            r::_ImplicitHybridTransportReport{T}
        else
            r isa _ImplicitHybridEvolvingReport{T} ||
                throw(ArgumentError("implicit hybrid evolving report/model policy differs"))
            r::_ImplicitHybridEvolvingReport{T}
        end
        isequal(pressure_report.pressure.gamma, T(st.model.closure.γ)) &&
            (!iszero(st.model.η) || iszero(_implicit_hybrid_joule_work(pressure_report))) ||
            throw(ArgumentError("implicit hybrid evolving report/model policy differs"))
        pressure_report.solver
    else
        r isa ImplicitHybridSolveReport{T} ||
            throw(ArgumentError("implicit hybrid isothermal report policy differs"))
        r::ImplicitHybridSolveReport{T}
    end
    # A completed interval of a subcycled stepper resolved every substep.
    _implicit_hybrid_substep_duration(st, solver.dt)
    c = st.controls
    expected = _from_exact(
        T,
        _exact_rational(c.atol) +
        _exact_rational(c.rtol) * _exact_rational(solver.initial_residual),
    )
    updates = BigInt(solver.newton_iterations)
    isequal(solver.tolerance, expected) &&
        solver.newton_iterations <= c.max_newton &&
        solver.linear_iterations <= updates * c.max_linear &&
        solver.backtracks <= updates * c.max_backtrack &&
        solver.residual_evaluations >= updates + 2 ||
        throw(ArgumentError("implicit hybrid report differs from its fixed solver policy"))
    # Necessary metadata relations do not re-solve the preceding interval.
    return nothing
end

function _acquire_implicit_hybrid!(st::ImplicitHybridStepper)
    st.busy &&
        throw(ArgumentError("implicit hybrid does not permit concurrent or reentrant operations"))
    st.busy = true
    return nothing
end

_implicit_hybrid_field_arrays(f::HybridFields) = (
    f.n,
    f.ui...,
    f.B...,
    f.E...,
    f.J...,
    f.pe,
    f.gradp...,
    f.ninv,
    f.lapJ...,
    f.pforce...,
    f.cgl_dp,
)

function _implicit_hybrid_failure(
    st::ImplicitHybridStepper{D,T},
    reason,
    cause = nothing,
) where {D,T}
    w = st.work
    return ImplicitHybridConvergenceError{T}(
        reason,
        w.velocity_residual,
        w.magnetic_residual,
        w.tolerance,
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        cause,
        st.model.closure isa _ImplicitHybridIndependentPressure ? w.pressure_residual : nothing,
    )
end

_implicit_hybrid_particle_arrays(species) =
    Tuple(a for ps in species for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))

function _implicit_hybrid_work_arrays(w::_ImplicitHybridWorkspace)
    hall, advection = w.hall, w.advection
    block_arrays = if hall !== nothing
        (hall.inverse, hall.spectra...)
    elseif advection !== nothing
        (advection.magnetic_inverse, advection.pressure_inverse, advection.spectra...)
    else
        ()
    end
    return (
        block_arrays...,
        _implicit_hybrid_magnetic_arrays(w.magnetic)...,
        (w.chain === nothing ? () : (w.chain,))...,
        (_implicit_hybrid_preconditioned(w) ? (w.solver.p,) : ())...,
        (w.ion_electric === nothing ? () : w.ion_electric)...,
        _friction_arrays(w.friction)...,
        (w.external_pressure_profile === nothing ? () : (w.external_pressure_profile,))...,
        _conduction_arrays(w.conduction)...,
        _implicit_hybrid_gyrotropic_arrays(w.gyrotropic)...,
        _implicit_hybrid_field_arrays(w.old)...,
        _implicit_hybrid_field_arrays(w.midpoint)...,
        _implicit_hybrid_field_arrays(w.endpoint)...,
        w.old_species,
        w.midpoint_species,
        w.endpoint_species,
        _implicit_hybrid_particle_arrays(w.old_species)...,
        _implicit_hybrid_particle_arrays(w.midpoint_species)...,
        _implicit_hybrid_particle_arrays(w.endpoint_species)...,
        w.moment...,
        w.density_scratch,
        w.moment_scratch...,
        w.electron_velocity...,
        w.divergence,
        w.rate...,
        w.pressure_rate,
        w.Ep...,
        w.Bp...,
        w.z,
        w.residual,
        w.probe,
        w.probe_residual,
        w.trial,
        w.trial_residual,
        w.rhs,
        w.action,
        _gmres_arrays(w.solver)...,
    )
end

_implicit_hybrid_magnetic_grids(m::_ImplicitHybridMagneticWorkspace) =
    (m.flow..., m.guide..., m.change..., m.current..., m.electric...)
_implicit_hybrid_magnetic_arrays(::Nothing) = ()
_implicit_hybrid_magnetic_arrays(m::_ImplicitHybridMagneticWorkspace) =
    (_implicit_hybrid_magnetic_grids(m)..., m.input, m.solver.p, _gmres_arrays(m.solver)...)

function _implicit_hybrid_storage(st::ImplicitHybridStepper{D,T}) where {D,T}
    g, w = st.g, st.work
    ns = length(st.owners)
    axes(st._species_scalars, 1) == Base.OneTo(ns) &&
        axes(st._population_counts, 1) == Base.OneTo(ns) ||
        throw(DimensionMismatch("implicit hybrid binding storage differs from its ordered species"))
    for f in (st.fields, w.old, w.midpoint, w.endpoint)
        for (name, value) in pairs(_hybrid_field_state(f))
            expected =
                name in (:pforce, :cgl_dp) && !(st.model.closure isa EvolvingCGLElectrons) ?
                ntuple(_ -> 0, D) : g.n
            for a in (value isa Tuple ? value : (value,))
                size(a) == expected || throw(
                    DimensionMismatch("implicit hybrid $name storage differs from its grid role"),
                )
            end
        end
    end
    refs = (
        st.initialized,
        st.time,
        st.step,
        st.last_dt,
        st.fields.floor_count,
        w.old.floor_count,
        w.midpoint.floor_count,
        w.endpoint.floor_count,
    )
    for i in eachindex(refs), j = 1:(i-1)
        refs[i] === refs[j] &&
            throw(ArgumentError("implicit hybrid clock and field references must be independent"))
    end
    for stages in (w.old_species, w.midpoint_species, w.endpoint_species)
        length(stages) == ns ||
            throw(DimensionMismatch("implicit hybrid stage species count differs"))
        for ps in stages
            _check_particle_storage_axes(ps)
        end
    end
    for a in (g.cbuf, g.tbuf, g.abuf, g.sbuf)
        size(a) == g.n || throw(DimensionMismatch("implicit hybrid Fourier work dimensions differ"))
    end
    for d = 1:D, a in (g.midx[d], g.kfull[d], g.ik[d], g.kvec[d])
        axes(a, 1) == Base.OneTo(g.n[d]) ||
            throw(DimensionMismatch("implicit hybrid Fourier metadata dimensions differ"))
    end
    for a in (
        w.moment...,
        w.density_scratch,
        w.moment_scratch...,
        w.electron_velocity...,
        w.divergence,
        w.rate...,
        (w.ion_electric === nothing ? () : w.ion_electric)...,
        _friction_arrays(w.friction)...,
    )
        size(a) == g.n || throw(DimensionMismatch("implicit hybrid grid work dimensions differ"))
    end
    closure = st.model.closure
    _implicit_hybrid_heat_storage(st.external_heat, w.external_pressure_profile, g)
    κ = _electron_conductivity(closure, T)
    isequal(w.conductivity, κ) && iszero(κ) == (w.conduction === nothing) ||
        throw(ArgumentError("implicit hybrid conduction scratch disagrees with its closure"))
    iszero(κ) || SpectralOperators._laplacian_gain(g.kfull)
    all(a -> size(a) == g.n, _conduction_arrays(w.conduction)) ||
        throw(DimensionMismatch("implicit hybrid conduction work dimensions differ"))
    n = length(w.z)
    hall = w.hall
    if hall !== nothing
        all(a -> size(a) == g.n, (hall.inverse, hall.spectra...)) ||
            throw(DimensionMismatch("implicit hybrid Hall work dimensions differ"))
    end
    advection = w.advection
    if advection !== nothing
        all(a -> size(a) == g.n, (advection.magnetic_inverse, advection.spectra...)) ||
            throw(DimensionMismatch("implicit hybrid advection work dimensions differ"))
        size(advection.pressure_inverse) == size(w.pressure_rate) ||
            throw(DimensionMismatch("implicit hybrid pressure inverse dimensions differ"))
    end
    magnetic = w.magnetic
    (magnetic === nothing) == (hall === nothing && advection === nothing) ||
        throw(ArgumentError("implicit hybrid magnetic work disagrees with its preconditioner"))
    if magnetic !== nothing
        rows = length(magnetic.input)
        rows == 3length(w.rate[1]) &&
            all(a -> size(a) == g.n, _implicit_hybrid_magnetic_grids(magnetic)) ||
            throw(DimensionMismatch("implicit hybrid magnetic work dimensions differ"))
        _validate_gmres_layout(magnetic.solver, rows; right_preconditioned = true)
        all(a -> length(a) == rows, _gmres_vectors(magnetic.solver)) ||
            throw(DimensionMismatch("implicit hybrid magnetic GMRES vector lengths differ"))
    end
    _validate_gmres_layout(
        w.solver,
        n;
        right_preconditioned = _implicit_hybrid_preconditioned(w),
        variable_rows = _implicit_hybrid_variable_rows(magnetic, n, 3length(w.Ep[1])),
    )
    all(a -> length(a) == n, _gmres_vectors(w.solver)) ||
        throw(DimensionMismatch("implicit hybrid GMRES vector lengths differ"))
    all(
        a -> length(a) == n,
        (w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action),
    ) || throw(DimensionMismatch("implicit hybrid nonlinear vector dimensions differ"))
    _implicit_hybrid_subcycles(st.subcycles)
    old_count = 0
    for ps in w.old_species
        old_count = Base.checked_add(old_count, length(ps.weight))
    end
    # Every particle owns one velocity unknown and one gather slot per substep.
    slots = Base.checked_mul(old_count, st.subcycles)
    pressure_rows = _implicit_hybrid_pressure_rows(st.model.closure)
    size(w.pressure_rate) == (iszero(pressure_rows) ? ntuple(_ -> 0, D) : g.n) ||
        throw(DimensionMismatch("implicit hybrid pressure-rate storage differs"))
    _implicit_hybrid_gyrotropic_storage(st)
    n == _implicit_hybrid_dimension(g, slots, pressure_rows) &&
        all(a -> length(a) == slots, (w.Ep..., w.Bp...)) ||
        throw(DimensionMismatch("implicit hybrid particle work dimensions differ"))
    w.chain === nothing ||
        (st.subcycles > 1 && length(w.chain) == slots - old_count) ||
        throw(DimensionMismatch("implicit hybrid Boris-chain work dimensions differ"))
    # Writers, cached bindings and particle containers are separate roles even
    # when empty. Read-only Fourier metadata may share only with other metadata.
    arrays = (
        _implicit_hybrid_field_arrays(st.fields)...,
        st.owners,
        st._species_scalars,
        st._population_counts,
        _implicit_hybrid_particle_arrays(st.owners)...,
        _implicit_hybrid_work_arrays(w)...,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
    )
    metadata = (g.midx..., g.kfull..., g.ik..., g.kvec...)
    heat_arrays = _implicit_hybrid_heat_arrays(st.external_heat)
    for i in eachindex(heat_arrays), j = 1:(i-1)
        _particle_arrays_mightalias(heat_arrays[i], heat_arrays[j]) &&
            throw(ArgumentError("implicit hybrid electron heat schedule storage overlaps"))
    end
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _particle_arrays_mightalias(arrays[i], arrays[j]) && throw(
                ArgumentError("implicit hybrid public/private storage roles must be independent"),
            )
        end
        for a in metadata
            _particle_arrays_mightalias(arrays[i], a) &&
                throw(ArgumentError("implicit hybrid writers must not alias Fourier metadata"))
        end
        for a in heat_arrays
            _particle_arrays_mightalias(arrays[i], a) && throw(
                ArgumentError(
                    "implicit hybrid writers must not alias electron heat schedule storage",
                ),
            )
        end
    end
    return nothing
end

function _implicit_hybrid_binding(
    st::ImplicitHybridStepper{D,T},
    species;
    values::Bool = true,
    counts::Bool = values,
) where {D,T}
    _implicit_hybrid_mode(T)
    _implicit_hybrid_storage(st)
    species isa Vector{<:ParticleSet{D,T}} && length(species) == length(st.owners) ||
        throw(ArgumentError("implicit hybrid requires its fixed ordinary ordered species Vector"))
    for (s, ps) in enumerate(species)
        ps isa _ElectrostaticHostParticle{D,T} && ps === st.owners[s] || throw(
            ArgumentError(
                "implicit hybrid owner identity/order and Vector-backed storage are fixed",
            ),
        )
        _check_particle_storage_axes(ps)
        q, m = st._species_scalars[s]
        _validated_charge_mass(q, m, T)
        _stored_positive(q) ||
            throw(ArgumentError("implicit hybrid cached ion charge must be positive"))
        values &&
            !isequal((ps.q, ps.m), (q, m)) &&
            throw(ArgumentError("implicit hybrid charge/mass binding changed"))
        counts &&
            st._population_counts[s] != length(ps.weight) &&
            throw(ArgumentError("implicit hybrid population counts changed"))
    end
    values && _validate_hybrid_species(species)
    return nothing
end

function _implicit_hybrid_boundary(st::ImplicitHybridStepper{D,T}) where {D,T}
    st.initialized[] || throw(ArgumentError("initialize implicit hybrid before ready use"))
    _implicit_hybrid_phase_values(
        st.initialized[],
        st.time[],
        st.step[],
        st.last_dt[],
        st.last_report,
    )
    _implicit_hybrid_report_policy(st, st.last_report)
    _implicit_hybrid_validate_heat_phase(
        st,
        st.heat_phase,
        st.time[],
        st.step[],
        st.last_dt[],
        st.last_report,
    )
    nf = _implicit_hybrid_model(st.model, T)
    all(a -> all(isfinite, a), _implicit_hybrid_field_arrays(st.fields)) &&
        all(n -> n >= nf, st.fields.n) &&
        st.fields.floor_count[] == 0 || throw(
        ArgumentError("implicit hybrid public fields must be finite with inactive density floor"),
    )
    st.model.closure isa _ImplicitHybridPressureClosure &&
        _validate_evolving_pressure(st.fields.pe, st.g)
    _validate_flux_pressure(st.fields.pe, st.model.closure)
    _validate_field_aligned_direction(st.model.closure, st.fields.B, T)
    _implicit_hybrid_validate_gyrotropic(st, st.fields)
    return nothing
end

function _implicit_hybrid_dimension(g, particles::Int, pressure_rows::Int)
    cells = foldl(Base.checked_mul, g.n; init = 1)
    base = Base.checked_mul(3, Base.checked_add(particles, cells))
    return Base.checked_add(base, Base.checked_mul(pressure_rows, cells))
end

function _implicit_hybrid_workspace(
    g::FourierGrid{D,T},
    particles,
    controls,
    ohmic::Bool,
    closure::ElectronClosure,
    preconditioner::Symbol,
    subcycles::Int = 1,
    profiled_heat::Bool = false,
    species = (),
) where {D,T}
    vector() = ntuple(_ -> zeros(T, g.n), 3)
    particle_vector() = ntuple(_ -> zeros(T, particles), 3)
    pressure_rows = _implicit_hybrid_pressure_rows(closure)
    n = _implicit_hybrid_dimension(g, particles, pressure_rows)
    anisotropic = closure isa EvolvingCGLElectrons
    hall = if preconditioner === :hall
        inverse = Array{NTuple{9,T},D}(undef, g.n)
        spectra = ntuple(_ -> zeros(Complex{T}, g.n), 3)
        _ImplicitHybridHallWorkspace(inverse, spectra)
    else
        nothing
    end
    advection = if preconditioner in (:hall_advection, :hall_advection_chain)
        magnetic_inverse = Array{NTuple{9,Complex{T}},D}(undef, g.n)
        pressure_inverse = zeros(Complex{T}, pressure_rows == 1 ? g.n : ntuple(_ -> 0, D))
        spectra = ntuple(_ -> zeros(Complex{T}, g.n), 3)
        _ImplicitHybridAdvectionWorkspace(magnetic_inverse, pressure_inverse, spectra)
    else
        nothing
    end
    magnetic = if hall === nothing && advection === nothing
        nothing
    else
        rows = 3prod(g.n)
        _ImplicitHybridMagneticWorkspace(
            vector(),
            vector(),
            vector(),
            vector(),
            vector(),
            fill!(Vector{T}(undef, rows), zero(T)),
            _RestartedGMRES(T, rows, _IMPLICIT_HYBRID_FIELD_STEPS; right_preconditioned = true),
        )
    end
    chain = if preconditioner in (:boris_chain, :hall_advection_chain)
        Vector{NTuple{9,T}}(undef, particles - div(particles, subcycles))
    else
        nothing
    end
    friction = if ohmic && length(species) > 1
        rows = _SpeciesFriction{D,T}(g.n; recoil = [vector() for _ in species])
        _set_friction_species!(rows, species)
        rows
    else
        nothing
    end
    conductivity = _electron_conductivity(closure, T)
    return _ImplicitHybridWorkspace(
        hall,
        advection,
        magnetic,
        chain,
        ohmic ? vector() : nothing,
        friction,
        conductivity,
        profiled_heat ? zeros(Rational{BigInt}, g.n) : nothing,
        iszero(conductivity) ? nothing : _conduction_storage(g, closure),
        _implicit_hybrid_gyrotropic_workspace(g, closure),
        HybridFields{D,T}(g.n; anisotropic),
        HybridFields{D,T}(g.n; anisotropic),
        HybridFields{D,T}(g.n; anisotropic),
        _ElectrostaticHostParticle{D,T}[],
        _ElectrostaticHostParticle{D,T}[],
        _ElectrostaticHostParticle{D,T}[],
        vector(),
        zeros(T, g.n),
        vector(),
        vector(),
        zeros(T, g.n),
        vector(),
        zeros(T, iszero(pressure_rows) ? ntuple(_ -> 0, D) : g.n),
        particle_vector(),
        particle_vector(),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        _RestartedGMRES(
            T,
            n,
            controls.memory;
            right_preconditioned = preconditioner !== :identity,
            variable_rows = _implicit_hybrid_variable_rows(magnetic, n, 3particles),
        ),
        zero(T),
        zero(Rational{BigInt}),
        zero(Rational{BigInt}),
        ntuple(_ -> zero(Rational{BigInt}), 3),
        one(T),
        one(T),
        one(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(T),
        zero(Rational{BigInt}),
        0,
        0,
        0,
        0,
    )
end

function _implicit_hybrid_reserve!(st::ImplicitHybridStepper{D,T}, species) where {D,T}
    w = st.work
    total = 0
    for ps in species
        total = Base.checked_add(total, length(ps.weight))
    end
    slots = Base.checked_mul(total, st.subcycles)
    n = _implicit_hybrid_dimension(st.g, slots, _implicit_hybrid_pressure_rows(st.model.closure))
    for stages in (w.old_species, w.midpoint_species, w.endpoint_species)
        _pic_prepare_species_stages!(stages, species)
    end
    for a in (w.Ep..., w.Bp...)
        resize!(a, slots)
    end
    w.chain === nothing || resize!(w.chain, slots - total)
    for a in
        (w.z, w.residual, w.probe, w.probe_residual, w.trial, w.trial_residual, w.rhs, w.action)
        resize!(a, n)
    end
    if length(w.solver.x) != n
        w.solver = _RestartedGMRES(
            T,
            n,
            st.controls.memory;
            right_preconditioned = _implicit_hybrid_preconditioned(w),
            variable_rows = _implicit_hybrid_variable_rows(w.magnetic, n, 3slots),
        )
    end
    return nothing
end

"""
    ImplicitHybridStepper(g, model, shape, species; nonlinear_rtol=sqrt(eps(T)),
        nonlinear_atol=64eps(T), max_newton=20, max_linear=200, memory=20,
        max_backtrack=12, max_jv_shrink=8, preconditioner=:identity, subcycles=1,
        electron_heat_power_density=nothing, electron_heat_envelope=nothing,
        electron_heat_energy_limit=nothing)

Allocate a synchronous periodic CPU Float32/64 massless hybrid with
isothermal or independently evolving scalar or gyrotropic electron pressures.
Use `CIC()`, `TSC()` or `PCS()` for matched orbit deposition and gathering. Use
`TransportElectrons` for constant Ohmic induction and paired electron heating,
or `ConductingElectrons` to include isotropic heat transport at the midpoint.
`FieldAlignedConductingElectrons` uses the actual midpoint magnetic field for
anisotropic transport. Equal conductivities use the isotropic operator.
The spectral flux-limited closures evaluate the cap and optional Spitzer
mobility from the same trial midpoint as the other coupled pressure terms.
Every ordinary Vector-backed positive-ion population is mobile. Seed `fields.B`
and, for evolving electrons, nonnegative `fields.pe`, then call `init!` with
full-time velocities. With `preconditioner=:hall` or `:hall_advection` a short
inner iteration solves the magnetic rows for fixed ion orbits. It uses the
fields of every cell at the current Newton base. Its own preconditioner is the
exact inverse for uniform fields: the Hall term of the opening means, or with
`:hall_advection` also resistivity and the transport of field and evolving
pressure by the current means.
With `subcycles > 1`, `preconditioner=:boris_chain` inverts the frozen-field
particle chain. `preconditioner=:hall_advection_chain` applies both blocks.
The dimensionless solver defaults set bounded iteration and convergence policies.
With the default `subcycles=1` the particle path uses a single lifted midpoint
for deposition and gathering. A power-of-two `subcycles=N > 1` instead solves N
chained Boris substeps of duration `dt/N` per particle inside the same joint
solve; Ohm, Faraday and pressure use the orbit-averaged midpoint moments.
An evolving closure accepts a uniform or grid-shaped `electron_heat_power_density`,
an optional piecewise-linear `electron_heat_envelope` and an optional total
`electron_heat_energy_limit`.
See `docs/IMPLICIT_HYBRID.md` for the represented residual and work limitations.
"""
function ImplicitHybridStepper(
    g::FourierGrid{D,T},
    model::HybridModel,
    shape::Union{CIC,TSC,PCS},
    species;
    nonlinear_rtol = sqrt(eps(T)),
    nonlinear_atol = 64eps(T),
    max_newton = 20,
    max_linear = 200,
    memory = 20,
    max_backtrack = 12,
    max_jv_shrink = 8,
    preconditioner = :identity,
    subcycles = 1,
    electron_heat_power_density = nothing,
    electron_heat_envelope = nothing,
    electron_heat_energy_limit = nothing,
) where {D,T}
    _implicit_hybrid_mode(T)
    preconditioner isa Symbol && preconditioner in
    (:identity, :hall, :hall_advection, :boris_chain, :hall_advection_chain) ||
        throw(ArgumentError("unsupported implicit hybrid right preconditioner"))
    N = _implicit_hybrid_subcycles(subcycles)
    N > 1 ||
        !(preconditioner in (:boris_chain, :hall_advection_chain)) ||
        throw(ArgumentError("implicit hybrid Boris-chain preconditioning requires subcycles > 1"))
    _implicit_hybrid_model(model, T)
    anisotropic = model.closure isa EvolvingCGLElectrons
    anisotropic &&
        preconditioner in (:hall_advection, :hall_advection_chain) &&
        throw(ArgumentError("evolving CGL requires identity, Hall or Boris-chain preconditioning"))
    heat = _implicit_hybrid_heat_source(
        g,
        model.closure,
        electron_heat_power_density,
        electron_heat_envelope,
        electron_heat_energy_limit,
    )
    species isa Vector{<:ParticleSet{D,T}} &&
        all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) || throw(
        ArgumentError(
            "implicit hybrid requires an ordinary Vector of Vector-backed matching species",
        ),
    )
    total = _validate_hybrid_species(species)
    controls = _implicit_hybrid_controls(
        T,
        nonlinear_rtol,
        nonlinear_atol,
        max_newton,
        max_linear,
        memory,
        max_backtrack,
        max_jv_shrink,
    )
    owners = _ElectrostaticHostParticle{D,T}[ps for ps in species]
    st = ImplicitHybridStepper(
        g,
        model,
        shape,
        HybridFields{D,T}(g.n; anisotropic),
        owners,
        Tuple{T,T}[(ps.q, ps.m) for ps in owners],
        Int[length(ps.weight) for ps in owners],
        controls,
        N,
        heat,
        _implicit_hybrid_workspace(
            g,
            Base.checked_mul(total, N),
            controls,
            !iszero(model.η),
            model.closure,
            preconditioner,
            N,
            _implicit_hybrid_profiled_heat(heat),
            owners,
        ),
        Ref(false),
        Ref(zero(T)),
        Ref(0),
        Ref(zero(T)),
        _implicit_hybrid_initial_heat(heat, T),
        nothing,
        false,
    )
    _implicit_hybrid_reserve!(st, owners)
    _implicit_hybrid_binding(st, owners)
    return st
end

@inline function _implicit_hybrid_mean(a::T, b::T) where {T}
    value = _implicit_pic_mean_value(a, b)
    isfinite(value) || throw(_ImplicitHybridTrialError(:affine_range))
    return value
end

function _implicit_hybrid_moments!(
    st::ImplicitHybridStepper,
    f,
    species;
    keep_momentum::Bool = false,
)
    _zero_ion_moments!(f.n, f.ui)
    _zero_species_moments!(st.work.friction)
    for (s, ps) in enumerate(species)
        _implicit_hybrid_accumulate_moments!(st, f, ps, s)
    end
    return _implicit_hybrid_complete_moments!(st, f; keep_momentum)
end

function _implicit_hybrid_accumulate_moments!(st::ImplicitHybridStepper, f, ps, s)
    w = st.work
    _accumulate_charge_moments!(
        f.n,
        f.ui,
        ps,
        st.g,
        st.shape,
        w.density_scratch,
        w.moment_scratch,
        nothing,
    )
    _add_species_moments!(w.friction, s, w.density_scratch, w.moment_scratch, ps.q)
    return nothing
end

# Raw charge density and momentum summed over N power-of-two substeps become
# their orbit average. Division by a power of two is exact unless it underflows.
function _implicit_hybrid_orbit_average!(f, subcycles::T) where {T}
    for I in eachindex(f.n)
        f.n[I] /= subcycles
    end
    for a in f.ui, I in eachindex(a)
        a[I] /= subcycles
    end
    return nothing
end

# Only the moments that enter Ohm's law are checked: the orbit-averaged
# density for subcycled residuals, never an individual substep density.
function _implicit_hybrid_complete_moments!(
    st::ImplicitHybridStepper{D,T},
    f;
    keep_momentum::Bool = false,
) where {D,T}
    w = st.work
    nf = T(st.model.nfloor)
    all(n -> isfinite(n) && n >= nf, f.n) || throw(_ImplicitHybridTrialError(:strict_density))
    all(a -> all(isfinite, a), f.ui) || throw(_ImplicitHybridTrialError(:momentum_range))
    keep_momentum && foreach(copyto!, w.moment, f.ui)
    _normalize_ion_moments!(f.n, f.ui, nf)
    all(a -> all(isfinite, a), f.ui) || throw(_ImplicitHybridTrialError(:velocity_range))
    _mix_friction!(w.friction, st.model.η)
    return nothing
end

function _implicit_hybrid_ohm!(st::ImplicitHybridStepper, f, ion_electric = nothing)
    # These are private fixed-zero inputs to the inactive hyperresistive row.
    foreach(a -> fill!(a, zero(eltype(a))), f.lapJ)
    if st.model.closure isa EvolvingCGLElectrons
        _implicit_hybrid_gyrotropic_ohm!(st, f)
    elseif ion_electric === nothing
        _friction_ohms_law!(f, st.model, st.g, st.work.friction)
    else
        _transport_ohms_law!(f, ion_electric, st.model, st.g)
        _add_friction_field!(f.E, f.J, st.work.friction)
        all(a -> all(isfinite, a), ion_electric) ||
            throw(_ImplicitHybridTrialError(:ion_force_range))
    end
    all(a -> all(isfinite, a), _implicit_hybrid_field_arrays(f)) && f.floor_count[] == 0 ||
        throw(_ImplicitHybridTrialError(:field_range))
    return nothing
end

# The field that moves the species s: the midpoint field without the recoil of its friction. The
# scratch of the deposits is free after the moments are complete.
function _implicit_hybrid_push_field!(w, ion_electric, s)
    w.friction === nothing && return ion_electric
    for (out, E, R) in zip(w.moment_scratch, w.midpoint.E, w.friction.recoil[s])
        @. out = E - R
    end
    return w.moment_scratch
end

# Three works of the friction between species for the time h, before the endpoint replaces the
# moments: the loss of the magnetic field and the heat of the electrons, each without the part
# η|J|², and the work of the push fields on the ions.
function _implicit_hybrid_friction_work(st::ImplicitHybridStepper)
    w, Q = st.work, _exact_rational
    friction = w.friction
    friction === nothing && return ntuple(_ -> zero(Rational{BigInt}), 3)
    volume = Q(w.h) * prod(Q, st.g.dx)
    crossed = _exact_array_dot(w.midpoint.J, friction.field)
    slipped = _exact_float_sum(friction.heat)
    recoiled = sum(map(_exact_array_dot, friction.flux, friction.recoil))
    pushed = _exact_array_dot(w.moment, w.midpoint.E) - recoiled
    return volume * crossed, volume * (2 * crossed + slipped), volume * pushed
end

# The pressure residuals after entry `i` of the unknowns. `increment` is the external heat, one
# number for all cells or one for each. Also return the exact largest magnitude.
function _implicit_hybrid_pressure_residual!(out, z, i, old, rate, h, scale, increment)
    T, nearest = eltype(out), _boris_accuracy_mode()
    largest, exactmax = zero(T), zero(Rational{BigInt})
    for I in eachindex(old)
        i += 1
        values = (z[i], old[I], h, rate[I], scale, _implicit_hybrid_cell_increment(increment, I))
        value = _round_once(T, nearest) do number
            return _implicit_hybrid_pressure_defect(number, values...)
        end
        isfinite(value) || throw(_ImplicitHybridTrialError(:residual_range))
        out[i] = value
        # Rounding keeps the order, so no smaller value can be the exact maximum.
        abs(value) >= largest || continue
        largest = abs(value)
        exact = _implicit_hybrid_pressure_defect(_ExactNumber(), values...)
        exactmax = max(exactmax, abs(exact))
    end
    return i, exactmax
end
@inline function _implicit_hybrid_pressure_defect(number, after, before, h, rate, scale, increment)
    change = number(after) - number(before) - number(h) * number(rate)
    return (increment === nothing ? change : change - number(increment)) / number(scale)
end
_implicit_hybrid_cell_increment(increment, i) = increment
_implicit_hybrid_cell_increment(profile::Array, i) = _PreparedRational(profile[i])

# Velocity unknowns are population-major. Population s with n particles and
# earlier particle count off owns z[3N*off+1 : 3N*(off+n)], ordered by
# substep k, component c and particle p. Gather slots use N*off+(k-1)*n+p.
# With N = 1 both layouts are the single-midpoint layout.
#
# Fill midpoint_species[s] with the stored-input mean velocity and wrapped
# lifted midpoint of substep k, and advance the wrapped position chain kept in
# endpoint_species[s].x. The chain is private scratch until the endpoint
# reconstruction overwrites it with the same values.
function _implicit_hybrid_substep!(
    st::ImplicitHybridStepper{D,T},
    s::Int,
    k::Int,
    z::Vector{T},
    base::Int,
    dtau::T,
) where {D,T}
    w, g = st.work, st.g
    old, mid, chain = w.old_species[s], w.midpoint_species[s], w.endpoint_species[s]
    n = length(old.weight)
    block = base + (k - 1) * 3n
    for c = 1:3, p in eachindex(old.weight)
        current = z[block+(c-1)*n+p]
        previous = k == 1 ? old.v[c][p] : z[block-3n+(c-1)*n+p]
        mid.v[c][p] = _implicit_hybrid_mean(previous, current)
    end
    for d = 1:D, p in eachindex(old.weight)
        start = k == 1 ? old.x[d][p] : chain.x[d][p]
        lifted = _coordinate_eval(Val(true), start, mid.v[d][p], dtau / 2)
        endpoint_lift = _coordinate_eval(Val(true), start, mid.v[d][p], dtau)
        isfinite(lifted) && isfinite(endpoint_lift) || throw(_ImplicitHybridTrialError(:lift_range))
        mid.x[d][p] = _periodic_coordinate(lifted, zero(T), g.L[d], g.L[d])
        chain.x[d][p] = _periodic_coordinate(endpoint_lift, zero(T), g.L[d], g.L[d])
    end
    return nothing
end

function _implicit_hybrid_residual!(
    out::Vector{T},
    st::ImplicitHybridStepper{D,T},
    z::Vector{T},
) where {D,T}
    w, g = st.work, st.g
    w.residual_evaluations = Base.checked_add(w.residual_evaluations, 1)
    # An incomplete attempted block has no finite norm; do not report a stale
    # accepted/base norm as if that invalid trial had completed.
    w.velocity_residual = T(Inf)
    w.magnetic_residual = T(Inf)
    closure = st.model.closure
    pressure = closure isa _ImplicitHybridIndependentPressure
    gyro = w.gyrotropic
    w.pressure_residual = pressure ? T(Inf) : zero(T)
    pressure && (w.exact_pressure_residual = zero(Rational{BigInt}))
    all(isfinite, z) || throw(_ImplicitHybridTrialError(:iterate_range))
    N = st.subcycles
    dtau = w.h / N
    # Pass 1 deposits every substep midpoint into one raw moment sum.
    _zero_ion_moments!(w.midpoint.n, w.midpoint.ui)
    _zero_species_moments!(w.friction)
    base = 0
    for s in eachindex(w.old_species)
        n = length(w.old_species[s].weight)
        for k = 1:N
            _implicit_hybrid_substep!(st, s, k, z, base, dtau)
            _implicit_hybrid_accumulate_moments!(st, w.midpoint, w.midpoint_species[s], s)
        end
        base += 3N * n
    end
    i = base
    for c = 1:3, I in eachindex(w.midpoint.B[c])
        i += 1
        w.midpoint.B[c][I] = _implicit_hybrid_mean(w.old.B[c][I], z[i])
    end
    for (midpoint, old) in zip(
        _implicit_hybrid_pressure_arrays(w.midpoint, closure),
        _implicit_hybrid_pressure_arrays(w.old, closure),
    )
        for I in eachindex(midpoint)
            i += 1
            (gyro === nothing ? z[i] >= zero(T) : z[i] > zero(T)) ||
                throw(_ImplicitHybridTrialError(:pressure_positivity))
            midpoint[I] = _implicit_hybrid_mean(old[I], z[i])
        end
    end
    if N != 1
        _implicit_hybrid_orbit_average!(w.midpoint, T(N))
        w.friction === nothing ||
            foreach(a -> a ./= T(N), (w.friction.density..., Iterators.flatten(w.friction.flux)...))
    end
    _implicit_hybrid_complete_moments!(st, w.midpoint; keep_momentum = true)
    _implicit_hybrid_ohm!(st, w.midpoint, w.ion_electric)
    ion_electric = w.ion_electric === nothing ? w.midpoint.E : w.ion_electric
    eta = T(st.model.η)
    if w.friction !== nothing
        common = w.moment_scratch
        foreach((a, J) -> a .= eta .* J, common, w.midpoint.J)
        _carry_friction!(w.friction, common, w.midpoint.J, w.midpoint.n, eta)
    end
    if gyro !== nothing
        _implicit_hybrid_gyrotropic_rates!(st, gyro)
    elseif pressure
        electron_velocity!(
            w.electron_velocity,
            w.midpoint.ui,
            w.midpoint.J,
            w.midpoint.n;
            nfloor = T(st.model.nfloor),
        )
        all(a -> all(isfinite, a), w.electron_velocity) ||
            throw(_ImplicitHybridTrialError(:electron_velocity_range))
        gamma = T(st.model.closure.γ)
        conduction = w.conduction
        # A rate that overflows is an invalid argument there, but here it ends only this trial.
        reason = conduction === nothing ? :pressure_rate_range : :conductive_pressure_rate
        try
            if conduction === nothing
                active, derivative_risk = _prepare_scalar_pressure_rhs!(
                    w.pressure_rate,
                    w.midpoint.pe,
                    w.electron_velocity,
                    w.midpoint.gradp,
                    w.divergence,
                    w.midpoint.J,
                    gamma,
                    eta,
                    g,
                )
                iszero(eta) ||
                    _add_ohmic_pressure_heating!(w.pressure_rate, w.midpoint.J, gamma, eta)
                _complete_scalar_pressure_if_needed!(
                    w.pressure_rate,
                    w.midpoint.pe,
                    w.electron_velocity,
                    w.midpoint.gradp,
                    w.divergence,
                    w.midpoint.J,
                    gamma,
                    eta,
                    active,
                    g;
                    derivative_risk,
                )
            else
                heat = _conduction_heat!(
                    conduction,
                    st.model.closure,
                    w.midpoint.pe,
                    w.midpoint.n,
                    w.midpoint.B,
                    g,
                )
                _complete_transport_pressure_rhs!(
                    w.pressure_rate,
                    w.midpoint.pe,
                    w.electron_velocity,
                    w.midpoint.J,
                    gamma,
                    eta,
                    zero(T),
                    g;
                    context = "implicit hybrid conductive pressure rate",
                    heat,
                    rate = conduction.rate,
                )
            end
        catch err
            err isa ArgumentError || rethrow()
            throw(_ImplicitHybridTrialError(reason, CapturedException(err, catch_backtrace())))
        end
        _add_friction_heating!(w.pressure_rate, w.midpoint.J, gamma, w.friction)
        all(isfinite, w.pressure_rate) || throw(_ImplicitHybridTrialError(:pressure_rate_range))
    end
    i = base
    vmax = zero(T)
    nearest = _boris_accuracy_mode()
    # Pass 2 gathers the orbit-averaged fields at each substep midpoint. With
    # N = 1, pass 1 already left the only substep in midpoint_species.
    base, slot = 0, 0
    for s in eachindex(w.old_species)
        mid, old = w.midpoint_species[s], w.old_species[s]
        n = length(old.weight)
        factor = _validated_boris_factor(old)
        push_electric = _implicit_hybrid_push_field!(w, ion_electric, s)
        for k = 1:N
            N == 1 || _implicit_hybrid_substep!(st, s, k, z, base, dtau)
            indices = (slot+1):(slot+n)
            Ep = ntuple(c -> view(w.Ep[c], indices), 3)
            Bp = ntuple(c -> view(w.Bp[c], indices), 3)
            gather_vector!(Ep, push_electric, mid, g, st.shape)
            gather_vector!(Bp, w.midpoint.B, mid, g, st.shape)
            all(a -> all(isfinite, a), (Ep..., Bp...)) ||
                throw(_ImplicitHybridTrialError(:gather_range))
            block = base + (k - 1) * 3n
            # The unknown uses component-major storage within each substep block.
            for p in eachindex(old.weight)
                if k == 1
                    vx, vy, vz = old.v[1][p], old.v[2][p], old.v[3][p]
                else
                    vx, vy, vz = z[block-3n+p], z[block-2n+p], z[block-n+p]
                end
                kicked = _kick_eval(
                    Val(true),
                    vx,
                    vy,
                    vz,
                    Ep[1][p],
                    Ep[2][p],
                    Ep[3][p],
                    Bp[1][p],
                    Bp[2][p],
                    Bp[3][p],
                    factor,
                    dtau,
                )
                all(isfinite, kicked) || throw(_ImplicitHybridTrialError(:boris_range))
                for c = 1:3
                    index = block + (c - 1) * n + p
                    value = _implicit_pic_quotient(z[index], kicked[c], w.velocity_scale, nearest)
                    isfinite(value) || throw(_ImplicitHybridTrialError(:residual_range))
                    out[index] = value
                    vmax = max(vmax, abs(value))
                end
            end
            slot += n
        end
        base += 3N * n
    end
    w.velocity_residual = vmax
    if iszero(eta)
        faraday_rhs!(w.rate, w.midpoint.E, g)
    else
        # The shared Ohmic helper reports a nonfinite or wholly underflowed
        # rate as ArgumentError; inside a Newton trial that is the same owned
        # Faraday range failure as the ideal path, so the solver can backtrack.
        ideal = ion_electric
        if w.friction !== nothing
            ideal = w.moment_scratch
            foreach((a, E, F) -> a .= E .+ F, ideal, ion_electric, w.friction.field)
        end
        try
            _complete_transport_faraday_rhs!(w.rate, ideal, w.midpoint.J, eta, zero(T), g)
        catch err
            err isa ArgumentError || rethrow()
            throw(_ImplicitHybridTrialError(:faraday_range))
        end
    end
    all(a -> all(isfinite, a), w.rate) || throw(_ImplicitHybridTrialError(:faraday_range))
    bmax = zero(T)
    for c = 1:3, I in eachindex(w.old.B[c])
        i += 1
        old, rate = w.old.B[c][I], w.rate[c][I]
        value = _implicit_pic_defect(z[i], old, w.h, rate, w.magnetic_scale, nearest)
        isfinite(value) || throw(_ImplicitHybridTrialError(:residual_range))
        out[i] = value
        bmax = max(bmax, abs(value))
    end
    w.magnetic_residual = bmax
    if gyro !== nothing
        i, perpendicular_exact = _implicit_hybrid_pressure_residual!(
            out,
            z,
            i,
            w.old.pe,
            w.pressure_rate,
            w.h,
            w.pressure_scale,
            nothing,
        )
        _, parallel_exact = _implicit_hybrid_pressure_residual!(
            out,
            z,
            i,
            w.old.cgl_dp,
            gyro.parallel_rate,
            w.h,
            w.pressure_scale,
            nothing,
        )
        gyro.exact_residuals = perpendicular_exact, parallel_exact
        exactmax = max(perpendicular_exact, parallel_exact)
        pmax = _from_exact(T, exactmax)
        w.pressure_residual = pmax
        w.exact_pressure_residual = exactmax
        return vmax, bmax, pmax
    elseif pressure
        profile = w.external_pressure_profile
        increment =
            iszero(w.external_heat_work) ? nothing :
            profile === nothing ? _PreparedRational(w.external_pressure_increment) : profile
        _, exactmax = _implicit_hybrid_pressure_residual!(
            out,
            z,
            i,
            w.old.pe,
            w.pressure_rate,
            w.h,
            w.pressure_scale,
            increment,
        )
        pmax = _from_exact(T, exactmax)
        w.pressure_residual = pmax
        w.exact_pressure_residual = exactmax
        return vmax, bmax, pmax
    end
    return vmax, bmax
end

struct _ImplicitHybridJacobian{S,T}
    state::S
    scale::Vector{T} # The unit of each unknown.
end
_ImplicitHybridJacobian(st) = _ImplicitHybridJacobian(st, similar(st.work.z))
Base.size(A::_ImplicitHybridJacobian) = (length(A.state.work.z), length(A.state.work.z))
Base.eltype(::_ImplicitHybridJacobian{<:ImplicitHybridStepper{D,T}}) where {D,T} = T

function LinearAlgebra.mul!(out::Vector{T}, A::_ImplicitHybridJacobian, p::Vector{T}) where {T}
    return _implicit_pic_jv!(out, A, p)
end

function _implicit_hybrid_linear_tick!(st)
    # GMRES calls this after every iteration, including the final one.
    st.work.linear_iterations = Base.checked_add(st.work.linear_iterations, 1)
    return nothing
end

function _implicit_hybrid_set_metrics!(st, metrics::Tuple{T,T}) where {T}
    st.work.velocity_residual, st.work.magnetic_residual = metrics
    return max(metrics[1], metrics[2])
end

function _implicit_hybrid_set_metrics!(st, metrics::Tuple{T,T,T}) where {T}
    st.work.velocity_residual, st.work.magnetic_residual = metrics[1], metrics[2]
    st.work.pressure_residual = metrics[3]
    return max(metrics[1], metrics[2], metrics[3])
end

# This and the inverse with advection act on vectors of the magnetic rows alone.
struct _ImplicitHybridHallInverse{S,W}
    state::S
    work::W
end

function _implicit_hybrid_preconditioner_axes(st)
    return map(st.g.ik) do axis
        n = length(axis)
        iszero(first(axis)) &&
            all(k -> iszero(real(k)) && isfinite(imag(k)), axis) &&
            all(i -> axis[i] == -axis[n-i+2], 2:n) ||
            throw(_implicit_hybrid_failure(st, :hall_preconditioner_symbol))
        return imag.(axis)
    end
end

# The formulas of the inverses run on certified double-double values, and on rationals where a
# rounding stays open.

# The part of `x` that remains when a quantity of the magnitude `width` is scaled down to `cap`.
@inline _implicit_hybrid_limited(x::Rational{BigInt}, width, cap) =
    width > cap ? x * cap / width : x
@inline function _implicit_hybrid_limited(x::_BoundedDouble, width, cap)
    _bounded_nonpositive(width - cap) && return x
    return _bounded_nonpositive(cap - width) ? x * cap / width : _BOUNDED_UNDECIDED
end

# The vector t = (guide·k)k of the wave k, limited to `cap` in its largest component.
@inline function _implicit_hybrid_hall_vector(number::N, k, guide, cap) where {N}
    along = _formula_dot(number, guide, k)
    width = abs(along) * number(maximum(abs, k))
    return map(x -> _implicit_hybrid_limited(along * number(x), width, number(cap)), k)
end

# The inverse of I - [t×] for one wave, row by row.
function _implicit_hybrid_hall_mode(number::N, k, guide, cap) where {N}
    t = _implicit_hybrid_hall_vector(number, k, guide, cap)
    tx, ty, tz = t
    unit = number(1.0)
    xy, xz, yz = tx * ty, tx * tz, ty * tz
    numerators = (
        unit + tx * tx,
        xy - tz,
        xz + ty,
        xy + tz,
        unit + ty * ty,
        yz - tx,
        xz - ty,
        yz + tx,
        unit + tz * tz,
    )
    denominator = unit + _formula_dot(number, t, t)
    return map(c -> c / denominator, numerators)
end

# Whether t vanishes because no component of the wave k lies along the field.
_implicit_hybrid_crosses(guide, k) = all(map((B, x) -> iszero(B.exact) || iszero(x), guide, k))

function _implicit_hybrid_hall_inverse(
    st::ImplicitHybridStepper{D,T},
    hall::_ImplicitHybridHallWorkspace{D,T},
) where {D,T}
    w, g = st.work, st.g
    factor = _exact_rational(w.h) / (2 * _exact_float_sum(w.old.n))
    guide = map(B -> _PreparedRational(factor * _exact_float_sum(B)), w.old.B)
    all(B -> iszero(B.exact), guide) && return I
    axes_k = _implicit_hybrid_preconditioner_axes(st)
    cap, nearest = inv(sqrt(eps(T))), _boris_accuracy_mode()
    o, z = one(T), zero(T)
    identity = (o, z, z, z, o, z, z, z, o)
    active = false
    order = LinearIndices(hall.inverse)
    for mode in CartesianIndices(hall.inverse)
        partner = CartesianIndex(ntuple(d -> mode[d] == 1 ? 1 : g.n[d] - mode[d] + 2, Val(D)))
        order[partner] < order[mode] && continue
        k = ntuple(c -> c <= D ? axes_k[c][mode[c]] : z, Val(3))
        coefficients = if _implicit_hybrid_crosses(guide, k)
            identity
        else
            _round_each_once(T, nearest) do number
                _implicit_hybrid_hall_mode(number, k, guide, cap)
            end
        end
        # The validated opposite wavevectors preserve t = (guide⋅k)k exactly.
        hall.inverse[mode] = hall.inverse[partner] = coefficients
        active |= coefficients != identity
    end
    active || return I
    return _ImplicitHybridHallInverse(st, hall)
end

# Odd derivatives annihilate fields that depend only on the parity of indices
# on even-length axes. The exact identity path avoids an FFT even for signed
# zeros, nonzero uniform fields and combinations of represented Nyquist modes.
function _implicit_hybrid_hall_odd_null(field, n::NTuple{D,Int}) where {D}
    for index in CartesianIndices(field)
        sample = ntuple(d -> iseven(n[d]) && iseven(index[d]) ? 2 : 1, Val(D))
        field[index] == field[sample...] || return false
    end
    return true
end

function LinearAlgebra.mul!(
    out::Vector{T},
    N::_ImplicitHybridHallInverse{<:ImplicitHybridStepper{D,T}},
    src::Vector{T},
) where {D,T}
    st, hall = N.state, N.work
    g = st.g
    cells = length(hall.inverse)
    length(out) == length(src) == 3cells ||
        throw(DimensionMismatch("implicit hybrid Hall inverse vector dimensions differ"))
    component(c) = ((c-1)*cells+1):(c*cells)
    input = ntuple(c -> reshape(view(src, component(c)), g.n), Val(3))
    magnitude = maximum(a -> maximum(abs, a), input)
    isfinite(magnitude) || throw(_implicit_hybrid_failure(st, :hall_preconditioner_input))
    copyto!(out, src)
    all(a -> _implicit_hybrid_hall_odd_null(a, g.n), input) && return out

    scale = _implicit_hybrid_preconditioner_scale(st, input, magnitude, one(T))
    hats = hall.spectra
    _implicit_hybrid_preconditioner_load!(st, hats, input, scale)
    _implicit_hybrid_preconditioner_mix!(hats, hall.inverse)
    target = ntuple(c -> reshape(view(out, component(c)), g.n), Val(3))
    _implicit_hybrid_preconditioner_store!(st, target, hats, scale)
    return out
end

include("implicit_hybrid_preconditioner.jl")

function _implicit_hybrid_solve!(st::ImplicitHybridStepper{D,T}) where {D,T}
    return _implicit_pic_solve!(st, T)
end

function _implicit_hybrid_stage!(st::ImplicitHybridStepper{D,T}, species, h::T) where {D,T}
    _implicit_hybrid_reserve!(st, species)
    w = st.work
    _copy_hybrid_fields!(w.old, st.fields)
    w.h = h
    w.external_pressure_increment = zero(Rational{BigInt})
    w.external_heat_work = zero(Rational{BigInt})
    w.velocity_scale = one(T)
    w.magnetic_scale = one(T)
    w.pressure_scale = one(T)
    w.initial_residual = zero(T)
    w.tolerance = zero(T)
    w.velocity_residual = zero(T)
    w.magnetic_residual = zero(T)
    w.pressure_residual = zero(T)
    st.model.closure isa _ImplicitHybridIndependentPressure &&
        (w.exact_pressure_residual = zero(Rational{BigInt}))
    w.newton_iterations = 0
    w.linear_iterations = 0
    w.residual_evaluations = 0
    w.backtracks = 0
    # Every substep block starts from the old velocity; Sv uses v0 only.
    i = 0
    for ps in w.old_species, _ = 1:st.subcycles, c = 1:3, p in eachindex(ps.weight)
        i += 1
        value = ps.v[c][p]
        w.z[i] = value
        w.velocity_scale = max(w.velocity_scale, abs(value))
    end
    for c = 1:3, I in eachindex(w.old.B[c])
        i += 1
        value = w.old.B[c][I]
        w.z[i] = value
        w.magnetic_scale = max(w.magnetic_scale, abs(value))
    end
    for p in _implicit_hybrid_pressure_arrays(w.old, st.model.closure)
        for value in p
            i += 1
            w.z[i] = value
            w.pressure_scale = max(w.pressure_scale, abs(value))
        end
    end
    return nothing
end

function _implicit_hybrid_endpoint!(st::ImplicitHybridStepper{D,T}) where {D,T}
    w = st.work
    w.friction_work = _implicit_hybrid_friction_work(st)
    N = st.subcycles
    dtau = w.h / N
    base = 0
    for s in eachindex(w.old_species)
        endpoint, old = w.endpoint_species[s], w.old_species[s]
        n = length(old.weight)
        block = base + (N - 1) * 3n
        for c = 1:3, p in eachindex(old.weight)
            endpoint.v[c][p] = w.z[block+(c-1)*n+p]
        end
        # Recompute the accepted chain; it leaves the wrapped x_N in endpoint.x.
        for k = 1:N
            _implicit_hybrid_substep!(st, s, k, w.z, base, dtau)
        end
        base += 3N * n
    end
    i = base
    for c = 1:3, I in eachindex(w.endpoint.B[c])
        i += 1
        w.endpoint.B[c][I] = w.z[i]
    end
    if st.model.closure isa _ImplicitHybridIndependentPressure
        w.exact_pressure_residual <= _exact_rational(w.tolerance) ||
            throw(_ImplicitHybridTrialError(:exact_pressure_residual))
        for p in _implicit_hybrid_pressure_arrays(w.endpoint, st.model.closure)
            for I in eachindex(p)
                i += 1
                value = w.z[i]
                (w.gyrotropic === nothing ? value >= zero(T) : value > zero(T)) ||
                    throw(_ImplicitHybridTrialError(:pressure_positivity))
                p[I] = value
            end
        end
    end
    if w.conduction !== nothing
        try
            _validate_flux_pressure(w.endpoint.pe, st.model.closure)
        catch err
            err isa ArgumentError || rethrow()
            throw(
                _ImplicitHybridTrialError(
                    :pressure_positivity,
                    CapturedException(err, catch_backtrace()),
                ),
            )
        end
        try
            _validate_field_aligned_direction(st.model.closure, w.endpoint.B, T)
        catch err
            err isa ArgumentError || rethrow()
            throw(
                _ImplicitHybridTrialError(
                    :conductive_direction,
                    CapturedException(err, catch_backtrace()),
                ),
            )
        end
    end
    _implicit_hybrid_moments!(st, w.endpoint, w.endpoint_species)
    _implicit_hybrid_ohm!(st, w.endpoint)
    return nothing
end

function _implicit_hybrid_pressure_work(
    st::ImplicitHybridStepper{D,T},
    delta_electron,
    rate_work,
    pressure_work,
    joule_work,
    heat_work,
) where {D,T}
    w, Q = st.work, _exact_rational
    volume, h = prod(Q.(st.g.dx)), Q(w.h)
    ion_electric = w.ion_electric === nothing ? w.midpoint.E : w.ion_electric
    delta_kinetic =
        _kinetic_energy_rational(w.endpoint_species) - _kinetic_energy_rational(w.old_species)
    delta_magnetic =
        volume * (_field_square_sum_exact(w.endpoint.B) - _field_square_sum_exact(w.old.B)) / 2
    # Each substep works with its exact mean velocity and its gathered force.
    N = st.subcycles
    tau = Q(w.h / N)
    particle_work = zero(Rational{BigInt})
    base, slot = 0, 0
    for old in w.old_species
        n = length(old.weight)
        work = _ExactTripleSum()
        for k = 1:N
            block = base + (k - 1) * 3n
            for p in eachindex(old.weight), c = 1:3
                previous = k == 1 ? old.v[c][p] : w.z[block-3n+(c-1)*n+p]
                force = w.Ep[c][slot+p]
                _add_product!(work, old.weight[p], previous, force)
                _add_product!(work, old.weight[p], w.z[block+(c-1)*n+p], force)
            end
            slot += n
        end
        particle_work += tau * Q(old.q) * _exact_rational(work) / 2
        base += 3N * n
    end
    magnetic, heat, pushed = w.friction_work
    ion_work =
        w.friction === nothing ? h * volume * _exact_array_dot(w.moment, ion_electric) : pushed
    current_work = h * volume * _exact_array_dot(w.midpoint.J, ion_electric)
    residual_energy = delta_electron - rate_work - heat_work
    # Faraday uses the complete field before Ohmic field publication rounding.
    current_work += joule_work - heat + magnetic
    defects = (
        delta_kinetic - particle_work,
        particle_work - ion_work,
        delta_magnetic + current_work,
        ion_work - current_work - pressure_work + joule_work,
        residual_energy,
        rate_work + pressure_work - joule_work,
    )
    return (
        delta_kinetic,
        delta_magnetic,
        delta_electron,
        particle_work,
        ion_work,
        current_work,
        pressure_work,
        rate_work,
        residual_energy,
        defects,
        delta_kinetic + delta_magnetic + delta_electron,
    )
end

function _implicit_hybrid_pressure_report(
    st::ImplicitHybridStepper{D,T},
    pressure_work,
    joule_work,
    heat_work,
) where {D,T}
    w, g, Q = st.work, st.g, _exact_rational
    gamma = T(st.model.closure.γ)
    delta_electron =
        _stored_pressure_energy_rational(w.endpoint.pe, gamma, g.dx) -
        _stored_pressure_energy_rational(w.old.pe, gamma, g.dx)
    rate_work = Q(w.h) * prod(Q, g.dx) * sum(Q, w.pressure_rate) / (Q(gamma) - 1)
    terms = _implicit_hybrid_pressure_work(
        st,
        delta_electron,
        rate_work,
        pressure_work,
        joule_work,
        heat_work,
    )
    return _ImplicitHybridPressureReport(
        w.pressure_residual,
        w.exact_pressure_residual,
        w.pressure_scale,
        gamma,
        terms...,
    )
end

function _implicit_hybrid_report(st::ImplicitHybridStepper{D,T}, time::T, step::Int) where {D,T}
    w, g, closure = st.work, st.g, st.model.closure
    pressure = closure isa _ImplicitHybridPressureClosure
    gyro = closure isa EvolvingCGLElectrons
    exact_before, exact_after = if gyro
        _gyrotropic_energy(w.old.pe, w.old.cgl_dp, g),
        _gyrotropic_energy(w.endpoint.pe, w.endpoint.cgl_dp, g)
    else
        nothing, nothing
    end
    before =
        gyro ? _from_exact(T, exact_before) :
        pressure ? electron_internal_energy(w.old.n, closure, g; pe = w.old.pe) :
        electron_internal_energy(w.old.n, closure, g)
    after =
        gyro ? _from_exact(T, exact_after) :
        pressure ? electron_internal_energy(w.endpoint.n, closure, g; pe = w.endpoint.pe) :
        electron_internal_energy(w.endpoint.n, closure, g)
    !isnan(before) && !isnan(after) || throw(_ImplicitHybridTrialError(:free_energy_nan))
    if !gyro
        electron_velocity!(
            w.electron_velocity,
            w.midpoint.ui,
            w.midpoint.J,
            w.midpoint.n;
            nfloor = T(st.model.nfloor),
        )
    end
    all(a -> all(isfinite, a), w.electron_velocity) ||
        throw(_ImplicitHybridTrialError(:electron_velocity_range))
    # Use the actual canonical standalone divergence, not a reconstructed flux
    # or a new fused derivative with different range/rounding behavior.
    divergence!(w.divergence, w.moment, g)
    all(isfinite, w.divergence) || throw(_ImplicitHybridTrialError(:continuity_range))
    Q = _exact_rational
    volume = prod(Q.(g.dx))
    pressure_work_exact = zero(Q(w.h))
    continuity_exact = zero(Q(w.h))
    force = gyro ? w.midpoint.pforce : w.midpoint.gradp
    for I in eachindex(w.old.n)
        for d in eachindex(force)
            pressure_work_exact -= Q(w.h) * volume * Q(w.electron_velocity[d][I]) * Q(force[d][I])
        end
        value = Q(w.endpoint.n[I]) - Q(w.old.n[I]) + Q(w.h) * Q(w.divergence[I])
        continuity_exact = max(continuity_exact, abs(value))
    end
    pressure_work = _from_exact(T, pressure_work_exact)
    continuity_defect = _from_exact(T, continuity_exact)
    finite_energy = isfinite(before) && isfinite(after)
    transport = st.model.closure isa _ImplicitHybridTransportClosure
    joule_work =
        w.ion_electric === nothing ? zero(Rational{BigInt}) :
        Q(w.h) * volume * Q(T(st.model.η)) * _field_square_sum_exact(w.midpoint.J) +
        w.friction_work[2]
    heat_work = w.external_heat_work
    defect =
        finite_energy ?
        _from_exact(T, Q(after) - Q(before) + pressure_work_exact - joule_work - heat_work) :
        nothing
    report = ImplicitHybridSolveReport{T}(
        step,
        time,
        w.h,
        w.initial_residual,
        w.tolerance,
        w.velocity_residual,
        w.magnetic_residual,
        w.velocity_scale,
        w.magnetic_scale,
        w.newton_iterations,
        w.linear_iterations,
        w.residual_evaluations,
        w.backtracks,
        before,
        after,
        pressure_work,
        continuity_defect,
        defect,
        finite_energy ? :represented_reservoir : :unresolved_free_energy_range,
    )
    if gyro
        report = (
            solver = report,
            gyrotropic_pressure = _implicit_hybrid_gyrotropic_report(
                st,
                pressure_work_exact,
                exact_before,
                exact_after,
            ),
        )
    elseif pressure
        report = (
            solver = report,
            pressure = _implicit_hybrid_pressure_report(
                st,
                pressure_work_exact,
                joule_work,
                heat_work,
            ),
        )
        if st.external_heat !== nothing
            report = merge(report, (; joule_work, external_heat_work = heat_work))
        elseif transport
            report = merge(report, (; joule_work))
        end
    end
    _implicit_hybrid_validate_report(report, T, time, step, w.h)
    return report
end

function _implicit_hybrid_replacements(species::Vector{_ElectrostaticHostParticle{D,T}}) where {D,T}
    prepared = _ElectrostaticHostParticle{D,T}[
        _prepare_particle_replacement(ps, eachindex(ps.weight)) for ps in species
    ]
    counts = Int[length(ps.weight) for ps in prepared]
    return prepared, counts
end

function _implicit_hybrid_commit!(
    st::ImplicitHybridStepper{D,T},
    prepared,
    counts,
    fields,
    initialized::Bool,
    time::T,
    step::Int,
    last_dt::T,
    report::_ImplicitHybridReport{T},
    heat_phase::Union{Nothing,_ImplicitHybridHeatPhase{T}},
) where {D,T}
    # Every leaf/type/count and field shape has already passed preparation.
    # Preserve public ParticleSet identities and field-array identities.
    for s in eachindex(st.owners)
        destination, source = st.owners[s], prepared[s]
        _publish_particle_replacement!(destination, source)
        destination.q = source.q
        destination.m = source.m
    end
    _copy_hybrid_fields!(st.fields, fields)
    copyto!(st._population_counts, counts)
    st.initialized[] = initialized
    st.time[] = time
    st.step[] = step
    st.last_dt[] = last_dt
    st.last_report = report
    st.heat_phase = heat_phase
    return st
end

"""
    init!(st::ImplicitHybridStepper, species)

Initialize integer-time fields from the bound full-time particle state and the
seeded `st.fields.B`. Positions are wrapped on private copies. Strict density,
canonical Ohm completion and all replacements finish before publication. This
starts a new zero-clock history without a leapfrog half kick.
"""
function init!(st::ImplicitHybridStepper{D,T}, species::AbstractVector) where {D,T}
    _acquire_implicit_hybrid!(st)
    try
        _implicit_hybrid_binding(st, species)
        all(a -> all(isfinite, a), st.fields.B) ||
            throw(ArgumentError("implicit hybrid initial magnetic field must be finite"))
        st.model.closure isa _ImplicitHybridPressureClosure &&
            _validate_evolving_pressure(st.fields.pe, st.g)
        _validate_flux_pressure(st.fields.pe, st.model.closure)
        _validate_field_aligned_direction(st.model.closure, st.fields.B, T)
        _implicit_hybrid_validate_gyrotropic(st, st.fields)
        _implicit_hybrid_stage!(st, species, zero(T))
        w = st.work
        for ps in w.endpoint_species, d = 1:D, p in eachindex(ps.weight)
            ps.x[d][p] = _periodic_coordinate(ps.x[d][p], zero(T), st.g.L[d], st.g.L[d])
        end
        foreach(copyto!, w.endpoint.B, st.fields.B)
        foreach(
            copyto!,
            _implicit_hybrid_pressure_arrays(w.endpoint, st.model.closure),
            _implicit_hybrid_pressure_arrays(st.fields, st.model.closure),
        )
        try
            _implicit_hybrid_moments!(st, w.endpoint, w.endpoint_species)
            _implicit_hybrid_ohm!(st, w.endpoint)
        catch err
            err isa _ImplicitHybridTrialError || rethrow()
            throw(
                _implicit_hybrid_failure(
                    st,
                    :initialization_domain,
                    CapturedException(err, catch_backtrace()),
                ),
            )
        end
        prepared, counts = _implicit_hybrid_replacements(w.endpoint_species)
        return _implicit_hybrid_commit!(
            st,
            prepared,
            counts,
            w.endpoint,
            true,
            zero(T),
            0,
            zero(T),
            nothing,
            _implicit_hybrid_initial_heat(st.external_heat, T),
        )
    finally
        st.busy = false
    end
end

"""
    step!(st::ImplicitHybridStepper, species, dt)

Solve one synchronous joint velocity/B and, when active, electron-pressure interval.
A zero stored timestep is a
validated no-op only for an originally zero input. Nonzero inputs must survive
conversion. Positive timesteps require resolved half steps, a substep
`dt/subcycles >= 2*floatmin(T)` and strict clock progress.
Newton/GMRES/probe/backtracking budgets are fixed; failure never retries
with a different timestep and leaves the public state and prior report intact.
"""
function step!(st::ImplicitHybridStepper{D,T}, species::AbstractVector, dt::Real) where {D,T}
    _acquire_implicit_hybrid!(st)
    try
        _implicit_hybrid_binding(st, species)
        _implicit_hybrid_boundary(st)
        h = _validated_step_dt(T, dt, 1; min_NB = 1, name = "implicit hybrid step!")
        iszero(h) &&
            !iszero(dt) &&
            throw(
                ArgumentError(
                    "implicit hybrid nonzero dt must survive conversion to grid precision",
                ),
            )
        iszero(h) && return st
        time, count = _validated_step_clock(st.time[], st.step[], h)
        _implicit_hybrid_substep_duration(st, h)
        _implicit_hybrid_stage!(st, species, h)
        heat_phase = _implicit_hybrid_stage_heat!(st, h)
        _implicit_hybrid_solve!(st)
        report = try
            _implicit_hybrid_endpoint!(st)
            _implicit_hybrid_report(st, time, count)
        catch err
            err isa _ImplicitHybridTrialError || rethrow()
            throw(
                _implicit_hybrid_failure(
                    st,
                    :endpoint_domain,
                    CapturedException(err, catch_backtrace()),
                ),
            )
        end
        _implicit_hybrid_validate_heat_phase(st, heat_phase, time, count, h, report)
        prepared, counts = _implicit_hybrid_replacements(st.work.endpoint_species)
        return _implicit_hybrid_commit!(
            st,
            prepared,
            counts,
            st.work.endpoint,
            true,
            time,
            count,
            h,
            report,
            heat_phase,
        )
    finally
        st.busy = false
    end
end

function _implicit_hybrid_log_norm(components)
    scale = maximum(components)
    return iszero(scale) ? -Inf : log(scale) + log(sum(c -> abs2(c / scale), components)) / 2
end

function _implicit_hybrid_log_sum(a, b)
    lo, hi = minmax(a, b)
    return isinf(hi) ? hi : hi + log1p(exp(lo - hi))
end

function _implicit_hybrid_resolution_log_rate(st::ImplicitHybridStepper{D,T}) where {D,T}
    g, f, closure = st.g, st.fields, st.model.closure
    k = ntuple(d -> Float64(maximum(abs, g.ik[d])), Val(D))
    all(isfinite, k) || throw(ArgumentError("implicit hybrid Fourier symbols must be finite"))
    log_k = _implicit_hybrid_log_norm(k)
    log_B = _implicit_hybrid_log_norm(map(a -> Float64(maximum(abs, a)), f.B))
    log_n = log(Float64(minimum(f.n)))
    log_qm, log_crossing = -Inf, -Inf
    for ps in st.owners
        isempty(ps.weight) && continue
        log_qm = max(log_qm, log(Float64(ps.q)) - log(Float64(ps.m)))
        for d = 1:D
            log_v = log(Float64(maximum(abs, ps.v[d])))
            log_crossing = max(log_crossing, log_v - log(Float64(g.dx[d])))
        end
    end

    log_transport = -Inf
    for d = 1:D
        log_ui = log(Float64(maximum(abs, f.ui[d])))
        log_J_over_n = log(Float64(maximum(abs, f.J[d]))) - log_n
        log_ue = _implicit_hybrid_log_sum(log_ui, log_J_over_n)
        log_transport = _implicit_hybrid_log_sum(log_transport, log(k[d]) + log_ue)
    end

    log_dp_dn = if closure isa _ImplicitHybridPressureClosure
        log(Float64(T(closure.γ))) + log(Float64(maximum(f.pe))) - log_n
    elseif closure isa EvolvingCGLElectrons
        log(3.0) + log(Float64(max(maximum(f.pe), maximum(f.cgl_dp)))) - log_n
    else
        log(Float64(closure.Te))
    end
    # Combine the uniform parallel Hall branch and a frozen fast-wave estimate
    # in log space. Large products/quotients need not fit if their duration does.
    log_half_hall = 2log_k + log_B - log_n - log(2.0)
    log_fast = log_k + (log_qm + _implicit_hybrid_log_sum(2log_B - log_n, log_dp_dn)) / 2
    log_wave = _implicit_hybrid_log_sum(
        log_half_hall,
        _implicit_hybrid_log_sum(2log_half_hall, 2log_fast) / 2,
    )
    log_ohmic = log(Float64(T(st.model.η))) + 2log_k
    log_friction = log(Float64(_friction_rate(st.work.friction, f.n, st.model.η)))
    κ = st.work.conductivity
    log_conduction = if iszero(κ)
        -Inf
    else
        full_k = map(axis -> Float64(maximum(abs, axis)), g.kfull)
        all(isfinite, full_k) ||
            throw(ArgumentError("implicit hybrid full Fourier symbols must be finite"))
        log_κ = log(Float64(κ))
        reference = _spitzer_reference(closure)
        if reference !== nothing
            log_theta = log(Float64(maximum(f.pe))) - log_n
            log_reference = log(Float64(reference))
            log_κ += 2.5 * (log_theta - log_reference)
        end
        log(Float64(_pressure_heat_gamma(T(closure.γ)))) +
        log_κ +
        2 * _implicit_hybrid_log_norm(full_k) - log_n
    end
    # Particle travel and gyration are resolved per substep of duration h/N.
    log_N = log(Float64(st.subcycles))
    return max(
        log_crossing - log_N,
        log_qm + log_B - log_N,
        log_transport,
        log_wave,
        log_ohmic,
        log_friction,
        log_conduction,
    )
end

"""
    recommended_dt(st::ImplicitHybridStepper; safety=0.25, max_dt=floatmax(T))

Estimate a timestep from the initialized integer-time state using a shared
cell-crossing fraction and phase budget `safety ∈ (0, 1]`. The estimate uses
particle motion and gyromotion, electron transport and frozen Hall/fast-wave
scales on the grid's odd Fourier symbols. Conducting electrons also use the
thermal diffusion scale on the full Fourier symbols. With `subcycles=N`, the particle
travel and gyration rates apply to the substep `dt/N`. `max_dt` is a positive
finite cap at grid precision and sets the interval when all estimated rates
vanish. Returns zero if the capped estimate cannot resolve a half substep or
advance the clock and step count. This is accuracy advice. Nonlinear
convergence, pressure positivity and accuracy of a particular step still
require independent checks.
"""
function recommended_dt(
    st::ImplicitHybridStepper{D,T};
    safety::Real = 0.25,
    max_dt::Real = floatmax(T),
) where {D,T}
    _acquire_implicit_hybrid!(st)
    try
        _implicit_hybrid_binding(st, st.owners)
        _implicit_hybrid_boundary(st)
        budget = _require_finite_positive_real("implicit hybrid safety", safety, Float64)
        safety <= 1 || throw(ArgumentError("implicit hybrid safety must be in (0, 1]"))
        cap = _require_finite_positive_real("implicit hybrid max_dt", max_dt, T)
        time = st.time[]
        limit = min(cap, floatmax(T) - time)
        rate = _implicit_hybrid_resolution_log_rate(st)
        h = T(min(Float64(limit), exp(log(budget) - rate)))
        # The floating subtraction can round headroom up. One predecessor then
        # falls below the exact headroom if the sum would overflow.
        isfinite(time + h) || (h = prevfloat(h))
        return h / st.subcycles >= 2 * floatmin(T) && time + h > time && st.step[] < typemax(Int) ?
               h : zero(T)
    finally
        st.busy = false
    end
end

"""
    implicit_hybrid_diagnostics(st, species=st.owners)

Return synchronous integer-time energy/momentum reservoirs, clock and the last
accepted solve report. The report's represented work and continuity defects are
diagnostics of the completed interval, not an exact energy-conservation theorem.
"""
function implicit_hybrid_diagnostics(st::ImplicitHybridStepper, species = st.owners)
    _acquire_implicit_hybrid!(st)
    try
        _implicit_hybrid_binding(st, species)
        _implicit_hybrid_boundary(st)
        result = (
            time = st.time[],
            step = st.step[],
            last_dt = st.last_dt[],
            phase = :synchronous_integer,
            velocity_time_offset = zero(st.time[]),
            energy = if st.model.closure isa EvolvingCGLElectrons
                _implicit_hybrid_gyrotropic_energy(st, species)
            elseif st.model.closure isa _ImplicitHybridPressureClosure
                energy_budget(
                    species,
                    st.fields.B,
                    st.fields.n,
                    st.model.closure,
                    st.g;
                    pe = st.fields.pe,
                )
            else
                energy_budget(species, st.fields.B, st.fields.n, st.model.closure, st.g)
            end,
            momentum = momentum_budget(species, st.fields.B, st.g),
            last_solve = st.last_report,
        )
        source = st.external_heat
        return source === nothing ? result :
               merge(result, (external_heat = _implicit_hybrid_heat_diagnostics(st, source),))
    finally
        st.busy = false
    end
end
