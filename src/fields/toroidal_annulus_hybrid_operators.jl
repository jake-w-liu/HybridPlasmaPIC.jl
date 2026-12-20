include("toroidal_annulus_pressure_bath.jl")

struct ToroidalAnnulusStageReport{T}
    dt::T
    divergence::_CompositeQ
    divergence_tolerance::_CompositeQ
    nu::NTuple{2,_CompositeQ}
    kinetic_power::_CompositeQ
    particle_work::_CompositeQ
    grid_work::_CompositeQ
    current_work::_CompositeQ
    magnetic_power::_CompositeQ
    thermal_power::_CompositeQ
    pressure_work::_CompositeQ
    poynting::NTuple{2,_CompositeQ}
    enthalpy::NTuple{2,_CompositeQ}
    electric_controller::NTuple{2,_CompositeQ}
    thermal_controller::NTuple{2,_CompositeQ}
    lorentz_defect::_CompositeQ
    shape_defect::_CompositeQ
    ohm_defect::_CompositeQ
    magnetic_defect::_CompositeQ
    thermal_defect::_CompositeQ
    balance_defect::_CompositeQ
    logical_curl_defect::_CompositeQ
    pressure_assembly_defect::_CompositeQ
end

Base.isequal(a::ToroidalAnnulusStageReport, b::ToroidalAnnulusStageReport) =
    typeof(a) === typeof(b) &&
    all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
Base.hash(report::ToroidalAnnulusStageReport, seed::UInt) =
    hash((typeof(report), ntuple(i -> getfield(report, i), fieldcount(typeof(report)))), seed)

_tah_dot(a, b) = sum((x * y for (x, y) in zip(a, b)); init = zero(_CompositeQ))
_tah_row(a, I) = ntuple(c -> _exact_rational(a[c][I]), 3)
function _tah_cross(a, b)
    return ntuple(
        c -> a[mod1(c + 1, 3)] * b[mod1(c + 2, 3)] - a[mod1(c + 2, 3)] * b[mod1(c + 1, 3)],
        3,
    )
end

function _tah_fields(::Type{T}, n) where {T}
    scalar() = zeros(T, n)
    vector() = ntuple(_ -> scalar(), 3)
    return (
        n = scalar(),
        Ji = vector(),
        ui = vector(),
        B = vector(),
        Eohm = vector(),
        E = vector(),
        Ecov = vector(),
        J = vector(),
        pe = scalar(),
        gradp = vector(),
        ninv = scalar(),
        ue = vector(),
    )
end
_tah_field_arrays(f) = (
    f.n,
    f.Ji...,
    f.ui...,
    f.B...,
    f.Eohm...,
    f.E...,
    f.Ecov...,
    f.J...,
    f.pe,
    f.gradp...,
    f.ninv,
    f.ue...,
)

function _tah_divergence(st, beta, rings = _tah_ring_geometry(st.mesh))
    op, work = st.mesh.op, st.work
    mixed_divergence!(work.divbeta, beta, op)
    Q = _exact_rational
    bounds = (
        2 / Q(op.dx[1]),
        sum(abs ∘ Q, op.transverse[1].ky; init = zero(_CompositeQ)),
        sum(abs ∘ Q, op.transverse[2].ky; init = zero(_CompositeQ)),
    )
    magnitude = ntuple(c -> maximum(x -> abs(Q(x)), beta[c]), 3)
    bound = _tah_dot(bounds, magnitude)
    residual = scale = zero(_CompositeQ)
    for I in CartesianIndices(work.divbeta)
        J = rings[I[1], I[2]].J
        residual = max(residual, abs(Q(work.divbeta[I])) / J)
        scale = max(scale, bound / J)
    end
    tolerance = Q(st.div_atol) + Q(st.div_rtol) * scale
    residual <= tolerance ||
        throw(ArgumentError("annular magnetic flux failed its fresh physical-divergence gate"))
    return residual, tolerance
end

@inline _tah_incoming_pressure(reservoir::Real, I) = reservoir
@inline _tah_incoming_pressure(reservoir::Matrix, I) = reservoir[I[2], I[3]]

function _tah_pressure_source(
    st,
    pressure,
    I;
    flux = st.work.U[1][I],
    targets = _tah_pressure_targets(st, _tah_bath_energy(st.pressure_bath)),
)
    mesh = st.mesh
    side = I[1] == 1 ? 1 : I[1] == mesh.n[1] ? 2 : 0
    side == 0 && return zero(_CompositeQ), zero(_CompositeQ), 0
    normal = side == 1 ? -1 : 1
    incoming = max(-normal * _exact_rational(flux), zero(_CompositeQ))
    iszero(incoming) && return incoming, incoming, side
    _, J = _tah_metric(mesh, I)
    nu = incoming / (J * _exact_rational(mesh.op.sbp.H[I[1]]))
    reservoir = _tah_incoming_pressure(targets[side], I)
    source = -nu * (_exact_rational(pressure) - _exact_rational(reservoir))
    return source, nu, side
end

function _tah_volume_flux(mesh::ToroidalAnnulusGrid{T}, I, electron) where {T}
    h, J = _tah_metric(mesh, I)
    dual = _tah_reciprocal(mesh, _tah_basis(mesh, I), h)
    return _tah_volume_flux(T, dual, J, electron)
end

function _tah_volume_flux(::Type{T}, dual, J, electron) where {T}
    return ntuple(
        c -> _tah_round(
            T,
            J * _tah_dot(dual[c], electron),
            "annular electron volume flux";
            preserve_nonzero = true,
        ),
        3,
    )
end

# `geometry`, when given, holds the exact ring geometry and node frames of this mesh.
function _tah_contact_observation(
    st,
    f,
    targets = _tah_pressure_targets(st, _tah_bath_energy(st.pressure_bath));
    geometry = nothing,
)
    mesh, Q = st.mesh, _exact_rational
    gamma = Q(st.closure.γ)
    nu, thermal, electric, poynting, enthalpy =
        ntuple(_ -> [zero(_CompositeQ), zero(_CompositeQ)], 5)
    for (face, side) in enumerate((1, mesh.n[1])), index in CartesianIndices(Base.tail(mesh.n))
        I = CartesianIndex((side, Tuple(index)...))
        area = _tah_area_vector(mesh, I)
        E, Ji, j, ue = _tah_row(f.E, I), _tah_row(f.Ji, I), _tah_row(f.J, I), _tah_row(f.ue, I)
        volume, flux = if geometry === nothing
            _tah_volume(mesh, I), _tah_volume_flux(mesh, I, ue)
        else
            ring = geometry.rings[I[1], I[2]]
            ring.volume, _tah_volume_flux(eltype(f.n), geometry.frames[I].dual, ring.J, ue)
        end
        source, frequency, _ = _tah_pressure_source(st, f.pe[I], I; flux = flux[1], targets)
        nu[face] = max(nu[face], frequency)
        thermal[face] += volume * source / (gamma - 1)
        electric[face] +=
            volume * _tah_dot(ntuple(c -> Ji[c] - j[c], 3), ntuple(c -> E[c] - Q(f.Eohm[c][I]), 3))
        normal = face == 1 ? -1 : 1
        poynting[face] += normal * _tah_dot(_tah_cross(E, _tah_row(f.B, I)), area)
        enthalpy[face] += normal * gamma * Q(f.pe[I]) * _tah_dot(ue, area) / (gamma - 1)
    end
    return (
        nu = Tuple(nu),
        thermal_controller = Tuple(thermal),
        electric_controller = Tuple(electric),
        poynting = Tuple(poynting),
        enthalpy = Tuple(enthalpy),
    )
end

function _tah_contact_fields(st, f; frames = nothing)
    mesh, Q = st.mesh, _exact_rational
    for side in (1, mesh.n[1]), index in CartesianIndices(Base.tail(mesh.n))
        I = CartesianIndex((side, Tuple(index)...))
        _particle_stored_zero(f.Ecov[2][I]) && _particle_stored_zero(f.Ecov[3][I]) || throw(
            ArgumentError("annular contact tangential electric covectors must be stored zero"),
        )
        primal =
            frames === nothing ?
            _tah_primal(mesh, _tah_basis(mesh, I), first(_tah_metric(mesh, I))) : frames[I].primal
        actual = _tah_row(f.E, I)
        for c = 1:3
            intended = Q(f.Ecov[c][I])
            observed = _tah_dot(primal[c], actual)
            scale = sum(abs(primal[c][d] * actual[d]) for d = 1:3) + abs(intended)
            abs(observed - intended) <= Q(st.refresh_rtol) * scale || throw(
                ArgumentError(
                    "annular controlled electric reconstruction failed its relative gate",
                ),
            )
        end
    end
    return nothing
end

const _TAH_ENDPOINT_RAW_POWER_KEYS = (
    :kinetic_power,
    :particle_work,
    :grid_work,
    :current_work,
    :magnetic_power,
    :thermal_power,
    :pressure_work,
)
const _TAH_ENDPOINT_FACE_POWER_KEYS =
    (:poynting, :enthalpy, :electric_controller, :thermal_controller)
const _TAH_ENDPOINT_DEFECT_KEYS = (
    :lorentz_defect,
    :shape_defect,
    :ohm_defect,
    :magnetic_defect,
    :thermal_defect,
    :balance_defect,
    :logical_curl_defect,
    :pressure_assembly_defect,
)

function _tah_endpoint_receipt(
    saved,
    refreshed,
    fields,
    st,
    bath_energy = _tah_bath_energy(st.pressure_bath),
)
    _tah_report_valid(saved)
    _tah_report_valid(refreshed)
    contact = _tah_contact_observation(st, fields, _tah_pressure_targets(st, bath_energy))
    all(
        name -> getfield(saved, name) == getproperty(contact, name),
        (:nu, _TAH_ENDPOINT_FACE_POWER_KEYS...),
    ) || throw(
        ArgumentError("annular endpoint contact powers/relaxation differ from its actual fields"),
    )
    saved.divergence_tolerance == refreshed.divergence_tolerance ||
        throw(ArgumentError("annular endpoint divergence source allowance differs"))
    # Native derivative refresh is qualified by source work, while the saved
    # endpoint's own exact algebra/contact data remain unchanged. Signed defect
    # cancellation never supplies its own relative-error denominator.
    scale = zero(_CompositeQ)
    for receipt in (saved, refreshed)
        for name in _TAH_ENDPOINT_RAW_POWER_KEYS
            scale += abs(getfield(receipt, name))
        end
        for name in _TAH_ENDPOINT_FACE_POWER_KEYS
            scale += sum(abs, getfield(receipt, name))
        end
    end
    allowance = _exact_rational(st.refresh_rtol) * scale
    for name in (_TAH_ENDPOINT_RAW_POWER_KEYS..., _TAH_ENDPOINT_DEFECT_KEYS...)
        abs(getfield(saved, name) - getfield(refreshed, name)) <= allowance || throw(
            ArgumentError("annular endpoint power/defect failed its source-work refresh gate"),
        )
    end
    for name in _TAH_ENDPOINT_FACE_POWER_KEYS
        all(
            pair -> abs(pair[1] - pair[2]) <= allowance,
            zip(getfield(saved, name), getfield(refreshed, name)),
        ) || throw(ArgumentError("annular endpoint face power failed its source-work refresh gate"))
    end
    return nothing
end

function _tah_prepare_fields!(st, stage, rate, h::T, rf_gain, bath_energy) where {T}
    mesh, w, Q = st.mesh, st.work, _exact_rational
    f = w.fields
    foreach(p -> _tah_particle_values(p, mesh), stage.species)
    all(a -> all(isfinite, a), stage.beta) && all(p -> isfinite(p) && p >= 0, stage.pe) ||
        throw(ArgumentError("annular primary field/pressure stage is invalid"))
    _tah_normal_flux(st, stage.beta)
    # Geometry is recomputed once per preparation, never kept between calls.
    rings = _tah_ring_geometry(mesh)
    frames = _tah_node_frames(mesh, rings)
    divergence, tolerance = _tah_divergence(st, stage.beta, rings)
    _tah_moments!(st, stage.species, map(ring -> ring.volume, rings))
    copyto!(f.pe, stage.pe)
    for I in CartesianIndices(f.n)
        ring = rings[I[1], I[2]]
        contravariant = map(x -> x / ring.J, _tah_row(stage.beta, I))
        physical = _tah_transform(frames[I].primal, contravariant)
        covariant = _tah_tensor_apply(ring.tensor, contravariant)
        for c = 1:3
            f.B[c][I] = _tah_round(T, physical[c], "annular physical magnetic field")
            w.Bcov[c][I] = _tah_round(T, covariant[c], "annular magnetic covector")
        end
    end
    mixed_curl!(w.curlB, w.Bcov, mesh.op)
    mixed_gradient!(w.gradient, stage.pe, mesh.op)
    for I in CartesianIndices(f.n)
        (; primal, dual) = frames[I]
        J = rings[I[1], I[2]].J
        for c = 1:3
            # sigma=-1: actual current flux is minus the logical curl.
            w.alpha[c][I] = -w.curlB[c][I]
        end
        current = _tah_transform(primal, map(x -> x / J, _tah_row(w.alpha, I)))
        gradp = _tah_transform(dual, _tah_row(w.gradient, I))
        for c = 1:3
            f.J[c][I] = _tah_round(T, current[c], "annular physical current")
            f.gradp[c][I] = _tah_round(T, gradp[c], "annular physical pressure gradient")
        end
    end
    risk =
        _ohm_field_rows!(f.Eohm, f.ui, f.B, f.J, w.zero_current, f.gradp, f.ninv, zero(T), zero(T))
    all(a -> all(isfinite, a), f.Eohm) || throw(ArgumentError("annular Ohm field is not finite"))
    risk &&
        !_ohm_field_resolved(f.Eohm) &&
        throw(ArgumentError("annular Ohm field underflows as a whole"))
    electron_velocity!(f.ue, f.ui, f.J, f.n; nfloor = minimum(f.n))
    all(a -> all(isfinite, a), f.ue) ||
        throw(ArgumentError("annular electron velocity is not finite"))
    for I in CartesianIndices(f.n)
        (; primal, dual) = frames[I]
        J = rings[I[1], I[2]].J
        electric, electron = _tah_row(f.Eohm, I), _tah_row(f.ue, I)
        flux = _tah_volume_flux(T, dual, J, electron)
        face = I[1] == 1 || I[1] == mesh.n[1]
        for c = 1:3
            if face && c != 1
                f.Ecov[c][I] = zero(T)
            else
                # For a shaped contact the reciprocal radial direction is
                # normal to the wall. Preserve the actual normal E component.
                covariant = if face && !_tah_orthogonal(mesh)
                    _tah_dot(dual[1], electric) / _tah_dot(dual[1], dual[1])
                else
                    _tah_dot(primal[c], electric)
                end
                f.Ecov[c][I] = _tah_round(T, covariant, "annular electric covector")
            end
            w.U[c][I] = flux[c]
        end
        for c = 1:3
            f.E[c][I] =
                face ?
                _tah_round(
                    T,
                    dual[1][c] * Q(f.Ecov[1][I]),
                    "annular controlled physical electric field",
                ) : f.Eohm[c][I]
        end
    end
    _tah_contact_fields(st, f; frames)
    mixed_curl!(w.curlE, f.Ecov, mesh.op)
    for c = 1:3
        # beta_dot=-sigma*curl(Ecov)=+curl(Ecov).
        copyto!(rate.beta[c], w.curlE[c])
    end
    for side in (1, mesh.n[1]), index in CartesianIndices(Base.tail(mesh.n))
        I = CartesianIndex((side, Tuple(index)...))
        _particle_stored_zero(rate.beta[1][I]) ||
            throw(ArgumentError("annular electrical contact changed its frozen normal flux rate"))
    end
    mixed_divergence!(w.divue, w.U, mesh.op)
    nu = [zero(_CompositeQ), zero(_CompositeQ)]
    thermal = [zero(_CompositeQ), zero(_CompositeQ)]
    assembly = zero(_CompositeQ)
    gamma = Q(st.closure.γ)
    thermal_factor = gamma - 1
    targets = _tah_pressure_targets(st, bath_energy)
    rf_density, rf_pressure_gain = _tah_rf_pressure_source(st, rf_gain, thermal_factor)
    for I in CartesianIndices(f.n)
        J, volume = rings[I[1], I[2]].J, rings[I[1], I[2]].volume
        w.divue[I] = _tah_round(T, Q(w.divue[I]) / J, "annular electron divergence")
        # Every operand, including gamma, enters the canonical primitive as Q.
        raw = _electron_pressure_rate(
            (Q(f.pe[I]),),
            ntuple(c -> (Q(f.ue[c][I]),), 3),
            ntuple(c -> (Q(f.gradp[c][I]),), 3),
            (Q(w.divue[I]),),
            gamma,
            1,
            Val(3),
        )
        source, frequency, side = _tah_pressure_source(st, f.pe[I], I; targets)
        Q(h) * frequency <= 1 ||
            throw(ArgumentError("annular h*nu exceeds the SAT-only relaxation bound"))
        complete = raw + source
        if rf_density !== nothing
            complete += rf_pressure_gain * rf_density[I[1], I[2]]
        end
        rate.pe[I] =
            _tah_round(T, complete, "annular complete pressure rate"; preserve_nonzero = true)
        assembly += volume * (Q(rate.pe[I]) - complete) / thermal_factor
        if side != 0
            nu[side] = max(nu[side], frequency)
            thermal[side] += volume * source / thermal_factor
        end
    end
    grid = current = magnetic = pressure = A = zero(_CompositeQ)
    for I in CartesianIndices(f.n)
        (; J, volume, tensor) = rings[I[1], I[2]]
        E, Ji, j, ue = _tah_row(f.E, I), _tah_row(f.Ji, I), _tah_row(f.J, I), _tah_row(f.ue, I)
        grid += volume * _tah_dot(Ji, E)
        current += volume * _tah_dot(j, E)
        A += volume * _tah_dot(ue, _tah_row(f.gradp, I))
        pressure += volume * Q(rate.pe[I]) / thermal_factor
        logical_volume = volume / J
        covariant = _tah_tensor_apply(tensor, _tah_row(stage.beta, I))
        magnetic += logical_volume * _tah_dot(covariant, _tah_row(rate.beta, I)) / J
    end
    contact = _tah_contact_observation(st, f, targets; geometry = (; rings, frames))
    Tuple(nu) == contact.nu && Tuple(thermal) == contact.thermal_controller || throw(
        ArgumentError("annular consumed pressure source differs from its contact observation"),
    )
    budget = mixed_magnetic_rate_budget(w.Bcov, f.Ecov, w.alpha, rate.beta, mesh.op)
    # The canonical ledger's face orientation is positive; our order has sigma=-1.
    curl_defect = budget.magnetic_power + budget.current_work - budget.outward_poynting
    return (
        divergence = divergence,
        tolerance = tolerance,
        nu = Tuple(nu),
        grid = grid,
        current = current,
        magnetic = magnetic,
        pressure = pressure,
        A = A,
        poynting = contact.poynting,
        enthalpy = contact.enthalpy,
        electric = contact.electric_controller,
        thermal = Tuple(thermal),
        curl_defect = curl_defect,
        assembly = assembly,
    )
end

function _tah_stage_report(::Type{T}, h, data, kinetic, particle) where {T}
    lorentz = kinetic - particle
    shape = particle - data.grid
    ohm = data.grid - data.current + data.A - sum(data.electric)
    magnetic = data.magnetic + data.current + sum(data.poynting)
    thermal = data.pressure - sum(data.thermal) - data.A + sum(data.enthalpy)
    return ToroidalAnnulusStageReport{T}(
        h,
        data.divergence,
        data.tolerance,
        data.nu,
        kinetic,
        particle,
        data.grid,
        data.current,
        data.magnetic,
        data.pressure,
        data.A,
        data.poynting,
        data.enthalpy,
        data.electric,
        data.thermal,
        lorentz,
        shape,
        ohm,
        magnetic,
        thermal,
        lorentz + shape + ohm + magnetic + thermal,
        data.curl_defect,
        data.assembly,
    )
end
