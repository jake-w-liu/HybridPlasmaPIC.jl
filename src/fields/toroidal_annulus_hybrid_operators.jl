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
@inline _tah_stored(a, I) = (a[1][I], a[2][I], a[3][I])
@inline function _tah_put!(a, I, values)
    a[1][I], a[2][I], a[3][I] = values
    return nothing
end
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

function _tah_divergence(st, beta, metric)
    op, work = st.mesh.op, st.work
    mixed_divergence!(work.divbeta, beta, op)
    Q = _exact_rational
    bounds = (
        2 / Q(op.dx[1]),
        sum(abs ∘ Q, op.transverse[1].ky; init = zero(_CompositeQ)),
        sum(abs ∘ Q, op.transverse[2].ky; init = zero(_CompositeQ)),
    )
    bound = _tah_dot(bounds, map(a -> Q(maximum(abs, a)), beta))
    # The volume element of a ring is the same at every toroidal index.
    largest = maximum(abs, work.divbeta; dims = 3)
    residual = maximum(I -> Q(largest[I]) / metric.exact[I].J, CartesianIndices(metric.exact))
    scale = bound / minimum(section -> section.J, metric.exact)
    tolerance = Q(st.div_atol) + Q(st.div_rtol) * scale
    residual <= tolerance ||
        throw(ArgumentError("annular magnetic flux failed its fresh physical-divergence gate"))
    return residual, tolerance
end

@inline _tah_incoming_pressure(reservoir, I) = reservoir
@inline _tah_incoming_pressure(reservoir::Matrix, I) = reservoir[I[2], I[3]]

# The electron volume flux J*dual*u of one node.
@inline _tah_volume_flux(::Type{T}, metric, I, electron) where {T} =
    _tah_settle(T, "annular electron volume flux"; preserve_nonzero = true) do number
        section, turn = _tah_node(metric, number, I)
        flux = _tah_components(section.dual, turn, map(number, electron))
        map(x -> section.J * x, flux)
    end

# The part of a radial volume flux that enters through a wall, or zero between the walls.
@inline function _tah_inflow(mesh, I, flux)
    outward = I[1] == 1 ? -flux : I[1] == mesh.n[1] ? flux : zero(flux)
    return max(-outward, zero(flux))
end

# Exact face powers and the largest relaxation rate of each wall.
function _tah_contact_observation(st, f, targets, metric)
    mesh, Q, T = st.mesh, _exact_rational, eltype(f.n)
    gamma, measure = Q(st.closure.γ), _tah_face_measure(mesh)
    nu, thermal, electric, poynting, enthalpy =
        ntuple(_ -> [zero(_CompositeQ), zero(_CompositeQ)], 5)
    supplied, entered, work = ntuple(_ -> _ExactProductSum(), 3)
    for (face, side) in enumerate((1, mesh.n[1]))
        normal, target = face == 1 ? -1 : 1, targets[face]
        foreach(_reset_product_sum!, (supplied, entered))
        for j = 1:mesh.n[2]
            section = metric.exact[side, j]
            _reset_product_sum!(work)
            fastest = zero(T)
            # Horizontal and vertical parts of the energy flux densities of this ring.
            field_flux = heat_flux = (zero(_CompositeQ), zero(_CompositeQ))
            for k = 1:mesh.n[3]
                I = CartesianIndex(side, j, k)
                _, (sine, cosine) = _tah_node(metric, _ExactNumber(), I)
                electron = _tah_stored(f.ue, I)
                inflow = _tah_inflow(mesh, I, first(_tah_volume_flux(T, metric, I, electron)))
                if !iszero(inflow)
                    fastest = max(fastest, inflow)
                    _add_product!(supplied, -inflow, f.pe[I])
                    _add_product!(entered, inflow, one(T))
                    target isa _CompositeQ ||
                        _add_product!(supplied, inflow, _tah_incoming_pressure(target, I))
                end
                for c = 1:3
                    _add_product!(work, f.Ji[c][I], f.E[c][I])
                    _add_product!(work, -f.Ji[c][I], f.Eohm[c][I])
                    _add_product!(work, -f.J[c][I], f.E[c][I])
                    _add_product!(work, f.J[c][I], f.Eohm[c][I])
                end
                x, y, z = _tah_cross(_tah_row(f.E, I), _tah_row(f.B, I))
                field_flux = field_flux .+ (cosine * x + sine * y, z)
                pressure = Q(f.pe[I])
                x, y, z = map(u -> pressure * Q(u), electron)
                heat_flux = heat_flux .+ (cosine * x + sine * y, z)
            end
            # A volume over J times the radial weight is the logical area of a node.
            nu[face] = max(nu[face], Q(fastest) / (section.J * Q(mesh.op.sbp.H[side])))
            electric[face] += metric.volumes[side, j] * _exact_rational(work)
            area = map(x -> normal * section.J * measure * x, section.dual[1])
            poynting[face] += _tah_dot(field_flux, area)
            enthalpy[face] += _tah_dot(heat_flux, area)
        end
        gained = _exact_rational(supplied)
        target isa _CompositeQ && (gained += target * _exact_rational(entered))
        thermal[face] = gained * measure / (gamma - 1)
        enthalpy[face] *= gamma / (gamma - 1)
    end
    return (
        nu = Tuple(nu),
        thermal_controller = Tuple(thermal),
        electric_controller = Tuple(electric),
        poynting = Tuple(poynting),
        enthalpy = Tuple(enthalpy),
    )
end

function _tah_contact_fields(st, f, metric)
    mesh = st.mesh
    for side in (1, mesh.n[1]), index in CartesianIndices(Base.tail(mesh.n))
        I = CartesianIndex((side, Tuple(index)...))
        _particle_stored_zero(f.Ecov[2][I]) && _particle_stored_zero(f.Ecov[3][I]) || throw(
            ArgumentError("annular contact tangential electric covectors must be stored zero"),
        )
        intended, actual = _tah_stored(f.Ecov, I), _tah_stored(f.E, I)
        # How far each covariant component exceeds its allowance.
        function excess(number)
            section, turn = _tah_node(metric, number, I)
            field = map(number, actual)
            observed = _tah_components(section.primal, turn, field)
            sizes = _tah_magnitudes(section.primal, turn, field)
            return map(observed, sizes, map(number, intended)) do seen, size, goal
                abs(seen - goal) - number(st.refresh_rtol) * (size + abs(goal))
            end
        end
        _boris_accuracy_mode() && all(_bounded_nonpositive, excess(_BoundedNumber())) ||
            all(<=(0), excess(_ExactNumber())) ||
            throw(
                ArgumentError(
                    "annular controlled electric reconstruction failed its relative gate",
                ),
            )
    end
    return nothing
end

# The sums of the magnitudes of the terms whose sums are the scalar products of a Cartesian
# vector with the directions of a frame.
@inline function _tah_magnitudes(frame, (s, c), v)
    radial = abs(c * v[1]) + abs(s * v[2])
    return (
        abs(frame[1][1]) * radial + abs(frame[1][2] * v[3]),
        abs(frame[2][1]) * radial + abs(frame[2][2] * v[3]),
        abs(frame[3]) * (abs(s * v[1]) + abs(c * v[2])),
    )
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
    metric,
    bath_energy = _tah_bath_energy(st.pressure_bath),
)
    _tah_report_valid(saved)
    _tah_report_valid(refreshed)
    contact = _tah_contact_observation(st, fields, _tah_pressure_targets(st, bath_energy), metric)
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

# The covariant electric components of one node. The walls have no tangential field.
@inline function _tah_electric_covector(::Type{T}, mesh, metric, I, electric) where {T}
    context = "annular electric covector"
    if I[1] != 1 && I[1] != mesh.n[1]
        return _tah_settle(T, context) do number
            section, turn = _tah_node(metric, number, I)
            _tah_components(section.primal, turn, map(number, electric))
        end
    end
    normal = only(
        _tah_settle(T, context) do number
            section, turn = _tah_node(metric, number, I)
            field = map(number, electric)
            _tah_orthogonal(mesh) && return (_tah_components(section.primal, turn, field)[1],)
            # For a shaped contact the reciprocal radial direction is normal to the wall.
            # Preserve the actual normal E component.
            radial, vertical = section.dual[1]
            along = _tah_components(section.dual, turn, field)[1]
            (along / (radial * radial + vertical * vertical),)
        end,
    )
    return (normal, zero(T), zero(T))
end

# Exact sums over the toroidal index of one ring.
struct _TAHRingSums
    grid::_ExactProductSum
    current::_ExactProductSum
    advection::_ExactProductSum
    compression::_ExactProductSum
    rate::_ExactProductSum
    magnetic::NTuple{4,_ExactProductSum}
end
_TAHRingSums() =
    _TAHRingSums(ntuple(_ -> _ExactProductSum(), 5)..., ntuple(_ -> _ExactProductSum(), 4))

function _tah_prepare_fields!(st, stage, rate, h::T, rf_gain, bath_energy, metric) where {T}
    mesh, w, Q = st.mesh, st.work, _exact_rational
    f = w.fields
    foreach(p -> _tah_particle_values(p, mesh), stage.species)
    all(a -> all(isfinite, a), stage.beta) && all(p -> isfinite(p) && p >= 0, stage.pe) ||
        throw(ArgumentError("annular primary field/pressure stage is invalid"))
    _tah_normal_flux(st, stage.beta)
    divergence, tolerance = _tah_divergence(st, stage.beta, metric)
    _tah_moments!(st, stage.species, metric.volumes)
    copyto!(f.pe, stage.pe)
    for I in CartesianIndices(f.n)
        flux = _tah_stored(stage.beta, I)
        physical = _tah_settle(T, "annular physical magnetic field") do number
            section, turn = _tah_node(metric, number, I)
            _tah_cartesian(section.primal, turn, map(x -> number(x) / section.J, flux))
        end
        covariant = _tah_settle(T, "annular magnetic covector") do number
            section, _ = _tah_node(metric, number, I)
            _tah_tensor_apply(section.tensor, map(x -> number(x) / section.J, flux))
        end
        _tah_put!(f.B, I, physical)
        _tah_put!(w.Bcov, I, covariant)
    end
    mixed_curl!(w.curlB, w.Bcov, mesh.op)
    mixed_gradient!(w.gradient, stage.pe, mesh.op)
    for I in CartesianIndices(f.n)
        # sigma=-1: actual current flux is minus the logical curl.
        flux, slope = map(-, _tah_stored(w.curlB, I)), _tah_stored(w.gradient, I)
        density = _tah_settle(T, "annular physical current") do number
            section, turn = _tah_node(metric, number, I)
            _tah_cartesian(section.primal, turn, map(x -> number(x) / section.J, flux))
        end
        gradp = _tah_settle(T, "annular physical pressure gradient") do number
            section, turn = _tah_node(metric, number, I)
            _tah_cartesian(section.dual, turn, map(number, slope))
        end
        _tah_put!(w.alpha, I, flux)
        _tah_put!(f.J, I, density)
        _tah_put!(f.gradp, I, gradp)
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
        electric = _tah_stored(f.Eohm, I)
        covariant = _tah_electric_covector(T, mesh, metric, I, electric)
        _tah_put!(f.Ecov, I, covariant)
        _tah_put!(w.U, I, _tah_volume_flux(T, metric, I, _tah_stored(f.ue, I)))
        controlled = if I[1] == 1 || I[1] == mesh.n[1]
            _tah_settle(T, "annular controlled physical electric field") do number
                section, turn = _tah_node(metric, number, I)
                _tah_cartesian(section.dual, turn, map(number, covariant))
            end
        else
            electric
        end
        _tah_put!(f.E, I, controlled)
    end
    _tah_contact_fields(st, f, metric)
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
    gamma = Q(st.closure.γ)
    targets = _tah_pressure_targets(st, bath_energy)
    contact = _tah_contact_observation(st, f, targets, metric)
    all(frequency -> Q(h) * frequency <= 1, contact.nu) ||
        throw(ArgumentError("annular h*nu exceeds the SAT-only relaxation bound"))
    rf_density, rf_pressure_gain = _tah_rf_pressure_source(st, rf_gain, gamma - 1)
    heating = rf_density === nothing ? nothing : map(x -> rf_pressure_gain * x, rf_density)
    _tah_pressure_rate!(rate.pe, st, f, targets, heating, metric)
    grid = current = magnetic = pressure = A = compression = heated = zero(_CompositeQ)
    sums = _TAHRingSums()
    for ring in CartesianIndices(metric.volumes)
        section, volume = metric.exact[ring], metric.volumes[ring]
        _tah_sum_ring!(sums, f, w.divue, stage.beta, rate, ring)
        grid += volume * _exact_rational(sums.grid)
        current += volume * _exact_rational(sums.current)
        A += volume * _exact_rational(sums.advection)
        compression += volume * _exact_rational(sums.compression)
        pressure += volume * _exact_rational(sums.rate)
        magnetic +=
            volume * _tah_dot(section.tensor, map(_exact_rational, sums.magnetic)) / section.J^2
        heating === nothing || (heated += volume * mesh.n[3] * heating[ring])
    end
    # The rounding of the pressure rates: the stored rates less the exact ones.
    assembly = (pressure + A + gamma * compression - heated) / (gamma - 1)
    assembly -= sum(contact.thermal_controller)
    budget = mixed_magnetic_rate_budget(w.Bcov, f.Ecov, w.alpha, rate.beta, mesh.op)
    # The canonical ledger's face orientation is positive; our order has sigma=-1.
    curl_defect = budget.magnetic_power + budget.current_work - budget.outward_poynting
    return (
        divergence = divergence,
        tolerance = tolerance,
        nu = contact.nu,
        grid = grid,
        current = current,
        magnetic = magnetic,
        pressure = pressure / (gamma - 1),
        A = A,
        poynting = contact.poynting,
        enthalpy = contact.enthalpy,
        electric = contact.electric_controller,
        thermal = contact.thermal_controller,
        curl_defect = curl_defect,
        assembly = assembly,
    )
end

# Finish the electron divergence and round the complete pressure rate of every node once.
# `heating` is the exact radio-frequency source of each ring.
function _tah_pressure_rate!(rate, st, f, targets, heating, metric)
    mesh, w, T = st.mesh, st.work, eltype(rate)
    certified = _BoundedNumber()
    bounded_targets = map(target -> target isa Matrix ? target : certified(target), targets)
    bounded_heating = heating === nothing ? nothing : map(certified, heating)
    choose(::_ExactNumber, exact, bounded) = exact
    choose(::_BoundedNumber, exact, bounded) = bounded
    for I in CartesianIndices(rate)
        divergence = only(
            _tah_settle(T, "annular electron divergence") do number
                (number(w.divue[I]) / _tah_node(metric, number, I)[1].J,)
            end,
        )
        w.divue[I] = divergence
        electron, gradient = _tah_stored(f.ue, I), _tah_stored(f.gradp, I)
        inflow = _tah_inflow(mesh, I, w.U[1][I])
        rate[I] = only(
            _tah_settle(T, "annular complete pressure rate"; preserve_nonzero = true) do number
                pressure = number(f.pe[I])
                # Every operand, including gamma, enters the canonical primitive as a number.
                total = _electron_pressure_rate(
                    (pressure,),
                    map(x -> (number(x),), electron),
                    map(x -> (number(x),), gradient),
                    (number(divergence),),
                    number(st.closure.γ),
                    1,
                    Val(3),
                )
                if !iszero(inflow)
                    J = _tah_node(metric, number, I)[1].J
                    side = I[1] == 1 ? 1 : 2
                    target = choose(number, targets, bounded_targets)[side]
                    reservoir = number(_tah_incoming_pressure(target, I))
                    frequency = number(inflow) / (J * number(mesh.op.sbp.H[I[1]]))
                    total -= frequency * (pressure - reservoir)
                end
                if heating !== nothing
                    total += choose(number, heating, bounded_heating)[I[1], I[2]]
                end
                (total,)
            end,
        )
    end
    return nothing
end

function _tah_sum_ring!(sums, f, divue, beta, rate, ring)
    foreach(_reset_product_sum!, (sums.grid, sums.current, sums.advection))
    foreach(_reset_product_sum!, (sums.compression, sums.rate, sums.magnetic...))
    unit = one(eltype(divue))
    for k in axes(divue, 3)
        I = CartesianIndex(ring, k)
        for c = 1:3
            _add_product!(sums.grid, f.Ji[c][I], f.E[c][I])
            _add_product!(sums.current, f.J[c][I], f.E[c][I])
            _add_product!(sums.advection, f.ue[c][I], f.gradp[c][I])
        end
        _add_product!(sums.compression, f.pe[I], divue[I])
        _add_product!(sums.rate, rate.pe[I], unit)
        flux, change = _tah_stored(beta, I), _tah_stored(rate.beta, I)
        # The order of the metric tensor (g11, g12, g22, g33).
        _add_product!(sums.magnetic[1], flux[1], change[1])
        _add_product!(sums.magnetic[2], flux[1], change[2])
        _add_product!(sums.magnetic[2], flux[2], change[1])
        _add_product!(sums.magnetic[3], flux[2], change[2])
        _add_product!(sums.magnetic[4], flux[3], change[3])
    end
    return nothing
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
