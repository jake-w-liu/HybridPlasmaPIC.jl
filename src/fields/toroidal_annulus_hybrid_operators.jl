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
        E = vector(),
        Ecov = vector(),
        J = vector(),
        pe = scalar(),
        gradp = vector(),
        ninv = scalar(),
        ue = vector(),
    )
end
_tah_field_arrays(f) =
    (f.n, f.Ji..., f.ui..., f.B..., f.E..., f.Ecov..., f.J..., f.pe, f.gradp..., f.ninv, f.ue...)

# A node on a wall stands for the half cell between the face of the wall and the middle of the
# first cell. The face has no tangential electric field, no electron flux and the initial magnetic
# flux. A derivative across this half cell therefore has to start from the value on the face. This
# adds the difference between the node and the face, divided by the signed thickness that comes
# with each wall, to the derivative of the mesh. The sums of the energies then have no terms on the
# walls. The magnetic field also stays free of divergence, because the face keeps its flux.
_tah_walls(mesh) = ((1, mesh.op.sbp.H[1]), (mesh.n[1], -mesh.op.sbp.H[end]))

function _tah_divergence(st, beta, metric)
    op, work = st.mesh.op, st.work
    mixed_divergence!(work.divbeta, beta, op)
    for ((side, thickness), face) in zip(_tah_walls(st.mesh), st._normal_flux)
        for (index, node) in enumerate(CartesianIndices(Base.tail(st.mesh.n)))
            flux = face[index]::eltype(work.divbeta)
            work.divbeta[side, node] += (beta[1][side, node] - flux) / thickness
        end
    end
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

# The exact power that each reservoir supplies and the largest relaxation rate of each wall.
function _tah_contact_observation(st, f, targets, metric)
    mesh, Q, T = st.mesh, _exact_rational, eltype(f.n)
    gamma, measure = Q(st.closure.γ), _tah_face_measure(mesh)
    nu, thermal = ntuple(_ -> [zero(_CompositeQ), zero(_CompositeQ)], 2)
    supplied, entered = _ExactProductSum(), _ExactProductSum()
    for (face, side) in enumerate((1, mesh.n[1]))
        target = targets[face]
        target === nothing && continue
        foreach(_reset_product_sum!, (supplied, entered))
        for j = 1:mesh.n[2]
            fastest = zero(T)
            for k = 1:mesh.n[3]
                I = CartesianIndex(side, j, k)
                flux = first(_tah_volume_flux(T, metric, I, _tah_stored(f.ue, I)))
                inflow = _tah_inflow(mesh, I, flux)
                iszero(inflow) && continue
                fastest = max(fastest, inflow)
                _add_product!(supplied, -inflow, f.pe[I])
                _add_product!(entered, inflow, one(T))
                target isa _CompositeQ ||
                    _add_product!(supplied, inflow, _tah_incoming_pressure(target, I))
            end
            # A volume over J times the radial weight is the logical area of a node.
            rate = Q(fastest) / (metric.exact[side, j].J * Q(mesh.op.sbp.H[side]))
            nu[face] = max(nu[face], rate)
        end
        gained = _exact_rational(supplied)
        target isa _CompositeQ && (gained += target * _exact_rational(entered))
        thermal[face] = gained * measure / (gamma - 1)
    end
    return (nu = Tuple(nu), thermal_controller = Tuple(thermal))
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
    saved.nu == contact.nu && saved.thermal_controller == contact.thermal_controller || throw(
        ArgumentError("annular endpoint contact powers/relaxation differ from its actual fields"),
    )
    saved.divergence_tolerance == refreshed.divergence_tolerance ||
        throw(ArgumentError("annular endpoint divergence source allowance differs"))
    saved.divergence == refreshed.divergence ||
        throw(ArgumentError("annular endpoint divergence differs from the saved magnetic flux"))
    # Native derivative refresh is qualified by source work, while the saved
    # endpoint's own exact algebra/contact data remain unchanged. Signed defect
    # cancellation never supplies its own relative-error denominator.
    scale = zero(_CompositeQ)
    for receipt in (saved, refreshed)
        for name in _TAH_ENDPOINT_RAW_POWER_KEYS
            scale += abs(getfield(receipt, name))
        end
        scale += sum(abs, receipt.thermal_controller)
    end
    allowance = _exact_rational(st.refresh_rtol) * scale
    for name in (_TAH_ENDPOINT_RAW_POWER_KEYS..., _TAH_ENDPOINT_DEFECT_KEYS...)
        abs(getfield(saved, name) - getfield(refreshed, name)) <= allowance || throw(
            ArgumentError("annular endpoint power/defect failed its source-work refresh gate"),
        )
    end
    all(abs.(saved.thermal_controller .- refreshed.thermal_controller) .<= allowance) ||
        throw(ArgumentError("annular endpoint face power failed its source-work refresh gate"))
    return nothing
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

function _tah_prepare_fields!(
    st,
    stage,
    rate,
    h::T,
    rf_gain,
    bath_energy,
    metric,
    stored_E,
) where {T}
    mesh, w, Q = st.mesh, st.work, _exact_rational
    f = w.fields
    foreach(p -> _tah_particle_values(p, mesh), stage.species)
    all(a -> all(isfinite, a), stage.beta) && all(p -> isfinite(p) && p >= 0, stage.pe) ||
        throw(ArgumentError("annular primary field/pressure stage is invalid"))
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
    risk = _ohm_field_rows!(f.E, f.ui, f.B, f.J, w.zero_current, f.gradp, f.ninv, zero(T), zero(T))
    all(a -> all(isfinite, a), f.E) || throw(ArgumentError("annular Ohm field is not finite"))
    risk &&
        !_ohm_field_resolved(f.E, stored_E) &&
        throw(ArgumentError("annular Ohm field underflows as a whole"))
    electron_velocity!(f.ue, f.ui, f.J, f.n; nfloor = minimum(f.n))
    all(a -> all(isfinite, a), f.ue) ||
        throw(ArgumentError("annular electron velocity is not finite"))
    for I in CartesianIndices(f.n)
        electric = _tah_stored(f.E, I)
        covariant = _tah_settle(T, "annular electric covector") do number
            section, turn = _tah_node(metric, number, I)
            _tah_components(section.primal, turn, map(number, electric))
        end
        _tah_put!(f.Ecov, I, covariant)
        _tah_put!(w.U, I, _tah_volume_flux(T, metric, I, _tah_stored(f.ue, I)))
    end
    mixed_curl!(w.curlE, f.Ecov, mesh.op)
    for c = 1:3
        # beta_dot=-sigma*curl(Ecov)=+curl(Ecov).
        copyto!(rate.beta[c], w.curlE[c])
    end
    mixed_divergence!(w.divue, w.U, mesh.op)
    for (side, thickness) in _tah_walls(mesh), node in CartesianIndices(Base.tail(mesh.n))
        rate.beta[2][side, node] -= f.Ecov[3][side, node] / thickness
        rate.beta[3][side, node] += f.Ecov[2][side, node] / thickness
        w.divue[side, node] += w.U[1][side, node] / thickness
    end
    gamma = Q(st.closure.γ)
    targets = _tah_pressure_targets(st, bath_energy)
    contact = _tah_contact_observation(st, f, targets, metric)
    all(frequency -> Q(h) * frequency <= 1, contact.nu) ||
        throw(ArgumentError("annular h*nu exceeds the SAT-only relaxation bound"))
    rf_density, rf_pressure_gain = _tah_rf_pressure_source(st, rf_gain, gamma - 1)
    heating = rf_density === nothing ? nothing : map(x -> rf_pressure_gain * x, rf_density)
    for I in CartesianIndices(w.divue)
        w.divue[I] = only(_tah_settle(T, "annular electron divergence") do number
            (number(w.divue[I]) / _tah_node(metric, number, I)[1].J,)
        end)
    end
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
    curl_defect = budget.magnetic_power + budget.current_work
    return (
        divergence = divergence,
        tolerance = tolerance,
        nu = contact.nu,
        grid = grid,
        current = current,
        magnetic = magnetic,
        pressure = pressure / (gamma - 1),
        A = A,
        thermal = contact.thermal_controller,
        curl_defect = curl_defect,
        assembly = assembly,
    )
end

# Round the complete pressure rate of every node once using the physical divergence.
# `heating` is the exact radio-frequency source of each ring.
function _tah_pressure_rate!(rate, st, f, targets, heating, metric)
    mesh, w, T = st.mesh, st.work, eltype(rate)
    certified = _BoundedNumber()
    bounded_targets = map(targets) do target
        target isa Union{Nothing,Matrix} ? target : certified(target)
    end
    bounded_heating = heating === nothing ? nothing : map(certified, heating)
    choose(::_ExactNumber, exact, bounded) = exact
    choose(::_BoundedNumber, exact, bounded) = bounded
    for I in CartesianIndices(rate)
        divergence = w.divue[I]
        electron, gradient = _tah_stored(f.ue, I), _tah_stored(f.gradp, I)
        side = I[1] == 1 ? 1 : 2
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
                if !iszero(inflow) && targets[side] !== nothing
                    J = _tah_node(metric, number, I)[1].J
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
    ohm = data.grid - data.current + data.A
    magnetic = data.magnetic + data.current
    thermal = data.pressure - sum(data.thermal) - data.A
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
